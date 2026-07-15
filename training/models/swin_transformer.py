"""
swin_transformer.py — From-Scratch Swin Transformer Implementation

A complete, self-contained implementation of the Swin Transformer backbone
(Ze Liu et al., ICCV 2021) for use as the Style Encoder in Deep Analog.

This implementation follows the original paper precisely:
  - Hierarchical feature maps via patch merging
  - Window-based multi-head self-attention (W-MSA)
  - Shifted window partitioning (SW-MSA) with cyclic shift
  - Relative position bias
  - Efficient batch computation for shifted windows via attention masking

Architecture (Swin-T configuration for Deep Analog):
  Stage 1: dim=96,  blocks=2, heads=3,  resolution=H/4  x W/4
  Stage 2: dim=192, blocks=2, heads=6,  resolution=H/8  x W/8
  Stage 3: dim=384, blocks=6, heads=12, resolution=H/16 x W/16
  Stage 4: dim=768, blocks=2, heads=24, resolution=H/32 x W/32

Reference:
  [5] Z. Liu et al., "Swin Transformer: Hierarchical Vision Transformer
      using Shifted Windows," ICCV, 2021.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List


# ============================================================
# Utility Functions
# ============================================================

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition feature map into non-overlapping windows.

    Args:
        x: (B, H, W, C) input feature map
        window_size: M, the side length of each square window

    Returns:
        windows: (num_windows * B, M, M, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    # (B, H//M, M, W//M, M, C) -> (B, H//M, W//M, M, M, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int,
                   H: int, W: int) -> torch.Tensor:
    """
    Reverse window_partition: merge windows back into feature map.

    Args:
        windows: (num_windows * B, M, M, C)
        window_size: M
        H, W: original feature map spatial dimensions

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size,
                     window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    x = x.view(B, H, W, -1)
    return x


def create_attention_mask(H: int, W: int, window_size: int,
                          shift_size: int, device: torch.device) -> torch.Tensor:
    """
    Create the attention mask for shifted window self-attention.

    After cyclic-shifting the feature map, some windows contain patches
    from non-adjacent regions. The mask ensures that self-attention is
    only computed between patches that were originally neighbors.

    Args:
        H, W: feature map spatial dimensions
        window_size: M
        shift_size: typically M // 2
        device: torch device

    Returns:
        attn_mask: (num_windows, M*M, M*M) float tensor
                   0 where attention is allowed, -100 where masked
    """
    # Create a region index map
    img_mask = torch.zeros((1, H, W, 1), device=device)
    h_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )
    w_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )

    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1

    # Partition into windows
    mask_windows = window_partition(img_mask, window_size)  # (nW, M, M, 1)
    mask_windows = mask_windows.view(-1, window_size * window_size)  # (nW, M*M)

    # Compare regions: patches in the same region get 0, different get -100
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0))
    attn_mask = attn_mask.masked_fill(attn_mask == 0, float(0.0))

    return attn_mask


# ============================================================
# Core Components
# ============================================================

class PatchEmbedding(nn.Module):
    """
    Patch Embedding: splits the input image into non-overlapping patches
    and projects each patch into a C-dimensional embedding.

    For Swin-T: patch_size=4, so a 224x224 image → 56x56 = 3136 tokens.
    Each 4x4x3 = 48-dimensional patch is linearly projected to C=96.
    """

    def __init__(self, img_size: int = 224, patch_size: int = 4,
                 in_channels: int = 3, embed_dim: int = 96,
                 norm_layer: Optional[nn.Module] = None):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim

        # Linear projection via Conv2d with kernel=stride=patch_size
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """
        Args:
            x: (B, C, H, W) input image

        Returns:
            x: (B, H', W', embed_dim) patch embeddings
            H', W': spatial dimensions after patching
        """
        B, C, H, W = x.shape
        # Ensure divisible by patch_size (pad if necessary)
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        x = self.proj(x)  # (B, embed_dim, H/patch, W/patch)
        Hp, Wp = x.shape[2], x.shape[3]
        x = x.permute(0, 2, 3, 1)  # (B, H', W', C)
        x = self.norm(x)
        return x, Hp, Wp


class PatchMerging(nn.Module):
    """
    Patch Merging Layer: reduces spatial resolution by 2x while doubling
    channel dimension, analogous to strided convolution in CNNs.

    Concatenates features from 2x2 neighboring patches (→ 4C dimensions)
    then projects down to 2C via a linear layer.
    """

    def __init__(self, dim: int, norm_layer: nn.Module = nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> Tuple[torch.Tensor, int, int]:
        """
        Args:
            x: (B, H, W, C)
            H, W: spatial dimensions

        Returns:
            x: (B, H/2, W/2, 2C)
        """
        B, _, _, C = x.shape

        # Pad if dimensions are odd
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
            H += pad_h
            W += pad_w

        # Gather 2x2 neighborhoods
        x0 = x[:, 0::2, 0::2, :]  # (B, H/2, W/2, C) — top-left
        x1 = x[:, 1::2, 0::2, :]  # bottom-left
        x2 = x[:, 0::2, 1::2, :]  # top-right
        x3 = x[:, 1::2, 1::2, :]  # bottom-right

        x = torch.cat([x0, x1, x2, x3], dim=-1)  # (B, H/2, W/2, 4C)
        x = self.norm(x)
        x = self.reduction(x)  # (B, H/2, W/2, 2C)

        return x, H // 2, W // 2


class WindowAttention(nn.Module):
    """
    Window-based Multi-Head Self-Attention (W-MSA / SW-MSA).

    Computes self-attention within each local window of size M x M.
    Includes learned relative position bias B ∈ R^{M²×M²} per head.

    Attention(Q, K, V) = SoftMax(QK^T / √d + B) V

    The relative position bias is parameterized as a smaller table
    B_hat ∈ R^{(2M-1)×(2M-1)} indexed by relative coordinates.
    """

    def __init__(self, dim: int, window_size: int, num_heads: int,
                 qkv_bias: bool = True, attn_drop: float = 0.0,
                 proj_drop: float = 0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        # QKV projection (combined for efficiency)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # Relative position bias table
        # B_hat has (2M-1) * (2M-1) entries for all possible relative positions
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Compute the relative position index for each pair in the window
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))  # (2, M, M)
        coords_flat = torch.flatten(coords, 1)  # (2, M*M)

        # Relative coordinates between all pairs
        relative_coords = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2, M², M²)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # (M², M², 2)

        # Shift to start from 0
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1

        # Flatten to 1D index into bias table
        relative_position_index = relative_coords.sum(-1)  # (M², M²)
        self.register_buffer("relative_position_index", relative_position_index)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (num_windows * B, M*M, C) — flattened window tokens
            mask: (num_windows, M*M, M*M) or None — attention mask for SW-MSA

        Returns:
            x: (num_windows * B, M*M, C)
        """
        B_, N, C = x.shape  # N = M * M

        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B_, nH, N, head_dim)
        q, k, v = qkv.unbind(0)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B_, nH, N, N)

        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(N, N, -1)  # (M², M², nH)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        # Apply attention mask for shifted windows
        if mask is not None:
            nW = mask.shape[0]  # number of windows
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        # Weighted sum
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class SwinTransformerBlock(nn.Module):
    """
    A single Swin Transformer block.

    Each block consists of:
      1. LayerNorm → (Shifted) Window Multi-Head Self-Attention → Residual
      2. LayerNorm → MLP (2-layer with GELU) → Residual

    Consecutive blocks alternate between regular (W-MSA, shift_size=0)
    and shifted (SW-MSA, shift_size=M//2) window partitioning.
    """

    def __init__(self, dim: int, num_heads: int, window_size: int = 7,
                 shift_size: int = 0, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, drop: float = 0.0,
                 attn_drop: float = 0.0, drop_path: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        # Layer 1: (S)W-MSA
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim, window_size=window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop
        )

        # Stochastic depth (drop path)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        # Layer 2: MLP
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor, H: int, W: int,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (B, H, W, C)
            H, W: spatial dimensions
            attn_mask: precomputed mask for shifted windows

        Returns:
            x: (B, H, W, C)
        """
        B, _, _, C = x.shape
        shortcut = x

        # Norm + prepare for windowing
        x = self.norm1(x)

        # Pad feature map to multiples of window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        if pad_b > 0 or pad_r > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        Hp, Wp = x.shape[1], x.shape[2]

        # Cyclic shift for SW-MSA
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # Partition into windows
        x_windows = window_partition(shifted_x, self.window_size)  # (nW*B, M, M, C)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # (nW*B, M², C)

        # Window attention
        attn_windows = self.attn(x_windows, mask=attn_mask)  # (nW*B, M², C)

        # Merge windows back
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)

        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        # Remove padding
        if pad_b > 0 or pad_r > 0:
            x = x[:, :H, :W, :].contiguous()

        # Residual connection
        x = shortcut + self.drop_path(x)

        # MLP
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class DropPath(nn.Module):
    """
    Stochastic Depth: randomly drops entire residual branches during training.
    Regularization technique from Huang et al. (2016).
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x

        keep_prob = 1 - self.drop_prob
        # Create random tensor with shape (B, 1, 1, ..., 1)
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        output = x / keep_prob * random_tensor
        return output


class SwinStage(nn.Module):
    """
    A single stage of the Swin Transformer, consisting of:
      1. Multiple Swin Transformer Blocks (alternating W-MSA / SW-MSA)
      2. Optional Patch Merging layer (downsampling) at the end

    The attention mask for shifted windows is precomputed once and reused
    across all shifted blocks in the stage for efficiency.
    """

    def __init__(self, dim: int, depth: int, num_heads: int,
                 window_size: int = 7, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, drop: float = 0.0,
                 attn_drop: float = 0.0, drop_path: float = 0.0,
                 downsample: bool = True):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.window_size = window_size
        self.shift_size = window_size // 2

        # Build blocks: even index → W-MSA (shift=0), odd index → SW-MSA (shift=M//2)
        if isinstance(drop_path, (list, tuple)):
            drop_path_rates = drop_path
        else:
            drop_path_rates = [drop_path] * depth

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else self.shift_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path_rates[i],
            )
            for i in range(depth)
        ])

        # Downsample at end of stage (except the last stage)
        self.downsample = PatchMerging(dim) if downsample else None

    def forward(self, x: torch.Tensor, H: int, W: int) -> Tuple[torch.Tensor, int, int]:
        """
        Args:
            x: (B, H, W, C)

        Returns:
            x: (B, H', W', C') where H'=H/2, C'=2C if downsampled
        """
        # Precompute attention mask for shifted blocks
        Hp = int(np.ceil(H / self.window_size)) * self.window_size
        Wp = int(np.ceil(W / self.window_size)) * self.window_size

        attn_mask = create_attention_mask(Hp, Wp, self.window_size,
                                          self.shift_size, x.device)

        for blk in self.blocks:
            mask = attn_mask if blk.shift_size > 0 else None
            x = blk(x, H, W, attn_mask=mask)

        # Downsample
        if self.downsample is not None:
            x, H, W = self.downsample(x, H, W)

        return x, H, W


# ============================================================
# Full Swin Transformer Backbone
# ============================================================

class SwinTransformer(nn.Module):
    """
    Complete Swin Transformer backbone for Deep Analog Style Encoding.

    Configuration presets:
      Swin-T: C=96,  layers=(2,2,6,2), heads=(3,6,12,24)   ~28M params
      Swin-S: C=96,  layers=(2,2,18,2), heads=(3,6,12,24)  ~50M params
      Swin-Nano: C=64, layers=(2,2,4,2), heads=(2,4,8,16)  ~10M params (custom, for Colab)

    Output: a feature vector of dimension `embed_dim * 8` (e.g., 768 for Swin-T)
    obtained by global average pooling over the Stage 4 feature map.

    Args:
        img_size: input image resolution (square)
        patch_size: patch embedding patch size
        in_channels: number of input channels (3 for RGB)
        embed_dim: base embedding dimension C
        depths: number of Swin blocks per stage
        num_heads: number of attention heads per stage
        window_size: attention window size M
        mlp_ratio: MLP expansion ratio
        drop_rate: dropout rate
        attn_drop_rate: attention dropout rate
        drop_path_rate: stochastic depth rate
    """

    # Preset configurations
    CONFIGS = {
        "swin_nano": {
            "embed_dim": 64,
            "depths": (2, 2, 4, 2),
            "num_heads": (2, 4, 8, 16),
        },
        "swin_tiny": {
            "embed_dim": 96,
            "depths": (2, 2, 6, 2),
            "num_heads": (3, 6, 12, 24),
        },
        "swin_small": {
            "embed_dim": 96,
            "depths": (2, 2, 18, 2),
            "num_heads": (3, 6, 12, 24),
        },
    }

    def __init__(self, img_size: int = 224, patch_size: int = 4,
                 in_channels: int = 3, embed_dim: int = 96,
                 depths: Tuple[int, ...] = (2, 2, 6, 2),
                 num_heads: Tuple[int, ...] = (3, 6, 12, 24),
                 window_size: int = 7, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, drop_rate: float = 0.0,
                 attn_drop_rate: float = 0.0, drop_path_rate: float = 0.1):
        super().__init__()
        self.num_stages = len(depths)
        self.embed_dim = embed_dim
        self.num_features = embed_dim * (2 ** (self.num_stages - 1))  # 8C for 4 stages

        # Patch Embedding
        self.patch_embed = PatchEmbedding(
            img_size=img_size, patch_size=patch_size,
            in_channels=in_channels, embed_dim=embed_dim,
            norm_layer=nn.LayerNorm
        )
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Stochastic depth decay rule
        total_depth = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]

        # Build stages
        self.stages = nn.ModuleList()
        for i_stage in range(self.num_stages):
            stage_dim = embed_dim * (2 ** i_stage)
            stage_depth = depths[i_stage]

            # Gather drop_path rates for this stage
            depth_offset = sum(depths[:i_stage])
            stage_dpr = dpr[depth_offset:depth_offset + stage_depth]

            stage = SwinStage(
                dim=stage_dim,
                depth=stage_depth,
                num_heads=num_heads[i_stage],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=stage_dpr,
                downsample=(i_stage < self.num_stages - 1),  # No downsample in last stage
            )
            self.stages.append(stage)

        # Final normalization
        self.norm = nn.LayerNorm(self.num_features)

        # Global average pooling (adaptive)
        self.avgpool = nn.AdaptiveAvgPool1d(1)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights following the original Swin implementation."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract hierarchical features through all stages.

        Args:
            x: (B, 3, H, W) input image

        Returns:
            features: (B, num_features) global feature vector
        """
        # Patch embedding
        x, H, W = self.patch_embed(x)  # (B, H/4, W/4, C)
        x = self.pos_drop(x)

        # Pass through stages
        for stage in self.stages:
            x, H, W = stage(x, H, W)

        # Final norm and pooling
        x = self.norm(x)  # (B, H', W', num_features)
        x = x.permute(0, 3, 1, 2).contiguous()  # (B, C, H', W')
        x = x.flatten(2)  # (B, C, H'*W')
        x = self.avgpool(x).flatten(1)  # (B, num_features)

        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)

    def get_feature_dim(self) -> int:
        """Return the output feature dimension."""
        return self.num_features

    @classmethod
    def from_config(cls, config_name: str, **kwargs) -> 'SwinTransformer':
        """Create a Swin Transformer from a preset configuration name."""
        assert config_name in cls.CONFIGS, \
            f"Unknown config: {config_name}. Choose from {list(cls.CONFIGS.keys())}"
        config = cls.CONFIGS[config_name].copy()
        config.update(kwargs)
        return cls(**config)


# ============================================================
# Convenience constructors
# ============================================================

def swin_nano(**kwargs) -> SwinTransformer:
    """Swin-Nano: lightweight variant for Colab training (~10M params)."""
    return SwinTransformer.from_config("swin_nano", **kwargs)


def swin_tiny(**kwargs) -> SwinTransformer:
    """Swin-T: standard configuration from the original paper (~28M params)."""
    return SwinTransformer.from_config("swin_tiny", **kwargs)


def swin_small(**kwargs) -> SwinTransformer:
    """Swin-S: larger variant with more Stage 3 blocks (~50M params)."""
    return SwinTransformer.from_config("swin_small", **kwargs)
