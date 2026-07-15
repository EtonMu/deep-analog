"""
lut_generator.py — Style-Conditioned 3D LUT Generator (The "Engine")

Implements the Conditional 3D LUT Generator from the Deep Analog architecture
(Section 6.2). This module extends the Image-Adaptive 3D LUT framework
(Zeng et al., TPAMI 2022 [1]) with style conditioning from the Swin
Transformer encoder.

Architecture:
  1. Content Encoder (lightweight CNN) — extracts spatial features from
     the downsampled source image
  2. Fusion Block — concatenates content features with style vector V_style
  3. Weight Predictor (FC layers) — predicts fusion weights for basis LUTs
  4. Basis 3D LUTs (learnable) — N basis LUTs of size D³×3
  5. Differentiable Trilinear Interpolation — applies the weighted LUT

The key innovation over the baseline [1] is that the Weight Predictor
is conditioned on V_style, allowing a single model to generate different
tone mappings for different film stock references.

Interface compatibility:
  This module is designed to be a drop-in replacement for the original
  Image-Adaptive-3DLUT model, maintaining the same input/output contract
  while adding style conditioning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Dict, Tuple


# ============================================================
# Differentiable Trilinear Interpolation
# ============================================================

class TrilinearInterpolation(nn.Module):
    """
    Differentiable 3D LUT application via grid_sample.

    Maps each pixel's RGB value through a 3D lookup table using
    trilinear interpolation. Fully differentiable for end-to-end training.

    This replaces the original C++/CUDA extension from Zeng et al.
    with a pure PyTorch implementation using F.grid_sample.
    """

    def __init__(self):
        super().__init__()

    def forward(self, lut: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """
        Apply a 3D LUT to an image via trilinear interpolation.

        Args:
            lut: (B, 3, D, D, D) — 3D lookup table
            image: (B, 3, H, W) — input image in [0, 1]

        Returns:
            output: (B, 3, H, W) — color-transformed image
        """
        B, C, H, W = image.shape

        # Prepare sampling grid from image pixel values
        # grid_sample expects coordinates in [-1, 1]
        grid = image.permute(0, 2, 3, 1).unsqueeze(1)  # (B, 1, H, W, 3)
        grid = grid * 2.0 - 1.0  # Map [0,1] -> [-1,1]

        # Sample the LUT
        # lut shape: (B, 3, D, D, D) — treat as 3D volume
        output = F.grid_sample(
            lut, grid,
            mode='bilinear', padding_mode='border', align_corners=True
        )
        output = output.squeeze(2)  # (B, 3, H, W)

        return output


# ============================================================
# Content Encoder (Lightweight CNN)
# ============================================================

class ContentEncoder(nn.Module):
    """
    Lightweight CNN to extract spatial content features from the
    downsampled source image.

    This is intentionally simple — the "intelligence" comes from
    the Swin Transformer style encoder. The content encoder only
    needs to capture basic spatial statistics of the input image
    to guide pixel-adaptive weight prediction.

    Architecture: 5 conv layers with progressive downsampling
    Output: flattened feature vector
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 16):
        super().__init__()

        self.features = nn.Sequential(
            # Layer 1: 256 -> 128
            nn.Conv2d(in_channels, base_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            # Layer 2: 128 -> 64
            nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),

            # Layer 3: 64 -> 32
            nn.Conv2d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),

            # Layer 4: 32 -> 16
            nn.Conv2d(base_channels * 4, base_channels * 8, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),

            # Layer 5: 16 -> 8
            nn.Conv2d(base_channels * 8, base_channels * 8, 3, stride=2, padding=1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) downsampled source image

        Returns:
            features: (B, base_channels * 8) content feature vector
        """
        x = self.features(x)
        x = self.pool(x)
        x = x.flatten(1)
        return x

    def get_output_dim(self, base_channels: int = 16) -> int:
        return base_channels * 8


# ============================================================
# Style-Conditioned Weight Predictor
# ============================================================

class FusionWeightPredictor(nn.Module):
    """
    Fusion Block + Weight Predictor.

    Concatenates the content features with the style vector V_style,
    then predicts the mixing weights for the basis 3D LUTs.

    This is where style conditioning happens: the same digital photo
    will receive different LUT weights depending on which film stock
    reference was provided.

    Weights are normalized via softmax to sum to 1, ensuring the
    output LUT is a valid convex combination of the basis LUTs.
    """

    def __init__(self, content_dim: int, style_dim: int,
                 num_luts: int = 5, hidden_dim: int = 256):
        super().__init__()
        self.num_luts = num_luts

        fused_dim = content_dim + style_dim

        self.predictor = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_luts),
        )

    def forward(self, content_features: torch.Tensor,
                v_style: torch.Tensor) -> torch.Tensor:
        """
        Args:
            content_features: (B, content_dim)
            v_style: (B, style_dim)

        Returns:
            weights: (B, num_luts) — softmax-normalized basis LUT weights
        """
        # Fusion: simple concatenation
        fused = torch.cat([content_features, v_style], dim=1)
        weights = self.predictor(fused)
        weights = F.softmax(weights, dim=1)
        return weights


# ============================================================
# Complete Style-Conditioned 3D LUT Generator
# ============================================================

class StyleConditionedLUTGenerator(nn.Module):
    """
    The complete "Engine" module of Deep Analog.

    Given a source image and a style vector (from the Style Encoder),
    this module:
      1. Extracts content features from the downsampled source
      2. Fuses content + style features
      3. Predicts basis LUT weights
      4. Blends learnable basis 3D LUTs into a target LUT
      5. Applies the LUT to the full-resolution source via trilinear interpolation

    The output is a color-graded image that approximates the non-linear
    sensitometric response (S-curve) of the target film stock.

    Args:
        style_dim: dimension of V_style from the Style Encoder
        num_luts: number of learnable basis 3D LUTs
        lut_dim: resolution of each 3D LUT (D×D×D)
        content_base_channels: base channel width for the content CNN
        hidden_dim: hidden dimension in the weight predictor
        input_resolution: expected input size for the content encoder
    """

    def __init__(self, style_dim: int = 256, num_luts: int = 5,
                 lut_dim: int = 33, content_base_channels: int = 16,
                 hidden_dim: int = 256, input_resolution: int = 256):
        super().__init__()
        self.style_dim = style_dim
        self.num_luts = num_luts
        self.lut_dim = lut_dim
        self.input_resolution = input_resolution

        # Content encoder
        self.content_encoder = ContentEncoder(
            in_channels=3, base_channels=content_base_channels
        )
        content_dim = content_base_channels * 8  # 128

        # Fusion + weight predictor
        self.weight_predictor = FusionWeightPredictor(
            content_dim=content_dim,
            style_dim=style_dim,
            num_luts=num_luts,
            hidden_dim=hidden_dim,
        )

        # Learnable basis 3D LUTs
        # Each LUT maps RGB -> RGB, stored as (3, D, D, D)
        # Initialized as identity mapping (input = output)
        self.basis_luts = nn.ParameterList([
            nn.Parameter(self._init_identity_lut(lut_dim))
            for _ in range(num_luts)
        ])

        # Trilinear interpolation operator
        self.trilinear = TrilinearInterpolation()

    def _init_identity_lut(self, dim: int) -> torch.Tensor:
        """
        Initialize a 3D LUT as the identity mapping.

        For the identity LUT, the output RGB at position (r, g, b)
        equals (r, g, b) normalized to [0, 1].
        """
        # Create coordinate grids
        coords = torch.linspace(0, 1, dim)
        r, g, b = torch.meshgrid(coords, coords, coords, indexing='ij')

        # Stack as (3, D, D, D) — channel ordering matches RGB
        lut = torch.stack([r, g, b], dim=0)

        # Add small random perturbation to break symmetry
        lut = lut + torch.randn_like(lut) * 0.01

        return lut

    def blend_luts(self, weights: torch.Tensor) -> torch.Tensor:
        """
        Blend basis LUTs using predicted weights.

        Args:
            weights: (B, num_luts)

        Returns:
            blended_lut: (B, 3, D, D, D)
        """
        B = weights.shape[0]

        # Stack all basis LUTs: (num_luts, 3, D, D, D)
        basis = torch.stack([lut for lut in self.basis_luts], dim=0)

        # Weighted sum: (B, num_luts, 1, 1, 1, 1) * (1, num_luts, 3, D, D, D)
        weights = weights.view(B, self.num_luts, 1, 1, 1, 1)
        basis = basis.unsqueeze(0).expand(B, -1, -1, -1, -1, -1)

        blended = (weights * basis).sum(dim=1)  # (B, 3, D, D, D)

        return blended

    def forward(self, source_image: torch.Tensor,
                v_style: torch.Tensor,
                source_lowres: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Generate and apply a style-conditioned 3D LUT.

        Args:
            source_image: (B, 3, H, W) full-resolution source in [0, 1]
            v_style: (B, style_dim) style vector from Style Encoder
            source_lowres: (B, 3, h, w) optional pre-downsampled source
                           for the content encoder. If None, auto-downsamples.

        Returns:
            dict with:
                "output": (B, 3, H, W) — color-graded output image
                "lut": (B, 3, D, D, D) — the generated 3D LUT
                "weights": (B, num_luts) — basis LUT weights
                "content_features": (B, content_dim) — content features
        """
        B = source_image.shape[0]

        # Downsample for content encoder if needed
        if source_lowres is None:
            source_lowres = F.interpolate(
                source_image,
                size=(self.input_resolution, self.input_resolution),
                mode='bilinear', align_corners=False
            )

        # Extract content features
        content_features = self.content_encoder(source_lowres)  # (B, content_dim)

        # Predict basis LUT weights
        weights = self.weight_predictor(content_features, v_style)  # (B, num_luts)

        # Blend basis LUTs
        blended_lut = self.blend_luts(weights)  # (B, 3, D, D, D)

        # Apply LUT to full-resolution image
        output = self.trilinear(blended_lut, source_image)  # (B, 3, H, W)

        # Clamp output to valid range
        output = torch.clamp(output, 0.0, 1.0)

        return {
            "output": output,
            "lut": blended_lut,
            "weights": weights,
            "content_features": content_features,
        }

    def export_lut_cube(self, lut: torch.Tensor, filepath: str, title: str = "DeepAnalog"):
        """
        Export a 3D LUT in .cube format (industry standard).

        Args:
            lut: (3, D, D, D) single LUT tensor
            filepath: output .cube file path
            title: LUT title string
        """
        D = lut.shape[1]
        lut_np = lut.detach().cpu().numpy()

        with open(filepath, 'w') as f:
            f.write(f"TITLE \"{title}\"\n")
            f.write(f"LUT_3D_SIZE {D}\n")
            f.write(f"DOMAIN_MIN 0.0 0.0 0.0\n")
            f.write(f"DOMAIN_MAX 1.0 1.0 1.0\n\n")

            # .cube format iterates: B fastest, then G, then R
            for r in range(D):
                for g in range(D):
                    for b in range(D):
                        rv = float(lut_np[0, r, g, b])
                        gv = float(lut_np[1, r, g, b])
                        bv = float(lut_np[2, r, g, b])
                        f.write(f"{rv:.6f} {gv:.6f} {bv:.6f}\n")
