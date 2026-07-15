"""
style_encoder.py — Style Encoder Module for Deep Analog

The Style Encoder is the "Brain" of the Deep Analog system (Section 6.1).
It extracts a latent style vector V_style from a user-provided reference
image (a film photograph), capturing the global "mood" and tonal character.

Architecture:
  1. Swin Transformer backbone → high-dimensional feature vector
  2. Style Projection Head → compact V_style ∈ R^{style_dim}

The style vector conditions both the 3D LUT Generator (tone mapping)
and the Film Physics Module (halation + grain parameters).

This module intentionally decouples from the content encoder:
  - Style Encoder: processes the REFERENCE image (film photo)
  - Content Encoder: processes the SOURCE image (digital photo to enhance)
  This ensures style is transferable across any content.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple

from swin_transformer import SwinTransformer, swin_tiny, swin_nano


class StyleProjectionHead(nn.Module):
    """
    Projects the high-dimensional Swin feature vector into a compact
    style representation V_style.

    The projection uses a 2-layer MLP with:
      - Bottleneck architecture (reduce → expand if needed)
      - LayerNorm for training stability
      - GELU activation for smooth gradients

    Additionally outputs physics parameters (halation radius, grain density)
    via a separate linear branch.
    """

    def __init__(self, in_dim: int, style_dim: int = 256,
                 hidden_dim: int = 512, dropout: float = 0.1,
                 num_physics_params: int = 8):
        super().__init__()
        self.style_dim = style_dim
        self.num_physics_params = num_physics_params

        # Main style projection
        self.style_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, style_dim),
        )

        # Physics parameter prediction branch
        # Predicts: [halation_spread_r, halation_spread_g, halation_spread_b,
        #            halation_intensity, grain_size, grain_intensity_r,
        #            grain_intensity_g, grain_intensity_b]
        self.physics_head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_physics_params),
            nn.Softplus(),  # Ensure positive values for physical parameters
        )

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            features: (B, in_dim) from Swin backbone

        Returns:
            dict with:
                "v_style": (B, style_dim) — main style vector for LUT conditioning
                "physics_params": (B, num_physics_params) — physical effect parameters
        """
        v_style = self.style_proj(features)
        physics_params = self.physics_head(features)

        return {
            "v_style": v_style,
            "physics_params": physics_params,
        }


class StyleEncoder(nn.Module):
    """
    Complete Style Encoder: Swin Transformer backbone + Style Projection.

    This is the primary module to instantiate for Deep Analog training.

    Usage:
        encoder = StyleEncoder(variant="swin_tiny", style_dim=256)
        ref_image = torch.randn(4, 3, 224, 224)
        output = encoder(ref_image)
        v_style = output["v_style"]          # (4, 256)
        physics = output["physics_params"]   # (4, 8)
    """

    def __init__(self, variant: str = "swin_tiny", style_dim: int = 256,
                 hidden_dim: int = 512, img_size: int = 224,
                 window_size: int = 7, drop_path_rate: float = 0.1,
                 dropout: float = 0.1, num_physics_params: int = 8):
        super().__init__()
        self.variant = variant
        self.style_dim = style_dim

        # Build Swin Transformer backbone
        if variant == "swin_tiny":
            self.backbone = swin_tiny(
                img_size=img_size, window_size=window_size,
                drop_path_rate=drop_path_rate
            )
        elif variant == "swin_nano":
            self.backbone = swin_nano(
                img_size=img_size, window_size=window_size,
                drop_path_rate=drop_path_rate
            )
        else:
            raise ValueError(f"Unknown variant: {variant}. Use 'swin_tiny' or 'swin_nano'.")

        # Get backbone output dimension
        backbone_dim = self.backbone.get_feature_dim()

        # Style projection head
        self.projection = StyleProjectionHead(
            in_dim=backbone_dim,
            style_dim=style_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            num_physics_params=num_physics_params,
        )

    def forward(self, ref_image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract style representation from a reference film image.

        Args:
            ref_image: (B, 3, H, W) reference image in [0, 1] range

        Returns:
            dict with "v_style", "physics_params", "backbone_features"
        """
        # Extract features through Swin backbone
        features = self.backbone(ref_image)  # (B, backbone_dim)

        # Project to style space
        output = self.projection(features)
        output["backbone_features"] = features

        return output

    def get_style_dim(self) -> int:
        return self.style_dim

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_backbone(self, freeze: bool = True):
        """Freeze/unfreeze the Swin backbone (useful for fine-tuning)."""
        for param in self.backbone.parameters():
            param.requires_grad = not freeze

    def summary(self) -> str:
        total = self.get_num_params()
        trainable = self.get_trainable_params()
        backbone_dim = self.backbone.get_feature_dim()
        return (
            f"StyleEncoder(\n"
            f"  variant={self.variant},\n"
            f"  backbone_dim={backbone_dim},\n"
            f"  style_dim={self.style_dim},\n"
            f"  total_params={total:,},\n"
            f"  trainable_params={trainable:,}\n"
            f")"
        )
