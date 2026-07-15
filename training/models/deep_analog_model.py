"""
deep_analog_model.py — Full Deep Analog Model Assembly

Assembles the complete Deep Analog pipeline by connecting:
  1. Style Encoder (Swin Transformer) → V_style + physics_params
  2. Style-Conditioned 3D LUT Generator → color-graded output
  3. Film Physics Module → halation + grain synthesis

Three training modes (matching the data pipeline's target structure):
  - "lut":     Input → Expert Color (LUT branch only)
  - "physics": LUT-graded → LUT-graded + Halation + Grain (physics branch only)
  - "e2e":     Input → Full Film Emulation (end-to-end, both branches)

This module also defines the training losses:
  - L1 reconstruction loss (primary)
  - PSNR monitoring
  - LUT smoothness regularization (prevents discontinuous color mapping)
  - LUT monotonicity regularization (encourages S-curve behavior)
  - Physics parameter regularization (prevent extreme values)

Usage:
    model = DeepAnalog(variant="swin_nano", mode="e2e")
    source = torch.randn(4, 3, 480, 640)  # digital photo
    reference = torch.randn(4, 3, 224, 224)  # film reference
    target = torch.randn(4, 3, 480, 640)  # expert retouched

    output = model(source, reference)
    losses = model.compute_losses(output, target)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Optional

from style_encoder import StyleEncoder
from lut_generator import StyleConditionedLUTGenerator
from film_physics import FilmPhysicsModule


class DeepAnalog(nn.Module):
    """
    Complete Deep Analog model for style-conditioned film emulation.

    Architecture Overview (end-to-end mode):
      Reference Image → [Style Encoder] → V_style + physics_params
                                              ↓               ↓
      Source Image → [Content Encoder] →  [LUT Branch]   [Physics Branch]
                                              ↓               ↓
                                         LUT-graded  →  Halation + Grain → Output

    Training modes:
      "lut"     — Only LUT branch is active. Target: expert-retouched color.
      "physics" — Only physics branch. Input: LUT-graded. Target: combined effects.
      "e2e"     — Full pipeline. Input: raw digital. Target: full film emulation.

    Args:
        variant: Swin Transformer variant ("swin_tiny" or "swin_nano")
        style_dim: dimension of the style vector
        num_luts: number of learnable basis 3D LUTs
        lut_dim: resolution of each LUT (D³ grid)
        ref_size: expected input size for reference images
        content_resolution: downsampled resolution for content encoder
        mode: training mode — "lut", "physics", or "e2e"
    """

    VALID_MODES = ("lut", "physics", "e2e")

    def __init__(self, variant: str = "swin_nano", style_dim: int = 256,
                 num_luts: int = 5, lut_dim: int = 33,
                 ref_size: int = 224, content_resolution: int = 256,
                 drop_path_rate: float = 0.1, mode: str = "lut"):
        super().__init__()
        assert mode in self.VALID_MODES, f"mode must be one of {self.VALID_MODES}"
        self.style_dim = style_dim
        self.ref_size = ref_size
        self.mode = mode

        # Module 1: Style Encoder (the "Brain") — always active
        self.style_encoder = StyleEncoder(
            variant=variant,
            style_dim=style_dim,
            img_size=ref_size,
            drop_path_rate=drop_path_rate,
        )

        # Module 2: LUT Generator (photometric response)
        # Active in "lut" and "e2e" modes
        self.lut_generator = StyleConditionedLUTGenerator(
            style_dim=style_dim,
            num_luts=num_luts,
            lut_dim=lut_dim,
            input_resolution=content_resolution,
        )

        # Module 3: Film Physics (optical response — halation + grain)
        # Active in "physics" and "e2e" modes
        self.film_physics = FilmPhysicsModule()

    def set_mode(self, mode: str):
        """Switch training mode at runtime (for phased training)."""
        assert mode in self.VALID_MODES, f"mode must be one of {self.VALID_MODES}"
        self.mode = mode

    def forward(self, source: torch.Tensor,
                reference: torch.Tensor,
                mode: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass with mode-dependent pipeline routing.

        Args:
            source: (B, 3, H, W) source image in [0, 1]
            reference: (B, 3, H_ref, W_ref) reference film image in [0, 1]
            mode: override instance mode for this call (optional)

        Returns:
            dict with all intermediate and final outputs
        """
        active_mode = mode or self.mode

        # Resize reference to expected encoder input if needed
        if reference.shape[-2:] != (self.ref_size, self.ref_size):
            reference = F.interpolate(
                reference, size=(self.ref_size, self.ref_size),
                mode='bilinear', align_corners=False
            )

        # Step 1: Extract style from reference (always)
        style_output = self.style_encoder(reference)
        v_style = style_output["v_style"]        # (B, style_dim)
        physics_params = style_output["physics_params"]  # (B, 8)

        output = {
            "v_style": v_style,
            "physics_params": physics_params,
            "mode": active_mode,
        }

        # Step 2: Route through active branches based on mode
        if active_mode == "lut":
            # LUT branch only — target is expert-retouched color
            lut_output = self.lut_generator(source, v_style)
            output["output"] = lut_output["output"]
            output["lut"] = lut_output["lut"]
            output["lut_weights"] = lut_output["weights"]
            output["lut_output"] = lut_output["output"]

        elif active_mode == "physics":
            # Physics branch only — source is already LUT-graded,
            # target includes halation + grain effects
            physics_output = self.film_physics(source, physics_params)
            output["output"] = physics_output["output"]
            output["halation_glow"] = physics_output["halation_glow"]
            output["grain_noise"] = physics_output["grain_noise"]
            output["decoded_params"] = physics_output["decoded_params"]
            # No LUT in this mode
            output["lut"] = None
            output["lut_weights"] = None

        elif active_mode == "e2e":
            # Full pipeline: LUT → Physics
            lut_output = self.lut_generator(source, v_style)
            lut_graded = lut_output["output"]

            physics_output = self.film_physics(lut_graded, physics_params)

            output["output"] = physics_output["output"]
            output["lut"] = lut_output["lut"]
            output["lut_weights"] = lut_output["weights"]
            output["lut_output"] = lut_graded
            output["halation_glow"] = physics_output["halation_glow"]
            output["grain_noise"] = physics_output["grain_noise"]
            output["decoded_params"] = physics_output["decoded_params"]

        return output

    def forward_with_style(self, source: torch.Tensor,
                            v_style: torch.Tensor,
                            physics_params: Optional[torch.Tensor] = None,
                            mode: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass with pre-computed style vector.
        Useful for applying the same style to multiple images efficiently.
        """
        active_mode = mode or self.mode
        lut_output = self.lut_generator(source, v_style)
        result = dict(lut_output)

        if active_mode in ("physics", "e2e") and physics_params is not None:
            base = lut_output["output"] if active_mode == "e2e" else source
            physics_output = self.film_physics(base, physics_params)
            result["output"] = physics_output["output"]
            result.update({k: v for k, v in physics_output.items() if k != "output"})

        return result


# ============================================================
# Loss Functions
# ============================================================

class DeepAnalogLoss(nn.Module):
    """
    Combined loss function for Deep Analog training.

    Mode-aware: applies different loss components depending on training mode.

    Components:
      1. L1 Reconstruction — primary pixel-wise loss (all modes)
      2. LUT Smoothness — adjacent LUT entry consistency (lut + e2e modes)
      3. LUT Monotonicity — encourages physically plausible tone curves (lut + e2e)
      4. Physics Regularization — prevents extreme halation/grain params (physics + e2e)

    Args:
        lambda_smooth: weight for LUT smoothness regularization
        lambda_monotone: weight for monotonicity regularization
        lambda_physics_reg: weight for physics parameter regularization
    """

    def __init__(self, lambda_smooth: float = 1.0,
                 lambda_monotone: float = 10.0,
                 lambda_physics_reg: float = 0.01):
        super().__init__()
        self.lambda_smooth = lambda_smooth
        self.lambda_monotone = lambda_monotone
        self.lambda_physics_reg = lambda_physics_reg

        self.l1_loss = nn.L1Loss()

    def lut_smoothness_loss(self, lut: torch.Tensor) -> torch.Tensor:
        """
        Smoothness regularization: penalizes large differences between
        adjacent entries in the 3D LUT to ensure smooth color gradients.
        """
        dr = (lut[:, :, 1:, :, :] - lut[:, :, :-1, :, :]) ** 2
        dg = (lut[:, :, :, 1:, :] - lut[:, :, :, :-1, :]) ** 2
        db = (lut[:, :, :, :, 1:] - lut[:, :, :, :, :-1]) ** 2
        return (dr.mean() + dg.mean() + db.mean()) / 3.0

    def lut_monotonicity_loss(self, lut: torch.Tensor) -> torch.Tensor:
        """
        Monotonicity regularization: soft constraint encouraging monotonic
        tone curves. Penalizes negative gradients along diagonal.
        """
        dr_r = lut[:, 0, 1:, :, :] - lut[:, 0, :-1, :, :]
        dg_g = lut[:, 1, :, 1:, :] - lut[:, 1, :, :-1, :]
        db_b = lut[:, 2, :, :, 1:] - lut[:, 2, :, :, :-1]

        mono_loss = (
            F.relu(-dr_r).pow(2).mean() +
            F.relu(-dg_g).pow(2).mean() +
            F.relu(-db_b).pow(2).mean()
        ) / 3.0
        return mono_loss

    def physics_regularization(self, physics_params: torch.Tensor) -> torch.Tensor:
        """
        Regularize physics parameters to stay in reasonable physical ranges.
        The style encoder's Softplus already ensures positivity; we add L2
        regularization to prevent extreme values (e.g., massive blur radii).
        """
        return physics_params.pow(2).mean()

    def forward(self, output: Dict[str, torch.Tensor],
                target: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute mode-aware losses.

        Args:
            output: dict from DeepAnalog.forward() — must include "mode" key
            target: (B, 3, H, W) target image in [0, 1]

        Returns:
            dict of individual losses and total loss
        """
        pred = output["output"]
        mode = output.get("mode", "lut")
        lut = output.get("lut")

        losses = {}

        # Primary reconstruction loss (always active)
        losses["l1"] = self.l1_loss(pred, target)
        losses["total"] = losses["l1"]

        # LUT regularization (active in lut and e2e modes)
        if lut is not None and mode in ("lut", "e2e"):
            losses["smooth"] = self.lut_smoothness_loss(lut) * self.lambda_smooth
            losses["monotone"] = self.lut_monotonicity_loss(lut) * self.lambda_monotone
            losses["total"] = losses["total"] + losses["smooth"] + losses["monotone"]

        # Physics regularization (active in physics and e2e modes)
        if mode in ("physics", "e2e"):
            physics_params = output.get("physics_params")
            if physics_params is not None:
                losses["physics_reg"] = self.physics_regularization(physics_params) * self.lambda_physics_reg
                losses["total"] = losses["total"] + losses["physics_reg"]

        # Metrics (not part of loss, for monitoring)
        with torch.no_grad():
            mse = F.mse_loss(pred, target)
            losses["psnr"] = 10 * torch.log10(1.0 / (mse + 1e-8))
            losses["mse"] = mse

        return losses


# ============================================================
# Model Factory
# ============================================================

def build_deep_analog(config: str = "colab_default") -> tuple:
    """
    Factory function to build model + loss with predefined configurations.

    Configs:
      "colab_default" — Swin-Nano, suitable for Colab free tier (T4 GPU)
      "full" — Swin-Tiny, full paper configuration
      "debug" — minimal config for debugging
    """
    configs = {
        "colab_default": {
            "variant": "swin_nano",
            "style_dim": 192,
            "num_luts": 5,
            "lut_dim": 33,
            "ref_size": 224,
            "content_resolution": 256,
            "drop_path_rate": 0.1,
            "lambda_smooth": 1.0,
            "lambda_monotone": 10.0,
        },
        "full": {
            "variant": "swin_tiny",
            "style_dim": 256,
            "num_luts": 5,
            "lut_dim": 33,
            "ref_size": 224,
            "content_resolution": 256,
            "drop_path_rate": 0.1,
            "lambda_smooth": 1.0,
            "lambda_monotone": 10.0,
        },
        "debug": {
            "variant": "swin_nano",
            "style_dim": 64,
            "num_luts": 3,
            "lut_dim": 17,
            "ref_size": 112,
            "content_resolution": 128,
            "drop_path_rate": 0.0,
            "lambda_smooth": 0.5,
            "lambda_monotone": 5.0,
        },
    }

    assert config in configs, f"Unknown config: {config}. Choose from {list(configs.keys())}"
    cfg = configs[config]

    model = DeepAnalog(
        variant=cfg["variant"],
        style_dim=cfg["style_dim"],
        num_luts=cfg["num_luts"],
        lut_dim=cfg["lut_dim"],
        ref_size=cfg["ref_size"],
        content_resolution=cfg["content_resolution"],
        drop_path_rate=cfg["drop_path_rate"],
    )

    criterion = DeepAnalogLoss(
        lambda_smooth=cfg["lambda_smooth"],
        lambda_monotone=cfg["lambda_monotone"],
    )

    return model, criterion
