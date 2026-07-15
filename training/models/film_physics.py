"""
film_physics.py — Differentiable Film Physics Module for Deep Analog

Implements two physically-grounded, fully differentiable simulation branches:

  1. Halation Branch:
     Models light diffusion through film emulsion layers (Spencer et al.,
     SIGGRAPH 1995). Bright highlights scatter through the film base with
     wavelength-dependent Gaussian PSF — red penetrates furthest, blue least.
     Implementation: threshold → per-channel Gaussian blur → screen blend.

  2. Grain Branch:
     Models silver-halide crystal noise with intensity-dependent visibility
     (Ameur et al., IEEE TIP 2023 / Hurter-Driffield curve). Grain is most
     visible in midtones, suppressed in shadows and saturated highlights.
     Implementation: spatially-correlated noise × H-D modulation curve.

Both branches are parameterized by the style encoder's physics_params vector,
making the synthesis fully data-driven and end-to-end trainable.

Physics parameter layout (8-dim vector from StyleProjectionHead):
  [0:3] halation_spread_rgb   — per-channel PSF sigma (pixels)
  [3]   halation_intensity     — overall halation strength
  [4]   grain_size             — spatial correlation sigma
  [5:8] grain_intensity_rgb    — per-channel noise amplitude
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Optional, Tuple


class DifferentiableGaussianBlur(nn.Module):
    """
    Applies a Gaussian blur with a differentiable, dynamically-sized kernel.

    Unlike fixed-kernel blurs, this module constructs the Gaussian kernel from
    a sigma parameter at forward time, allowing gradient flow back through sigma.
    Uses separable (1D horizontal + 1D vertical) convolution for efficiency.

    The kernel is built per-sample to support batch-varying sigma values.
    """

    def __init__(self, max_kernel_size: int = 51):
        super().__init__()
        self.max_kernel_size = max_kernel_size

    def _make_gaussian_kernel_1d(self, sigma: torch.Tensor, size: int) -> torch.Tensor:
        """
        Build a 1D Gaussian kernel from sigma. Fully differentiable.

        Args:
            sigma: (B,) or scalar — standard deviation(s)
            size: kernel width (must be odd)

        Returns:
            (B, 1, size) normalized kernel
        """
        device = sigma.device
        half = size // 2
        x = torch.arange(-half, half + 1, dtype=torch.float32, device=device)  # (size,)
        x = x.unsqueeze(0)  # (1, size)
        sigma = sigma.unsqueeze(-1).clamp(min=0.5)  # (B, 1) — clamp to avoid div-by-zero

        kernel = torch.exp(-0.5 * (x / sigma) ** 2)
        kernel = kernel / (kernel.sum(dim=-1, keepdim=True) + 1e-8)
        return kernel.unsqueeze(1)  # (B, 1, size)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """
        Apply per-channel Gaussian blur with dynamic sigma.

        Args:
            x: (B, C, H, W) image tensor
            sigma: (B, C) per-channel sigma values

        Returns:
            (B, C, H, W) blurred image
        """
        B, C, H, W = x.shape

        # Determine kernel size from max sigma (cover ±3σ)
        max_sigma = sigma.max().item()
        ksize = min(int(6 * max_sigma + 1) | 1, self.max_kernel_size)  # ensure odd
        if ksize < 3:
            ksize = 3
        pad = ksize // 2

        output = torch.zeros_like(x)
        for c in range(C):
            channel = x[:, c:c+1, :, :]  # (B, 1, H, W)
            s = sigma[:, c]  # (B,)

            # Build separable kernels
            k1d = self._make_gaussian_kernel_1d(s, ksize)  # (B, 1, ksize)

            # For efficiency with varying sigma per sample, process per-sample
            # (in practice batches are small enough that this is fine)
            blurred = []
            for b in range(B):
                kh = k1d[b:b+1]  # (1, 1, ksize)
                kw = kh.permute(0, 1, 2).unsqueeze(-1)  # (1, 1, ksize, 1)
                kh_2d = kh.unsqueeze(-1)                  # (1, 1, ksize, 1) → vert
                kw_2d = kh.unsqueeze(-2)                  # (1, 1, 1, ksize) → horiz

                ch = channel[b:b+1]
                # Horizontal pass
                ch = F.pad(ch, [pad, pad, 0, 0], mode='reflect')
                ch = F.conv2d(ch, kw_2d, padding=0)
                # Vertical pass
                ch = F.pad(ch, [0, 0, pad, pad], mode='reflect')
                ch = F.conv2d(ch, kh_2d, padding=0)
                blurred.append(ch)

            output[:, c:c+1, :, :] = torch.cat(blurred, dim=0)

        return output


class HalationBranch(nn.Module):
    """
    Differentiable halation synthesis.

    Physical model:
      1. Extract soft highlight mask using a differentiable sigmoid threshold
      2. Apply wavelength-dependent Gaussian PSF (red > green > blue spread)
      3. Composite with screen blending: out = 1 - (1 - base)(1 - halation)

    The highlight threshold is learned implicitly — we use a soft threshold
    centered at ~0.85 luminance to extract bright regions.

    Args:
        max_kernel_size: maximum convolution kernel size for PSF
        base_threshold: center of the sigmoid soft threshold (luminance 0-1)
        threshold_sharpness: steepness of the sigmoid transition
    """

    def __init__(self, max_kernel_size: int = 51,
                 base_threshold: float = 0.86,
                 threshold_sharpness: float = 20.0):
        super().__init__()
        self.blur = DifferentiableGaussianBlur(max_kernel_size)
        self.base_threshold = base_threshold
        self.threshold_sharpness = threshold_sharpness

    def forward(self, image: torch.Tensor,
                spread_rgb: torch.Tensor,
                intensity: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            image: (B, 3, H, W) input image in [0, 1]
            spread_rgb: (B, 3) per-channel PSF sigma
            intensity: (B, 1) overall halation strength

        Returns:
            dict with "halation_output", "halation_glow", "highlight_mask"
        """
        # BT.709 luminance
        lum = (0.2126 * image[:, 0:1] +
               0.7152 * image[:, 1:2] +
               0.0722 * image[:, 2:3])  # (B, 1, H, W)

        # Soft highlight mask (differentiable approximation of step function)
        highlight_mask = torch.sigmoid(
            self.threshold_sharpness * (lum - self.base_threshold)
        )  # (B, 1, H, W)

        # Isolate highlights for each channel
        highlights = image * highlight_mask  # (B, 3, H, W)

        # Apply wavelength-dependent Gaussian PSF
        # spread_rgb controls the blur radius per channel
        glow = self.blur(highlights, spread_rgb)  # (B, 3, H, W)

        # Scale by intensity parameter
        glow = glow * intensity.unsqueeze(-1).unsqueeze(-1)  # broadcast (B,1) → (B,1,1,1)

        # Screen blend: mimics light accumulation on the emulsion
        # screen(a, b) = 1 - (1 - a)(1 - b) = a + b - ab
        output = image + glow - image * glow
        output = output.clamp(0, 1)

        return {
            "halation_output": output,
            "halation_glow": glow,
            "highlight_mask": highlight_mask,
        }


class GrainBranch(nn.Module):
    """
    Differentiable intensity-dependent grain synthesis.

    Physical model (H-D curve):
      Grain visibility follows the Hurter-Driffield characteristic curve:
        - Shadows: few developed crystals → low grain
        - Midtones: optimal exposure → maximum grain visibility
        - Highlights: saturated emulsion → reduced visible grain

      Modulation curve: M(L) = 4 * L * (1 - L)  [parabolic approximation]
      with adjustable peak position via bias term.

    Spatial correlation:
      Real film grain has characteristic clumping due to crystal aggregation.
      We model this as Gaussian-filtered white noise, where the filter sigma
      controls the grain size (larger sigma = coarser grain).

    Args:
        midtone_peak: luminance value where grain is maximal (default 0.45)
    """

    def __init__(self, midtone_peak: float = 0.45):
        super().__init__()
        self.midtone_peak = midtone_peak

    def _hd_modulation(self, luminance: torch.Tensor) -> torch.Tensor:
        """
        Hurter-Driffield inspired intensity modulation curve.
        Peaks at midtones, suppressed in shadows and highlights.

        M(L) = 4 * L^a * (1 - L)^b  (normalized so max ≈ 1)

        Uses smooth power functions to allow the peak position to shift.
        """
        # Shift peak from 0.5 to midtone_peak using asymmetric exponents
        # When midtone_peak = 0.45: a ≈ 0.82, b ≈ 1.0
        p = self.midtone_peak
        # Solve: a/(a+b) = p → a = p*b/(1-p), normalize with b=1
        a = p / (1 - p + 1e-8)
        b = 1.0

        L = luminance.clamp(1e-4, 1 - 1e-4)
        curve = L.pow(a) * (1 - L).pow(b)

        # Normalize so peak value ≈ 1
        peak_val = p ** a * (1 - p) ** b
        curve = curve / (peak_val + 1e-8)

        return curve.clamp(0, 1)

    def forward(self, image: torch.Tensor,
                grain_size: torch.Tensor,
                grain_intensity_rgb: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            image: (B, 3, H, W) input image in [0, 1]
            grain_size: (B, 1) spatial correlation sigma
            grain_intensity_rgb: (B, 3) per-channel noise amplitude

        Returns:
            dict with "grain_output", "grain_noise", "modulation_mask"
        """
        B, C, H, W = image.shape
        device = image.device

        # BT.709 luminance for modulation
        lum = (0.2126 * image[:, 0:1] +
               0.7152 * image[:, 1:2] +
               0.0722 * image[:, 2:3])  # (B, 1, H, W)

        # H-D modulation mask: grain visibility as function of luminance
        modulation = self._hd_modulation(lum)  # (B, 1, H, W)

        # Generate white noise
        noise = torch.randn(B, C, H, W, device=device)

        # Apply spatial correlation via Gaussian filtering
        # grain_size controls the "clumpiness" of the grain
        # We reuse the DifferentiableGaussianBlur, but with a small kernel
        # For efficiency in the grain case, use a fixed small kernel approach
        grain_sigma = grain_size.expand(B, C)  # (B, C) — same sigma for all channels
        blur = DifferentiableGaussianBlur(max_kernel_size=15)
        correlated_noise = blur(noise, grain_sigma)

        # Normalize the correlated noise to unit variance
        correlated_noise = correlated_noise / (correlated_noise.std(dim=(-2, -1), keepdim=True) + 1e-8)

        # Apply intensity modulation and per-channel scaling
        # grain_intensity_rgb: (B, 3) → (B, 3, 1, 1)
        intensity = grain_intensity_rgb.unsqueeze(-1).unsqueeze(-1)
        grain = correlated_noise * modulation * intensity

        # Additive compositing (as in real film exposure)
        output = (image + grain).clamp(0, 1)

        return {
            "grain_output": output,
            "grain_noise": grain,
            "modulation_mask": modulation,
        }


class FilmPhysicsModule(nn.Module):
    """
    Complete Film Physics Module: Halation + Grain.

    Takes an image and the 8-dimensional physics parameter vector from the
    style encoder, applies physically-grounded halation and grain synthesis.

    Physics parameter layout:
      params[0:3] → halation_spread_rgb  (PSF sigma per channel)
      params[3]   → halation_intensity   (glow strength)
      params[4]   → grain_size           (spatial correlation)
      params[5:8] → grain_intensity_rgb  (noise amplitude per channel)

    The module applies halation first, then grain, matching the physical
    order of light interaction in real film:
      Light → Emulsion → Halation (scatter through base) → Grain (crystal noise)

    Args:
        max_kernel_size: maximum PSF kernel for halation blur
        halation_threshold: luminance threshold for highlight extraction
        grain_midtone_peak: luminance where grain is maximal
        param_scale: scaling factors for raw physics params to physical units
    """

    def __init__(self, max_kernel_size: int = 51,
                 halation_threshold: float = 0.86,
                 grain_midtone_peak: float = 0.45,
                 param_scale: Optional[Dict[str, float]] = None):
        super().__init__()

        self.halation = HalationBranch(
            max_kernel_size=max_kernel_size,
            base_threshold=halation_threshold,
        )
        self.grain = GrainBranch(midtone_peak=grain_midtone_peak)

        # Default scaling: raw Softplus outputs → physically meaningful ranges
        # Softplus outputs are in (0, ∞); we scale to typical film ranges:
        #   halation_spread: ~2-15 pixels, intensity: ~0.05-0.5
        #   grain_size: ~0.5-3.0, grain_intensity: ~0.02-0.08
        scales = param_scale or {}
        self.register_buffer("spread_scale", torch.tensor(scales.get("spread", 8.0)))
        self.register_buffer("spread_bias", torch.tensor(scales.get("spread_bias", 2.0)))
        self.register_buffer("halation_int_scale", torch.tensor(scales.get("halation_intensity", 0.3)))
        self.register_buffer("grain_size_scale", torch.tensor(scales.get("grain_size", 2.0)))
        self.register_buffer("grain_size_bias", torch.tensor(scales.get("grain_size_bias", 0.5)))
        self.register_buffer("grain_int_scale", torch.tensor(scales.get("grain_intensity", 0.05)))

    def _decode_physics_params(self, params: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Decode the raw 8-dim physics vector into named, scaled parameters.

        The style encoder outputs positive values via Softplus. We map these
        to physically meaningful ranges using learned-friendly affine transforms.

        Args:
            params: (B, 8) raw physics parameters from style encoder

        Returns:
            dict with named parameter tensors
        """
        return {
            "halation_spread_rgb": params[:, 0:3] * self.spread_scale + self.spread_bias,
            "halation_intensity": params[:, 3:4] * self.halation_int_scale,
            "grain_size": params[:, 4:5] * self.grain_size_scale + self.grain_size_bias,
            "grain_intensity_rgb": params[:, 5:8] * self.grain_int_scale,
        }

    def forward(self, image: torch.Tensor,
                physics_params: torch.Tensor,
                apply_halation: bool = True,
                apply_grain: bool = True) -> Dict[str, torch.Tensor]:
        """
        Full film physics forward pass.

        Args:
            image: (B, 3, H, W) input image in [0, 1] (typically LUT-graded output)
            physics_params: (B, 8) from style encoder's physics_head
            apply_halation: whether to apply halation effect
            apply_grain: whether to apply grain effect

        Returns:
            dict with:
                "output" — final image with film physics applied
                "halation_glow" — isolated halation contribution
                "grain_noise" — isolated grain contribution
                "decoded_params" — decoded physical parameters (for logging)
        """
        decoded = self._decode_physics_params(physics_params)
        current = image
        result = {"decoded_params": decoded}

        # Step 1: Halation (light diffusion through film base)
        if apply_halation:
            hal_out = self.halation(
                current,
                spread_rgb=decoded["halation_spread_rgb"],
                intensity=decoded["halation_intensity"],
            )
            current = hal_out["halation_output"]
            result["halation_glow"] = hal_out["halation_glow"]
            result["highlight_mask"] = hal_out["highlight_mask"]
        else:
            result["halation_glow"] = torch.zeros_like(image[:, :1])

        # Step 2: Grain (crystal noise modulated by H-D curve)
        if apply_grain:
            grain_out = self.grain(
                current,
                grain_size=decoded["grain_size"],
                grain_intensity_rgb=decoded["grain_intensity_rgb"],
            )
            current = grain_out["grain_output"]
            result["grain_noise"] = grain_out["grain_noise"]
            result["modulation_mask"] = grain_out["modulation_mask"]
        else:
            result["grain_noise"] = torch.zeros_like(image)

        result["output"] = current
        return result
