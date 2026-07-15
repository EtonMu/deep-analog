"""
Generate pipeline stage images + close-up crops for the grain/halation figure.

Usage (run from the deep-analog-app/ directory):
    python gen_stage_crops.py

Outputs go to: ../Deep_Analogue/figures/stages/

For each (target, reference) pair, saves:
    - stage_1_graded.png       = StyleLUT color grading only
    - stage_2_tone.png         = + tone curve matching
    - stage_3_film.png         = + film tone processing
    - stage_4_grain.png        = + grain (NO halation)
    - stage_5_final.png        = + halation (full pipeline)
    - grain_only.png           = grain layer visualization (amplified)
    - halation_only.png        = halation map visualization (amplified)

    - crop_grain_ref.png       = reference film scan crop (grain region)
    - crop_grain_ours.png      = our output crop (same region)
    - crop_grain_nofilm.png    = no-grain version crop (same region)
    - crop_halation_ref.png    = reference film scan crop (highlight region)
    - crop_halation_ours.png   = our output crop (same region)
    - crop_halation_nofilm.png = no-halation version crop (same region)
"""

import os
import sys
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms

# Add parent to path for model imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import (
    StyleLUTNet, match_tone_curve, render_grain, render_halation,
)
from pipeline import analyze_reference_tone, apply_film_tone, DEFAULT_FILM_PARAMS

# Exaggerated parameters for figure visibility in print.
# The real pipeline uses DEFAULT_FILM_PARAMS (subtle, natural-looking).
# For the paper figure we need the effect to be clearly visible at CVPR
# column width (~3.25 inches), so we amplify ~3x.
FIGURE_FILM_PARAMS = {
    'sigma': 0.032,           # was 0.018 — grain clearly visible in print
    'grain_size': 2.0,        # was 1.6 — coarser for visibility
    'lum_a': -2.0,
    'lum_b': 1.5,
    'lum_c': 0.8,
    'h_threshold': 0.50,      # was 0.72 — lower = more highlights trigger halation
    'h_radius': 10.0,         # was 4.5 — much wider spread for visible glow
    'h_intensity': 0.55,      # was 0.15 — ~3.5x stronger for print visibility
    'h_color_bias': [0.4, -0.1, -0.4],  # stronger red bias for visible warm halo
}


# ── Config ──────────────────────────────────────────────────────────────
STYLE_LUT_PATH = "../models_v3_style/style_lut_best.pth"
OUTPUT_DIR = "../Deep_Analogue/figures/stages"

# Pairs to process: (target_path, reference_path, name)
PAIRS = [
    # Target 5 (window sill): uniform white surfaces for grain demo
    ("../DemoPhoto/Film Experiment/tar 5.jpg",
     "../DemoPhoto/Film Experiment/ref gold 400.JPG",
     "window_gold400"),
    # Target 4 (rainy NYC night): streetlights for halation demo
    ("../DemoPhoto/Film Experiment/tar 4.jpg",
     "../DemoPhoto/Film Experiment/ref gold 400.JPG",
     "rainy_nyc"),
    # Target 4 (rainy NYC night) + Escura Showa: for pipeline architecture figure
    ("../DemoPhoto/Film Experiment Renamed/Input_04_Rainy_Night_NYC.jpg",
     "../DemoPhoto/Film Experiment Renamed/Reference_Escura_Showa.jpg",
     "rainy_escura_showa"),
]

# Crop regions — auto-detected, see auto_find_* functions below


# ── Helpers ─────────────────────────────────────────────────────────────

def load_image(path, device, max_side=2048):
    """Load image as (1, 3, H, W) tensor."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    tensor = transforms.ToTensor()(img).unsqueeze(0).to(device)
    return tensor


def save_tensor(tensor, path):
    """Save (1, 3, H, W) tensor as PNG."""
    img = tensor.squeeze(0).cpu().clamp(0, 1)
    pil = transforms.ToPILImage()(img)
    pil.save(path, format="PNG")
    print(f"  Saved: {path}")


def crop_region(tensor, x_frac, y_frac, size):
    """Crop a square region from tensor. (x_frac, y_frac) = center as fraction."""
    _, _, H, W = tensor.shape
    cx = int(x_frac * W)
    cy = int(y_frac * H)
    half = size // 2
    x0 = max(0, min(cx - half, W - size))
    y0 = max(0, min(cy - half, H - size))
    return tensor[:, :, y0:y0+size, x0:x0+size]


def auto_find_highlight_region(tensor, crop_size=256):
    """Find the region with the brightest average luminance."""
    _, _, H, W = tensor.shape
    lum = 0.2126 * tensor[0, 0] + 0.7152 * tensor[0, 1] + 0.0722 * tensor[0, 2]
    # Use a sliding window (stride = crop_size//2) to find brightest region
    stride = crop_size // 2
    best_val = -1
    best_pos = (0, 0)
    for y in range(0, H - crop_size, stride):
        for x in range(0, W - crop_size, stride):
            patch = lum[y:y+crop_size, x:x+crop_size]
            # Score: mean luminance weighted toward highlights
            score = (patch > 0.7).float().mean().item() + patch.mean().item() * 0.5
            if score > best_val:
                best_val = score
                best_pos = (x, y)
    return best_pos


def auto_find_midtone_region(tensor, crop_size=256):
    """Find a region with mid-tone values (good for showing grain texture)."""
    _, _, H, W = tensor.shape
    lum = 0.2126 * tensor[0, 0] + 0.7152 * tensor[0, 1] + 0.0722 * tensor[0, 2]
    stride = crop_size // 2
    best_val = -1
    best_pos = (0, 0)
    for y in range(0, H - crop_size, stride):
        for x in range(0, W - crop_size, stride):
            patch = lum[y:y+crop_size, x:x+crop_size]
            # Mid-tone: want pixels clustered around 0.3–0.6, low variance
            midtone_frac = ((patch > 0.25) & (patch < 0.65)).float().mean().item()
            variance = patch.var().item()
            # Prefer high midtone fraction, low variance (uniform mid-tone surface)
            score = midtone_frac * 2.0 - variance * 10.0
            if score > best_val:
                best_val = score
                best_pos = (x, y)
    return best_pos


def amplify_for_viz(layer, gain=5.0):
    """Amplify a residual layer (grain or halation map) for visualization.
    Maps to [0, 1] range with 0.5 = neutral gray."""
    return (layer * gain + 0.5).clamp(0, 1)


# ── Main ────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available()
                          else "cpu")
    print(f"Device: {device}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load model
    print("Loading StyleLUTNet...")
    model = StyleLUTNet(lut_dim=33, lut_dim_low=17).to(device)
    ckpt = torch.load(STYLE_LUT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print("  Model loaded.\n")

    fp = FIGURE_FILM_PARAMS  # boosted for figure visibility

    for tar_path, ref_path, name in PAIRS:
        print(f"=== Processing: {name} ===")
        pair_dir = os.path.join(OUTPUT_DIR, name)
        os.makedirs(pair_dir, exist_ok=True)

        # Load images
        target = load_image(tar_path, device)
        reference = load_image(ref_path, device)
        ref_224 = F.interpolate(reference, size=(224, 224),
                                mode="bilinear", align_corners=False)
        _, _, H, W = target.shape
        print(f"  Target: {W}x{H}")

        with torch.no_grad():
            # Stage 1: StyleLUT color grading
            print("  Stage 1: Color grading...")
            graded, _, _ = model(target, ref_224)
            save_tensor(graded, os.path.join(pair_dir, "stage_1_graded.png"))

            # Stage 2: Tone curve matching
            print("  Stage 2: Tone curve matching...")
            tone_matched = match_tone_curve(graded, reference, strength=0.7)
            save_tensor(tone_matched, os.path.join(pair_dir, "stage_2_tone.png"))

            # Stage 3: Film tone processing
            print("  Stage 3: Film tone processing...")
            ref_tone = analyze_reference_tone(reference)
            film_toned = apply_film_tone(tone_matched, ref_tone, strength=0.7)
            save_tensor(film_toned, os.path.join(pair_dir, "stage_3_film.png"))

            # Stage 4: Grain (NO halation)
            print("  Stage 4: Grain synthesis...")
            sigma_t = torch.tensor([[fp["sigma"]]], device=device)
            grain_size_t = torch.tensor([[fp["grain_size"]]], device=device)
            lum_params_t = torch.tensor(
                [[fp["lum_a"], fp["lum_b"], fp["lum_c"]]], device=device
            )
            grained, grain_layer = render_grain(
                film_toned, sigma_t, grain_size_t, lum_params_t, grain_mult=1.0
            )
            save_tensor(grained, os.path.join(pair_dir, "stage_4_grain.png"))

            # Grain-only visualization (amplified residual)
            save_tensor(
                amplify_for_viz(grain_layer, gain=8.0),
                os.path.join(pair_dir, "grain_only.png"),
            )

            # Stage 5: Halation (full pipeline)
            print("  Stage 5: Halation...")
            h_threshold_t = torch.tensor([[fp["h_threshold"]]], device=device)
            h_radius_t = torch.tensor([[fp["h_radius"]]], device=device)
            h_intensity_t = torch.tensor([[fp["h_intensity"]]], device=device)
            h_color_bias_t = torch.tensor([fp["h_color_bias"]], device=device)

            final, halation_map = render_halation(
                grained, h_threshold_t, h_radius_t, h_intensity_t, h_color_bias_t
            )
            save_tensor(final, os.path.join(pair_dir, "stage_5_final.png"))

            # Halation-only visualization (amplified)
            save_tensor(
                amplify_for_viz(halation_map, gain=5.0),
                os.path.join(pair_dir, "halation_only.png"),
            )

            # ── Crops ───────────────────────────────────────────────
            crop_size = 256

            # Auto-find best grain region (mid-tone)
            gx, gy = auto_find_midtone_region(final, crop_size)
            print(f"  Grain crop region: ({gx}, {gy})")

            # Auto-find best halation region (bright highlights)
            hx, hy = auto_find_highlight_region(final, crop_size)
            print(f"  Halation crop region: ({hx}, {hy})")

            # Reference crops (resize reference to match target dimensions)
            ref_resized = F.interpolate(reference, size=(H, W),
                                        mode="bilinear", align_corners=False)

            # Grain crops
            def crop_at(t, x, y, s):
                return t[:, :, y:y+s, x:x+s]

            save_tensor(
                crop_at(ref_resized, gx, gy, crop_size),
                os.path.join(pair_dir, "crop_grain_ref.png"),
            )
            save_tensor(
                crop_at(film_toned, gx, gy, crop_size),
                os.path.join(pair_dir, "crop_grain_nofilm.png"),
            )
            save_tensor(
                crop_at(final, gx, gy, crop_size),
                os.path.join(pair_dir, "crop_grain_ours.png"),
            )
            save_tensor(
                crop_at(amplify_for_viz(grain_layer, gain=8.0), gx, gy, crop_size),
                os.path.join(pair_dir, "crop_grain_layer.png"),
            )

            # Halation crops
            save_tensor(
                crop_at(ref_resized, hx, hy, crop_size),
                os.path.join(pair_dir, "crop_halation_ref.png"),
            )
            save_tensor(
                crop_at(grained, hx, hy, crop_size),
                os.path.join(pair_dir, "crop_halation_nohalation.png"),
            )
            save_tensor(
                crop_at(final, hx, hy, crop_size),
                os.path.join(pair_dir, "crop_halation_ours.png"),
            )
            save_tensor(
                crop_at(amplify_for_viz(halation_map, gain=5.0), hx, hy, crop_size),
                os.path.join(pair_dir, "crop_halation_layer.png"),
            )

            # Also save the reference image itself for figure composition
            save_tensor(reference, os.path.join(pair_dir, "reference.png"))
            save_tensor(target, os.path.join(pair_dir, "target.png"))

        print(f"  Done: {name}\n")

    print("=" * 60)
    print(f"All outputs saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("\nNext steps:")
    print("  1. Review the crop regions — if they're not ideal, adjust")
    print("     GRAIN_CROP / HALATION_CROP in this script and re-run.")
    print("  2. The auto-detected regions are usually good, but check")
    print("     that grain crops show a uniform surface and halation")
    print("     crops show bright highlight areas.")
    print("  3. Send the outputs back to Claude to compose the figure.")


if __name__ == "__main__":
    main()
