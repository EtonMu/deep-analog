"""
Generate publication-quality stage visualizations for CVPR architecture figure.

Produces for each pipeline stage:
  - Clean thumbnail PNG (400px wide, white border)
  - RGB histogram PNG (transparent bg, CVPR style)
  - Tone curve PNG (for tone-matching stage)
  - Combined strip figure (all stages + histograms)

No PyTorch required — works entirely with PIL + matplotlib on any machine.

Usage:
    python gen_stage_visualizations.py [stages_dir] [output_dir]

Default:
    stages_dir  = ../Deep_Analogue/figures/stages/rainy_escura_showa
    output_dir  = ../Deep_Analogue/figures/stage_viz
"""

import os
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Configuration ──────────────────────────────────────────────────────

STAGES = [
    ("target.png",        "Input Image",     None),
    ("reference.png",     "Reference",       None),
    ("stage_1_graded.png","Color Graded",    "StyleLUT"),
    ("stage_2_tone.png",  "Tone Matched",    "Tone Curve\nMatching"),
    ("stage_3_film.png",  "Film Toned",      "Film Tone\nProcessing"),
    ("stage_4_grain.png", "Grain Added",     "Grain\nSynthesis"),
    ("stage_5_final.png", "Final Output",    "Halation\nRendering"),
]

# Extra layers for separate visualization
LAYERS = [
    ("grain_only.png",    "Grain Layer"),
    ("halation_only.png", "Halation Map"),
]

THUMB_WIDTH  = 480   # px — individual thumbnails
THUMB_HEIGHT = None  # auto from aspect ratio
HIST_DPI     = 200
HIST_SIZE    = (2.4, 1.2)  # inches — individual histogram
COMBINED_DPI = 300

# CVPR color palette
COLOR_OP   = "#FADBD8"  # pink — operations
COLOR_NN   = "#D4E6F1"  # blue — neural network
COLOR_PHYS = "#FEF9E7"  # amber — physics
COLOR_OUT  = "#E8DAEF"  # purple — export


# ── Helpers ────────────────────────────────────────────────────────────

def load_and_resize(path, width=THUMB_WIDTH):
    """Load image and resize to fixed width, maintaining aspect ratio."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    new_h = int(h * width / w)
    return img.resize((width, new_h), Image.LANCZOS)


def compute_histogram(img_array, bins=128):
    """Compute per-channel histogram. Returns (r_hist, g_hist, b_hist, bin_edges)."""
    r = img_array[:, :, 0].ravel()
    g = img_array[:, :, 1].ravel()
    b = img_array[:, :, 2].ravel()
    edges = np.linspace(0, 255, bins + 1)
    r_h, _ = np.histogram(r, bins=edges)
    g_h, _ = np.histogram(g, bins=edges)
    b_h, _ = np.histogram(b, bins=edges)
    centers = (edges[:-1] + edges[1:]) / 2
    return r_h, g_h, b_h, centers


def plot_rgb_histogram(img_array, save_path, title=None,
                       figsize=HIST_SIZE, dpi=HIST_DPI):
    """Plot a clean RGB histogram suitable for CVPR figures."""
    r_h, g_h, b_h, centers = compute_histogram(img_array, bins=128)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # Normalize to [0, 1] for cleaner y-axis
    total = img_array.shape[0] * img_array.shape[1]
    r_h = r_h / total
    g_h = g_h / total
    b_h = b_h / total

    alpha = 0.45
    lw = 0.8
    ax.fill_between(centers, r_h, alpha=alpha, color="#e74c3c", linewidth=0)
    ax.fill_between(centers, g_h, alpha=alpha, color="#27ae60", linewidth=0)
    ax.fill_between(centers, b_h, alpha=alpha, color="#2980b9", linewidth=0)
    ax.plot(centers, r_h, color="#c0392b", linewidth=lw)
    ax.plot(centers, g_h, color="#1e8449", linewidth=lw)
    ax.plot(centers, b_h, color="#1f618d", linewidth=lw)

    ax.set_xlim(0, 255)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Intensity", fontsize=7, labelpad=2)
    ax.set_ylabel("Density", fontsize=7, labelpad=2)
    ax.tick_params(labelsize=6, length=2, pad=1)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(64))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(3))

    if title:
        ax.set_title(title, fontsize=8, fontweight="bold", pad=4)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)

    fig.tight_layout(pad=0.3)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight",
                transparent=True, facecolor="white")
    plt.close(fig)


def plot_tone_curves(input_arr, output_arr, save_path,
                     figsize=(2.0, 2.0), dpi=HIST_DPI):
    """Plot per-channel tone transfer curves (input vs output intensity)."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # Build empirical transfer curves by sorting input intensities
    for ch, color, label in [(0, "#c0392b", "R"), (1, "#1e8449", "G"), (2, "#1f618d", "B")]:
        inp = input_arr[:, :, ch].ravel().astype(float)
        out = output_arr[:, :, ch].ravel().astype(float)

        # Bin input intensities and compute mean output per bin
        bins = np.linspace(0, 255, 65)
        bin_idx = np.digitize(inp, bins) - 1
        bin_idx = np.clip(bin_idx, 0, len(bins) - 2)
        bin_means = np.zeros(len(bins) - 1)
        for i in range(len(bins) - 1):
            mask = bin_idx == i
            if mask.any():
                bin_means[i] = out[mask].mean()
            else:
                bin_means[i] = (bins[i] + bins[i + 1]) / 2
        centers = (bins[:-1] + bins[1:]) / 2
        ax.plot(centers, bin_means, color=color, linewidth=1.2, label=label)

    # Identity line
    ax.plot([0, 255], [0, 255], color="#bdc3c7", linewidth=0.6,
            linestyle="--", zorder=0)

    ax.set_xlim(0, 255)
    ax.set_ylim(0, 255)
    ax.set_aspect("equal")
    ax.set_xlabel("Input", fontsize=7, labelpad=2)
    ax.set_ylabel("Output", fontsize=7, labelpad=2)
    ax.tick_params(labelsize=6, length=2, pad=1)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(64))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(64))
    ax.legend(fontsize=6, loc="lower right", frameon=False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)

    ax.set_title("Tone Curves", fontsize=8, fontweight="bold", pad=4)

    fig.tight_layout(pad=0.3)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight",
                transparent=True, facecolor="white")
    plt.close(fig)


def plot_grain_pattern(grain_arr, save_path,
                       figsize=(2.0, 1.4), dpi=HIST_DPI):
    """Visualize grain noise pattern (center crop, amplified)."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    h, w = grain_arr.shape[:2]
    # Center crop 25% of the image
    cs = min(h, w) // 4
    cy, cx = h // 2, w // 2
    crop = grain_arr[cy-cs:cy+cs, cx-cs:cx+cs]
    # Convert to luminance if color
    if len(crop.shape) == 3:
        lum = 0.2126 * crop[:,:,0] + 0.7152 * crop[:,:,1] + 0.0722 * crop[:,:,2]
    else:
        lum = crop
    ax.imshow(lum, cmap="gray", vmin=64, vmax=192, interpolation="nearest")
    ax.set_title("Grain Pattern", fontsize=8, fontweight="bold", pad=4)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight",
                transparent=True, facecolor="white")
    plt.close(fig)


def plot_halation_heatmap(hal_arr, save_path,
                          figsize=(2.4, 1.4), dpi=HIST_DPI):
    """Visualize halation map as a warm heatmap."""
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    # Compute luminance difference from neutral gray (0.5 in [0,1])
    arr_f = hal_arr.astype(float) / 255.0
    if len(arr_f.shape) == 3:
        # Halation map: red channel shows the warm glow
        heat = arr_f[:,:,0] - 0.5  # deviation from neutral
    else:
        heat = arr_f - 0.5
    ax.imshow(heat, cmap="hot", vmin=-0.1, vmax=0.4, interpolation="bilinear")
    ax.set_title("Halation Map", fontsize=8, fontweight="bold", pad=4)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight",
                transparent=True, facecolor="white")
    plt.close(fig)


# ── Combined strip figure ──────────────────────────────────────────────

def create_combined_strip(stages_dir, output_dir, dpi=COMBINED_DPI):
    """Create a horizontal strip showing all pipeline stages with histograms."""
    # Load pipeline stages (skip reference for the strip)
    pipeline_stages = [
        ("target.png",        "Input"),
        ("stage_1_graded.png","Graded"),
        ("stage_2_tone.png",  "Tone\nMatched"),
        ("stage_3_film.png",  "Film\nToned"),
        ("stage_4_grain.png", "Grain\nAdded"),
        ("stage_5_final.png", "Final\nOutput"),
    ]

    imgs = []
    labels = []
    for fname, label in pipeline_stages:
        path = os.path.join(stages_dir, fname)
        if os.path.exists(path):
            imgs.append(np.array(load_and_resize(path, width=360)))
            labels.append(label)

    if not imgs:
        print("  No stage images found, skipping combined strip.")
        return

    n = len(imgs)
    img_h = imgs[0].shape[0]
    img_w = imgs[0].shape[1]

    # Figure: images on top, histograms below
    hist_h_inches = 1.0
    img_h_inches = img_h / dpi * (dpi / 72)  # scale for readability
    img_w_inches = img_w / dpi * (dpi / 72)

    fig_w = n * 2.2 + 0.5
    fig_h = 4.0

    fig, axes = plt.subplots(2, n, figsize=(fig_w, fig_h), dpi=dpi,
                             gridspec_kw={"height_ratios": [2.5, 1]})

    for i in range(n):
        # Image
        ax_img = axes[0, i]
        ax_img.imshow(imgs[i])
        ax_img.set_title(labels[i], fontsize=7, fontweight="bold", pad=3)
        ax_img.axis("off")

        # Add arrow between stages (except before first)
        if i > 0:
            # Arrow in figure coordinates
            fig.patches.append(
                matplotlib.patches.FancyArrowPatch(
                    posA=(axes[0, i-1].get_position().x1 + 0.005, 0.72),
                    posB=(axes[0, i].get_position().x0 - 0.005, 0.72),
                    transform=fig.transFigure,
                    arrowstyle="->,head_width=3,head_length=3",
                    color="#555555", linewidth=0.8,
                    mutation_scale=8,
                )
            )

        # Histogram
        ax_hist = axes[1, i]
        r_h, g_h, b_h, centers = compute_histogram(imgs[i], bins=64)
        total = imgs[i].shape[0] * imgs[i].shape[1]
        r_h, g_h, b_h = r_h / total, g_h / total, b_h / total

        ax_hist.fill_between(centers, r_h, alpha=0.4, color="#e74c3c", linewidth=0)
        ax_hist.fill_between(centers, g_h, alpha=0.4, color="#27ae60", linewidth=0)
        ax_hist.fill_between(centers, b_h, alpha=0.4, color="#2980b9", linewidth=0)
        ax_hist.plot(centers, r_h, color="#c0392b", linewidth=0.6)
        ax_hist.plot(centers, g_h, color="#1e8449", linewidth=0.6)
        ax_hist.plot(centers, b_h, color="#1f618d", linewidth=0.6)
        ax_hist.set_xlim(0, 255)
        ax_hist.set_ylim(bottom=0)
        ax_hist.tick_params(labelsize=4, length=1.5, pad=1)
        ax_hist.xaxis.set_major_locator(ticker.MultipleLocator(128))
        ax_hist.yaxis.set_major_locator(ticker.MaxNLocator(2))
        ax_hist.spines["top"].set_visible(False)
        ax_hist.spines["right"].set_visible(False)
        ax_hist.spines["left"].set_linewidth(0.3)
        ax_hist.spines["bottom"].set_linewidth(0.3)

    fig.suptitle("Pipeline Stages: Input → Final Output", fontsize=9,
                 fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95], w_pad=0.8)

    path = os.path.join(output_dir, "combined_pipeline_strip.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Combined strip: {path}")

    # Also save as PDF
    path_pdf = os.path.join(output_dir, "combined_pipeline_strip.pdf")
    fig2, axes2 = plt.subplots(2, n, figsize=(fig_w, fig_h), dpi=dpi,
                               gridspec_kw={"height_ratios": [2.5, 1]})
    for i in range(n):
        axes2[0, i].imshow(imgs[i])
        axes2[0, i].set_title(labels[i], fontsize=7, fontweight="bold", pad=3)
        axes2[0, i].axis("off")
        r_h, g_h, b_h, centers = compute_histogram(imgs[i], bins=64)
        total = imgs[i].shape[0] * imgs[i].shape[1]
        r_h, g_h, b_h = r_h / total, g_h / total, b_h / total
        ax_h = axes2[1, i]
        ax_h.fill_between(centers, r_h, alpha=0.4, color="#e74c3c", linewidth=0)
        ax_h.fill_between(centers, g_h, alpha=0.4, color="#27ae60", linewidth=0)
        ax_h.fill_between(centers, b_h, alpha=0.4, color="#2980b9", linewidth=0)
        ax_h.plot(centers, r_h, color="#c0392b", linewidth=0.6)
        ax_h.plot(centers, g_h, color="#1e8449", linewidth=0.6)
        ax_h.plot(centers, b_h, color="#1f618d", linewidth=0.6)
        ax_h.set_xlim(0, 255)
        ax_h.set_ylim(bottom=0)
        ax_h.tick_params(labelsize=4, length=1.5, pad=1)
        ax_h.xaxis.set_major_locator(ticker.MultipleLocator(128))
        ax_h.yaxis.set_major_locator(ticker.MaxNLocator(2))
        ax_h.spines["top"].set_visible(False)
        ax_h.spines["right"].set_visible(False)
        ax_h.spines["left"].set_linewidth(0.3)
        ax_h.spines["bottom"].set_linewidth(0.3)

    fig2.suptitle("Pipeline Stages: Input → Final Output", fontsize=9,
                  fontweight="bold", y=0.98)
    fig2.tight_layout(rect=[0, 0, 1, 0.95], w_pad=0.8)
    fig2.savefig(path_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print(f"  Combined strip PDF: {path_pdf}")


# ── Main ────────────────────────────────────────────────────────────────

def main():
    stages_dir = sys.argv[1] if len(sys.argv) > 1 else \
        "../Deep_Analogue/figures/stages/rainy_escura_showa"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else \
        "../Deep_Analogue/figures/stage_viz"

    # Fall back to rainy_nyc if escura_showa doesn't exist yet
    if not os.path.isdir(stages_dir):
        fallback = stages_dir.replace("rainy_escura_showa", "rainy_nyc")
        if os.path.isdir(fallback):
            print(f"[INFO] {stages_dir} not found, using fallback: {fallback}")
            stages_dir = fallback
        else:
            print(f"ERROR: {stages_dir} does not exist. Run gen_stage_crops.py first.")
            sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    print(f"Stages dir : {stages_dir}")
    print(f"Output dir : {output_dir}")
    print()

    # ── 1. Individual thumbnails ───────────────────────────────────────
    print("=== Individual Thumbnails ===")
    for fname, label, _ in STAGES:
        src = os.path.join(stages_dir, fname)
        if not os.path.exists(src):
            print(f"  SKIP (not found): {fname}")
            continue
        thumb = load_and_resize(src, THUMB_WIDTH)
        out_name = fname.replace(".png", "_thumb.png")
        out_path = os.path.join(output_dir, out_name)
        thumb.save(out_path, "PNG")
        print(f"  {out_name}: {thumb.size}")

    # ── 2. Individual RGB histograms ───────────────────────────────────
    print("\n=== RGB Histograms ===")
    for fname, label, _ in STAGES:
        src = os.path.join(stages_dir, fname)
        if not os.path.exists(src):
            continue
        img = Image.open(src).convert("RGB")
        arr = np.array(img)
        out_name = fname.replace(".png", "_hist.png")
        out_path = os.path.join(output_dir, out_name)
        plot_rgb_histogram(arr, out_path, title=label)
        print(f"  {out_name}")

        # Also save PDF version
        out_pdf = out_path.replace(".png", ".pdf")
        plot_rgb_histogram(arr, out_pdf, title=label)
        print(f"  {out_name.replace('.png', '.pdf')}")

    # ── 3. Tone curves (input → graded, graded → tone-matched) ────────
    print("\n=== Tone Curves ===")
    input_path = os.path.join(stages_dir, "target.png")
    graded_path = os.path.join(stages_dir, "stage_1_graded.png")
    tone_path = os.path.join(stages_dir, "stage_2_tone.png")

    if os.path.exists(input_path) and os.path.exists(graded_path):
        inp_arr = np.array(Image.open(input_path).convert("RGB"))
        grd_arr = np.array(Image.open(graded_path).convert("RGB"))
        tc_path = os.path.join(output_dir, "tone_curve_stylelut.png")
        plot_tone_curves(inp_arr, grd_arr, tc_path)
        print(f"  tone_curve_stylelut.png (Input → Graded)")
        # PDF
        plot_tone_curves(inp_arr, grd_arr, tc_path.replace(".png", ".pdf"))

    if os.path.exists(graded_path) and os.path.exists(tone_path):
        grd_arr = np.array(Image.open(graded_path).convert("RGB"))
        ton_arr = np.array(Image.open(tone_path).convert("RGB"))
        tc_path = os.path.join(output_dir, "tone_curve_matching.png")
        plot_tone_curves(grd_arr, ton_arr, tc_path)
        print(f"  tone_curve_matching.png (Graded → Tone Matched)")
        plot_tone_curves(grd_arr, ton_arr, tc_path.replace(".png", ".pdf"))

    # ── 4. Grain pattern visualization ─────────────────────────────────
    print("\n=== Layer Visualizations ===")
    grain_path = os.path.join(stages_dir, "grain_only.png")
    if os.path.exists(grain_path):
        grain_arr = np.array(Image.open(grain_path).convert("RGB"))
        gp_path = os.path.join(output_dir, "grain_pattern.png")
        plot_grain_pattern(grain_arr, gp_path)
        print(f"  grain_pattern.png")
        # Also save full-res grain layer thumbnail
        gt = load_and_resize(grain_path, THUMB_WIDTH)
        gt.save(os.path.join(output_dir, "grain_only_thumb.png"), "PNG")
        print(f"  grain_only_thumb.png")

    hal_path = os.path.join(stages_dir, "halation_only.png")
    if os.path.exists(hal_path):
        hal_arr = np.array(Image.open(hal_path).convert("RGB"))
        hp_path = os.path.join(output_dir, "halation_heatmap.png")
        plot_halation_heatmap(hal_arr, hp_path)
        print(f"  halation_heatmap.png")
        ht = load_and_resize(hal_path, THUMB_WIDTH)
        ht.save(os.path.join(output_dir, "halation_only_thumb.png"), "PNG")
        print(f"  halation_only_thumb.png")

    # ── 5. Combined strip ──────────────────────────────────────────────
    print("\n=== Combined Strip Figure ===")
    create_combined_strip(stages_dir, output_dir)

    # ── 6. Reference image (for figure composition) ────────────────────
    ref_path = os.path.join(stages_dir, "reference.png")
    if os.path.exists(ref_path):
        ref_thumb = load_and_resize(ref_path, THUMB_WIDTH)
        ref_thumb.save(os.path.join(output_dir, "reference_thumb.png"), "PNG")
        ref_arr = np.array(Image.open(ref_path).convert("RGB"))
        plot_rgb_histogram(ref_arr,
                           os.path.join(output_dir, "reference_hist.png"),
                           title="Reference")
        plot_rgb_histogram(ref_arr,
                           os.path.join(output_dir, "reference_hist.pdf"),
                           title="Reference")
        print("  reference_thumb.png + reference_hist.png")

    print("\n" + "=" * 60)
    print(f"All visualizations saved to: {os.path.abspath(output_dir)}")
    print("\nFiles produced:")
    print("  *_thumb.png  — stage thumbnails (480px wide)")
    print("  *_hist.png   — RGB histograms (individual)")
    print("  *_hist.pdf   — RGB histograms (vector PDF)")
    print("  tone_curve_*.png/pdf — per-channel tone curves")
    print("  grain_pattern.png    — grain noise close-up")
    print("  halation_heatmap.png — halation map heatmap")
    print("  combined_pipeline_strip.png/pdf — all stages in one figure")


if __name__ == "__main__":
    main()
