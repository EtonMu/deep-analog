"""
inference.py — Inference and Visualization for Deep Analog

Provides tools for:
  1. Loading a trained model and applying it to new images
  2. Extracting and visualizing style vectors
  3. Exporting generated 3D LUTs in .cube format
  4. Generating comparison visualizations for thesis figures

Usage:
    python inference.py --checkpoint checkpoints/best.pt \
                         --source photo.jpg \
                         --reference film_scan.jpg \
                         --output result.jpg
"""

import os
import sys
import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deep_analog_model import DeepAnalog, build_deep_analog


def load_image(path: str, size: int = None) -> torch.Tensor:
    """Load image as tensor in [0, 1]."""
    img = Image.open(path).convert("RGB")
    if size:
        from torchvision.transforms.functional import resize
        img = resize(img, [size, size])
    from torchvision.transforms.functional import to_tensor
    return to_tensor(img).unsqueeze(0)


def save_image(tensor: torch.Tensor, path: str):
    """Save tensor as image."""
    img = tensor.squeeze(0).clamp(0, 1).cpu()
    img = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    Image.fromarray(img).save(path, quality=95)


@torch.no_grad()
def apply_style(model, source_path: str, reference_path: str,
                output_path: str, device: torch.device,
                ref_size: int = 224, export_lut: bool = False):
    """Apply film style from reference to source image."""
    model.eval()

    source = load_image(source_path).to(device)
    reference = load_image(reference_path, size=ref_size).to(device)

    output = model(source, reference)

    save_image(output["output"], output_path)
    print(f"  Saved: {output_path}")

    # Print style analysis
    weights = output["lut_weights"][0].cpu().numpy()
    physics = output["physics_params"][0].cpu().numpy()
    print(f"  LUT weights: {weights}")
    print(f"  Physics params: {physics}")

    # Export LUT
    if export_lut:
        lut_path = output_path.replace('.jpg', '.cube').replace('.png', '.cube')
        model.lut_generator.export_lut_cube(
            output["lut"][0], lut_path,
            title=f"DeepAnalog_{os.path.basename(reference_path)}"
        )
        print(f"  LUT exported: {lut_path}")

    return output


@torch.no_grad()
def generate_comparison_grid(model, source_path: str,
                              reference_paths: list,
                              output_path: str,
                              device: torch.device,
                              ref_size: int = 224):
    """
    Generate a comparison grid for thesis figures.
    Shows the source and results for multiple reference styles.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    model.eval()
    source = load_image(source_path).to(device)

    n_refs = len(reference_paths)
    fig, axes = plt.subplots(1, n_refs + 1, figsize=(4 * (n_refs + 1), 4))

    # Show source
    src_img = source.squeeze(0).cpu().permute(1, 2, 0).numpy()
    axes[0].imshow(src_img)
    axes[0].set_title("Source (Digital)", fontsize=10)
    axes[0].axis('off')

    # Apply each reference style
    for i, ref_path in enumerate(reference_paths):
        reference = load_image(ref_path, size=ref_size).to(device)
        output = model(source, reference)
        result = output["output"].squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1).numpy()

        axes[i + 1].imshow(result)
        ref_name = os.path.splitext(os.path.basename(ref_path))[0]
        axes[i + 1].set_title(f"Style: {ref_name}", fontsize=10)
        axes[i + 1].axis('off')

    plt.suptitle("Deep Analog — Multi-Style Transfer Results", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Comparison grid saved: {output_path}")


@torch.no_grad()
def visualize_lut_slices(model, reference_path: str,
                          output_path: str, device: torch.device,
                          ref_size: int = 224):
    """
    Visualize the generated 3D LUT as 2D slices.
    Shows the R-G, R-B, and G-B planes at fixed third-channel values.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    model.eval()

    # Use a neutral gray source to extract the pure style-driven LUT
    source = torch.ones(1, 3, 256, 256).to(device) * 0.5
    reference = load_image(reference_path, size=ref_size).to(device)
    output = model(source, reference)

    lut = output["lut"][0].cpu().numpy()  # (3, D, D, D)
    D = lut.shape[1]
    mid = D // 2

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))

    slices = [0, mid, D - 1]
    labels = ["B=0 (shadows)", f"B={mid} (midtones)", f"B={D-1} (highlights)"]

    for col, (b_idx, label) in enumerate(zip(slices, labels)):
        for row, (ch_name, ch_idx) in enumerate(zip(["R output", "G output", "B output"], range(3))):
            ax = axes[row, col]
            slice_2d = lut[ch_idx, :, :, b_idx]

            im = ax.imshow(slice_2d, cmap='viridis', vmin=0, vmax=1,
                          origin='lower', aspect='equal')
            ax.set_xlabel("G input")
            ax.set_ylabel("R input")
            if row == 0:
                ax.set_title(label, fontsize=11, fontweight='bold')
            if col == 0:
                ax.set_ylabel(f"{ch_name}\nR input", fontsize=10)
            plt.colorbar(im, ax=ax, fraction=0.046)

    ref_name = os.path.splitext(os.path.basename(reference_path))[0]
    plt.suptitle(f"3D LUT Visualization — Style: {ref_name}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  LUT visualization saved: {output_path}")


def load_model(checkpoint_path: str, config: str = "colab_default",
               device: torch.device = None):
    """Load a trained Deep Analog model from checkpoint."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, _ = build_deep_analog(config)

    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded model from {checkpoint_path}")
        print(f"  Epoch: {ckpt.get('epoch', '?')}, Best PSNR: {ckpt.get('best_psnr', '?')}")
    else:
        print(f"  WARNING: Checkpoint not found: {checkpoint_path}")
        print(f"  Using randomly initialized model.")

    model = model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Deep Analog Inference")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="colab_default")
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--reference", type=str, required=True)
    parser.add_argument("--output", type=str, default="output.jpg")
    parser.add_argument("--export_lut", action="store_true")
    parser.add_argument("--visualize_lut", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, args.config, device)

    apply_style(model, args.source, args.reference, args.output,
                device, export_lut=args.export_lut)

    if args.visualize_lut:
        lut_vis_path = args.output.replace('.jpg', '_lut_vis.png')
        visualize_lut_slices(model, args.reference, lut_vis_path, device)


if __name__ == "__main__":
    main()
