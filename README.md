# Deep Analog — AI Color Reconstruction & Film Look Extraction

### Reference-based color extraction, color rebuild, cinematic color transfer, and neural 3D LUT generation

[![arXiv](https://img.shields.io/badge/arXiv-2608.14702-b31b1b?logo=arxiv&logoColor=fff)](https://arxiv.org/abs/2608.14702)
[![Live demo](https://img.shields.io/badge/Hugging%20Face-Live%20Demo-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/spaces/EtonMu/deep-analog)
![Patent pending](https://img.shields.io/badge/USPTO-Patent%20Pending-1F4E79)
![License](https://img.shields.io/badge/License-All%20Rights%20Reserved-lightgrey)

Deep Analog is an AI color reconstruction and film-look extraction system. Given a single reference film scan, it extracts the reference color characteristics, rebuilds the look as an exportable `.cube` 3D LUT, and applies differentiable tone mapping, film grain, and halation to a target photograph.

**[Try the interactive Hugging Face demo →](https://huggingface.co/spaces/EtonMu/deep-analog)**

**[Read the paper (arXiv:2608.14702) →](https://arxiv.org/abs/2608.14702)** &nbsp;·&nbsp; 


![Reference-conditioned 3D LUT color extraction and reconstruction examples](assets/figures/fig4_qualitative_lut.png)

## What it does

- **Reference color extraction** — analyzes the palette, black and white points, tonal distribution, shadow tint, and highlight color of an example image.
- **Color reconstruction / color rebuild** — reconstructs the extracted look as a portable neural 3D LUT rather than a fixed filter.
- **Cinematic color transfer** — transfers the color language of a reference film scan to a new photograph while preserving image structure.
- **AI color grading** — predicts tone and color adjustments from an unseen reference instead of selecting from a closed set of presets.
- **Film look transfer** — adds highlight roll-off, luminance-dependent grain, and halation after the photometric color stage.
- **LUT extraction and export** — produces an industry-standard `.cube` LUT for Photoshop, DaVinci Resolve, Capture One, and other color workflows.

## Network architecture

The network separates photometric reconstruction from optical rendering. `StyleLUTNet` extracts and rebuilds reference color as a 3D LUT, while `FilmAnalyzerNet` estimates physical parameters for tone response, grain, and halation.

![Deep Analog StyleLUTNet, FilmAnalyzerNet, and rendering architecture](assets/figures/fig_architecture_split.png)

## Reference-conditioned workflow

The processing sequence makes each intermediate stage inspectable: reference conditioning, StyleLUT grading, tone-curve matching, film-tone processing, grain synthesis, and halation rendering.

![Deep Analog reference-conditioned processing stages](assets/figures/fig_workflow_stages.png)

## How it works

1. A reference encoder extracts the visual characteristics of an unseen film scan.
2. A conditional network reconstructs a 3D LUT for global color and tone mapping.
3. A film-physics stage models highlight roll-off, luminance-dependent grain, and halation.
4. The LUT and physical parameters can be reused as a portable generated preset.

The separation keeps the color transform portable while reserving spatial effects for an image-domain renderer.

## Film-look reconstruction matrix

Different reference scans produce distinct extracted 3D LUTs and visibly different color reconstructions when applied to the same input scenes.

![Deep Analog film look and reference-conditioned LUT matrix](assets/figures/fig_film_matrix_lut.png)

## Selected results

The current internal evaluation uses a 350-image MIT-Adobe FiveK test split.

| Configuration | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Naive baseline | 21.19 | 0.9148 | 0.5167 |
| StyleLUT color stage | **22.05** | **0.9246** | **0.3080** |
| Full pipeline | 21.72 | 0.9229 | 0.4161 |

Grain and halation intentionally add high-frequency structure, so pixel-level metrics decline slightly even when the rendered result appears more film-like. Quantitative color reconstruction and perceptual film rendering are therefore reported separately.

![Deep Analog V6 ablation study](results/ablation_chart.png)

## Repository contents

```text
app/              FastAPI inference application and browser UI
training/models/  Core PyTorch architecture, LUT operator, and physics modules
results/          Evaluation summaries and ablation visualizations
assets/figures/   Public teaser, architecture, and optical-effect figures
assets/demo/      Small demonstration images
```

The unpublished manuscript, large checkpoints, datasets, experimental notebooks, cluster-specific scripts, user-study answer material, and deployment credentials are intentionally excluded. See [MODEL_WEIGHTS.md](MODEL_WEIGHTS.md).

## Local application

The public source can be inspected locally, but trained checkpoints are not distributed in this research-preview repository.

```bash
cd app
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py \
  --style-lut /path/to/style_lut_best.pth \
  --v7 /path/to/analyzer_best.pth
```

Open `http://localhost:8000`. The hosted demo is the supported way to evaluate the current trained model without private checkpoints.

## Applications

Deep Analog is relevant to AI color matching, reference image color extraction, automatic color grading, cinematic look transfer, photo color reconstruction, film emulation, neural LUT generation, color palette transfer, digital intermediate workflows, and reference-to-preset generation.

## Research status, patent, and license

This method is the subject of one or more pending U.S. patent applications. **Patent pending.** Publication of this repository does not grant a patent license, covenant not to sue, or permission to practice any claimed invention.

The repository is a source-available research preview and is **not open source**. Copyright is reserved; no permission to use, reproduce, modify, distribute, deploy, sublicense, or commercialize the materials is granted without prior written authorization. See [LICENSE](LICENSE) and [PATENTS.md](PATENTS.md).

Third-party packages, pretrained backbones, datasets, and cited research remain subject to their own terms. No MIT-Adobe FiveK images or third-party model weights are included.

## Citation

If you discuss this work in academic writing, please cite the paper:

> Yitong Mu. *Deep Analog: Open-Set Film Emulation with Reference-Conditioned 3D LUTs.* arXiv:2608.14702, 2026.

```bibtex
@article{mu2026deepanalog,
  title   = {Deep Analog: Open-Set Film Emulation with Reference-Conditioned 3D LUTs},
  author  = {Mu, Yitong},
  journal = {arXiv preprint arXiv:2608.14702},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.14702}
}
```

Machine-readable metadata is also provided in [CITATION.cff](CITATION.cff).

## Author

Yitong Mu — MSCS Capstone Thesis, Rochester Institute of Technology.
