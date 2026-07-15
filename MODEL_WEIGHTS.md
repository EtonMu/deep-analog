# Model weights

The trained Deep Analog checkpoints are not distributed in this public research-preview repository. This keeps large artifacts out of Git history and avoids granting unintended access while the related U.S. patent application is pending.

Use the hosted model through the [Hugging Face Space](https://huggingface.co/spaces/EtonMu/deep-analog).

The local application expects the following private checkpoints when available:

| Checkpoint | Stage | Approximate size | Used by |
|---|---|---:|---|
| `style_lut_best.pth` | StyleLUT color model | 946 MB | Web app and inference pipeline |
| `analyzer_best.pth` | FilmAnalyzer | Varies | Reference-parameter estimation |
| `v6_best.pth` | End-to-end model | 330 MB | End-to-end evaluation |
| `grain_net_best.pth` | Grain synthesis | 3 MB | Grain stage |
| `halation_net_best.pth` | Halation synthesis | 3 MB | Halation stage |

Weights may be offered later under separate terms. No rights to any checkpoint or associated patent claims are granted by this repository.
