# Deep Analog — Web Application

Open-set film look transfer. Upload a reference film scan and a target photo — the system extracts the color style, grain, and halation characteristics and applies them to your image. Download the final result and a .cube 3D LUT compatible with Photoshop, DaVinci Resolve, and other editors.

## Quick Start

```bash
pip install -r requirements.txt

python app.py \
  --style-lut /path/to/models_v3_style/style_lut_best.pth \
  --v7 /path/to/models_v7/analyzer_best.pth
```

Open http://localhost:8000 in your browser.

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--style-lut` | (required) | Path to StyleLUT checkpoint |
| `--v7` | (required) | Path to V7 FilmAnalyzer checkpoint |
| `--device` | `auto` | `auto`, `cuda`, or `cpu` |
| `--host` | `0.0.0.0` | Bind address |
| `--port` | `8000` | Port |

## Running on Google Colab

```python
# In a Colab cell:
!pip install fastapi uvicorn python-multipart

# Upload app files to /content/deep-analog-app/
# Then run with ngrok or Colab's port forwarding:
!python /content/deep-analog-app/app.py \
  --style-lut "/content/drive/MyDrive/MSCS Capstone Thesis/weights/v3_style_lut/style_lut_best.pth" \
  --v7 "/content/drive/MyDrive/models_v7/analyzer_best.pth" \
  --port 8000
```

## Architecture

- **Backend**: FastAPI + PyTorch inference
- **Frontend**: Vanilla HTML/CSS/JS (no build step)
- **Pipeline**: StyleLUT color grading → tone curve matching → multi-scale grain → per-channel halation
- **LUT Export**: Industry-standard .cube format (33x33x33)
