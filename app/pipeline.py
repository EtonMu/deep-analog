"""
Deep Analog — Inference Pipeline
Runs the full Mode 2 pipeline: StyleLUT → film tone → grain → halation
Exports predicted 3D LUT as .cube file
"""

import io
import math
import os
import struct
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms

# Optional: RAW and HEIF support
try:
    import rawpy
    HAS_RAWPY = True
except ImportError:
    HAS_RAWPY = False

try:
    import pillow_heif
    pillow_heif.register_heif_opener()  # registers HEIF/HEIC with PIL
    HAS_HEIF = True
except ImportError:
    HAS_HEIF = False


# =========================================================================
#  Format detection helpers
# =========================================================================

# RAW extensions supported by rawpy (libraw)
RAW_EXTENSIONS = {
    '.raf', '.cr2', '.cr3', '.nef', '.nrw', '.arw', '.srf', '.sr2',
    '.dng', '.orf', '.rw2', '.pef', '.srw', '.x3f', '.erf', '.mrw',
    '.3fr', '.mos', '.mef', '.iiq', '.rwl', '.kdc', '.dcr',
}

HEIF_EXTENSIONS = {'.heif', '.heic', '.hif', '.avif'}


def _detect_format_from_bytes(file_bytes: bytes) -> str:
    """Detect image format from magic bytes. Returns 'raw', 'heif', or 'standard'."""
    if len(file_bytes) < 12:
        return 'standard'

    # HEIF/HEIC: ftyp box at offset 4
    if file_bytes[4:8] == b'ftyp':
        brand = file_bytes[8:12]
        heif_brands = [b'heic', b'heix', b'hevc', b'hevx', b'mif1', b'msf1', b'avif']
        if brand in heif_brands:
            return 'heif'

    # TIFF header (many RAW formats are TIFF-based: CR2, NEF, ARW, DNG, etc.)
    if file_bytes[:2] in (b'II', b'MM'):
        # Could be TIFF or RAW. Check for known RAW signatures.
        # CR2: TIFF + 'CR' at offset 8
        if len(file_bytes) > 10 and file_bytes[8:10] == b'CR':
            return 'raw'
        # DNG: TIFF-based, has DNG version tag (we'll try rawpy first)
        return 'raw_or_tiff'

    # Fuji RAF: starts with 'FUJIFILMCCD-RAW '
    if file_bytes[:16].startswith(b'FUJIFILMCCD-RAW'):
        return 'raw'

    # ORF (Olympus): TIFF variant with 'IIRO' or 'MMOR'
    if file_bytes[:4] in (b'IIRO', b'MMOR'):
        return 'raw'

    # RW2 (Panasonic): TIFF variant with 'IIU\x00'
    if file_bytes[:4] == b'IIU\x00':
        return 'raw'

    return 'standard'


def _open_raw(file_bytes: bytes) -> Image.Image:
    """Open RAW file bytes and return a PIL Image (16-bit → sRGB)."""
    if not HAS_RAWPY:
        raise RuntimeError(
            'rawpy is required to process RAW files. '
            'Install it with: pip install rawpy'
        )
    raw = rawpy.imread(io.BytesIO(file_bytes))
    # postprocess: demosaic, white balance, convert to sRGB 8-bit
    rgb = raw.postprocess(
        use_camera_wb=True,
        half_size=False,
        no_auto_bright=False,
        output_bps=8,
    )
    return Image.fromarray(rgb)


def _open_image_any(file_bytes: bytes, filename: str = '') -> Image.Image:
    """Open image from bytes, supporting JPEG/PNG/TIFF/RAW/HEIF/AVIF."""
    ext = os.path.splitext(filename)[1].lower() if filename else ''

    # 1. Check by extension first (most reliable)
    if ext in RAW_EXTENSIONS:
        return _open_raw(file_bytes)

    if ext in HEIF_EXTENSIONS:
        if not HAS_HEIF:
            raise RuntimeError(
                'pillow-heif is required to process HEIF/HEIC files. '
                'Install it with: pip install pillow-heif'
            )
        # pillow_heif registered as PIL opener, so PIL.Image.open works
        return Image.open(io.BytesIO(file_bytes)).convert('RGB')

    # 2. Fallback: detect from magic bytes
    fmt = _detect_format_from_bytes(file_bytes)

    if fmt == 'raw':
        return _open_raw(file_bytes)

    if fmt == 'raw_or_tiff':
        # Try rawpy first (handles DNG, some TIFFs that are actually RAW)
        if HAS_RAWPY:
            try:
                return _open_raw(file_bytes)
            except Exception:
                pass  # not a RAW, fall through to PIL
        return Image.open(io.BytesIO(file_bytes)).convert('RGB')

    if fmt == 'heif':
        if not HAS_HEIF:
            raise RuntimeError(
                'pillow-heif is required to process HEIF/HEIC files. '
                'Install it with: pip install pillow-heif'
            )
        return Image.open(io.BytesIO(file_bytes)).convert('RGB')

    # 3. Standard formats: JPEG, PNG, BMP, WebP, TIFF, etc.
    return Image.open(io.BytesIO(file_bytes)).convert('RGB')

from models import (
    StyleLUTNet, FilmAnalyzerNet,
    match_tone_curve, render_grain, render_halation,
)


# =========================================================================
#  Film-specific tone processing — what StyleLUT can't do alone
# =========================================================================

def analyze_reference_tone(ref_tensor):
    """Extract tonal characteristics from the reference film scan.
    Returns a dict of measured values used to drive film tone processing."""
    img = ref_tensor.squeeze(0)  # (3, H, W)
    lum = 0.2126 * img[0] + 0.7152 * img[1] + 0.0722 * img[2]

    # Black point: what's the darkest 2% of the reference?
    dark_thresh = torch.quantile(lum, 0.02).item()
    # White point: what's the brightest 2%?
    bright_thresh = torch.quantile(lum, 0.98).item()
    # Overall contrast range
    contrast_range = bright_thresh - dark_thresh

    # Shadow color cast: average color in darkest 15%
    shadow_mask = (lum < torch.quantile(lum, 0.15)).float()
    shadow_pixels = shadow_mask.sum().clamp(min=1)
    shadow_color = torch.stack([
        (img[c] * shadow_mask).sum() / shadow_pixels for c in range(3)
    ])

    # Highlight color cast: average color in brightest 15%
    highlight_mask = (lum > torch.quantile(lum, 0.85)).float()
    highlight_pixels = highlight_mask.sum().clamp(min=1)
    highlight_color = torch.stack([
        (img[c] * highlight_mask).sum() / highlight_pixels for c in range(3)
    ])

    # Saturation level: mean chroma
    gray = img.mean(dim=0, keepdim=True)
    chroma = (img - gray).pow(2).sum(dim=0).sqrt().mean().item()

    return {
        'black_point': dark_thresh,
        'white_point': bright_thresh,
        'contrast_range': contrast_range,
        'shadow_color': shadow_color,
        'highlight_color': highlight_color,
        'saturation': chroma,
    }


def apply_film_tone(img, ref_tone, strength=0.7):
    """Apply film-specific tonal adjustments derived from reference analysis.

    This handles what the neural LUT misses:
      - Black point lift (film doesn't clip to pure black)
      - Highlight rolloff (soft shoulder, non-linear)
      - Shadow/highlight color tinting (cross-channel)
      - Contrast matching
    """
    B, C, H, W = img.shape
    dev = img.device

    # 1. Black point lift — film has lifted, non-zero blacks
    ref_black = ref_tone['black_point']
    if ref_black > 0.02:
        # Lift shadows: map [0, 1] → [black_lift, 1]
        black_lift = ref_black * strength * 0.8  # don't go full strength
        img = img * (1.0 - black_lift) + black_lift

    # 2. Highlight rolloff — smooth shoulder curve (no hard knee)
    # Film's highlight response is non-linear: it compresses rather than clips
    # Only applies to actual highlights (above knee point), not the whole image.
    ref_white = ref_tone['white_point']
    if ref_white < 0.95:
        compression = 1.0 - (1.0 - ref_white) * strength
        # Knee: rolloff starts at 0.6, full effect at 1.0
        knee = 0.6
        above_knee = ((img - knee) / (1.0 - knee)).clamp(0, 1)
        # Smooth-step transition: 3t² - 2t³ avoids hard discontinuity at knee
        rolloff_amount = above_knee.pow(2) * (3.0 - 2.0 * above_knee)
        img = img * (1.0 - rolloff_amount * (1.0 - compression) * 0.6)

    # 3. Shadow color tinting — the signature of film stocks
    lum = (0.2126 * img[:, 0:1] + 0.7152 * img[:, 1:2] + 0.0722 * img[:, 2:3])
    shadow_weight = (1.0 - lum).clamp(0, 1).pow(2)  # stronger in deep shadows

    ref_shadow = ref_tone['shadow_color'].to(dev)
    # Neutral gray reference for comparison
    shadow_mean = ref_shadow.mean()
    shadow_tint = (ref_shadow - shadow_mean).view(1, 3, 1, 1)  # relative color cast

    img = img + shadow_tint * shadow_weight * strength * 0.5

    # 4. Highlight color tinting
    highlight_weight = lum.clamp(0, 1).pow(2)  # stronger in bright areas

    ref_highlight = ref_tone['highlight_color'].to(dev)
    highlight_mean = ref_highlight.mean()
    highlight_tint = (ref_highlight - highlight_mean).view(1, 3, 1, 1)

    img = img + highlight_tint * highlight_weight * strength * 0.3

    # Dithering to prevent banding from the above manipulations
    dither = (torch.rand_like(img) + torch.rand_like(img) - 1.0) * (0.4 / 256.0)
    img = img + dither

    return img.clamp(0, 1)


# =========================================================================
#  Pipeline
# =========================================================================

# Default film parameters (used when V7 model is not available)
# Based on typical 35mm color negative film characteristics
DEFAULT_FILM_PARAMS = {
    'sigma': 0.018,
    'grain_size': 1.6,
    'lum_a': -2.0,
    'lum_b': 1.5,
    'lum_c': 0.8,
    'h_threshold': 0.72,
    'h_radius': 4.5,
    'h_intensity': 0.15,
    'h_color_bias': [0.3, -0.1, -0.3],  # warm halation (red-biased)
}


class DeepAnalogPipeline:
    """Stateful pipeline: loads models once, runs inference on demand."""

    def __init__(self, style_lut_path: str, v7_path: str = None, device: str = 'auto'):
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f'[Pipeline] Device: {self.device}')
        self._load_models(style_lut_path, v7_path)

    def _load_models(self, style_lut_path, v7_path):
        # StyleLUT
        print('[Pipeline] Loading StyleLUT...')
        self.style_lut = StyleLUTNet(lut_dim=33, lut_dim_low=17).to(self.device)
        ckpt = torch.load(style_lut_path, map_location=self.device, weights_only=False)
        self.style_lut.load_state_dict(ckpt['model_state_dict'])
        self.style_lut.eval()
        print(f'  StyleLUT loaded ({style_lut_path})')

        # V7 FilmAnalyzer (optional)
        self.v7 = None
        if v7_path:
            print('[Pipeline] Loading V7 FilmAnalyzer...')
            self.v7 = FilmAnalyzerNet().to(self.device)
            v7_ckpt = torch.load(v7_path, map_location=self.device, weights_only=False)
            self.v7.load_state_dict(v7_ckpt)
            self.v7.eval()
            print(f'  V7 loaded ({v7_path})')
        else:
            print('[Pipeline] V7 not provided — using default film parameters')

    def _load_image(self, file_bytes: bytes, max_side: int = 4096,
                    filename: str = '') -> torch.Tensor:
        """Load image preserving full resolution. Supports JPEG, PNG, TIFF,
        RAW (RAF, CR2, CR3, NEF, ARW, DNG, ...), HEIF/HEIC, and AVIF.
        Only caps at max_side for memory safety."""
        img = _open_image_any(file_bytes, filename)
        w, h = img.size
        if max_side and max(w, h) > max_side:
            s = max_side / max(w, h)
            img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
        return transforms.ToTensor()(img).unsqueeze(0).to(self.device)

    def _tensor_to_pil(self, tensor: torch.Tensor) -> Image.Image:
        img = tensor.squeeze(0).cpu().clamp(0, 1)
        return transforms.ToPILImage()(img)

    def _tensor_to_jpeg_bytes(self, tensor: torch.Tensor, quality: int = 95) -> bytes:
        pil = self._tensor_to_pil(tensor)
        buf = io.BytesIO()
        pil.save(buf, format='JPEG', quality=quality, subsampling=0)
        return buf.getvalue()

    def _lut_to_cube(self, lut: torch.Tensor, title: str = 'Deep Analog StyleLUT') -> str:
        """Export 3D LUT tensor (3, D, D, D) to .cube format string."""
        lut = lut.squeeze(0).cpu().clamp(0, 1)
        D = lut.shape[1]
        lines = [
            f'TITLE "{title}"',
            f'LUT_3D_SIZE {D}',
            f'DOMAIN_MIN 0.0 0.0 0.0',
            f'DOMAIN_MAX 1.0 1.0 1.0',
            '',
        ]
        for b_idx in range(D):
            for g_idx in range(D):
                for r_idx in range(D):
                    r = lut[0, r_idx, g_idx, b_idx].item()
                    g = lut[1, r_idx, g_idx, b_idx].item()
                    b = lut[2, r_idx, g_idx, b_idx].item()
                    lines.append(f'{r:.6f} {g:.6f} {b:.6f}')
        return '\n'.join(lines)

    @torch.no_grad()
    def process(
        self,
        reference_bytes: bytes,
        target_bytes: bytes,
        tone_strength: float = 0.7,
        grain_mult: float = 1.0,
        film_tone_strength: float = 0.7,
        max_side: int = 4096,
        reference_filename: str = '',
        target_filename: str = '',
    ) -> dict:
        """Run the full pipeline.

        Returns dict with keys:
            final_jpg, graded_jpg, tone_jpg, film_jpg: bytes (JPEG)
            cube_lut:  str (.cube text)
            params:    dict (extracted film parameters)
            size:      [width, height]
        """

        # Load images at full resolution (supports JPEG, PNG, RAW, HEIF, etc.)
        reference = self._load_image(reference_bytes, max_side,
                                     filename=reference_filename)
        target = self._load_image(target_bytes, max_side,
                                  filename=target_filename)
        ref_224 = F.interpolate(reference, size=(224, 224),
                                mode='bilinear', align_corners=False)

        _, _, H, W = target.shape
        print(f'[Pipeline] Processing {W}x{H} target image...')

        # Step 1: Extract grain + halation params
        if self.v7 is not None:
            print('  [1/6] V7 film analysis...')
            v7_out = self.v7(ref_224)
            fp = {k: v7_out[k].item() if isinstance(v7_out[k], torch.Tensor) and v7_out[k].numel() == 1 else v7_out[k]
                  for k in v7_out}
        else:
            print('  [1/6] Using default film parameters...')
            fp = DEFAULT_FILM_PARAMS

        sigma_t = torch.tensor([[fp['sigma']]], device=self.device)
        grain_size_t = torch.tensor([[fp['grain_size']]], device=self.device)
        lum_params_t = torch.tensor([[fp['lum_a'], fp['lum_b'], fp['lum_c']]], device=self.device)
        h_threshold_t = torch.tensor([[fp['h_threshold']]], device=self.device)
        h_radius_t = torch.tensor([[fp['h_radius']]], device=self.device)
        h_intensity_t = torch.tensor([[fp['h_intensity']]], device=self.device)
        if isinstance(fp['h_color_bias'], list):
            h_color_bias_t = torch.tensor([fp['h_color_bias']], device=self.device)
        else:
            h_color_bias_t = fp['h_color_bias']

        # Step 2: Color grading via StyleLUT
        print('  [2/6] StyleLUT color grading...')
        graded, predicted_lut, _ = self.style_lut(target, ref_224)

        # Step 3: Tone curve matching (per-channel histogram)
        print(f'  [3/6] Tone curve matching (strength={tone_strength:.2f})...')
        tone_matched, tone_transfer = match_tone_curve(
            graded, reference, strength=tone_strength, return_transfer=True
        )

        # Step 4: Film tone processing (shadow lift, highlight rolloff, color tinting)
        print(f'  [4/6] Film tone processing (strength={film_tone_strength:.2f})...')
        ref_tone = analyze_reference_tone(reference)
        film_toned = apply_film_tone(tone_matched, ref_tone, strength=film_tone_strength)

        # Step 5: Multi-scale grain
        print(f'  [5/6] Multi-scale grain (mult={grain_mult:.1f})...')
        grained, _ = render_grain(film_toned, sigma_t, grain_size_t,
                                  lum_params_t, grain_mult=grain_mult)

        # Step 6: Per-channel halation
        print('  [6/6] Per-channel halation...')
        final, _ = render_halation(grained, h_threshold_t, h_radius_t,
                                   h_intensity_t, h_color_bias_t)

        print(f'  Done. Output: {W}x{H}')

        # Export LUT as .cube
        cube_text = self._lut_to_cube(predicted_lut)

        # Collect parameters
        def _val(x):
            return x.item() if isinstance(x, torch.Tensor) else x

        def _color_list(x):
            if isinstance(x, torch.Tensor):
                x = x.detach().cpu().flatten().tolist()
            return [round(float(v), 4) for v in x]

        params = {
            'grain_sigma': round(_val(fp['sigma']), 6),
            'grain_size': round(_val(fp['grain_size']), 4),
            'lum_a': round(_val(fp['lum_a']), 4),
            'lum_b': round(_val(fp['lum_b']), 4),
            'lum_c': round(_val(fp['lum_c']), 4),
            'h_threshold': round(_val(fp['h_threshold']), 4),
            'h_radius': round(_val(fp['h_radius']), 4),
            'h_intensity': round(_val(fp['h_intensity']), 4),
            'h_color_bias': [
                round(h_color_bias_t[0, 0].item(), 4),
                round(h_color_bias_t[0, 1].item(), 4),
                round(h_color_bias_t[0, 2].item(), 4),
            ],
            'residual_scale': round(self.style_lut.residual_scale.item(), 4),
            'ref_black_point': round(ref_tone['black_point'], 4),
            'ref_white_point': round(ref_tone['white_point'], 4),
            'ref_contrast_range': round(ref_tone['contrast_range'], 4),
            'ref_shadow_color': _color_list(ref_tone['shadow_color']),
            'ref_highlight_color': _color_list(ref_tone['highlight_color']),
            # Per-channel 256-sample CDF mappings used by tone-curve matching.
            # Exporting these curves makes the JSON preset sufficient to
            # reproduce the deterministic tone-transfer stage.
            'tone_transfer_rgb': [
                [round(float(v), 6) for v in channel]
                for channel in tone_transfer.detach().cpu().tolist()
            ],
            'tone_strength': round(float(tone_strength), 4),
            'film_tone_strength': round(float(film_tone_strength), 4),
            'grain_mult': round(float(grain_mult), 4),
        }

        return {
            'final_jpg': self._tensor_to_jpeg_bytes(final),
            'graded_jpg': self._tensor_to_jpeg_bytes(graded),
            'tone_jpg': self._tensor_to_jpeg_bytes(tone_matched),
            'film_jpg': self._tensor_to_jpeg_bytes(film_toned),
            'cube_lut': cube_text,
            'params': params,
            'size': [W, H],
        }
