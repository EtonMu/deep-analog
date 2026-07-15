"""
Compose the grain/halation close-up figure for the paper.

Uses TWO different source images:
  - Grain row: tar 5 (window sill) — white bottle surface shows grain texture clearly
  - Halation row: tar 4 (rainy NYC night) — streetlight shows classic halation glow

Layout (figure*):
  Row 1 — Grain:
    (a) Full image with crop box  (b) Without grain  (c) With grain  (d) Grain layer ×8
  Row 2 — Halation:
    (e) Full image with crop box  (f) Without halation  (g) With halation  (h) Halation map ×5

Output: ../Deep_Analogue/figures/fig_grain_halation.png
"""

import os
from PIL import Image, ImageDraw, ImageFont

# ── Config ──────────────────────────────────────────────────────────────

GRAIN_DIR = "../Deep_Analogue/figures/stages/window_gold400"
HALATION_DIR = "../Deep_Analogue/figures/stages/rainy_nyc"
OUTPUT_PATH = "../Deep_Analogue/figures/fig_grain_halation.png"

# Grain crop: white bottle surface (uniform, grain clearly visible)
GRAIN_CROP_X, GRAIN_CROP_Y = 150, 300
GRAIN_CROP_SIZE = 350

# Halation crop: wet road reflections (strong light scatter on wet pavement)
HALATION_CROP_X, HALATION_CROP_Y = 1300, 950
HALATION_CROP_SIZE = 400

# Panel dimensions
CROP_DISPLAY = 400     # display size for each crop panel
THUMB_HEIGHT = 400     # height for the full-image thumbnail
LABEL_HEIGHT = 32      # space for labels below each panel
GAP = 12               # gap between panels
ROW_GAP = 40           # gap between rows
BORDER = 3             # crop box border width
OUTLINE = 1            # panel outline width

# Colors
CROP_BOX_GRAIN = (0, 200, 0)       # green
CROP_BOX_HALATION = (255, 100, 0)  # orange
LABEL_COLOR = (0, 0, 0)
BG_COLOR = (255, 255, 255)


# ── Helpers ─────────────────────────────────────────────────────────────

def crop(img, x, y, size):
    w, h = img.size
    x = max(0, min(x, w - size))
    y = max(0, min(y, h - size))
    return img.crop((x, y, x + size, y + size))


def make_thumbnail(img, target_height):
    w, h = img.size
    scale = target_height / h
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def draw_crop_box(img, x, y, size, color, border=3):
    draw = ImageDraw.Draw(img)
    draw.rectangle([x, y, x + size - 1, y + size - 1], outline=color, width=border)


def add_label(draw, text, cx, y, font, color=(0, 0, 0)):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    draw.text((cx - tw // 2, y), text, fill=color, font=font)


# ── Main ────────────────────────────────────────────────────────────────

def main():
    # Try to get fonts
    try:
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        font_label = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except (IOError, OSError):
        font_small = ImageFont.load_default()
        font_label = font_small

    # ── Load grain images ───────────────────────────────────────────
    g_film_toned = Image.open(os.path.join(GRAIN_DIR, "stage_3_film.png")).convert("RGB")
    g_grained = Image.open(os.path.join(GRAIN_DIR, "stage_4_grain.png")).convert("RGB")
    g_final = Image.open(os.path.join(GRAIN_DIR, "stage_5_final.png")).convert("RGB")
    g_grain_layer = Image.open(os.path.join(GRAIN_DIR, "grain_only.png")).convert("RGB")
    g_w, g_h = g_final.size
    print(f"Grain source: {g_w}×{g_h}")

    # ── Load halation images ────────────────────────────────────────
    h_grained = Image.open(os.path.join(HALATION_DIR, "stage_4_grain.png")).convert("RGB")
    h_final = Image.open(os.path.join(HALATION_DIR, "stage_5_final.png")).convert("RGB")
    h_halation_map = Image.open(os.path.join(HALATION_DIR, "halation_only.png")).convert("RGB")
    h_w, h_h = h_final.size
    print(f"Halation source: {h_w}×{h_h}")

    # ── Create grain crops ──────────────────────────────────────────
    grain_no = crop(g_film_toned, GRAIN_CROP_X, GRAIN_CROP_Y, GRAIN_CROP_SIZE)
    grain_yes = crop(g_grained, GRAIN_CROP_X, GRAIN_CROP_Y, GRAIN_CROP_SIZE)
    grain_layer = crop(g_grain_layer, GRAIN_CROP_X, GRAIN_CROP_Y, GRAIN_CROP_SIZE)

    grain_no = grain_no.resize((CROP_DISPLAY, CROP_DISPLAY), Image.LANCZOS)
    grain_yes = grain_yes.resize((CROP_DISPLAY, CROP_DISPLAY), Image.LANCZOS)
    grain_layer = grain_layer.resize((CROP_DISPLAY, CROP_DISPLAY), Image.LANCZOS)

    # ── Create halation crops ───────────────────────────────────────
    halation_no = crop(h_grained, HALATION_CROP_X, HALATION_CROP_Y, HALATION_CROP_SIZE)
    halation_yes = crop(h_final, HALATION_CROP_X, HALATION_CROP_Y, HALATION_CROP_SIZE)
    halation_map = crop(h_halation_map, HALATION_CROP_X, HALATION_CROP_Y, HALATION_CROP_SIZE)

    halation_no = halation_no.resize((CROP_DISPLAY, CROP_DISPLAY), Image.LANCZOS)
    halation_yes = halation_yes.resize((CROP_DISPLAY, CROP_DISPLAY), Image.LANCZOS)
    halation_map = halation_map.resize((CROP_DISPLAY, CROP_DISPLAY), Image.LANCZOS)

    # ── Thumbnails with crop boxes ──────────────────────────────────
    # Grain thumbnail (from tar 5)
    thumb_g = make_thumbnail(g_final.copy(), THUMB_HEIGHT)
    sg = THUMB_HEIGHT / g_h
    draw_crop_box(thumb_g, int(GRAIN_CROP_X * sg), int(GRAIN_CROP_Y * sg),
                  int(GRAIN_CROP_SIZE * sg), CROP_BOX_GRAIN, BORDER)
    tw_g = thumb_g.size[0]

    # Halation thumbnail (from tar 4)
    thumb_h = make_thumbnail(h_final.copy(), THUMB_HEIGHT)
    sh = THUMB_HEIGHT / h_h
    draw_crop_box(thumb_h, int(HALATION_CROP_X * sh), int(HALATION_CROP_Y * sh),
                  int(HALATION_CROP_SIZE * sh), CROP_BOX_HALATION, BORDER)
    tw_h = thumb_h.size[0]

    # ── Compose figure ──────────────────────────────────────────────
    thumb_max = max(tw_g, tw_h)
    row_width = thumb_max + GAP + 3 * CROP_DISPLAY + 2 * GAP
    total_height = (LABEL_HEIGHT + THUMB_HEIGHT + LABEL_HEIGHT +
                    ROW_GAP +
                    LABEL_HEIGHT + THUMB_HEIGHT + LABEL_HEIGHT)

    canvas = Image.new("RGB", (row_width, total_height), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    x_crops = thumb_max + GAP
    x2 = x_crops + CROP_DISPLAY + GAP
    x3 = x2 + CROP_DISPLAY + GAP

    # ── Row 1: Grain ────────────────────────────────────────────────
    y0 = 0
    draw.text((4, y0 + 4), "Grain synthesis", fill=LABEL_COLOR, font=font_label)
    yp = y0 + LABEL_HEIGHT

    # Thumbnail (center vertically if narrower)
    canvas.paste(thumb_g, ((thumb_max - tw_g) // 2, yp))
    draw.rectangle([(thumb_max - tw_g) // 2, yp,
                     (thumb_max - tw_g) // 2 + tw_g - 1, yp + THUMB_HEIGHT - 1],
                    outline=(180, 180, 180), width=OUTLINE)

    # Crops
    for x, img in [(x_crops, grain_no), (x2, grain_yes), (x3, grain_layer)]:
        canvas.paste(img, (x, yp))
        draw.rectangle([x, yp, x + CROP_DISPLAY - 1, yp + CROP_DISPLAY - 1],
                        outline=(180, 180, 180), width=OUTLINE)

    # Labels
    yl = yp + CROP_DISPLAY + 4
    add_label(draw, "(a) Full output", (thumb_max - tw_g) // 2 + tw_g // 2, yl, font_small)
    add_label(draw, "(b) Without grain", x_crops + CROP_DISPLAY // 2, yl, font_small)
    add_label(draw, "(c) With grain", x2 + CROP_DISPLAY // 2, yl, font_small)
    add_label(draw, "(d) Grain layer (×8)", x3 + CROP_DISPLAY // 2, yl, font_small)

    # ── Row 2: Halation ─────────────────────────────────────────────
    y1 = yl + LABEL_HEIGHT + ROW_GAP - LABEL_HEIGHT
    draw.text((4, y1 + 4), "Halation rendering", fill=LABEL_COLOR, font=font_label)
    yp2 = y1 + LABEL_HEIGHT

    canvas.paste(thumb_h, ((thumb_max - tw_h) // 2, yp2))
    draw.rectangle([(thumb_max - tw_h) // 2, yp2,
                     (thumb_max - tw_h) // 2 + tw_h - 1, yp2 + THUMB_HEIGHT - 1],
                    outline=(180, 180, 180), width=OUTLINE)

    for x, img in [(x_crops, halation_no), (x2, halation_yes), (x3, halation_map)]:
        canvas.paste(img, (x, yp2))
        draw.rectangle([x, yp2, x + CROP_DISPLAY - 1, yp2 + CROP_DISPLAY - 1],
                        outline=(180, 180, 180), width=OUTLINE)

    yl2 = yp2 + CROP_DISPLAY + 4
    add_label(draw, "(e) Full output", (thumb_max - tw_h) // 2 + tw_h // 2, yl2, font_small)
    add_label(draw, "(f) Without halation", x_crops + CROP_DISPLAY // 2, yl2, font_small)
    add_label(draw, "(g) With halation", x2 + CROP_DISPLAY // 2, yl2, font_small)
    add_label(draw, "(h) Halation map (×5)", x3 + CROP_DISPLAY // 2, yl2, font_small)

    # ── Save ────────────────────────────────────────────────────────
    canvas.save(OUTPUT_PATH, dpi=(300, 300))
    print(f"Saved: {OUTPUT_PATH}")
    print(f"Canvas: {canvas.size}")


if __name__ == "__main__":
    main()
