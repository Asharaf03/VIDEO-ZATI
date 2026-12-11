"""Lightweight 'talking photo': open the mouth / drop the jaw by an amount 0..1.

Coordinates are for assets/izzati.jpg (960x1280).
"""
import numpy as np
from PIL import Image, ImageFilter

SEAM_Y = 728          # line between the lips
CX = 549              # mouth centre x
LIP_HALF = 70         # half-width of the lips
JAW_HALF = 120        # half-width of the moving jaw area
MAX_OPEN = 20         # pixels of jaw drop at full volume


def _bump(x, c, half):
    t = np.clip(np.abs(x - c) / half, 0, 1)
    return 0.5 * (1 + np.cos(np.pi * t))


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def open_mouth(img, amount):
    """Return a copy of img (RGB PIL) with the mouth opened by amount (0..1)."""
    if amount <= 0.01:
        return img.copy()
    arr = np.asarray(img).astype(np.float32)
    h, w, _ = arr.shape
    y0, y1, x0, x1 = SEAM_Y - 10, 900, CX - JAW_HALF - 10, CX + JAW_HALF + 10
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)

    open_px = MAX_OPEN * amount
    d = open_px * _bump(xs, CX, JAW_HALF) ** 0.7
    d *= _smoothstep(SEAM_Y - 2, SEAM_Y + 10, ys) * (1 - _smoothstep(805, 895, ys))
    src_y = np.clip(ys - d, 0, h - 1)

    # bilinear sample in y (x unchanged)
    yf = np.floor(src_y).astype(int)
    fy = (src_y - yf)[..., None]
    yc = np.clip(yf + 1, 0, h - 1)
    xi = xs.astype(int)
    region = arr[yf, xi] * (1 - fy) + arr[yc, xi] * fy

    # dark mouth interior between the lips
    lip = _bump(xs, CX, LIP_HALF)
    gap = 0.85 * open_px * lip
    inside = ((ys >= SEAM_Y) & (ys <= SEAM_Y + gap) & (gap > 2.5)).astype(np.float32)
    mask = Image.fromarray((inside * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6))
    m = (np.asarray(mask).astype(np.float32) / 255)[..., None]
    depth = np.clip((ys - SEAM_Y) / np.maximum(gap, 1), 0, 1)[..., None]
    interior = np.array([70, 28, 32], np.float32) * (1 - 0.5 * depth)
    # hint of upper teeth when open wide
    region = region * (1 - m) + interior * m

    out = arr.copy()
    out[y0:y1, x0:x1] = region
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    import sys
    im = Image.open(sys.argv[1]).convert("RGB")
    tiles = [open_mouth(im, a).crop((400, 600, 700, 900)) for a in (0, 0.33, 0.66, 1.0)]
    sheet = Image.new("RGB", (1200, 300))
    for i, t in enumerate(tiles):
        sheet.paste(t, (300 * i, 0))
    sheet.save(sys.argv[2])
