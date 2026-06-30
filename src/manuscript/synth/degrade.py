"""Degradation + damage synthesis for palm-leaf images.

Two categories:
  * benign ageing (ink fade, blur, grain, uneven illumination)
        -> makes the denoising task non-trivial, no ground-truth mask
  * physical damage (holes, stains, cracks)
        -> recorded into a class mask for the damage-detection task

Damage class ids: 0 background, 1 hole, 2 stain, 3 crack.
"""
from __future__ import annotations

import numpy as np
import cv2

DAMAGE_CLASSES = {0: "background", 1: "hole", 2: "stain", 3: "crack"}
DAMAGE_COLORS_BGR = {1: (255, 120, 50), 2: (60, 220, 60), 3: (50, 60, 255)}


def _blob(rng: np.random.Generator, max_r: int) -> np.ndarray:
    """Irregular filled blob mask (uint8 {0,1}), roughly max_r in radius."""
    size = max_r * 2 + 1
    m = np.zeros((size, size), np.uint8)
    pts = []
    n = int(rng.integers(6, 12))
    for i in range(n):
        ang = 2 * np.pi * i / n
        r = max_r * rng.uniform(0.45, 1.0)
        pts.append([max_r + r * np.cos(ang), max_r + r * np.sin(ang)])
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    return m


def apply_ageing(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Benign degradations applied to the whole leaf (no mask)."""
    out = img.astype(np.float32)

    # Uneven illumination
    h, w = out.shape[:2]
    gx = np.linspace(-1, 1, w)[None, :] * rng.uniform(-18, 18)
    gy = np.linspace(-1, 1, h)[:, None] * rng.uniform(-14, 14)
    out += (gx + gy)[..., None]

    # Mild blur sometimes (camera focus)
    if rng.random() < 0.5:
        k = int(rng.choice([3, 3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)

    # Sensor grain
    out += rng.normal(0, rng.uniform(1.5, 5.0), out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def fade_ink(text_alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Spatially-varying ink fade applied to the text alpha layer."""
    h, w = text_alpha.shape
    gh, gw = max(2, h // 64), max(2, w // 64)
    field = cv2.resize(rng.random((gh, gw)).astype(np.float32), (w, h),
                       interpolation=cv2.INTER_CUBIC)
    fade = rng.uniform(0.55, 0.95) + 0.35 * (field - 0.5)
    return np.clip(text_alpha.astype(np.float32) * fade, 0, 255).astype(np.uint8)


def apply_damage(
    img: np.ndarray,
    rng: np.random.Generator,
    hole_mask_init: np.ndarray | None = None,
    severity: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inflict physical damage. Returns (image, class_mask uint8 HxW)."""
    h, w = img.shape[:2]
    out = img.copy()
    mask = np.zeros((h, w), np.uint8)
    if hole_mask_init is not None:
        mask[hole_mask_init > 0] = 1
    sev = rng.uniform(0.3, 1.0) if severity is None else severity

    # --- insect / breakage holes ---
    for _ in range(int(rng.integers(0, max(2, int(6 * sev))))):
        r = int(rng.integers(4, max(6, int(h * 0.11))))
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        blob = _blob(rng, r)
        y0, x0 = cy - r, cx - r
        ys, xs = np.where(blob > 0)
        ys, xs = ys + y0, xs + x0
        keep = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
        ys, xs = ys[keep], xs[keep]
        out[ys, xs] = (14, 12, 10)  # dark void (backing board)
        mask[ys, xs] = 1

    # Edge bites (chipped leaf edges)
    for _ in range(int(rng.integers(0, 3))):
        r = int(rng.integers(6, max(8, int(h * 0.16))))
        cx = int(rng.integers(0, w))
        cy = 0 if rng.random() < 0.5 else h - 1
        blob = _blob(rng, r)
        y0, x0 = cy - r, cx - r
        ys, xs = np.where(blob > 0)
        ys, xs = ys + y0, xs + x0
        keep = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
        ys, xs = ys[keep], xs[keep]
        out[ys, xs] = (14, 12, 10)
        mask[ys, xs] = 1

    # --- stains (water/oil/ink blots) ---
    for _ in range(int(rng.integers(0, max(2, int(5 * sev))))):
        r = int(rng.integers(8, max(10, int(h * 0.3))))
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        blob = _blob(rng, r).astype(np.float32)
        blob = cv2.GaussianBlur(blob, (0, 0), r * 0.25)
        y0, x0 = cy - r, cx - r
        y1, x1 = y0 + blob.shape[0], x0 + blob.shape[1]
        sy0, sx0 = max(0, -y0), max(0, -x0)
        y0, x0 = max(0, y0), max(0, x0)
        y1, x1 = min(h, y1), min(w, x1)
        if y1 <= y0 or x1 <= x0:
            continue
        b = blob[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)][..., None]
        dark = rng.uniform(0.35, 0.7)
        tint = np.array([rng.uniform(0.7, 1.0), rng.uniform(0.75, 1.0), 1.0], np.float32)
        region = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(
            region * (1 - b) + region * (dark * tint) * b, 0, 255
        ).astype(np.uint8)
        mask[y0:y1, x0:x1][b[..., 0] > 0.45] = 2

    # --- cracks / fibre splits (horizontal random walks) ---
    for _ in range(int(rng.integers(0, max(2, int(4 * sev))))):
        y = float(rng.integers(int(h * 0.1), int(h * 0.9)))
        x0 = int(rng.integers(0, int(w * 0.6)))
        length = int(rng.integers(int(w * 0.15), int(w * 0.7)))
        thickness = int(rng.choice([1, 1, 2]))
        for x in range(x0, min(w, x0 + length)):
            y += rng.normal(0, 0.35)
            yi = int(np.clip(y, 0, h - 1))
            out[max(0, yi - thickness // 2): yi + thickness // 2 + 1, x] = (20, 16, 14)
            mask[max(0, yi - thickness // 2): yi + thickness // 2 + 1, x] = 3

    return out, mask


def overlay_damage(img: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Colour-coded visualisation of a damage class mask over an image."""
    vis = img.copy()
    for cls, color in DAMAGE_COLORS_BGR.items():
        sel = mask == cls
        if sel.any():
            vis[sel] = (vis[sel].astype(np.float32) * (1 - alpha)
                        + np.array(color, np.float32) * alpha).astype(np.uint8)
    return vis
