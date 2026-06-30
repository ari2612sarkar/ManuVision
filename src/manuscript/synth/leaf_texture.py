"""Procedural palm-leaf background textures.

Real palm leaves (talapatra) are long horizontal strips with:
  * an ochre/brown base tone that varies leaf to leaf,
  * fine horizontal fibre striations,
  * darkened edges and corners from handling,
  * occasional vertical segment seams,
  * one or two circular binding holes near the centre line.

Everything here is numpy/cv2 only so generation is fast on CPU.
"""
from __future__ import annotations

import numpy as np
import cv2


def _smooth_noise(rng: np.random.Generator, h: int, w: int, scale: int) -> np.ndarray:
    """Low-frequency noise in [0,1]: random grid upsampled with cubic interp."""
    gh, gw = max(2, h // scale), max(2, w // scale)
    grid = rng.random((gh, gw)).astype(np.float32)
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)


def make_leaf_texture(
    rng: np.random.Generator,
    h: int = 256,
    w: int = 1024,
    with_binding_holes: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (texture_bgr uint8 HxWx3, hole_mask uint8 HxW {0,1}).

    Binding holes are part of the physical leaf, but we also report them in
    the hole mask so the damage task can treat them as ground truth.
    """
    # Base tone: ochre..brown..dark tan
    base_hue = rng.uniform(14, 26)            # OpenCV hue 0..180
    base_sat = rng.uniform(90, 170)
    base_val = rng.uniform(120, 195)

    hsv = np.zeros((h, w, 3), np.float32)
    hsv[..., 0] = base_hue + 4.0 * (_smooth_noise(rng, h, w, 64) - 0.5)
    hsv[..., 1] = base_sat + 50.0 * (_smooth_noise(rng, h, w, 48) - 0.5)
    hsv[..., 2] = base_val + 55.0 * (_smooth_noise(rng, h, w, 56) - 0.5)

    # Horizontal fibre striations: noise stretched along x
    fibres = _smooth_noise(rng, h, max(8, w // 24), 3)
    fibres = cv2.resize(fibres, (w, h), interpolation=cv2.INTER_LINEAR)
    hsv[..., 2] += 26.0 * (fibres - 0.5)

    # A few sharper fibre lines
    for _ in range(rng.integers(6, 16)):
        y = int(rng.integers(0, h))
        thickness = int(rng.integers(1, 3))
        shade = rng.uniform(-22, 14)
        yy = np.clip(y + rng.normal(0, 1.2, w).cumsum() * 0.06, 0, h - 1).astype(int)
        for t in range(thickness):
            hsv[np.clip(yy + t, 0, h - 1), np.arange(w), 2] += shade

    # Vertical seams where leaf segments join
    for _ in range(rng.integers(0, 3)):
        x = int(rng.integers(int(w * 0.15), int(w * 0.85)))
        width = int(rng.integers(2, 6))
        hsv[:, x:x + width, 2] -= rng.uniform(10, 30)

    # Edge / corner darkening (vignette stronger top & bottom)
    yv = np.linspace(-1, 1, h)[:, None]
    xv = np.linspace(-1, 1, w)[None, :]
    vignette = (np.abs(yv) ** rng.uniform(2.0, 4.0)) * rng.uniform(28, 60) \
             + (np.abs(xv) ** rng.uniform(4.0, 8.0)) * rng.uniform(15, 45)
    hsv[..., 2] -= vignette

    hsv[..., 0] = np.clip(hsv[..., 0], 0, 180)
    hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2], 0, 255)
    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Fine grain
    grain = rng.normal(0, rng.uniform(2, 5), (h, w, 1)).astype(np.float32)
    bgr = np.clip(bgr.astype(np.float32) + grain, 0, 255).astype(np.uint8)

    hole_mask = np.zeros((h, w), np.uint8)
    if with_binding_holes:
        n_holes = int(rng.choice([1, 1, 2]))
        xs = [w // 2] if n_holes == 1 else [int(w * 0.25), int(w * 0.75)]
        for cx in xs:
            cy = h // 2 + int(rng.integers(-h // 10, h // 10))
            r = int(rng.integers(max(4, h // 24), max(6, h // 14)))
            cx = int(cx + rng.integers(-w // 40, w // 40))
            cv2.circle(hole_mask, (cx, cy), r, 1, -1)
            # darken rim, black out hole
            cv2.circle(bgr, (cx, cy), r + rng.integers(2, 5),
                       tuple(int(c * 0.55) for c in bgr[cy % h, cx % w].tolist()), -1)
            cv2.circle(bgr, (cx, cy), r, (12, 10, 8), -1)

    return bgr, hole_mask
