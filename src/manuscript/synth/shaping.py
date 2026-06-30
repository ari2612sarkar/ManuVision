"""Correctly-shaped Devanagari rasterisation via HarfBuzz + FreeType.

Pillow on this platform lacks Raqm, so conjuncts (e.g. nta) and the
pre-base i-matra would render in the wrong order. HarfBuzz gives us the
proper OpenType shaping; FreeType rasterises the positioned glyphs.
"""
from __future__ import annotations

import numpy as np
import freetype
import uharfbuzz as hb

DEFAULT_FONT = r"C:\Windows\Fonts\Nirmala.ttc"


class DevanagariRenderer:
    """Renders a Devanagari string to a greyscale ink mask (uint8, 0..255)."""

    def __init__(self, font_path: str = DEFAULT_FONT, size_px: int = 48):
        with open(font_path, "rb") as fh:
            font_data = fh.read()
        face = hb.Face(font_data)
        self.hb_font = hb.Font(face)
        self.hb_font.scale = (size_px * 64, size_px * 64)

        self.ft_face = freetype.Face(font_path)
        self.ft_face.set_pixel_sizes(0, size_px)
        self.size_px = size_px

    def render(self, text: str) -> np.ndarray:
        """Shape + rasterise `text`. Returns HxW uint8 mask (255 = ink)."""
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb_font, buf, {"kern": True, "liga": True})

        infos, positions = buf.glyph_infos, buf.glyph_positions

        # First pass: measure extents
        pen_x = 0
        glyphs = []  # (glyph_index, x, y, bitmap)
        for info, pos in zip(infos, positions):
            self.ft_face.load_glyph(info.codepoint, freetype.FT_LOAD_RENDER)
            slot = self.ft_face.glyph
            bm = slot.bitmap
            gx = pen_x + (pos.x_offset // 64) + slot.bitmap_left
            gy = -(pos.y_offset // 64) - slot.bitmap_top  # y grows downward
            arr = np.array(bm.buffer, np.uint8).reshape(bm.rows, bm.width) \
                if bm.rows and bm.width else np.zeros((0, 0), np.uint8)
            glyphs.append((gx, gy, arr))
            pen_x += pos.x_advance // 64

        if not glyphs:
            return np.zeros((self.size_px, 4), np.uint8)

        min_x = min(g[0] for g in glyphs)
        max_x = max(g[0] + g[2].shape[1] for g in glyphs)
        min_y = min(g[1] for g in glyphs)
        max_y = max(g[1] + g[2].shape[0] for g in glyphs)
        w = max(max_x - min_x, 1) + 2
        h = max(max_y - min_y, 1) + 2

        canvas = np.zeros((h, w), np.uint8)
        for gx, gy, arr in glyphs:
            if arr.size == 0:
                continue
            x0, y0 = gx - min_x + 1, gy - min_y + 1
            region = canvas[y0:y0 + arr.shape[0], x0:x0 + arr.shape[1]]
            np.maximum(region, arr[: region.shape[0], : region.shape[1]], out=region)
        return canvas
