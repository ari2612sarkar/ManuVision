"""Compose fully-annotated synthetic palm-leaf manuscripts.

A single pass produces ground truth for all four tasks:
  * denoising      : binary ink mask (the clean text layer)
  * line seg       : per-line instance map + line-core bands
  * transcription  : word crops with IAST labels
  * damage         : class mask (hole / stain / crack)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import cv2

from .leaf_texture import make_leaf_texture
from .shaping import DevanagariRenderer
from .transliterate import to_iast
from .corpus import random_word
from .degrade import apply_ageing, fade_ink, apply_damage

RENDER_PX = 64  # words are rendered once at this size and rescaled


class _WordCache:
    def __init__(self, renderer: DevanagariRenderer):
        self.renderer = renderer
        self.cache: dict[str, np.ndarray] = {}

    def get(self, word: str) -> np.ndarray:
        if word not in self.cache:
            self.cache[word] = self.renderer.render(word)
        return self.cache[word]


def compose_leaf(
    rng: np.random.Generator,
    words: _WordCache,
    h: int = 256,
    w: int = 1024,
) -> dict:
    """Build one annotated leaf. Returns dict of arrays + metadata."""
    texture, binding_holes = make_leaf_texture(rng, h, w)

    n_lines = int(rng.integers(4, 8))
    margin_y = int(h * rng.uniform(0.05, 0.10))
    margin_x = int(w * rng.uniform(0.02, 0.05))
    line_h = (h - 2 * margin_y) // n_lines
    glyph_h = int(line_h * rng.uniform(0.55, 0.72))

    text_alpha = np.zeros((h, w), np.float32)      # ink opacity 0..255
    line_map = np.zeros((h, w), np.uint16)         # instance ids 1..n
    core_map = np.zeros((h, w), np.uint8)          # line-core bands
    lines_meta: list[dict] = []

    for li in range(n_lines):
        y_top = margin_y + li * line_h + int(rng.integers(-2, 3))
        x = margin_x + int(rng.integers(0, max(1, int(w * 0.03))))
        line_alpha = np.zeros((h, w), np.float32)
        line_words: list[dict] = []
        line_text_parts: list[str] = []

        while True:
            word = random_word(rng)
            glyph = words.get(word)
            if glyph.size == 0 or glyph.shape[0] < 2:
                continue
            scale = glyph_h / RENDER_PX
            gw = max(2, int(glyph.shape[1] * scale))
            gh = max(2, int(glyph.shape[0] * scale))
            if x + gw > w - margin_x:
                break
            g = cv2.resize(glyph, (gw, gh), interpolation=cv2.INTER_AREA)
            y0 = y_top + int(rng.integers(-1, 2))
            y1, x1 = min(h, y0 + gh), x + gw
            if y0 < 0 or y1 <= y0:
                break
            region = line_alpha[y0:y1, x:x1]
            np.maximum(region, g[: region.shape[0], : region.shape[1]], out=region)
            line_words.append({"word": word, "iast": to_iast(word),
                               "bbox": [int(x), int(y0), int(x1), int(y1)]})
            line_text_parts.append(word)
            x = x1 + int(glyph_h * rng.uniform(0.25, 0.5))

        if not line_words:
            continue

        line_alpha = fade_ink(line_alpha.astype(np.uint8), rng).astype(np.float32)
        np.maximum(text_alpha, line_alpha, out=text_alpha)
        line_id = len(lines_meta) + 1
        line_map[line_alpha > 40] = line_id

        # line-core band: middle 40% of the ink's vertical extent
        ys, xs = np.where(line_alpha > 40)
        yc = ys.mean()
        band = max(3, int((ys.max() - ys.min()) * 0.4))
        b0, b1 = int(yc - band // 2), int(yc + band // 2)
        core_map[max(0, b0):min(h, b1), xs.min():xs.max()] = 1

        lines_meta.append({
            "id": line_id,
            "text": " ".join(line_text_parts),
            "iast": to_iast(" ".join(line_text_parts)),
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "words": line_words,
        })

    # Composite ink onto the leaf
    ink_shade = rng.uniform(0.0, 1.0)
    ink = np.array([18, 14, 12], np.float32) if ink_shade < 0.6 \
        else np.array([30, 28, 60], np.float32)  # occasionally reddish-brown ink
    a = (text_alpha / 255.0 * rng.uniform(0.82, 0.98))[..., None]
    clean = (texture.astype(np.float32) * (1 - a) + ink * a).astype(np.uint8)

    aged = apply_ageing(clean, rng)
    damaged, damage_mask = apply_damage(aged, rng, hole_mask_init=binding_holes)

    return {
        "image": damaged,                       # network input
        "image_undamaged": aged,                # for clean word crops
        "text_mask": (text_alpha > 40).astype(np.uint8),
        "line_map": line_map,
        "core_map": core_map,
        "damage_mask": damage_mask,
        "lines": lines_meta,
    }


def build_dataset(
    out_root: str | Path,
    n_train: int = 600,
    n_val: int = 60,
    h: int = 256,
    w: int = 1024,
    seed: int = 7,
    font_path: str | None = None,
) -> None:
    out_root = Path(out_root)
    renderer = DevanagariRenderer(font_path or
                                  r"C:\Windows\Fonts\Nirmala.ttc", RENDER_PX)
    words = _WordCache(renderer)

    for split, count in [("train", n_train), ("val", n_val)]:
        rng = np.random.default_rng(seed if split == "train" else seed + 1)
        leaf_dir = out_root / "leaves" / split
        word_dir = out_root / "words" / split
        for sub in ["images", "text_masks", "core_maps", "damage_masks", "meta"]:
            (leaf_dir / sub).mkdir(parents=True, exist_ok=True)
        (word_dir / "images").mkdir(parents=True, exist_ok=True)

        word_labels: list[str] = []
        word_idx = 0
        for i in range(count):
            s = compose_leaf(rng, words, h, w)
            sid = f"{i:05d}"
            cv2.imwrite(str(leaf_dir / "images" / f"{sid}.png"), s["image"])
            cv2.imwrite(str(leaf_dir / "text_masks" / f"{sid}.png"), s["text_mask"] * 255)
            cv2.imwrite(str(leaf_dir / "core_maps" / f"{sid}.png"), s["core_map"] * 255)
            cv2.imwrite(str(leaf_dir / "damage_masks" / f"{sid}.png"), s["damage_mask"])
            meta = {"lines": s["lines"]}
            (leaf_dir / "meta" / f"{sid}.json").write_text(
                json.dumps(meta, ensure_ascii=False), encoding="utf-8")

            # word + multi-word fragment crops for the transcription task
            # (fragments teach the model the space character and longer
            #  contexts so it can read whole segmented lines)
            for line in s["lines"]:
                spans = [[wd] for wd in line["words"]]
                wds = line["words"]
                for _ in range(2):
                    if len(wds) >= 2:
                        i = int(rng.integers(0, len(wds) - 1))
                        j = min(len(wds), i + int(rng.integers(2, 4)))
                        spans.append(wds[i:j])
                for span in spans:
                    x0 = min(wd["bbox"][0] for wd in span)
                    y0 = min(wd["bbox"][1] for wd in span)
                    x1 = max(wd["bbox"][2] for wd in span)
                    y1 = max(wd["bbox"][3] for wd in span)
                    pad = 4
                    crop = s["image_undamaged"][max(0, y0 - pad):y1 + pad,
                                                max(0, x0 - pad):x1 + pad]
                    if crop.shape[0] < 8 or crop.shape[1] < 8:
                        continue
                    label = " ".join(wd["iast"] for wd in span)
                    wid = f"{sid}_{word_idx:05d}"
                    cv2.imwrite(str(word_dir / "images" / f"{wid}.png"), crop)
                    word_labels.append(f"{wid}\t{label}")
                    word_idx += 1

            if (i + 1) % 100 == 0:
                print(f"  [{split}] {i + 1}/{count} leaves "
                      f"({word_idx} word crops)", flush=True)

        (word_dir / "labels.tsv").write_text("\n".join(word_labels), encoding="utf-8")
        print(f"[{split}] done: {count} leaves, {word_idx} word crops", flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Generate synthetic palm-leaf dataset")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--train", type=int, default=600)
    p.add_argument("--val", type=int, default=60)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=1024)
    args = p.parse_args()
    build_dataset(args.out, args.train, args.val, args.height, args.width)
