"""Unified inference over all four manuscript tasks.

All segmentation models were trained at leaf height 256, so inputs are
rescaled to that height (aspect preserved) and predictions are mapped
back to the original resolution.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from manuscript.models import UNet, CRNN
from manuscript.models.crnn import greedy_decode
from manuscript.synth.degrade import DAMAGE_CLASSES, overlay_damage

NET_H = 256
MAX_W = 4096

LINE_COLORS = [  # BGR, distinct hues for line overlays
    (80, 200, 255), (255, 160, 60), (120, 255, 120), (255, 120, 255),
    (90, 240, 240), (255, 255, 100), (180, 130, 255), (100, 160, 255),
    (200, 255, 160), (255, 200, 200),
]


def _load_unet(path: Path, dev: torch.device) -> UNet:
    ckpt = torch.load(path, map_location=dev, weights_only=True)
    cfg = ckpt["config"]
    net = UNet(cfg["in_ch"], cfg["out_ch"],
               tuple(cfg.get("widths", (32, 64, 128, 256)))).to(dev).eval()
    net.load_state_dict(ckpt["state_dict"])
    return net


class ManuscriptPipeline:
    def __init__(self, models_dir: str | Path, device: str | None = None):
        self.dev = torch.device(device or
                                ("cuda" if torch.cuda.is_available() else "cpu"))
        models_dir = Path(models_dir)
        missing = [n for n in ["denoise", "lineseg", "damage", "transcribe"]
                   if not (models_dir / f"{n}.pt").exists()]
        if missing:
            raise FileNotFoundError(
                f"missing checkpoints {missing} in {models_dir}; "
                "run scripts/train_all.py first")
        self.denoise_net = _load_unet(models_dir / "denoise.pt", self.dev)
        self.lineseg_net = _load_unet(models_dir / "lineseg.pt", self.dev)
        self.damage_net = _load_unet(models_dir / "damage.pt", self.dev)

        ckpt = torch.load(models_dir / "transcribe.pt",
                          map_location=self.dev, weights_only=True)
        self.charset: list[str] = ckpt["charset"]
        self.crnn = CRNN(n_classes=len(self.charset) + 1).to(self.dev).eval()
        self.crnn.load_state_dict(ckpt["state_dict"])

    # ---------- shared helpers ----------

    def _prep(self, img: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
        """Resize to net height, pad W to /16. Returns tensor + scaled size."""
        h, w = img.shape[:2]
        scale = NET_H / h
        new_w = int(min(MAX_W, max(64, round(w * scale))))
        resized = cv2.resize(img, (new_w, NET_H), interpolation=cv2.INTER_AREA)
        pad_w = (16 - new_w % 16) % 16
        if pad_w:
            resized = cv2.copyMakeBorder(resized, 0, 0, 0, pad_w,
                                         cv2.BORDER_REPLICATE)
        x = torch.from_numpy(resized.transpose(2, 0, 1)).float()[None] / 255.0
        return x.to(self.dev), (NET_H, new_w)

    @torch.no_grad()
    def _run_unet(self, net: UNet, img: np.ndarray) -> np.ndarray:
        """Returns raw network output upsampled to original image size (C,H,W).

        fp32 on purpose: fp16 autocast overflows to NaN in these U-Nets.
        """
        x, (nh, nw) = self._prep(img)
        out = net(x).float()[0, :, :nh, :nw].cpu().numpy()
        h, w = img.shape[:2]
        return np.stack([cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)
                         for c in out])

    # ---------- task 1: denoising ----------

    def denoise(self, img: np.ndarray) -> dict:
        prob = 1 / (1 + np.exp(-self._run_unet(self.denoise_net, img)[0]))
        mask = (prob > 0.5).astype(np.uint8)

        extracted = np.zeros_like(img)               # text on black, like the
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # reference output example
        ink = 255 - cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        for c in range(3):
            extracted[..., c] = ink * mask

        overlay = img.copy()
        overlay[mask > 0] = (0.35 * overlay[mask > 0]
                             + 0.65 * np.array([60, 255, 120])).astype(np.uint8)
        coverage = float(mask.mean())
        return {"mask": mask, "extracted": extracted, "overlay": overlay,
                "ink_coverage": coverage}

    # ---------- task 2: line segmentation ----------

    def segment_lines(self, img: np.ndarray) -> dict:
        out = self._run_unet(self.lineseg_net, img)
        text = 1 / (1 + np.exp(-out[0])) > 0.5
        core = 1 / (1 + np.exp(-out[1])) > 0.5

        n_cc, cc = cv2.connectedComponents(core.astype(np.uint8))
        h, w = img.shape[:2]
        # drop tiny cores, order top-to-bottom
        comps = []
        for k in range(1, n_cc):
            ys, xs = np.where(cc == k)
            if len(ys) < 0.0005 * h * w:
                continue
            comps.append((ys.mean(), k, ys, xs))
        comps.sort()

        # per-column centre line of each core, then assign text pixels to
        # the vertically-nearest core
        centers = np.full((len(comps), w), np.nan, np.float32)
        for i, (_, k, ys, xs) in enumerate(comps):
            for col in np.unique(xs):
                centers[i, col] = ys[xs == col].mean()
            # fill gaps by interpolation
            valid = ~np.isnan(centers[i])
            if valid.any():
                centers[i] = np.interp(np.arange(w), np.where(valid)[0],
                                       centers[i][valid])

        line_map = np.zeros((h, w), np.uint16)
        ty, tx = np.where(text)
        if len(comps) and len(ty):
            d = np.abs(centers[:, tx] - ty[None, :])     # (K, Npix)
            line_map[ty, tx] = d.argmin(0) + 1

        overlay = img.copy()
        lines = []
        for i in range(len(comps)):
            m = (line_map == i + 1).astype(np.uint8)
            if m.sum() < 30:
                continue
            color = LINE_COLORS[i % len(LINE_COLORS)]
            m_d = cv2.dilate(m, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(m_d, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, color, 2)
            ys, xs = np.where(m > 0)
            lines.append({"index": len(lines) + 1,
                          "bbox": [int(xs.min()), int(ys.min()),
                                   int(xs.max()), int(ys.max())]})
        return {"overlay": overlay, "lines": lines, "line_map": line_map,
                "count": len(lines)}

    # ---------- task 3: transcription ----------

    @torch.no_grad()
    def _transcribe_patch(self, patch: np.ndarray) -> str:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) \
            if patch.ndim == 3 else patch
        h, w = gray.shape
        if h < 8 or w < 8:
            return ""
        new_w = int(np.clip(w * 48 / h, 16, 1600))
        gray = cv2.resize(gray, (new_w, 48), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(gray).float()[None, None].to(self.dev) / 255.0
        logits = self.crnn(x)
        return greedy_decode(logits, self.charset)[0]

    def transcribe(self, img: np.ndarray) -> dict:
        """Patch (single line) or whole leaf - decided by aspect/line count."""
        h, w = img.shape[:2]
        seg = None
        if h > 120 and w / h < 12:          # likely a full leaf, not a strip
            seg = self.segment_lines(img)
        if seg and seg["count"] >= 2:
            results = []
            for line in seg["lines"]:
                x0, y0, x1, y1 = line["bbox"]
                pad = max(2, (y1 - y0) // 8)
                patch = img[max(0, y0 - pad):min(h, y1 + pad),
                            max(0, x0 - pad):min(w, x1 + pad)]
                text = self._transcribe_patch(patch)
                results.append({"line": line["index"], "iast": text})
            vis = seg["overlay"]
            return {"lines": results, "overlay": vis,
                    "full_text": "\n".join(r["iast"] for r in results)}
        text = self._transcribe_patch(img)
        return {"lines": [{"line": 1, "iast": text}], "overlay": img.copy(),
                "full_text": text}

    # ---------- task 4: damage detection ----------

    def detect_damage(self, img: np.ndarray) -> dict:
        logits = self._run_unet(self.damage_net, img)
        cls = logits.argmax(0).astype(np.uint8)
        overlay = overlay_damage(img, cls)
        h, w = cls.shape
        stats = {}
        for cid, name in DAMAGE_CLASSES.items():
            if cid == 0:
                continue
            stats[name] = float((cls == cid).sum()) / (h * w)
        total = sum(stats.values())
        condition = ("good" if total < 0.03 else
                     "fair" if total < 0.10 else "poor")
        return {"mask": cls, "overlay": overlay, "stats": stats,
                "total_damage": total, "condition": condition}

    # ---------- combined report ----------

    def analyze(self, img: np.ndarray) -> dict:
        den = self.denoise(img)
        seg = self.segment_lines(img)
        dmg = self.detect_damage(img)
        trans = self.transcribe(img)
        return {"denoise": den, "lines": seg, "damage": dmg,
                "transcription": trans}
