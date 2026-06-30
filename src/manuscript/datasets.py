"""PyTorch datasets over the synthetic palm-leaf data."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _imread(path: Path, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    img = cv2.imread(str(path), flags)
    if img is None:
        raise FileNotFoundError(path)
    return img


class LeafSegDataset(Dataset):
    """Full-leaf images + dense targets for one of the three pixel tasks.

    task='denoise' -> target: float {0,1} ink mask        (1 channel)
    task='lineseg' -> target: float {0,1} [text, core]    (2 channels)
    task='damage'  -> target: long class ids 0..3         (HxW)
    """

    def __init__(self, root: str | Path, split: str, task: str,
                 crop_w: int = 384, train: bool = True):
        self.dir = Path(root) / "leaves" / split
        self.ids = sorted(p.stem for p in (self.dir / "images").glob("*.png"))
        if not self.ids:
            raise RuntimeError(f"no images under {self.dir}/images - "
                               "run scripts/generate_data.py first")
        self.task = task
        self.crop_w = crop_w
        self.train = train

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        sid = self.ids[i]
        img = _imread(self.dir / "images" / f"{sid}.png")

        if self.task == "denoise":
            tgt = _imread(self.dir / "text_masks" / f"{sid}.png",
                          cv2.IMREAD_GRAYSCALE)[..., None]
        elif self.task == "lineseg":
            text = _imread(self.dir / "text_masks" / f"{sid}.png",
                           cv2.IMREAD_GRAYSCALE)
            core = _imread(self.dir / "core_maps" / f"{sid}.png",
                           cv2.IMREAD_GRAYSCALE)
            tgt = np.stack([text, core], axis=-1)
        elif self.task == "damage":
            tgt = _imread(self.dir / "damage_masks" / f"{sid}.png",
                          cv2.IMREAD_GRAYSCALE)[..., None]
        else:
            raise ValueError(self.task)

        if self.train:
            # random horizontal crop + photometric jitter
            w = img.shape[1]
            x0 = np.random.randint(0, max(1, w - self.crop_w))
            img = img[:, x0:x0 + self.crop_w]
            tgt = tgt[:, x0:x0 + self.crop_w]
            if np.random.rand() < 0.5:
                img = np.clip(img.astype(np.float32)
                              * np.random.uniform(0.8, 1.2)
                              + np.random.uniform(-15, 15), 0, 255).astype(np.uint8)

        x = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        if self.task == "damage":
            y = torch.from_numpy(tgt[..., 0]).long()
        else:
            y = torch.from_numpy(tgt.transpose(2, 0, 1)).float() / 255.0
            y = (y > 0.5).float()
        return x, y


class WordDataset(Dataset):
    """Word / fragment crops + IAST labels for CTC training."""

    def __init__(self, root: str | Path, split: str, charset: list[str],
                 img_h: int = 48, max_w: int = 640, max_items: int | None = None):
        self.dir = Path(root) / "words" / split
        self.img_h, self.max_w = img_h, max_w
        self.char_to_idx = {c: i + 1 for i, c in enumerate(charset)}  # 0 = blank
        self.items: list[tuple[str, str]] = []
        labels = (self.dir / "labels.tsv").read_text(encoding="utf-8")
        for row in labels.splitlines():
            if "\t" in row:
                wid, label = row.split("\t", 1)
                if all(c in self.char_to_idx for c in label):
                    self.items.append((wid, label))
        if not self.items:
            raise RuntimeError(f"no labelled words under {self.dir}")
        if max_items and len(self.items) > max_items:
            rng = np.random.default_rng(0)
            keep = rng.choice(len(self.items), max_items, replace=False)
            self.items = [self.items[i] for i in keep]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        wid, label = self.items[i]
        img = _imread(self.dir / "images" / f"{wid}.png", cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        new_w = min(self.max_w, max(8, int(w * self.img_h / h)))
        img = cv2.resize(img, (new_w, self.img_h), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(img).float()[None] / 255.0
        y = torch.tensor([self.char_to_idx[c] for c in label], dtype=torch.long)
        return x, y


def collate_words(batch):
    """Pad word images to the widest in batch; pack CTC targets."""
    xs, ys = zip(*batch)
    max_w = max(x.shape[-1] for x in xs)
    # pad with each image's own background-ish median value
    padded = torch.zeros(len(xs), 1, xs[0].shape[1], max_w)
    for i, x in enumerate(xs):
        padded[i, :, :, : x.shape[-1]] = x
        if x.shape[-1] < max_w:
            padded[i, :, :, x.shape[-1]:] = x.median()
    input_lengths = torch.tensor([x.shape[-1] // 4 for x in xs], dtype=torch.long)
    target_lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    targets = torch.cat(ys)
    return padded, targets, input_lengths, target_lengths
