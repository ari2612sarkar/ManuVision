"""Train the denoising / text-extraction U-Net (task 1)."""
from __future__ import annotations

import argparse

import torch.nn as nn

from manuscript.models import UNet
from manuscript.datasets import LeafSegDataset
from manuscript.train.common import DiceLoss, train_segmentation


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/synthetic")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()

    bce, dice = nn.BCEWithLogitsLoss(), DiceLoss()

    def loss_fn(logits, target):
        return bce(logits, target) + dice(logits, target)

    widths = (24, 48, 96, 192)
    config = {"task": "denoise", "in_ch": 3, "out_ch": 1, "widths": widths}
    train_segmentation(
        UNet(3, 1, widths),
        LeafSegDataset(args.data, "train", "denoise", train=True),
        LeafSegDataset(args.data, "val", "denoise", train=False),
        loss_fn, "denoise", config,
        epochs=args.epochs, batch_size=args.batch,
    )


if __name__ == "__main__":
    main()
