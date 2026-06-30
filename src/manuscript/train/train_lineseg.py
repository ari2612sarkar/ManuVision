"""Train the line-segmentation U-Net (task 2): text fg + line-core bands."""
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
    config = {"task": "lineseg", "in_ch": 3, "out_ch": 2, "widths": widths}
    train_segmentation(
        UNet(3, 2, widths),
        LeafSegDataset(args.data, "train", "lineseg", train=True),
        LeafSegDataset(args.data, "val", "lineseg", train=False),
        loss_fn, "lineseg", config,
        epochs=args.epochs, batch_size=args.batch,
    )


if __name__ == "__main__":
    main()
