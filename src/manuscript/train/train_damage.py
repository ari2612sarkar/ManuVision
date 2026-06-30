"""Train the damage-segmentation U-Net (task 4): bg / hole / stain / crack."""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from manuscript.models import UNet
from manuscript.datasets import LeafSegDataset
from manuscript.train.common import train_segmentation, device


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/synthetic")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()

    # background dominates; cracks are thin -> weight them up
    weights = torch.tensor([0.3, 2.0, 1.5, 4.0]).to(device())
    ce = nn.CrossEntropyLoss(weight=weights)

    widths = (24, 48, 96, 192)
    config = {"task": "damage", "in_ch": 3, "out_ch": 4, "widths": widths}
    train_segmentation(
        UNet(3, 4, widths),
        LeafSegDataset(args.data, "train", "damage", train=True),
        LeafSegDataset(args.data, "val", "damage", train=False),
        ce, "damage", config,
        epochs=args.epochs, batch_size=args.batch,
    )


if __name__ == "__main__":
    main()
