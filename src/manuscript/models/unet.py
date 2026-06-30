"""Compact U-Net sized for a 4 GB GPU.

Used by three tasks with different heads:
  denoising : out_ch=1 (ink probability)
  line seg  : out_ch=2 (text foreground, line-core band)
  damage    : out_ch=4 (softmax: bg / hole / stain / crack)
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(min(8, cout), cout),
        nn.SiLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(min(8, cout), cout),
        nn.SiLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 1,
                 widths: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.enc = nn.ModuleList()
        c = in_ch
        for wdt in widths:
            self.enc.append(_block(c, wdt))
            c = wdt
        self.pool = nn.MaxPool2d(2)
        self.mid = _block(widths[-1], widths[-1] * 2)

        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        c = widths[-1] * 2
        for wdt in reversed(widths):
            self.up.append(nn.ConvTranspose2d(c, wdt, 2, stride=2))
            self.dec.append(_block(wdt * 2, wdt))
            c = wdt
        self.head = nn.Conv2d(widths[0], out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.mid(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:  # odd sizes
                x = nn.functional.interpolate(x, size=skip.shape[-2:],
                                              mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)
