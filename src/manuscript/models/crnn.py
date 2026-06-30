"""CRNN (CNN + BiLSTM + CTC) for Devanagari -> IAST transcription.

Input : greyscale patches, height 48, variable width.
Output: per-timestep logits over IAST charset + CTC blank (index 0).
The conv stack downsamples H 48 -> 3 -> collapsed; W is downsampled 4x,
so a width-W image yields W/4 timesteps.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, n_classes: int, img_h: int = 48):
        super().__init__()
        assert img_h == 48, "architecture is tuned for height 48"
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d(2, 2),                        # 24 x W/2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2),                        # 12 x W/4
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                      # 6 x W/4
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),                      # 3 x W/4
            nn.Conv2d(256, 256, (3, 1)),               # 1 x W/4
            nn.BatchNorm2d(256), nn.ReLU(True),
        )
        self.rnn = nn.LSTM(256, 256, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.1)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,1,48,W) -> logits (B, T=W/4, n_classes)."""
        f = self.cnn(x)                  # (B, 256, 1, T)
        f = f.squeeze(2).permute(0, 2, 1)  # (B, T, 256)
        f, _ = self.rnn(f)
        return self.fc(f)


def greedy_decode(logits: torch.Tensor, charset: list[str]) -> list[str]:
    """CTC greedy decoding. logits: (B, T, C); blank = 0."""
    out = []
    ids = logits.argmax(-1).cpu().numpy()
    for seq in ids:
        chars, prev = [], -1
        for t in seq:
            if t != prev and t != 0:
                chars.append(charset[t - 1])
            prev = t
        out.append("".join(chars))
    return out
