"""Shared training utilities for all four tasks."""
from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

MODELS_DIR = Path(__file__).resolve().parents[3] / "models"


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DiceLoss(nn.Module):
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        num = 2 * (p * target).sum(dim=(-2, -1)) + 1.0
        den = p.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1)) + 1.0
        return 1 - (num / den).mean()


def train_segmentation(
    model: nn.Module,
    train_ds, val_ds,
    loss_fn,
    out_name: str,
    config: dict,
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 1e-3,
    num_workers: int = 2,
) -> Path:
    dev = device()
    torch.backends.cudnn.benchmark = True
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True,
                          persistent_workers=num_workers > 0)
    val_dl = DataLoader(val_ds, batch_size=2, shuffle=False,
                        num_workers=0)

    best = float("inf")
    out_path = MODELS_DIR / f"{out_name}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
                logits = model(x)
            # loss in fp32: dice sums over HxW pixels overflow fp16
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()

        model.eval()
        vtot, vn = 0.0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(dev), y.to(dev)
                with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
                    logits = model(x)
                vtot += loss_fn(logits.float(), y).item() * x.size(0)
                vn += x.size(0)
        vloss = vtot / max(vn, 1)
        marker = ""
        if vloss < best:
            best = vloss
            torch.save({"state_dict": model.state_dict(), "config": config}, out_path)
            marker = "  * saved"
        print(f"[{out_name}] epoch {ep:2d}/{epochs}  "
              f"train {tot / max(n, 1):.4f}  val {vloss:.4f}  "
              f"({time.time() - t0:.0f}s){marker}", flush=True)
    print(f"[{out_name}] best val loss {best:.4f} -> {out_path}", flush=True)
    return out_path
