"""Train the CRNN+CTC transcription model (task 3): Devanagari -> IAST."""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from manuscript.models import CRNN
from manuscript.models.crnn import greedy_decode
from manuscript.datasets import WordDataset, collate_words
from manuscript.synth.transliterate import IAST_CHARSET
from manuscript.train.common import MODELS_DIR, device


def _cer(pred: str, truth: str) -> float:
    """Levenshtein distance / len(truth)."""
    if not truth:
        return float(bool(pred))
    prev = list(range(len(truth) + 1))
    for i, pc in enumerate(pred, 1):
        cur = [i]
        for j, tc in enumerate(truth, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (pc != tc)))
        prev = cur
    return prev[-1] / len(truth)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/synthetic")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=8e-4)
    args = p.parse_args()

    dev = device()
    charset = IAST_CHARSET
    model = CRNN(n_classes=len(charset) + 1).to(dev)

    train_ds = WordDataset(args.data, "train", charset, max_items=28000)
    val_ds = WordDataset(args.data, "val", charset, max_items=2000)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=2, collate_fn=collate_words,
                          pin_memory=True, persistent_workers=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        num_workers=0, collate_fn=collate_words)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    best_cer = float("inf")
    out_path = MODELS_DIR / "transcribe.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, targets, in_lens, tgt_lens in train_dl:
            x = x.to(dev, non_blocking=True)
            targets = targets.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda"):
                logits = model(x)                       # (B, T, C)
            logp = logits.float().log_softmax(-1).permute(1, 0, 2)  # (T, B, C)
            loss = ctc(logp, targets, in_lens, tgt_lens)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()

        # validation CER
        model.eval()
        cers, idx = [], 0
        with torch.no_grad():
            for x, targets, in_lens, tgt_lens in val_dl:
                x = x.to(dev)
                preds = greedy_decode(model(x), charset)
                offset = 0
                for k, pred in enumerate(preds):
                    tl = int(tgt_lens[k])
                    truth = "".join(charset[t - 1] for t in
                                    targets[offset:offset + tl].tolist())
                    offset += tl
                    cers.append(_cer(pred, truth))
                idx += len(preds)
        cer = sum(cers) / max(len(cers), 1)
        marker = ""
        if cer < best_cer:
            best_cer = cer
            torch.save({"state_dict": model.state_dict(),
                        "charset": charset,
                        "config": {"task": "transcribe", "img_h": 48}}, out_path)
            marker = "  * saved"
        print(f"[transcribe] epoch {ep:2d}/{args.epochs}  "
              f"ctc {tot / max(n, 1):.4f}  val-CER {cer:.4f}  "
              f"({time.time() - t0:.0f}s){marker}", flush=True)
    print(f"[transcribe] best CER {best_cer:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
