"""Train all four models sequentially. Run from the project root:

    python scripts/train_all.py            # full training
    python scripts/train_all.py --quick    # short run to sanity-check
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

JOBS = [
    ("manuscript.train.train_denoise", {"full": 6, "quick": 2}),
    ("manuscript.train.train_lineseg", {"full": 6, "quick": 2}),
    ("manuscript.train.train_damage", {"full": 6, "quick": 2}),
    ("manuscript.train.train_transcribe", {"full": 8, "quick": 2}),
]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    mode = "quick" if args.quick else "full"

    env_path = str(ROOT / "src")
    for module, epochs in JOBS:
        cmd = [sys.executable, "-m", module,
               "--data", str(ROOT / "data" / "synthetic"),
               "--epochs", str(epochs[mode])]
        print("\n=== " + " ".join(cmd) + " ===", flush=True)
        r = subprocess.run(cmd, cwd=ROOT,
                           env={**__import__("os").environ,
                                "PYTHONPATH": env_path,
                                "PYTHONIOENCODING": "utf-8"})
        if r.returncode != 0:
            sys.exit(f"{module} failed with code {r.returncode}")
    print("\nAll models trained. Checkpoints in models/", flush=True)
