"""Generate the synthetic palm-leaf dataset (all four tasks at once)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from manuscript.synth.generate import build_dataset  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent
                                        / "data" / "synthetic"))
    p.add_argument("--train", type=int, default=600)
    p.add_argument("--val", type=int, default=60)
    args = p.parse_args()
    build_dataset(args.out, args.train, args.val)
