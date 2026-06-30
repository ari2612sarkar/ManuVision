"""CLI access to the pipeline (no UI needed):

    python scripts/analyze.py path/to/leaf.jpg --task all --out results/
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from manuscript.infer import ManuscriptPipeline  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--task", default="all",
                   choices=["all", "denoise", "lines", "transcribe", "damage"])
    p.add_argument("--out", default="results")
    args = p.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"cannot read {args.image}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem

    pipe = ManuscriptPipeline(ROOT / "models")

    if args.task in ("all", "denoise"):
        r = pipe.denoise(img)
        cv2.imwrite(str(out / f"{stem}_denoised.png"), r["extracted"])
        print(f"denoise: ink coverage {r['ink_coverage'] * 100:.1f}% "
              f"-> {stem}_denoised.png")
    if args.task in ("all", "lines"):
        r = pipe.segment_lines(img)
        cv2.imwrite(str(out / f"{stem}_lines.png"), r["overlay"])
        print(f"lines: {r['count']} found -> {stem}_lines.png")
    if args.task in ("all", "transcribe"):
        r = pipe.transcribe(img)
        (out / f"{stem}_transcript.txt").write_text(r["full_text"],
                                                    encoding="utf-8")
        print(f"transcribe -> {stem}_transcript.txt")
    if args.task in ("all", "damage"):
        r = pipe.detect_damage(img)
        cv2.imwrite(str(out / f"{stem}_damage.png"), r["overlay"])
        stats = {k: round(v * 100, 2) for k, v in r["stats"].items()}
        print(f"damage: condition {r['condition']} {json.dumps(stats)} "
              f"-> {stem}_damage.png")


if __name__ == "__main__":
    main()
