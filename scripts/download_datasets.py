"""Download real palm-leaf / document datasets for fine-tuning & evaluation.

The models in this repo train fully on the synthetic engine, but real data
makes them much stronger. Sources:

  sharada    Bhagavadgita in Sharada script (McGill Library, archive.org)
             - the manuscript referenced in the problem statement.
             Downloads page images via the archive.org IIIF service.

  dibco      DIBCO document-image-binarisation benchmarks (H-DIBCO 2016).
             Useful extra supervision for the denoising/binarisation model.

  lontar     AMADI_LontarSet (Balinese palm leaves, ICFHR 2016 contest).
             Mirrored on Kaggle - requires the kaggle CLI + API token:
                 pip install kaggle
                 kaggle datasets download -d ayueliyana/balinese-palm-leaf-dataset

Usage:
    python scripts/download_datasets.py sharada --pages 20
    python scripts/download_datasets.py dibco
    python scripts/download_datasets.py --list
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import requests

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

SHARADA_ID = "McGillLibrary-rbsc_ms36_bhagavadgita_sarada-script-18083"

DIBCO_URLS = [
    # H-DIBCO 2016 originals + GT (hosted by University of Athens / Demokritos)
    ("https://vc.ee.duth.gr/h-dibco2016/benchmark/DIBCO2016_dataset-original.zip",
     "dibco2016_original.zip"),
    ("https://vc.ee.duth.gr/h-dibco2016/benchmark/DIBCO2016_dataset-GT.zip",
     "dibco2016_gt.zip"),
]


def _fetch(url: str, dest: Path, timeout: int = 60) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  exists: {dest.name}")
        return True
    try:
        r = requests.get(url, timeout=timeout, stream=True,
                         headers={"User-Agent": "manuscript-research/1.0"})
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(1 << 16):
                fh.write(chunk)
        print(f"  ok: {dest.name} ({dest.stat().st_size // 1024} KB)")
        return True
    except Exception as e:  # noqa: BLE001 - report and continue
        print(f"  FAILED {url}: {e}")
        if dest.exists():
            dest.unlink()
        return False


def download_sharada(pages: int) -> None:
    """Fetch page images of the Sharada Bhagavadgita via IIIF."""
    out = RAW / "sharada_bhagavadgita"
    print(f"Sharada Bhagavadgita -> {out}")
    ok = 0
    for n in range(pages):
        url = (f"https://iiif.archive.org/iiif/{SHARADA_ID}${n}"
               f"/full/!1600,1600/0/default.jpg")
        if _fetch(url, out / f"page_{n:03d}.jpg"):
            ok += 1
    print(f"downloaded {ok}/{pages} pages")


def download_dibco() -> None:
    out = RAW / "dibco"
    print(f"DIBCO -> {out}")
    for url, name in DIBCO_URLS:
        dest = out / name
        if _fetch(url, dest):
            try:
                with zipfile.ZipFile(dest) as zf:
                    zf.extractall(out / dest.stem)
                print(f"  extracted -> {out / dest.stem}")
            except zipfile.BadZipFile:
                print(f"  {name} is not a valid zip (server may block scripts); "
                      f"download manually from https://vc.ee.duth.gr/h-dibco2016/")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", nargs="?", choices=["sharada", "dibco", "lontar"])
    p.add_argument("--pages", type=int, default=20, help="sharada: pages to fetch")
    p.add_argument("--list", action="store_true", help="list sources and exit")
    args = p.parse_args()

    if args.list or not args.source:
        print(__doc__)
        return

    if args.source == "sharada":
        download_sharada(args.pages)
    elif args.source == "dibco":
        download_dibco()
    elif args.source == "lontar":
        print("AMADI_LontarSet is distributed via Kaggle:")
        print("  pip install kaggle  (and place your API token in ~/.kaggle)")
        print("  kaggle datasets download -d ayueliyana/balinese-palm-leaf-dataset"
              f" -p {RAW / 'lontar'} --unzip")
        sys.exit(0)


if __name__ == "__main__":
    main()
