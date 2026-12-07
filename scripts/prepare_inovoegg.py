#!/usr/bin/env python3
"""Build a `path,sex` labels CSV for the Zhang & Jacobs (2025) inovoEgg data.

The inovoEgg folder holds `egg <n>.jpg|JPG` photos and `eggSexData.csv`
(columns EggNumber,EggSex with M/F). Eggs without a sex record (infertile or
failed during incubation) are skipped.

    python scripts/prepare_inovoegg.py --src inovoEgg --out output/inovoegg/labels.csv
    python main.py compare output/inovoegg/labels.csv --data-root inovoEgg --binarize rig
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=ROOT / "inovoEgg")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "inovoegg" / "labels.csv")
    args = ap.parse_args()

    images = {}
    for p in args.src.iterdir():
        m = re.fullmatch(r"egg (\d+)\.jpe?g", p.name, flags=re.IGNORECASE)
        if m:
            images[int(m.group(1))] = p.name

    rows, missing = [], []
    with (args.src / "eggSexData.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            n = int(r["EggNumber"])
            sex = {"M": "male", "F": "female"}.get(r["EggSex"].strip().upper())
            if sex is None:
                continue
            if n not in images:
                missing.append(n)
                continue
            rows.append({"path": images[n], "sex": sex})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "sex"])
        w.writeheader()
        w.writerows(rows)

    n_f = sum(r["sex"] == "female" for r in rows)
    print(f"wrote {len(rows)} labelled eggs ({n_f} female, {len(rows) - n_f} male) "
          f"to {args.out}")
    print(f"unlabelled images skipped: {len(images) - len(rows)}")
    if missing:
        print(f"labels without an image: {missing}")
    print(f"use --data-root {args.src}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
