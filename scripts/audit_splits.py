#!/usr/bin/env python3
"""Report duplication, leakage and label noise in a set of splits.

Run this before trusting any accuracy number:

    python scripts/audit_splits.py --data-dir data/processed/ys_binary

It answers three questions that a headline accuracy cannot:

1. How many evaluation rows repeat an input the model already saw in training?
2. How well does the model do on the uncontaminated remainder?
3. How many identical inputs carry contradictory labels, capping what any
   model can achieve?
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SPLITS = ("train", "val", "test")
TEXT_COLUMN = "text"
LABEL_COLUMN = "YS_Class"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", default="data/processed/ys_binary")
    parser.add_argument(
        "--predictions",
        default=None,
        help="predictions CSV from `alloybert evaluate`, to split accuracy by contamination",
    )
    return parser.parse_args(argv)


def load_splits(data_dir: Path) -> Dict[str, pd.DataFrame]:
    frames = {}
    for name in SPLITS:
        path = data_dir / f"{name}.pkl"
        if not path.is_file():
            path = data_dir / f"{name}.csv"
        if not path.is_file():
            raise SystemExit(f"no {name} split found under {data_dir}")
        frames[name] = pd.read_pickle(path) if path.suffix == ".pkl" else pd.read_csv(path)
    return frames


def section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    frames = load_splits(Path(args.data_dir))

    section("Split sizes")
    total = sum(len(frame) for frame in frames.values())
    for name, frame in frames.items():
        print(
            f"  {name:<6} {len(frame):>5} rows  "
            f"{frame[TEXT_COLUMN].nunique():>5} unique  "
            f"positive rate {frame[LABEL_COLUMN].mean():5.1%}"
        )
    print(f"  {'total':<6} {total:>5} rows")

    section("Within-split duplication")
    for name, frame in frames.items():
        duplicated = len(frame) - frame[TEXT_COLUMN].nunique()
        print(f"  {name:<6} {duplicated:>5} duplicated rows ({duplicated / len(frame):5.1%})")

    section("Cross-split contamination")
    seen = set(frames["train"][TEXT_COLUMN]) | set(frames["val"][TEXT_COLUMN])
    contaminated_mask = frames["test"][TEXT_COLUMN].isin(seen)
    contaminated = int(contaminated_mask.sum())
    print(
        f"  test rows repeating a training description: "
        f"{contaminated}/{len(frames['test'])} ({contaminated / len(frames['test']):.1%})"
    )
    print(f"  uncontaminated test rows: {len(frames['test']) - contaminated}")

    section("Label noise")
    combined = pd.concat(frames.values())
    per_text = combined.groupby(TEXT_COLUMN)[LABEL_COLUMN].nunique()
    conflicting = set(per_text[per_text > 1].index)
    rows = int(combined[TEXT_COLUMN].isin(conflicting).sum())
    print(f"  descriptions with contradictory labels: {len(conflicting)}")
    print(f"  rows involved: {rows} ({rows / len(combined):.1%})")
    print(f"  implied accuracy ceiling: ~{1 - rows / len(combined) / 2:.1%}")

    if args.predictions:
        section("Accuracy split by contamination")
        predictions = pd.read_csv(args.predictions)
        if len(predictions) != len(frames["test"]):
            raise SystemExit(
                f"predictions has {len(predictions)} rows but the test split has "
                f"{len(frames['test'])}; they must correspond row for row"
            )
        correct = (predictions["y_true"] == predictions["y_pred"]).to_numpy()
        mask = contaminated_mask.to_numpy()
        print(f"  overall           : {correct.mean():.4f}  (n={len(correct)})")
        if mask.any():
            print(f"  seen in training  : {correct[mask].mean():.4f}  (n={int(mask.sum())})")
        if (~mask).any():
            print(f"  unseen            : {correct[~mask].mean():.4f}  (n={int((~mask).sum())})")
        print("\n  The 'unseen' row is the number worth quoting.")

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
