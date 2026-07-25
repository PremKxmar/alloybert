#!/usr/bin/env python3
"""Build train/val/test splits of alloy descriptions from the raw RAYS table.

Two splitting strategies are available:

``--strategy random``
    Reproduces how the shipped splits under ``data/processed/ys_binary`` were
    made: a plain stratified shuffle over rows.

``--strategy group`` (default)
    Groups rows by their generated description before splitting, so no
    description can appear on both sides of the boundary. The raw table
    contains repeat measurements of the same composition at the same test
    temperature, and the random strategy leaks 46.6% of the test split into
    training as a result. See docs/results.md.

Example
-------
    python scripts/prepare_ys_dataset.py \\
        --input data/raw/ys_clean.csv \\
        --output-dir data/processed/ys_binary_grouped \\
        --strategy group
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alloybert.data.text import ELEMENT_COLUMNS, record_to_text  # noqa: E402
from alloybert.runtime import set_seed  # noqa: E402

TARGET_COLUMN = "YS_Class"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", default="data/raw/ys_clean.csv", help="raw CSV with a YS column")
    parser.add_argument("--output-dir", default="data/processed/ys_binary_grouped")
    parser.add_argument(
        "--strategy",
        choices=["group", "random"],
        default="group",
        help="group: no description crosses a split boundary (recommended)",
    )
    parser.add_argument("--verbosity", choices=["rich", "compact", "minimal"], default="rich")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument(
        "--val-size", type=float, default=0.10, help="fraction of the train remainder"
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def load_raw(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(
            f"raw table not found: {path}\n"
            f"See data/README.md for how to obtain the RAYS yield-strength dataset."
        )
    frame = pd.read_csv(path)
    if "YS" not in frame.columns:
        raise SystemExit(f"{path} has no 'YS' column; columns are {list(frame.columns)}")
    return frame.dropna(subset=["YS"]).reset_index(drop=True)


def add_binary_label(frame: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Threshold at the median so the two classes stay balanced."""
    threshold = float(frame["YS"].median())
    frame = frame.copy()
    frame[TARGET_COLUMN] = (frame["YS"] > threshold).astype(int)
    return frame, threshold


def add_descriptions(frame: pd.DataFrame, verbosity: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["text"] = [
        record_to_text(row, verbosity=verbosity) for row in frame.to_dict(orient="records")
    ]
    return frame


def split_random(frame: pd.DataFrame, args: argparse.Namespace):
    from sklearn.model_selection import train_test_split

    train_val, test = train_test_split(
        frame, test_size=args.test_size, random_state=args.seed, stratify=frame[TARGET_COLUMN]
    )
    train, val = train_test_split(
        train_val,
        test_size=args.val_size,
        random_state=args.seed,
        stratify=train_val[TARGET_COLUMN],
    )
    return train, val, test


def split_group(frame: pd.DataFrame, args: argparse.Namespace):
    """Split on unique descriptions, then map rows back to their group's split.

    Groups are shuffled and assigned greedily so the class balance of each
    split stays close to the overall balance without ever splitting a group.
    """
    rng = np.random.default_rng(args.seed)
    groups = frame.groupby("text")

    keys = np.array(list(groups.groups.keys()))
    rng.shuffle(keys)

    n_total = len(frame)
    quota = {
        "test": args.test_size * n_total,
        "val": args.val_size * (1 - args.test_size) * n_total,
    }
    assigned: dict[str, str] = {}
    filled = {"test": 0, "val": 0}

    for key in keys:
        size = len(groups.get_group(key))
        if filled["test"] + size <= quota["test"]:
            assigned[key], filled["test"] = "test", filled["test"] + size
        elif filled["val"] + size <= quota["val"]:
            assigned[key], filled["val"] = "val", filled["val"] + size
        else:
            assigned[key] = "train"

    membership = frame["text"].map(assigned)
    return (
        frame[membership == "train"],
        frame[membership == "val"],
        frame[membership == "test"],
    )


def report_split(name: str, frame: pd.DataFrame, total: int) -> None:
    positives = float(frame[TARGET_COLUMN].mean()) if len(frame) else 0.0
    print(
        f"  {name:<6} {len(frame):>5} rows ({len(frame) / total:5.1%})  "
        f"positive rate {positives:5.1%}  unique descriptions {frame['text'].nunique()}"
    )


def audit_leakage(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> int:
    seen = set(train["text"]) | set(val["text"])
    contaminated = int(test["text"].isin(seen).sum())
    if contaminated:
        print(
            f"\n  ⚠ {contaminated}/{len(test)} test rows ({contaminated / len(test):.1%}) "
            f"repeat a description seen in training."
        )
    else:
        print("\n  ✓ no description appears on both sides of the split boundary")
    return contaminated


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)

    frame = load_raw(Path(args.input))
    frame, threshold = add_binary_label(frame)
    print(f"Loaded {len(frame)} rows; median YS = {threshold:.2f} MPa")

    missing = [column for column in ELEMENT_COLUMNS if column not in frame.columns]
    if missing:
        print(f"  note: absent elemental columns will be skipped in the text: {missing}")

    frame = add_descriptions(frame, args.verbosity)
    print(f"Generated {frame['text'].nunique()} unique descriptions from {len(frame)} rows")

    splitter = split_group if args.strategy == "group" else split_random
    train, val, test = splitter(frame, args)

    print(f"\nSplit strategy: {args.strategy}")
    for name, split in (("train", train), ("val", val), ("test", test)):
        report_split(name, split, len(frame))
    audit_leakage(train, val, test)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("val", val), ("test", test)):
        columns = ["text", TARGET_COLUMN]
        split[columns].to_pickle(output_dir / f"{name}.pkl")
        split[columns].to_csv(output_dir / f"{name}.csv", index=False)

    print(f"\nWrote splits to {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
