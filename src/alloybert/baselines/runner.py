"""Run every shallow baseline and assemble the head-to-head benchmark table."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..evaluation.metrics import ClassificationReport, evaluate_binary
from ..evaluation.report import write_benchmark_table
from ..runtime import set_seed
from .shallow import FEATURE_COLUMNS, TARGET_COLUMN, majority_class_baseline, run_baselines


def load_feature_table(path: str | Path, target_column: str = TARGET_COLUMN) -> pd.DataFrame:
    """Read the numeric table, deriving the binary label if it is not present.

    The threshold is the median yield strength of the dataset, which keeps the
    two classes balanced and makes accuracy an honest headline number.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"feature table not found: {path}\n"
            f"See data/README.md for how to obtain the RAYS yield-strength dataset."
        )

    frame = pd.read_csv(path)

    if target_column not in frame.columns:
        if "YS" not in frame.columns:
            raise KeyError(f"{path} has neither '{target_column}' nor 'YS'; cannot build a label")
        frame = frame.dropna(subset=["YS"])
        threshold = float(frame["YS"].median())
        frame[target_column] = (frame["YS"] > threshold).astype(int)
        print(f"Derived '{target_column}' at median YS = {threshold:.2f} MPa")

    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise KeyError(f"{path} is missing feature column(s): {missing}")

    return frame


def read_transformer_predictions(path: str | Path) -> ClassificationReport:
    """Re-score the transformer from a predictions CSV, no GPU required."""
    path = Path(path)
    truth: List[int] = []
    probability: List[float] = []
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            truth.append(int(row["y_true"]))
            probability.append(float(row["y_prob"]))
    return evaluate_binary(truth, probability)


def run_benchmark(
    data_path: str | Path,
    seed: int = 42,
    test_size: float = 0.2,
    report_dir: str | Path = "reports",
    transformer_predictions: Optional[str | Path] = None,
) -> Dict[str, ClassificationReport]:
    """Fit the baselines on a stratified split and write the comparison table."""
    from sklearn.model_selection import train_test_split

    set_seed(seed)
    frame = load_feature_table(data_path)

    features = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    labels = frame[TARGET_COLUMN].to_numpy(dtype=np.int64)

    x_train, x_eval, y_train, y_eval = train_test_split(
        features, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    print(f"Train {len(y_train)} | evaluation {len(y_eval)} | positive rate {y_eval.mean():.3f}\n")

    results: Dict[str, ClassificationReport] = {
        "Majority class": majority_class_baseline(y_train, y_eval)
    }
    results.update(run_baselines(x_train, y_train, x_eval, y_eval, seed=seed))

    if transformer_predictions:
        results["AlloyBERT (RoBERTa)"] = read_transformer_predictions(transformer_predictions)

    report_dir = Path(report_dir)
    rows = []
    for name, report in results.items():
        print(report.pretty(name))
        print()
        rows.append({"model": name, **report.to_dict()})

    # Rank by ROC-AUC: with a balanced split it is less sensitive to the
    # arbitrary 0.5 threshold than accuracy is.
    rows.sort(key=lambda row: np.nan_to_num(row["roc_auc"], nan=-1.0), reverse=True)

    write_benchmark_table(rows, report_dir / "benchmark.csv", report_dir / "benchmark.md")
    print(f"Benchmark table written to {(report_dir / 'benchmark.md').resolve()}")
    return results
