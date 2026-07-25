"""Turn raw predictions into the figures and tables committed under ``reports/``."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np

from .metrics import ClassificationReport, confusion_matrix

CLASS_NAMES = ("Low YS (0)", "High YS (1)")

BENCHMARK_COLUMNS = (
    "model",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "macro_f1",
    "roc_auc",
    "log_loss",
    "brier",
    "ece",
    "n_samples",
)


def save_confusion_matrix_figure(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    path: str | Path,
    *,
    class_names: Sequence[str] = CLASS_NAMES,
    title: str = "Confusion matrix",
    normalize: bool = False,
) -> Path:
    """Render a confusion matrix to PNG using a non-interactive backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = confusion_matrix(y_true, y_pred, num_labels=len(class_names)).astype(float)
    annotations = matrix.copy()
    if normalize:
        row_totals = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, row_totals, out=np.zeros_like(matrix), where=row_totals > 0)
        annotations = matrix

    figure, axes = plt.subplots(figsize=(5.5, 4.8))
    image = axes.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.max() or 1)
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)

    axes.set_xticks(range(len(class_names)), class_names, rotation=15)
    axes.set_yticks(range(len(class_names)), class_names)
    axes.set_xlabel("Predicted")
    axes.set_ylabel("True")
    axes.set_title(title)

    threshold = (matrix.max() or 1) / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            text = f"{annotations[i, j]:.2f}" if normalize else f"{int(annotations[i, j])}"
            axes.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
                fontsize=12,
            )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def save_reliability_diagram(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    path: str | Path,
    *,
    n_bins: int = 10,
    title: str = "Reliability diagram",
) -> Path:
    """Plot observed accuracy against predicted confidence, per bin."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth = np.asarray(y_true).astype(int)
    probability = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    centres, observed = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (probability > lo) & (probability <= hi)
        if not in_bin.any():
            continue
        centres.append(probability[in_bin].mean())
        observed.append(truth[in_bin].mean())

    figure, axes = plt.subplots(figsize=(5.0, 5.0))
    axes.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    axes.plot(centres, observed, "o-", color="#2c6fbb", label="model")
    axes.set_xlabel("Mean predicted probability")
    axes.set_ylabel("Observed frequency of high YS")
    axes.set_title(title)
    axes.set_xlim(0, 1)
    axes.set_ylim(0, 1)
    axes.legend(loc="upper left", fontsize=9)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def save_predictions(y_true: Sequence[int], y_prob: Sequence[float], path: str | Path) -> Path:
    """Write per-sample predictions so results can be re-scored without a GPU."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "y_true", "y_prob", "y_pred"])
        for index, (truth, probability) in enumerate(zip(y_true, y_prob)):
            writer.writerow(
                [index, int(truth), f"{float(probability):.6f}", int(probability >= 0.5)]
            )
    return path


def save_report_json(report: ClassificationReport, path: str | Path, **extra: object) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = dict(report.to_dict())
    payload.update(extra)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_benchmark_table(
    rows: Iterable[Mapping[str, object]], csv_path: str | Path, markdown_path: str | Path
) -> None:
    """Emit the head-to-head comparison in both machine and human formats."""
    rows = list(rows)

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=BENCHMARK_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    header = "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Log-loss | Brier | ECE |"
    divider = "|---|---|---|---|---|---|---|---|---|"
    lines = [header, divider]
    for row in rows:
        lines.append(
            "| {model} | {accuracy:.4f} | {precision:.4f} | {recall:.4f} | {f1:.4f} | "
            "{roc_auc:.4f} | {log_loss:.4f} | {brier:.4f} | {ece:.4f} |".format(**row)
        )

    markdown_path = Path(markdown_path)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
