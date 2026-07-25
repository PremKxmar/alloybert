"""Classification metrics implemented on top of NumPy only.

These are deliberately dependency-free (no scikit-learn) so that the numbers
reported for the transformer and for the shallow baselines come out of exactly
the same code path, and so the metric suite is unit-testable without a deep
learning stack installed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Sequence, Union

import numpy as np

# Written with typing.Union rather than `|` so the alias evaluates at runtime on
# Python 3.9, which `from __future__ import annotations` does not cover.
ArrayLike = Union[Sequence[float], np.ndarray]

EPS = 1e-15


def _as_int_array(values: ArrayLike) -> np.ndarray:
    arr = np.asarray(values).ravel()
    return arr.astype(np.int64)


def _as_float_array(values: ArrayLike) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).ravel()


def confusion_matrix(y_true: ArrayLike, y_pred: ArrayLike, num_labels: int = 2) -> np.ndarray:
    """Rows are true labels, columns are predictions."""
    t = _as_int_array(y_true)
    p = _as_int_array(y_pred)
    if t.shape != p.shape:
        raise ValueError(f"shape mismatch: y_true {t.shape} vs y_pred {p.shape}")
    if t.size and (t.min() < 0 or t.max() >= num_labels or p.min() < 0 or p.max() >= num_labels):
        raise ValueError(f"labels must lie in [0, {num_labels})")
    matrix = np.zeros((num_labels, num_labels), dtype=np.int64)
    np.add.at(matrix, (t, p), 1)
    return matrix


def accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    t, p = _as_int_array(y_true), _as_int_array(y_pred)
    if t.size == 0:
        return 0.0
    return float((t == p).mean())


def precision_recall_f1(
    y_true: ArrayLike, y_pred: ArrayLike, positive_label: int = 1
) -> tuple[float, float, float]:
    """Binary precision / recall / F1 for ``positive_label``."""
    t, p = _as_int_array(y_true), _as_int_array(y_pred)
    tp = float(((p == positive_label) & (t == positive_label)).sum())
    fp = float(((p == positive_label) & (t != positive_label)).sum())
    fn = float(((p != positive_label) & (t == positive_label)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def macro_f1(y_true: ArrayLike, y_pred: ArrayLike, num_labels: int = 2) -> float:
    scores = [precision_recall_f1(y_true, y_pred, positive_label=c)[2] for c in range(num_labels)]
    return float(np.mean(scores))


def roc_auc(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Rank-based AUC (Mann-Whitney U), correct in the presence of ties.

    Returns ``nan`` when only one class is present, which is the honest answer
    rather than the 0.5 that a naive implementation would produce.
    """
    t = _as_int_array(y_true)
    s = _as_float_array(y_score)
    if t.shape != s.shape:
        raise ValueError(f"shape mismatch: y_true {t.shape} vs y_score {s.shape}")

    n_pos = int((t == 1).sum())
    n_neg = int((t == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    ranks = np.empty(len(s), dtype=np.float64)

    # Average ranks within groups of tied scores.
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1

    rank_sum_pos = float(ranks[t == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def log_loss(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Binary cross-entropy against the probability of the positive class."""
    t = _as_int_array(y_true).astype(np.float64)
    p = np.clip(_as_float_array(y_prob), EPS, 1.0 - EPS)
    if t.shape != p.shape:
        raise ValueError(f"shape mismatch: y_true {t.shape} vs y_prob {p.shape}")
    return float(-np.mean(t * np.log(p) + (1.0 - t) * np.log(1.0 - p)))


def brier_score(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    t = _as_int_array(y_true).astype(np.float64)
    p = _as_float_array(y_prob)
    return float(np.mean((p - t) ** 2))


def expected_calibration_error(y_true: ArrayLike, y_prob: ArrayLike, n_bins: int = 10) -> float:
    """Equal-width ECE: how far predicted confidence drifts from observed accuracy.

    Materials screening is a decision problem — a model that is 90% accurate but
    claims 99% confidence sends the wrong candidates to the furnace — so
    calibration is reported alongside discrimination throughout this project.
    """
    t = _as_int_array(y_true)
    p = _as_float_array(y_prob)
    if t.size == 0:
        return 0.0

    confidence = np.where(p >= 0.5, p, 1.0 - p)
    prediction = (p >= 0.5).astype(np.int64)
    correct = (prediction == t).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi) if lo > 0 else (confidence <= hi)
        count = int(in_bin.sum())
        if count == 0:
            continue
        error += (count / t.size) * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(error)


@dataclass
class ClassificationReport:
    """Every headline number for one model on one split."""

    n_samples: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    macro_f1: float
    roc_auc: float
    log_loss: float
    brier: float
    ece: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    def to_markdown_row(self, name: str) -> str:
        return (
            f"| {name} | {self.accuracy:.4f} | {self.precision:.4f} | {self.recall:.4f} | "
            f"{self.f1:.4f} | {self.roc_auc:.4f} | {self.log_loss:.4f} | {self.brier:.4f} |"
        )

    def pretty(self, title: str = "Classification report") -> str:
        lines = [title, "-" * len(title)]
        for key, value in self.to_dict().items():
            if key == "n_samples":
                lines.append(f"{key:<12}: {int(value)}")
            else:
                lines.append(f"{key:<12}: {value:.4f}")
        return "\n".join(lines)


def evaluate_binary(
    y_true: ArrayLike, y_prob: ArrayLike, threshold: float = 0.5
) -> ClassificationReport:
    """Score positive-class probabilities against ground truth."""
    t = _as_int_array(y_true)
    p = _as_float_array(y_prob)
    y_pred = (p >= threshold).astype(np.int64)

    precision, recall, f1 = precision_recall_f1(t, y_pred, positive_label=1)
    return ClassificationReport(
        n_samples=int(t.size),
        accuracy=accuracy(t, y_pred),
        precision=precision,
        recall=recall,
        f1=f1,
        macro_f1=macro_f1(t, y_pred),
        roc_auc=roc_auc(t, p),
        log_loss=log_loss(t, p),
        brier=brier_score(t, p),
        ece=expected_calibration_error(t, p),
    )


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / np.sum(exponentiated, axis=axis, keepdims=True)
