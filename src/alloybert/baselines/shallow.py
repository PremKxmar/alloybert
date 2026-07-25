"""Shallow-learning baselines over the numeric feature table.

These are the models AlloyBERT has to beat. They read the same 15 columns the
text descriptions are generated from — 14 elemental fractions plus test
temperature — so any gap between them and the transformer is attributable to
the representation rather than to extra information.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Sequence, Tuple

import numpy as np

from ..data.text import ELEMENT_COLUMNS
from ..evaluation.metrics import ClassificationReport, evaluate_binary

FEATURE_COLUMNS: Tuple[str, ...] = ELEMENT_COLUMNS + ("Test temp",)
TARGET_COLUMN = "YS_Class"


@dataclass
class BaselineSpec:
    """A named estimator plus the hyperparameters used in the reported run."""

    name: str
    factory: Callable[[int], object]
    needs_scaling: bool = False


def _logistic_regression(seed: int):
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=2000, random_state=seed)


def _random_forest(seed: int):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)


def _gradient_boosting(seed: int):
    from sklearn.ensemble import GradientBoostingClassifier

    return GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=seed)


def _svm(seed: int):
    from sklearn.svm import SVC

    return SVC(C=1.0, kernel="rbf", probability=True, random_state=seed)


def _mlp(seed: int):
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        alpha=1e-3,
        max_iter=1500,
        early_stopping=True,
        random_state=seed,
    )


BASELINES: Dict[str, BaselineSpec] = {
    "logistic_regression": BaselineSpec("Logistic Regression", _logistic_regression, True),
    "random_forest": BaselineSpec("Random Forest", _random_forest, False),
    "gradient_boosting": BaselineSpec("Gradient Boosting", _gradient_boosting, False),
    "svm_rbf": BaselineSpec("SVM (RBF)", _svm, True),
    "mlp": BaselineSpec("MLP", _mlp, True),
}


def fit_predict(
    spec: BaselineSpec,
    x_train: np.ndarray,
    y_train: Sequence[int],
    x_eval: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Train one baseline and return positive-class probabilities on ``x_eval``.

    The scaler is fit on the training split only — fitting it on the full table
    would leak evaluation statistics into training and inflate every number
    that follows.
    """
    from sklearn.preprocessing import StandardScaler

    if spec.needs_scaling:
        scaler = StandardScaler().fit(x_train)
        x_train = scaler.transform(x_train)
        x_eval = scaler.transform(x_eval)

    model = spec.factory(seed)
    model.fit(x_train, y_train)
    return model.predict_proba(x_eval)[:, 1]


def run_baselines(
    x_train: np.ndarray,
    y_train: Sequence[int],
    x_eval: np.ndarray,
    y_eval: Sequence[int],
    seed: int = 42,
    names: Sequence[str] | None = None,
) -> Dict[str, ClassificationReport]:
    """Fit every requested baseline and score it with the shared metric suite."""
    selected = list(names) if names else list(BASELINES)
    results: Dict[str, ClassificationReport] = {}

    for key in selected:
        if key not in BASELINES:
            raise KeyError(f"unknown baseline {key!r}; available: {sorted(BASELINES)}")
        spec = BASELINES[key]
        probabilities = fit_predict(spec, x_train, y_train, x_eval, seed=seed)
        results[spec.name] = evaluate_binary(y_eval, probabilities)

    return results


def majority_class_baseline(y_train: Sequence[int], y_eval: Sequence[int]) -> ClassificationReport:
    """The floor any real model must clear. Included so the gains are honest."""
    train = np.asarray(y_train).astype(int)
    majority = int(np.bincount(train).argmax())
    rate = float((train == 1).mean())
    probabilities = np.full(len(y_eval), rate if majority == 1 else 1.0 - rate)
    return evaluate_binary(y_eval, probabilities)
