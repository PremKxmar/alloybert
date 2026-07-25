"""Determinism and device selection.

Every result in ``reports/`` was produced through these helpers so that a run
can be reproduced from its config file alone.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and Torch.

    ``deterministic`` also pins cuDNN's algorithm choice. It costs some
    throughput, which is the right trade for a benchmark whose entire point is
    that the numbers are comparable across models.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # metrics-only usage does not need torch
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto"):
    """Pick a compute device, falling back gracefully when one is unavailable.

    Apple Silicon (MPS) is preferred over CPU when present, since this project
    was developed on an M-series laptop.
    """
    import torch

    requested = (requested or "auto").lower()

    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("[device] CUDA requested but unavailable — falling back to CPU")
        return torch.device("cpu")

    if requested == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        print("[device] MPS requested but unavailable — falling back to CPU")
        return torch.device("cpu")

    if requested == "cpu":
        return torch.device("cpu")

    if requested != "auto":
        raise ValueError(f"unknown device {requested!r}; use auto|cpu|cuda|mps")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device) -> str:
    import torch

    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    if device.type == "mps":
        return "mps (Apple Silicon)"
    return "cpu"
