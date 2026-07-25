"""Shared fixtures. Torch-dependent tests skip cleanly when torch is absent."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def data_dir(repo_root: Path) -> Path:
    return repo_root / "data" / "processed" / "ys_binary"


def pytest_collection_modifyitems(config, items):
    """Skip anything marked ``torch`` when the deep-learning stack is not installed."""
    try:
        import torch  # noqa: F401
    except ImportError:
        skip = pytest.mark.skip(reason="torch is not installed")
        for item in items:
            if "torch" in item.keywords:
                item.add_marker(skip)
