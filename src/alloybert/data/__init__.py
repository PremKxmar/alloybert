"""Alloy-to-text serialisation, torch datasets and DataLoader assembly.

The dataset and loader classes need torch; the text serialiser does not. They
are exposed lazily so that ``from alloybert.data import record_to_text`` works
in a metrics-only environment (CI's fast job, a notebook, a laptop without the
deep-learning stack installed) instead of failing on an unrelated import.
"""

from __future__ import annotations

from typing import Any, List

from .text import ELEMENT_COLUMNS, ELEMENT_FACTS, frame_to_texts, record_to_text

_LAZY = {
    "FinetuneDataset": ".datasets",
    "PretrainDataset": ".datasets",
    "apply_mlm_mask": ".datasets",
    "build_tokenizer": ".loaders",
    "load_data": ".loaders",
    "load_split": ".loaders",
    "read_table": ".loaders",
}

__all__ = [
    "ELEMENT_COLUMNS",
    "ELEMENT_FACTS",
    "FinetuneDataset",
    "PretrainDataset",
    "apply_mlm_mask",
    "build_tokenizer",
    "frame_to_texts",
    "load_data",
    "load_split",
    "read_table",
    "record_to_text",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        from importlib import import_module

        module = import_module(_LAZY[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(__all__)
