"""Dataset discovery, tokenizer construction and DataLoader assembly."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
from torch.utils.data import DataLoader

from ..config import ExperimentConfig
from .datasets import FinetuneDataset, PretrainDataset


def read_table(path: str | Path) -> pd.DataFrame:
    """Load a split from CSV, pickle or parquet based on its suffix."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"data split not found: {path}\n"
            f"Run `python scripts/prepare_ys_dataset.py` to regenerate the splits."
        )
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".pkl", ".pickle"):
        return pd.read_pickle(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"unsupported data format {suffix!r} for {path}")


def _require_columns(frame: pd.DataFrame, path: str, *columns: str) -> None:
    missing = [column for column in columns if column and column not in frame.columns]
    if missing:
        raise KeyError(
            f"{path} is missing column(s) {missing}; available columns: {list(frame.columns)}"
        )


def build_tokenizer(config: ExperimentConfig):
    """Instantiate the RoBERTa tokenizer named in the config."""
    from transformers import RobertaTokenizerFast

    return RobertaTokenizerFast.from_pretrained(
        config.paths.tokenizer, model_max_length=config.max_length
    )


def build_dataset(frame: pd.DataFrame, config: ExperimentConfig, tokenizer):
    if config.stage == "pretrain":
        return PretrainDataset(
            texts=frame[config.text_column].tolist(),
            tokenizer=tokenizer,
            max_length=config.max_length,
        )
    return FinetuneDataset(
        texts=frame[config.text_column].tolist(),
        targets=frame[config.target_column].tolist(),
        tokenizer=tokenizer,
        max_length=config.max_length,
        task_type=config.task_type,
    )


def load_split(path: str, config: ExperimentConfig, tokenizer, *, shuffle: bool) -> DataLoader:
    frame = read_table(path)
    required = (
        (config.text_column,)
        if config.stage == "pretrain"
        else (
            config.text_column,
            config.target_column,
        )
    )
    _require_columns(frame, path, *required)
    dataset = build_dataset(frame, config, tokenizer)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.dataloader.num_workers,
        pin_memory=config.dataloader.pin_memory,
        drop_last=False,
    )


def load_data(config: ExperimentConfig) -> Tuple[DataLoader, DataLoader]:
    """Build the train and validation loaders and record steps-per-epoch.

    ``steps_per_epoch`` feeds the learning-rate schedule, so it has to be known
    before the optimiser is constructed.
    """
    tokenizer = build_tokenizer(config)

    train_loader = load_split(config.paths.train_data, config, tokenizer, shuffle=True)
    val_loader = load_split(config.paths.val_data, config, tokenizer, shuffle=False)

    config.steps_per_epoch = len(train_loader)

    print(f"{'=' * 30}{'DATA':^20}{'=' * 30}")
    print(f"  tokenizer          : {config.paths.tokenizer}")
    print(f"  batch size         : {config.batch_size}")
    print(f"  train samples      : {len(train_loader.dataset)}")
    print(f"  validation samples : {len(val_loader.dataset)}")
    print(f"  steps per epoch    : {config.steps_per_epoch}")
    print(f"  total steps        : {config.total_training_steps}\n")

    return train_loader, val_loader
