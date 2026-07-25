"""Typed configuration objects backed by YAML.

Every entry point in the project (train / evaluate / benchmark) is driven by a
single YAML file so that a run is fully described by one artefact that can be
committed alongside its results.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import yaml

Stage = Literal["pretrain", "finetune"]
TaskType = Literal["classification", "regression"]


class ConfigError(ValueError):
    """Raised when a YAML file does not describe a runnable experiment."""


@dataclass
class OptimConfig:
    lr: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: Optional[float] = 1.0


@dataclass
class SchedulerConfig:
    name: str = "linear"
    warmup_steps: int = 0


@dataclass
class PathsConfig:
    train_data: str = ""
    val_data: str = ""
    test_data: str = ""
    tokenizer: str = "roberta-base"
    pretrained: str = ""
    output_dir: str = "outputs"


@dataclass
class DataLoaderConfig:
    num_workers: int = 0
    pin_memory: bool = False


@dataclass
class ExperimentConfig:
    """A complete description of one training or evaluation run."""

    stage: Stage = "finetune"
    task_type: TaskType = "classification"

    epochs: int = 20
    batch_size: int = 4
    max_length: int = 512
    num_labels: int = 2
    dropout: float = 0.1
    freeze_encoder: bool = False

    seed: int = 42
    device: str = "auto"
    load_pretrained: bool = False

    text_column: str = "text"
    target_column: str = "YS_Class"

    notes: str = ""

    optim: OptimConfig = field(default_factory=OptimConfig)
    sch: SchedulerConfig = field(default_factory=SchedulerConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    dataloader: DataLoaderConfig = field(default_factory=DataLoaderConfig)

    # Populated at runtime by the data layer; not read from YAML.
    steps_per_epoch: int = 0

    def __post_init__(self) -> None:
        if self.stage not in ("pretrain", "finetune"):
            raise ConfigError(f"stage must be 'pretrain' or 'finetune', got {self.stage!r}")
        if self.task_type not in ("classification", "regression"):
            raise ConfigError(
                f"task_type must be 'classification' or 'regression', got {self.task_type!r}"
            )
        if self.task_type == "classification" and self.num_labels < 2:
            raise ConfigError("classification requires num_labels >= 2")
        if self.epochs < 1:
            raise ConfigError("epochs must be >= 1")
        if self.batch_size < 1:
            raise ConfigError("batch_size must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError("dropout must lie in [0, 1)")
        if self.load_pretrained and not self.paths.pretrained:
            raise ConfigError("load_pretrained is true but paths.pretrained is empty")

    @property
    def total_training_steps(self) -> int:
        return self.steps_per_epoch * self.epochs

    def to_dict(self) -> Dict[str, Any]:
        return _asdict(self)


def _asdict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _asdict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {k: _asdict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_asdict(v) for v in obj]
    return obj


_NESTED = {
    "optim": OptimConfig,
    "sch": SchedulerConfig,
    "paths": PathsConfig,
    "dataloader": DataLoaderConfig,
}


def from_dict(raw: Dict[str, Any]) -> ExperimentConfig:
    """Build a config from a plain dict, rejecting unknown keys.

    Unknown keys are an error rather than a warning: a silently ignored typo in
    ``learning_rate`` vs ``lr`` is the kind of bug that costs a day of GPU time.
    """
    if raw is None:
        raise ConfigError("config file is empty")
    if not isinstance(raw, dict):
        raise ConfigError(f"config root must be a mapping, got {type(raw).__name__}")

    known = {f.name for f in fields(ExperimentConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"unknown config keys: {sorted(unknown)}")

    kwargs: Dict[str, Any] = {}
    for key, value in raw.items():
        if key in _NESTED:
            cls = _NESTED[key]
            if value is None:
                value = {}
            if not isinstance(value, dict):
                raise ConfigError(f"'{key}' must be a mapping, got {type(value).__name__}")
            sub_known = {f.name for f in fields(cls)}
            sub_unknown = set(value) - sub_known
            if sub_unknown:
                raise ConfigError(f"unknown keys under '{key}': {sorted(sub_unknown)}")
            kwargs[key] = cls(**value)
        else:
            kwargs[key] = value

    return ExperimentConfig(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    """Read and validate a YAML experiment file."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    try:
        return from_dict(raw)
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    """Write a config back out so a run directory is self-describing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = config.to_dict()
    payload.pop("steps_per_epoch", None)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
