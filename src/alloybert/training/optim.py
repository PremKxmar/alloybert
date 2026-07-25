"""Loss, optimiser and schedule construction."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

from ..config import ExperimentConfig

NO_DECAY = ("bias", "LayerNorm.weight", "layer_norm.weight")


def build_criterion(config: ExperimentConfig) -> Optional[nn.Module]:
    """Masked-language modelling computes its own loss inside the HF head."""
    if config.stage == "pretrain":
        return None
    if config.task_type == "classification":
        return nn.CrossEntropyLoss()
    return nn.MSELoss()


def build_optimizer(config: ExperimentConfig, model: nn.Module) -> torch.optim.Optimizer:
    """AdamW with weight decay withheld from biases and LayerNorm gains.

    Decaying those terms shrinks them toward zero without any regularising
    benefit; excluding them is standard practice for transformer fine-tuning.
    """
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if any(flag in name for flag in NO_DECAY) else decay).append(parameter)

    groups = [
        {"params": decay, "weight_decay": config.optim.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.optim.lr)


def build_scheduler(config: ExperimentConfig, optimizer: torch.optim.Optimizer):
    from transformers import get_scheduler

    total_steps = config.total_training_steps
    if total_steps <= 0:
        raise ValueError(
            "total_training_steps is 0 — call load_data() before building the scheduler "
            "so that steps_per_epoch is known."
        )
    return get_scheduler(
        config.sch.name,
        optimizer=optimizer,
        num_warmup_steps=config.sch.warmup_steps,
        num_training_steps=total_steps,
    )


def build_training_stack(
    config: ExperimentConfig, model: nn.Module
) -> Tuple[Optional[nn.Module], torch.optim.Optimizer, object]:
    """Convenience wrapper returning ``(criterion, optimizer, scheduler)``."""
    criterion = build_criterion(config)
    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer)
    return criterion, optimizer, scheduler
