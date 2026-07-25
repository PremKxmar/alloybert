"""Epoch-level training and evaluation loops for both stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import ExperimentConfig
from ..evaluation.metrics import ClassificationReport, evaluate_binary, softmax


@dataclass
class EpochResult:
    """What one pass over a split produced."""

    loss: float
    learning_rate: float = 0.0
    metric: float = 0.0
    metric_name: str = "loss"

    def format(self, epoch: int, total_epochs: int, prefix: str = "") -> str:
        metric = (
            f"{self.metric * 100:.2f}%" if self.metric_name == "accuracy" else f"{self.metric:.6f}"
        )
        return (
            f"{prefix}Epoch {epoch}/{total_epochs} | loss {self.loss:.6f} | "
            f"{self.metric_name} {metric} | lr {self.learning_rate:.2e}"
        )


def _clip_gradients(model: nn.Module, max_norm: Optional[float]) -> None:
    if max_norm:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)


def train_pretrain_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    config: ExperimentConfig,
) -> EpochResult:
    model.train()
    total_loss, total_lr = 0.0, 0.0

    for batch in tqdm(loader, desc="pretrain", leave=False):
        ids = batch["ids"].to(device)
        mask = batch["mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)
        loss = model(ids, attention_mask=mask, labels=labels).loss
        loss.backward()
        _clip_gradients(model, config.optim.max_grad_norm)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        total_lr += optimizer.param_groups[0]["lr"]

    steps = max(len(loader), 1)
    return EpochResult(loss=total_loss / steps, learning_rate=total_lr / steps, metric_name="loss")


@torch.no_grad()
def validate_pretrain_epoch(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> EpochResult:
    model.eval()
    total_loss = 0.0

    for batch in tqdm(loader, desc="validate", leave=False):
        ids = batch["ids"].to(device)
        mask = batch["mask"].to(device)
        labels = batch["labels"].to(device)
        total_loss += model(ids, attention_mask=mask, labels=labels).loss.item()

    steps = max(len(loader), 1)
    loss = total_loss / steps
    # Perplexity is the interpretable form of MLM loss.
    return EpochResult(loss=loss, metric=float(np.exp(min(loss, 20.0))), metric_name="perplexity")


def train_finetune_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scheduler,
    device: torch.device,
    config: ExperimentConfig,
) -> EpochResult:
    model.train()
    total_loss, total_lr = 0.0, 0.0
    correct, seen, abs_error = 0, 0, 0.0
    classification = config.task_type == "classification"

    for batch in tqdm(loader, desc="train", leave=False):
        ids = batch["ids"].to(device)
        mask = batch["mask"].to(device)
        target = batch["target"].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(ids, attention_mask=mask)

        if classification:
            loss = criterion(logits, target.long())
            correct += int((logits.argmax(dim=-1) == target).sum().item())
            seen += int(target.numel())
        else:
            predictions = logits.squeeze(-1)
            loss = criterion(predictions, target.float())
            abs_error += float(torch.abs(predictions - target).sum().item())
            seen += int(target.numel())

        loss.backward()
        _clip_gradients(model, config.optim.max_grad_norm)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        total_lr += optimizer.param_groups[0]["lr"]

    steps = max(len(loader), 1)
    metric = (
        (correct / seen if seen else 0.0) if classification else (abs_error / seen if seen else 0.0)
    )
    return EpochResult(
        loss=total_loss / steps,
        learning_rate=total_lr / steps,
        metric=metric,
        metric_name="accuracy" if classification else "mae",
    )


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference over a split.

    Returns:
        ``(targets, outputs)`` where ``outputs`` holds raw logits of shape
        ``(N, C)`` for classification or ``(N,)`` for regression.
    """
    model.eval()
    all_targets, all_outputs = [], []

    for batch in tqdm(loader, desc="predict", leave=False):
        ids = batch["ids"].to(device)
        mask = batch["mask"].to(device)
        logits = model(ids, attention_mask=mask)
        all_outputs.append(logits.detach().cpu().numpy())
        all_targets.append(batch["target"].detach().cpu().numpy())

    return np.concatenate(all_targets), np.concatenate(all_outputs)


def validate_finetune_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    config: ExperimentConfig,
) -> EpochResult:
    targets, outputs = predict(model, loader, device)
    classification = config.task_type == "classification"

    with torch.no_grad():
        logits = torch.from_numpy(outputs)
        target_tensor = torch.from_numpy(targets)
        if classification:
            loss = float(criterion(logits, target_tensor.long()).item())
            metric = float((outputs.argmax(axis=-1) == targets).mean())
        else:
            predictions = logits.squeeze(-1)
            loss = float(criterion(predictions, target_tensor.float()).item())
            metric = float(np.abs(outputs.squeeze(-1) - targets).mean())

    return EpochResult(
        loss=loss, metric=metric, metric_name="accuracy" if classification else "mae"
    )


def score_split(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[ClassificationReport, Dict[str, np.ndarray]]:
    """Full metric suite plus the raw arrays behind it, for a binary split."""
    targets, logits = predict(model, loader, device)
    probabilities = softmax(logits, axis=-1)[:, 1]
    report = evaluate_binary(targets, probabilities)
    return report, {
        "y_true": targets.astype(int),
        "y_prob": probabilities,
        "y_pred": (probabilities >= 0.5).astype(int),
        "logits": logits,
    }
