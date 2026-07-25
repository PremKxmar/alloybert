"""Orchestrates a full training run: build, loop, checkpoint, log."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

from ..config import ExperimentConfig, save_config
from ..data.loaders import load_data
from ..models.alloybert import create_model, load_pretrained, save_checkpoint
from ..runtime import describe_device, resolve_device, set_seed
from .loops import (
    train_finetune_epoch,
    train_pretrain_epoch,
    validate_finetune_epoch,
    validate_pretrain_epoch,
)
from .optim import build_training_stack


class Trainer:
    """Runs one experiment end to end and writes a self-describing run directory.

    Selection is on validation loss rather than validation accuracy. On 82
    validation alloys a single flipped prediction moves accuracy by 1.2
    percentage points, so accuracy-based selection mostly samples noise.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.output_dir = Path(config.paths.output_dir)
        self.history: List[Dict[str, float]] = []

    def setup(self) -> None:
        set_seed(self.config.seed)
        print(f"{'=' * 30}{'SETUP':^20}{'=' * 30}")
        print(f"  stage   : {self.config.stage}")
        print(f"  task    : {self.config.task_type}")
        print(f"  device  : {describe_device(self.device)}")
        print(f"  seed    : {self.config.seed}\n")

        self.train_loader, self.val_loader = load_data(self.config)
        self.model = create_model(self.config, self.device)

        if self.config.load_pretrained:
            load_pretrained(self.model, self.config.paths.pretrained)

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"  trainable parameters: {trainable / 1e6:.1f}M\n")

        self.criterion, self.optimizer, self.scheduler = build_training_stack(
            self.config, self.model
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        save_config(self.config, self.output_dir / "config.yaml")

    def run(self) -> Dict[str, float]:
        self.setup()
        print(f"{'=' * 30}{'TRAINING':^20}{'=' * 30}")

        best_val_loss = float("inf")
        best_epoch = 0
        started = time.time()

        for epoch in range(1, self.config.epochs + 1):
            if self.config.stage == "pretrain":
                train_result = train_pretrain_epoch(
                    self.model,
                    self.train_loader,
                    self.optimizer,
                    self.scheduler,
                    self.device,
                    self.config,
                )
                val_result = validate_pretrain_epoch(self.model, self.val_loader, self.device)
            else:
                train_result = train_finetune_epoch(
                    self.model,
                    self.train_loader,
                    self.optimizer,
                    self.criterion,
                    self.scheduler,
                    self.device,
                    self.config,
                )
                val_result = validate_finetune_epoch(
                    self.model, self.val_loader, self.criterion, self.device, self.config
                )

            print(train_result.format(epoch, self.config.epochs, prefix="  train | "))
            print(val_result.format(epoch, self.config.epochs, prefix="  valid | "))

            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_result.loss,
                    "train_metric": train_result.metric,
                    "val_loss": val_result.loss,
                    "val_metric": val_result.metric,
                    "lr": train_result.learning_rate,
                }
            )

            if val_result.loss < best_val_loss:
                best_val_loss = val_result.loss
                best_epoch = epoch
                save_checkpoint(
                    self.model,
                    self.output_dir / "best_model.pt",
                    epoch=epoch,
                    metric=val_result.metric,
                    config=self.config,
                )
                print("           ↳ new best — checkpoint saved")

        elapsed = time.time() - started
        (self.output_dir / "history.json").write_text(
            json.dumps(self.history, indent=2), encoding="utf-8"
        )

        print(f"\nFinished in {elapsed / 60:.1f} min")
        print(f"Best validation loss {best_val_loss:.6f} at epoch {best_epoch}")
        print(f"Artefacts written to {self.output_dir.resolve()}")

        return {
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "elapsed_seconds": elapsed,
        }
