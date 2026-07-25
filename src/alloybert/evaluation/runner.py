"""Score a saved checkpoint and write the artefacts under ``reports/``."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch

from ..config import ExperimentConfig
from ..data.loaders import build_tokenizer, load_split
from ..models.alloybert import AlloyBERT
from ..runtime import describe_device, resolve_device, set_seed
from ..training.loops import score_split
from .metrics import ClassificationReport
from .report import (
    save_confusion_matrix_figure,
    save_predictions,
    save_reliability_diagram,
    save_report_json,
)


def load_model_for_inference(
    config: ExperimentConfig, checkpoint_path: str | Path
) -> Tuple[AlloyBERT, object, torch.device]:
    """Rebuild the architecture, load weights into it, and return it in eval mode."""
    from transformers import RobertaModel, logging

    logging.set_verbosity_error()

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"checkpoint not found: {checkpoint_path}\n"
            f"Train one first: `alloybert train --config configs/finetune_ys_cls.yaml`"
        )

    device = resolve_device(config.device)
    encoder = RobertaModel.from_pretrained("roberta-base")
    model = AlloyBERT(encoder, config).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[warn] {len(missing)} tensors missing from checkpoint, left at initialisation")
    if unexpected:
        print(f"[warn] {len(unexpected)} unexpected tensors in checkpoint, ignored")

    model.eval()
    tokenizer = build_tokenizer(config)
    return model, tokenizer, device


def evaluate_checkpoint(
    config: ExperimentConfig,
    checkpoint_path: str | Path,
    split_path: str | Path,
    report_dir: str | Path = "reports",
    tag: str = "alloybert",
) -> ClassificationReport:
    """Full evaluation pass: metrics, confusion matrices, calibration, predictions."""
    if config.task_type != "classification":
        raise NotImplementedError("evaluate_checkpoint currently covers classification only")

    set_seed(config.seed)
    model, tokenizer, device = load_model_for_inference(config, checkpoint_path)
    print(f"Evaluating on {describe_device(device)}")

    loader = load_split(str(split_path), config, tokenizer, shuffle=False)
    report, arrays = score_split(model, loader, device)

    report_dir = Path(report_dir)
    figures = report_dir / "figures"

    save_confusion_matrix_figure(
        arrays["y_true"],
        arrays["y_pred"],
        figures / f"{tag}_confusion_matrix.png",
        title="AlloyBERT — confusion matrix",
    )
    save_confusion_matrix_figure(
        arrays["y_true"],
        arrays["y_pred"],
        figures / f"{tag}_confusion_matrix_normalized.png",
        title="AlloyBERT — confusion matrix (row-normalised)",
        normalize=True,
    )
    save_reliability_diagram(
        arrays["y_true"],
        arrays["y_prob"],
        figures / f"{tag}_reliability.png",
        title="AlloyBERT — reliability diagram",
    )
    save_predictions(arrays["y_true"], arrays["y_prob"], report_dir / f"{tag}_predictions.csv")
    save_report_json(
        report,
        report_dir / f"{tag}_report.json",
        split=str(split_path),
        checkpoint=str(checkpoint_path),
        device=describe_device(device),
    )

    print(f"Artefacts written to {report_dir.resolve()}")
    return report
