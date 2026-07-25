"""The AlloyBERT model: a RoBERTa encoder with a swappable prediction head."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
from torch import nn

from ..config import ExperimentConfig

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


class AlloyBERT(nn.Module):
    """RoBERTa encoder plus a classification or regression head.

    The same encoder serves both tasks; only the head changes. That is what
    makes a masked-language-modelling checkpoint trained on unlabelled alloy
    descriptions reusable as the starting point for supervised fine-tuning.
    """

    def __init__(self, encoder: nn.Module, config: ExperimentConfig) -> None:
        super().__init__()
        self.encoder = encoder
        self.task_type = config.task_type

        hidden_size = encoder.config.hidden_size
        out_features = config.num_labels if config.task_type == "classification" else 1

        self.head = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(hidden_size, out_features),
        )

        if config.freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output  # <s> representation, (B, H)
        return self.head(pooled)

    @property
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(config: ExperimentConfig, device: torch.device) -> nn.Module:
    """Build the model appropriate to the configured stage."""
    from transformers import RobertaForMaskedLM, RobertaModel, logging

    logging.set_verbosity_error()

    if config.stage == "pretrain":
        model = RobertaForMaskedLM.from_pretrained("roberta-base")
    else:
        encoder = RobertaModel.from_pretrained("roberta-base")
        model = AlloyBERT(encoder, config)

    return model.to(device)


def load_pretrained(model: nn.Module, checkpoint_path: str | Path) -> nn.Module:
    """Warm-start a fine-tuning run from a masked-language-modelling checkpoint.

    Only overlapping keys are transferred: the MLM head has no counterpart in
    the classifier and is dropped, which is expected rather than an error.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"pretrained checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)

    target = model.state_dict()
    matched = {k: v for k, v in state.items() if k in target and target[k].shape == v.shape}
    model.load_state_dict(matched, strict=False)

    print(f"Loaded {len(matched)}/{len(target)} tensors from {checkpoint_path}")
    return model


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    epoch: Optional[int] = None,
    metric: Optional[float] = None,
    config: Optional[ExperimentConfig] = None,
) -> None:
    """Persist weights together with enough metadata to interpret them later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "metric": metric,
    }
    if config is not None:
        payload["config"] = config.to_dict()
    torch.save(payload, path)
