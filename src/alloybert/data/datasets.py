"""Torch datasets for masked-language pretraining and supervised fine-tuning."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch.utils.data import Dataset

MLM_MASK_PROBABILITY = 0.15


def apply_mlm_mask(
    input_ids: torch.Tensor,
    mask_token_id: int,
    special_token_ids: Sequence[int] = (),
    probability: float = MLM_MASK_PROBABILITY,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Replace a random ``probability`` share of positions with ``[MASK]``.

    Special tokens are never masked — masking ``<s>`` or ``<pad>`` teaches the
    model to reconstruct scaffolding rather than chemistry.
    """
    masked = input_ids.clone()
    draw = torch.rand(masked.shape, generator=generator)
    selected = draw < probability
    for token_id in special_token_ids:
        selected &= input_ids != token_id
    masked[selected] = mask_token_id
    return masked


class PretrainDataset(Dataset):
    """Masked-language-modelling view over unlabelled alloy descriptions."""

    def __init__(self, texts: Sequence[str], tokenizer, max_length: int = 512) -> None:
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self._special_ids = tuple(
            token_id
            for token_id in (
                tokenizer.pad_token_id,
                tokenizer.cls_token_id,
                tokenizer.sep_token_id,
            )
            if token_id is not None
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[index],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
        )
        input_ids = torch.tensor(encoded["input_ids"], dtype=torch.long)
        return {
            "ids": apply_mlm_mask(input_ids, self.tokenizer.mask_token_id, self._special_ids),
            "mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "labels": input_ids,
        }


class FinetuneDataset(Dataset):
    """Supervised view: alloy description in, property label out."""

    def __init__(
        self,
        texts: Sequence[str],
        targets: Sequence[float],
        tokenizer,
        max_length: int = 512,
        task_type: str = "classification",
    ) -> None:
        if len(texts) != len(targets):
            raise ValueError(f"texts ({len(texts)}) and targets ({len(targets)}) differ in length")
        self.texts = list(texts)
        self.targets = list(targets)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.task_type = task_type

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[index],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
        )
        # Class indices must be integers for cross-entropy; regression targets
        # stay float. Getting this wrong surfaces as a cryptic dtype error deep
        # inside the loss, so it is pinned down here at the source.
        dtype = torch.long if self.task_type == "classification" else torch.float
        return {
            "ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "target": torch.tensor(self.targets[index], dtype=dtype),
        }
