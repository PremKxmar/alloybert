"""Token attribution: which part of the alloy description drove the prediction.

A 94% accurate black box is not useful to a metallurgist. Combining two
complementary signals — where the ``<s>`` token attends, and how sensitive the
predicted logit is to each token embedding — gives a per-token ranking that can
be checked against known strengthening mechanisms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch

SPECIAL_TOKENS = frozenset({"<s>", "</s>", "<pad>", "<mask>", "[CLS]", "[SEP]", "[PAD]"})


def min_max_normalize(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Scale to [0, 1]; a constant vector maps to all zeros rather than NaN."""
    values = np.asarray(values, dtype=np.float32)
    low, high = float(values.min()), float(values.max())
    if high - low < eps:
        return np.zeros_like(values, dtype=np.float32)
    return (values - low) / (high - low)


@dataclass
class TokenAttribution:
    token: str
    attention: float
    saliency: float
    combined: float


@dataclass
class Explanation:
    text: str
    predicted_class: int
    probabilities: np.ndarray
    tokens: List[TokenAttribution]

    def top(self, k: int = 10) -> List[TokenAttribution]:
        return sorted(self.tokens, key=lambda t: t.combined, reverse=True)[:k]

    def summary(self, k: int = 5) -> str:
        picks = [t.token.lstrip("Ġ") for t in self.top(k)]
        if not picks:
            return "No salient tokens — the input was empty after special-token removal."
        if len(picks) == 1:
            return f"The model keyed on '{picks[0]}'."
        return "The model keyed on " + ", ".join(picks[:-1]) + f" and {picks[-1]}."

    def render(self, k: int = 15, width: int = 24) -> str:
        lines = [
            "INPUT",
            "-----",
            self.text,
            "",
            "PREDICTION",
            "----------",
            f"class {self.predicted_class}  |  "
            + ", ".join(f"p(class {i})={p:.4f}" for i, p in enumerate(self.probabilities)),
            "",
            f"{'token':<18}{'attn':>9}{'saliency':>10}{'combined':>10}  bar",
            "-" * (47 + width),
        ]
        for item in self.top(k):
            filled = int(round(max(0.0, min(1.0, item.combined)) * width))
            bar = "█" * filled + " " * (width - filled)
            lines.append(
                f"{item.token:<18}{item.attention:>9.4f}{item.saliency:>10.4f}"
                f"{item.combined:>10.4f}  |{bar}|"
            )
        lines += ["", "SUMMARY", "-------", self.summary()]
        return "\n".join(lines)


@torch.no_grad()
def cls_attention(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> np.ndarray:
    """Last-layer attention from the pooled ``<s>`` position, averaged over heads."""
    outputs = model.encoder(
        input_ids, attention_mask=attention_mask, output_attentions=True, return_dict=True
    )
    last_layer = outputs.attentions[-1][0]  # (heads, T, T)
    return last_layer[:, 0, :].mean(dim=0).float().cpu().numpy()


def embedding_saliency(
    model, input_ids: torch.Tensor, attention_mask: torch.Tensor, target_class: int
) -> np.ndarray:
    """L2 norm of d(logit[target]) / d(embedding), per token position.

    Gradients are taken with respect to ``inputs_embeds`` rather than token ids,
    because ids are discrete and carry no gradient.
    """
    embedding_matrix = model.encoder.get_input_embeddings().weight
    inputs_embeds = embedding_matrix[input_ids[0]].unsqueeze(0).detach().clone()
    inputs_embeds.requires_grad_(True)

    encoded = model.encoder(
        inputs_embeds=inputs_embeds, attention_mask=attention_mask, return_dict=True
    )
    logits = model.head(encoded.pooler_output)

    model.zero_grad(set_to_none=True)
    logits[0, target_class].backward()

    return inputs_embeds.grad.detach().norm(dim=-1).squeeze(0).float().cpu().numpy()


def _strip_specials(
    tokens: Sequence[str], *columns: np.ndarray
) -> Tuple[List[str], List[np.ndarray]]:
    keep_tokens: List[str] = []
    keep_columns: List[List[float]] = [[] for _ in columns]
    for index, token in enumerate(tokens):
        if token in SPECIAL_TOKENS:
            continue
        keep_tokens.append(token)
        for slot, column in enumerate(columns):
            keep_columns[slot].append(float(column[index]))
    return keep_tokens, [np.asarray(values, dtype=np.float32) for values in keep_columns]


def explain(
    model,
    tokenizer,
    text: str,
    device: torch.device,
    attention_weight: float = 0.5,
) -> Explanation:
    """Attribute a single prediction back to the tokens of its input."""
    if not 0.0 <= attention_weight <= 1.0:
        raise ValueError("attention_weight must lie in [0, 1]")

    model.eval()
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())

    with torch.no_grad():
        logits = model(input_ids, attention_mask)[0]
        probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
    predicted = int(np.argmax(probabilities))

    attention = cls_attention(model, input_ids, attention_mask)
    saliency = embedding_saliency(model, input_ids, attention_mask, predicted)

    kept_tokens, (attention_n, saliency_n) = _strip_specials(
        tokens, min_max_normalize(attention), min_max_normalize(saliency)
    )
    combined = attention_weight * attention_n + (1.0 - attention_weight) * saliency_n

    return Explanation(
        text=text,
        predicted_class=predicted,
        probabilities=probabilities,
        tokens=[
            TokenAttribution(token, float(a), float(s), float(c))
            for token, a, s, c in zip(kept_tokens, attention_n, saliency_n, combined)
        ],
    )
