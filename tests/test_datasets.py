"""Dataset behaviour under a stub tokenizer — no model downloads required."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch is not installed")

from alloybert.data.datasets import FinetuneDataset, PretrainDataset, apply_mlm_mask  # noqa: E402


class FakeTokenizer:
    """Deterministic stand-in so dataset logic is testable without downloads."""

    pad_token_id = 0
    cls_token_id = 1
    sep_token_id = 2
    mask_token_id = 3

    def __call__(self, text, max_length=16, padding="max_length", truncation=True):
        body = [10 + (ord(character) % 50) for character in text][: max_length - 2]
        ids = [self.cls_token_id] + body + [self.sep_token_id]
        attention = [1] * len(ids)
        while len(ids) < max_length:
            ids.append(self.pad_token_id)
            attention.append(0)
        return {"input_ids": ids, "attention_mask": attention}


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


class TestMlmMasking:
    def test_never_masks_special_tokens(self):
        ids = torch.tensor([1, 5, 6, 7, 2, 0, 0, 0])
        masked = apply_mlm_mask(ids, mask_token_id=3, special_token_ids=(0, 1, 2), probability=1.0)
        assert masked.tolist() == [1, 3, 3, 3, 2, 0, 0, 0]

    def test_zero_probability_is_a_no_op(self):
        ids = torch.tensor([1, 5, 6, 2])
        assert apply_mlm_mask(ids, 3, (0, 1, 2), probability=0.0).tolist() == ids.tolist()

    def test_does_not_mutate_the_input(self):
        ids = torch.tensor([1, 5, 6, 2])
        apply_mlm_mask(ids, 3, (), probability=1.0)
        assert ids.tolist() == [1, 5, 6, 2]

    def test_masks_roughly_the_requested_share(self):
        ids = torch.full((10000,), 9)
        masked = apply_mlm_mask(ids, 3, (), probability=0.15)
        rate = (masked == 3).float().mean().item()
        assert rate == pytest.approx(0.15, abs=0.02)


class TestPretrainDataset:
    def test_labels_are_the_unmasked_ids(self, tokenizer):
        dataset = PretrainDataset(["tungsten niobium"], tokenizer, max_length=16)
        item = dataset[0]
        assert item["labels"].tolist() == tokenizer("tungsten niobium")["input_ids"]
        assert item["ids"].shape == item["labels"].shape

    def test_length_tracks_the_corpus(self, tokenizer):
        assert len(PretrainDataset(["a", "b", "c"], tokenizer)) == 3


class TestFinetuneDataset:
    def test_classification_targets_are_integers(self, tokenizer):
        dataset = FinetuneDataset(["alloy"], [1], tokenizer, 16, task_type="classification")
        assert dataset[0]["target"].dtype == torch.long

    def test_regression_targets_stay_float(self, tokenizer):
        dataset = FinetuneDataset(["alloy"], [391.6], tokenizer, 16, task_type="regression")
        assert dataset[0]["target"].dtype == torch.float

    def test_batch_keys_match_what_the_training_loop_reads(self, tokenizer):
        dataset = FinetuneDataset(["alloy"], [0], tokenizer, 16)
        assert set(dataset[0]) == {"ids", "mask", "target"}

    def test_padding_is_masked_out(self, tokenizer):
        dataset = FinetuneDataset(["ab"], [0], tokenizer, 16)
        item = dataset[0]
        padded = item["ids"] == tokenizer.pad_token_id
        assert item["mask"][padded].sum().item() == 0

    def test_length_mismatch_is_caught_at_construction(self, tokenizer):
        with pytest.raises(ValueError, match="differ in length"):
            FinetuneDataset(["a", "b"], [0], tokenizer)
