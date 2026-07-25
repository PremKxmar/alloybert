"""Integrity checks on the splits committed under ``data/processed/ys_binary``.

These run in CI on every push. Silent data corruption is the failure mode that
invalidates a benchmark without anything looking broken, so the splits are
asserted rather than assumed.
"""

from __future__ import annotations

import pandas as pd
import pytest

SPLITS = ("train", "val", "test")
EXPECTED_SIZES = {"train": 568, "val": 82, "test": 163}


@pytest.fixture(scope="module")
def frames(data_dir):
    if not (data_dir / "train.pkl").is_file():
        pytest.skip("processed splits are not present in this checkout")
    return {name: pd.read_pickle(data_dir / f"{name}.pkl") for name in SPLITS}


def test_split_sizes_match_the_documented_design(frames):
    assert {name: len(frame) for name, frame in frames.items()} == EXPECTED_SIZES


def test_total_matches_the_source_dataset(frames):
    assert sum(len(frame) for frame in frames.values()) == 813


@pytest.mark.parametrize("name", SPLITS)
def test_schema_is_text_plus_label(frames, name):
    assert list(frames[name].columns) == ["text", "YS_Class"]


@pytest.mark.parametrize("name", SPLITS)
def test_labels_are_binary_and_balanced(frames, name):
    counts = frames[name]["YS_Class"].value_counts()
    assert set(counts.index) == {0, 1}
    # Median thresholding should leave the classes within one sample of each other.
    assert abs(int(counts[0]) - int(counts[1])) <= 1


@pytest.mark.parametrize("name", SPLITS)
def test_no_missing_values(frames, name):
    assert not frames[name].isnull().to_numpy().any()


@pytest.mark.parametrize("name", SPLITS)
def test_no_empty_descriptions(frames, name):
    assert frames[name]["text"].str.strip().str.len().min() > 0


class TestKnownLeakage:
    """Pins the leakage measured in the shipped splits.

    The source table records repeat measurements of the same alloy at the same
    test temperature, so identical descriptions exist in more than one row. The
    original random split therefore placed some test descriptions in training
    too. These assertions do not endorse that — they lock the number in place so
    that ``scripts/prepare_ys_dataset.py --group-aware`` can be shown to fix it
    and no future change can quietly make it worse. See docs/results.md.
    """

    def test_contaminated_test_fraction_is_the_documented_value(self, frames):
        seen = set(frames["train"]["text"]) | set(frames["val"]["text"])
        contaminated = frames["test"]["text"].isin(seen)
        assert int(contaminated.sum()) == 76
        assert contaminated.mean() == pytest.approx(0.466, abs=0.005)

    def test_clean_subset_is_large_enough_to_report_on(self, frames):
        seen = set(frames["train"]["text"]) | set(frames["val"]["text"])
        assert int((~frames["test"]["text"].isin(seen)).sum()) == 87

    def test_contradictory_labels_bound_the_achievable_accuracy(self, frames):
        combined = pd.concat(frames.values())
        per_text = combined.groupby("text")["YS_Class"].nunique()
        conflicting = set(per_text[per_text > 1].index)
        assert len(conflicting) == 19
        # Identical inputs with opposite labels: no model can get both right.
        rows = int(combined["text"].isin(conflicting).sum())
        assert rows / len(combined) == pytest.approx(0.053, abs=0.005)

    def test_index_ranges_never_overlap(self, frames):
        """Row provenance is disjoint even where descriptions repeat."""
        assert not set(frames["train"].index) & set(frames["test"].index)
        assert not set(frames["val"].index) & set(frames["test"].index)
        assert not set(frames["train"].index) & set(frames["val"].index)


def test_descriptions_mention_the_test_temperature(frames):
    assert frames["train"]["text"].str.contains("Test temp").all()


def test_train_csv_mirrors_the_train_pickle(data_dir, frames):
    csv_path = data_dir / "train.csv"
    if not csv_path.is_file():
        pytest.skip("train.csv is not present")
    from_csv = pd.read_csv(csv_path)
    assert len(from_csv) == len(frames["train"])
    assert list(from_csv.columns) == ["text", "YS_Class"]
