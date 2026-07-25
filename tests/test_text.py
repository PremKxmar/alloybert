"""The alloy-to-text serialiser is the core idea, so it gets the closest reading."""

from __future__ import annotations

import pytest

from alloybert.data.text import (
    ELEMENT_COLUMNS,
    ELEMENT_FACTS,
    TRACE_THRESHOLD,
    describe_element,
    frame_to_texts,
    record_to_text,
)


@pytest.fixture
def w_nb_alloy():
    """A tungsten-niobium alloy with the usual float-noise columns."""
    record = dict.fromkeys(ELEMENT_COLUMNS, 1e-06)
    record.update({"W": 0.9, "Nb": 0.1, "Test temp": 1000.0, "Solidus temperature": 3700.0})
    return record


class TestElementFacts:
    def test_every_dataset_column_has_domain_facts(self):
        assert set(ELEMENT_COLUMNS) <= set(ELEMENT_FACTS)

    def test_facts_carry_the_fields_the_serialiser_reads(self):
        for symbol, facts in ELEMENT_FACTS.items():
            assert {"name", "z", "mass", "modulus_gpa", "structure", "melting_c"} <= set(facts), (
                symbol
            )

    def test_carbon_modulus_is_null_rather_than_a_made_up_number(self):
        assert ELEMENT_FACTS["C"]["modulus_gpa"] is None


class TestDescribeElement:
    def test_rich_mode_splices_in_domain_knowledge(self):
        text = describe_element("W", 0.9)
        assert "Tungsten" in text
        assert "411 GPa" in text
        assert "BCC" in text
        assert "90 atomic percent" in text

    def test_compact_mode_names_the_element_without_the_facts(self):
        text = describe_element("W", 0.9, verbosity="compact")
        assert "Tungsten" in text
        assert "411" not in text

    def test_minimal_mode_reproduces_the_bare_key_value_form(self):
        assert describe_element("W", 0.9, verbosity="minimal") == "W composition: 0.9."

    def test_missing_modulus_does_not_fabricate_a_value(self):
        text = describe_element("C", 0.05)
        assert "varies by allotrope" in text
        assert "None" not in text


class TestRecordToText:
    def test_names_only_the_real_alloying_additions(self, w_nb_alloy):
        text = record_to_text(w_nb_alloy)
        assert "Tungsten" in text and "Niobium" in text
        # 1e-6 fractions are noise in the source table, not additions.
        assert "Rhenium" not in text and "Hafnium" not in text

    def test_elements_are_ordered_by_decreasing_abundance(self, w_nb_alloy):
        text = record_to_text(w_nb_alloy)
        assert text.index("Tungsten") < text.index("Niobium")

    def test_temperatures_lead_the_description(self, w_nb_alloy):
        text = record_to_text(w_nb_alloy)
        assert text.startswith("Test temperature: 1000 K.")
        assert "Solidus temperature: 3700 K." in text

    def test_threshold_is_configurable(self, w_nb_alloy):
        w_nb_alloy["Re"] = 0.02
        assert "Rhenium" in record_to_text(w_nb_alloy)
        assert "Rhenium" not in record_to_text(w_nb_alloy, trace_threshold=0.05)

    def test_pure_noise_row_still_produces_valid_text(self):
        record = dict.fromkeys(ELEMENT_COLUMNS, 1e-09)
        text = record_to_text(record)
        assert "no alloying additions above trace level" in text

    def test_missing_columns_are_tolerated(self):
        text = record_to_text({"W": 0.5, "Test temp": 300.0})
        assert "Tungsten" in text
        assert "Solidus" not in text

    def test_output_is_a_single_line(self, w_nb_alloy):
        assert "\n" not in record_to_text(w_nb_alloy)

    def test_no_scientific_notation_leaks_into_the_text(self, w_nb_alloy):
        assert "e-" not in record_to_text(w_nb_alloy)

    def test_rich_output_is_longer_than_minimal(self, w_nb_alloy):
        rich = record_to_text(w_nb_alloy, verbosity="rich")
        minimal = record_to_text(w_nb_alloy, verbosity="minimal")
        assert len(rich) > len(minimal)

    def test_unknown_verbosity_is_rejected(self, w_nb_alloy):
        with pytest.raises(ValueError, match="unknown verbosity"):
            record_to_text(w_nb_alloy, verbosity="verbose")

    def test_serialisation_is_deterministic(self, w_nb_alloy):
        assert record_to_text(w_nb_alloy) == record_to_text(dict(w_nb_alloy))


class TestFrameToTexts:
    def test_maps_over_rows(self, w_nb_alloy):
        other = dict(w_nb_alloy, W=0.1, Nb=0.9)
        texts = frame_to_texts([w_nb_alloy, other])
        assert len(texts) == 2
        assert texts[0] != texts[1]

    def test_kwargs_reach_the_serialiser(self, w_nb_alloy):
        texts = frame_to_texts([w_nb_alloy], verbosity="minimal")
        assert "Tungsten" not in texts[0]

    def test_empty_input_gives_empty_output(self):
        assert frame_to_texts([]) == []


def test_trace_threshold_is_above_the_datasets_float_noise():
    # The source table encodes "absent" as values around 1e-6.
    assert TRACE_THRESHOLD > 1e-5
