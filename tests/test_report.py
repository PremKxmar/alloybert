"""Report writers produce the artefacts committed under ``reports/``."""

from __future__ import annotations

import csv
import json

import pytest

from alloybert.evaluation.metrics import evaluate_binary
from alloybert.evaluation.report import (
    BENCHMARK_COLUMNS,
    save_confusion_matrix_figure,
    save_predictions,
    save_reliability_diagram,
    save_report_json,
    write_benchmark_table,
)


@pytest.fixture
def scored_split():
    y_true = [0, 0, 1, 1, 0, 1]
    y_prob = [0.10, 0.35, 0.80, 0.95, 0.42, 0.61]
    return y_true, y_prob


class TestFigures:
    def test_confusion_matrix_png_is_written(self, tmp_path, scored_split):
        y_true, y_prob = scored_split
        y_pred = [int(p >= 0.5) for p in y_prob]
        path = save_confusion_matrix_figure(y_true, y_pred, tmp_path / "figures" / "cm.png")
        assert path.is_file() and path.stat().st_size > 1000

    def test_normalized_variant_is_written_too(self, tmp_path, scored_split):
        y_true, y_prob = scored_split
        y_pred = [int(p >= 0.5) for p in y_prob]
        path = save_confusion_matrix_figure(
            y_true, y_pred, tmp_path / "cm_norm.png", normalize=True
        )
        assert path.is_file()

    def test_reliability_diagram_is_written(self, tmp_path, scored_split):
        path = save_reliability_diagram(*scored_split, tmp_path / "reliability.png")
        assert path.is_file() and path.stat().st_size > 1000


class TestPredictionsCsv:
    def test_round_trips_the_scores(self, tmp_path, scored_split):
        y_true, y_prob = scored_split
        path = save_predictions(y_true, y_prob, tmp_path / "predictions.csv")

        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        assert len(rows) == len(y_true)
        assert [int(row["y_true"]) for row in rows] == y_true
        assert [float(row["y_prob"]) for row in rows] == pytest.approx(y_prob)
        assert [int(row["y_pred"]) for row in rows] == [int(p >= 0.5) for p in y_prob]

    def test_saved_predictions_rescore_identically(self, tmp_path, scored_split):
        """A GPU-free re-score has to reproduce the original numbers exactly."""
        y_true, y_prob = scored_split
        original = evaluate_binary(y_true, y_prob)

        path = save_predictions(y_true, y_prob, tmp_path / "predictions.csv")
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        reloaded = evaluate_binary(
            [int(row["y_true"]) for row in rows], [float(row["y_prob"]) for row in rows]
        )
        assert reloaded.to_dict() == pytest.approx(original.to_dict())


class TestJsonReport:
    def test_includes_metrics_and_provenance(self, tmp_path, scored_split):
        report = evaluate_binary(*scored_split)
        path = save_report_json(report, tmp_path / "report.json", split="test.pkl", device="cpu")
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["accuracy"] == pytest.approx(report.accuracy)
        assert payload["split"] == "test.pkl"
        assert payload["device"] == "cpu"


class TestBenchmarkTable:
    def test_writes_both_csv_and_markdown(self, tmp_path, scored_split):
        rows = [
            {"model": "AlloyBERT", **evaluate_binary(*scored_split).to_dict()},
            {"model": "Random Forest", **evaluate_binary(*scored_split).to_dict()},
        ]
        csv_path, markdown_path = tmp_path / "benchmark.csv", tmp_path / "benchmark.md"
        write_benchmark_table(rows, csv_path, markdown_path)

        with csv_path.open(encoding="utf-8") as handle:
            parsed = list(csv.DictReader(handle))
        assert [row["model"] for row in parsed] == ["AlloyBERT", "Random Forest"]
        assert list(parsed[0]) == list(BENCHMARK_COLUMNS)

        markdown = markdown_path.read_text(encoding="utf-8")
        assert markdown.startswith("| Model |")
        assert "AlloyBERT" in markdown
        assert len(markdown.strip().splitlines()) == 4  # header + divider + 2 rows

    def test_creates_missing_directories(self, tmp_path, scored_split):
        rows = [{"model": "M", **evaluate_binary(*scored_split).to_dict()}]
        write_benchmark_table(rows, tmp_path / "a" / "b.csv", tmp_path / "c" / "d.md")
        assert (tmp_path / "a" / "b.csv").is_file()
        assert (tmp_path / "c" / "d.md").is_file()
