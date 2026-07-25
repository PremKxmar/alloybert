"""The metric suite is hand-written, so it is checked against closed-form answers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from alloybert.evaluation.metrics import (
    accuracy,
    brier_score,
    confusion_matrix,
    evaluate_binary,
    expected_calibration_error,
    log_loss,
    macro_f1,
    precision_recall_f1,
    roc_auc,
    softmax,
)


class TestConfusionMatrix:
    def test_counts_land_in_the_right_cells(self):
        matrix = confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1])
        assert matrix.tolist() == [[1, 1], [0, 2]]

    def test_rows_sum_to_class_support(self):
        y_true = [0] * 82 + [1] * 81
        y_pred = [0] * 78 + [1] * 4 + [0] * 5 + [1] * 76
        matrix = confusion_matrix(y_true, y_pred)
        assert matrix.sum(axis=1).tolist() == [82, 81]

    def test_reproduces_the_reported_alloybert_matrix(self):
        # The committed run: 163 held-out alloys, 154 correct.
        y_true = [0] * 82 + [1] * 81
        y_pred = [0] * 78 + [1] * 4 + [0] * 5 + [1] * 76
        matrix = confusion_matrix(y_true, y_pred)
        assert matrix.tolist() == [[78, 4], [5, 76]]
        assert accuracy(y_true, y_pred) == pytest.approx(154 / 163)

    def test_rejects_out_of_range_labels(self):
        with pytest.raises(ValueError, match="labels must lie"):
            confusion_matrix([0, 2], [0, 1])

    def test_rejects_mismatched_shapes(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            confusion_matrix([0, 1, 1], [0, 1])


class TestPrecisionRecallF1:
    def test_matches_hand_computation(self):
        y_true = [0] * 82 + [1] * 81
        y_pred = [0] * 78 + [1] * 4 + [0] * 5 + [1] * 76
        precision, recall, f1 = precision_recall_f1(y_true, y_pred)
        assert precision == pytest.approx(76 / 80)
        assert recall == pytest.approx(76 / 81)
        assert f1 == pytest.approx(2 * (76 / 80) * (76 / 81) / ((76 / 80) + (76 / 81)))

    def test_no_positive_predictions_gives_zero_not_nan(self):
        precision, recall, f1 = precision_recall_f1([0, 1, 1], [0, 0, 0])
        assert (precision, recall, f1) == (0.0, 0.0, 0.0)

    def test_perfect_prediction(self):
        assert precision_recall_f1([0, 1, 0, 1], [0, 1, 0, 1]) == (1.0, 1.0, 1.0)

    def test_macro_f1_averages_both_classes(self):
        y_true, y_pred = [0, 0, 1, 1], [0, 1, 1, 1]
        f1_pos = precision_recall_f1(y_true, y_pred, positive_label=1)[2]
        f1_neg = precision_recall_f1(y_true, y_pred, positive_label=0)[2]
        assert macro_f1(y_true, y_pred) == pytest.approx((f1_pos + f1_neg) / 2)


class TestRocAuc:
    def test_perfect_separation(self):
        assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)

    def test_inverted_scores(self):
        assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)

    def test_all_ties_give_one_half(self):
        assert roc_auc([0, 0, 1, 1], [0.5] * 4) == pytest.approx(0.5)

    def test_partial_ties_handled_by_average_ranks(self):
        # A lone tied pair counts as half a win.
        assert roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
        # Pairs: (0.5,0.1) win, (0.5,0.5) tie, (0.9,0.1) win, (0.9,0.5) win.
        assert roc_auc([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9]) == pytest.approx(3.5 / 4)

    def test_single_class_returns_nan_rather_than_a_misleading_number(self):
        assert math.isnan(roc_auc([1, 1, 1], [0.2, 0.5, 0.9]))

    def test_matches_brute_force_pair_counting(self):
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, size=200)
        y_score = rng.random(200)

        positives = y_score[y_true == 1]
        negatives = y_score[y_true == 0]
        wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives)
        expected = wins / (len(positives) * len(negatives))
        assert roc_auc(y_true, y_score) == pytest.approx(expected)


class TestProbabilisticScores:
    def test_log_loss_of_a_confident_correct_model_is_near_zero(self):
        assert log_loss([1, 0], [1 - 1e-9, 1e-9]) < 1e-6

    def test_log_loss_is_clipped_not_infinite(self):
        assert math.isfinite(log_loss([1, 0], [0.0, 1.0]))

    def test_uninformative_model_scores_ln_two(self):
        assert log_loss([0, 1, 0, 1], [0.5] * 4) == pytest.approx(math.log(2))

    def test_brier_matches_mean_squared_error(self):
        assert brier_score([1, 0], [0.8, 0.3]) == pytest.approx((0.04 + 0.09) / 2)

    def test_perfectly_calibrated_model_has_zero_ece(self):
        y_true = [0] * 50 + [1] * 50
        y_prob = [0.0] * 50 + [1.0] * 50
        assert expected_calibration_error(y_true, y_prob) == pytest.approx(0.0)

    def test_overconfident_model_is_penalised(self):
        # Claims 99% confidence, is right only half the time.
        y_true = [1, 0, 1, 0]
        y_prob = [0.99, 0.99, 0.99, 0.99]
        assert expected_calibration_error(y_true, y_prob) == pytest.approx(0.49, abs=0.02)


class TestSoftmax:
    def test_rows_sum_to_one(self):
        probabilities = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
        assert probabilities.sum(axis=-1) == pytest.approx([1.0, 1.0])

    def test_stable_for_large_logits(self):
        probabilities = softmax(np.array([[1000.0, 1001.0]]))
        assert np.all(np.isfinite(probabilities))
        assert probabilities[0, 1] > probabilities[0, 0]


class TestEvaluateBinary:
    def test_bundles_every_headline_number(self):
        rng = np.random.default_rng(7)
        y_true = rng.integers(0, 2, size=100)
        y_prob = np.clip(y_true * 0.6 + rng.random(100) * 0.4, 0.01, 0.99)

        report = evaluate_binary(y_true, y_prob)
        assert report.n_samples == 100
        assert 0.0 <= report.accuracy <= 1.0
        assert 0.0 <= report.roc_auc <= 1.0
        assert report.log_loss > 0.0
        assert set(report.to_dict()) == {
            "n_samples",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "macro_f1",
            "roc_auc",
            "log_loss",
            "brier",
            "ece",
        }

    def test_threshold_shifts_the_decision(self):
        y_true = [0, 1, 1]
        y_prob = [0.4, 0.45, 0.9]
        assert evaluate_binary(y_true, y_prob, threshold=0.5).recall == pytest.approx(0.5)
        assert evaluate_binary(y_true, y_prob, threshold=0.42).recall == pytest.approx(1.0)

    def test_markdown_row_is_well_formed(self):
        row = evaluate_binary([0, 1], [0.2, 0.8]).to_markdown_row("Test model")
        assert row.startswith("| Test model |") and row.endswith("|")
        assert row.count("|") == 9
