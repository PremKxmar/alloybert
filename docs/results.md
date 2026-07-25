# Results

All numbers below come from `seed=42` on the splits committed under
`data/processed/ys_binary/`. Read [the data-quality section](#data-quality-audit)
before quoting any of them.

## Task

Binary classification of refractory alloys as high or low yield strength.

| | |
|---|---|
| Threshold | median YS = 391.62 MPa |
| Classes | `0` = low YS (≤ median), `1` = high YS (> median) |
| Class balance | 50.06% / 49.94% overall |
| Evaluation split | 163 alloys, identical for every model |

Median thresholding is deliberate. A fixed engineering threshold would have produced an
imbalanced problem where accuracy is a misleading headline; the median keeps the classes
within one sample of each other.

## Headline comparison

| Model | Accuracy | Precision | Recall | F1 | Macro-F1 | ROC-AUC | Log-loss | Brier |
|---|---|---|---|---|---|---|---|---|
| **AlloyBERT** (RoBERTa-base) | **0.9448** | **0.9500** | 0.9383 | **0.9441** | **0.9448** | n/a | n/a | n/a |
| MLP (Keras, 2 hidden layers, dropout 0.3) | 0.9325 | 0.9487 | 0.9136 | 0.9308 | 0.9325 | 0.9857 | 0.1500 | 0.0463 |
| Random Forest (300 trees) | 0.9264 | 0.9259 | 0.9259 | 0.9259 | 0.9264 | 0.9840 | 0.1781 | 0.0511 |
| Majority class | 0.5031 | 0.0000 | 0.0000 | 0.0000 | 0.3347 | 0.5000 | 0.6931 | 0.2500 |

Machine-readable copy: [`reports/benchmark.csv`](../reports/benchmark.csv).

### Confusion matrix — AlloyBERT

|  | Predicted low | Predicted high |
|---|---|---|
| **True low** | 78 | 4 |
| **True high** | 5 | 76 |

154 of 163 correct. The nine errors split almost evenly (4 false positives, 5 false
negatives), so the model is not systematically biased toward either class — which is what
you would hope for from a balanced training set and is worth checking rather than assuming.

### Reading the margins

AlloyBERT leads the MLP by 1.23 points and the random forest by 1.84. On 163 samples,
**one flipped prediction is worth 0.61 points**. The gap over the MLP is therefore about
two predictions wide and the gap over the random forest about three.

That is a real ordering but not a decisive one, and it comes at a steep price: 125M
parameters and a fine-tuning run, against a random forest that trains in under a second.
Anyone reporting "the transformer wins" from this table without stating the margin width
is overselling it.

The threshold-free metrics tell a subtler story. The MLP and random forest are within
0.002 ROC-AUC of each other (0.9857 vs 0.9840) despite a 0.6-point accuracy gap — meaning
they rank alloys almost identically and differ mainly in where their decision boundary
happens to fall. The MLP is also better calibrated (Brier 0.0463 vs 0.0511). The
transformer cannot be placed on these axes because the original run persisted only its
confusion matrix.

### Why the transformer's probabilistic metrics are missing

The original training script saved the confusion matrix and nothing else. ROC-AUC,
log-loss, Brier and ECE are all functions of per-sample probabilities, which were not
retained, and they cannot be reconstructed from a 2×2 table.

This is fixed structurally rather than by hand: `alloybert evaluate` now writes
`reports/alloybert_predictions.csv` with per-sample probabilities on every run, and
`tests/test_report.py::test_saved_predictions_rescore_identically` asserts that re-scoring
from that file reproduces the original metrics exactly. Any future run can be re-analysed
without a GPU.

## Data-quality audit

Reproduce with `make audit`.

```
Split sizes
-----------
  train    568 rows    399 unique  positive rate 50.0%
  val       82 rows     79 unique  positive rate 50.0%
  test     163 rows    141 unique  positive rate 49.7%
  total    813 rows

Within-split duplication
------------------------
  train    169 duplicated rows (29.8%)
  val        3 duplicated rows ( 3.7%)
  test      22 duplicated rows (13.5%)

Cross-split contamination
-------------------------
  test rows repeating a training description: 76/163 (46.6%)
  uncontaminated test rows: 87

Label noise
-----------
  descriptions with contradictory labels: 19
  rows involved: 43 (5.3%)
  implied accuracy ceiling: ~97.4%
```

### What causes it

The source table records repeat measurements: the same composition tested at the same
temperature appears in several rows, typically from different literature sources. The
description is generated from composition and temperature only, so those rows serialise to
**byte-identical strings**.

A stratified shuffle over rows treats them as independent and scatters them across the
split boundary. The result is that 46.6% of the evaluation set was memorisable rather than
predictable.

### How much does it inflate the numbers?

Unknown without retraining, and it would be dishonest to guess. Three things can be said:

1. **All four models are affected identically**, because they share the split. The
   *ranking* is more trustworthy than the absolute values.
2. **Higher-capacity models benefit more from memorisation.** A 125M-parameter transformer
   can memorise 568 training descriptions far more easily than a depth-limited forest can.
   If contamination favours anyone, it favours AlloyBERT — so the 1.2-point margin is more
   likely an overestimate than an underestimate.
3. **The clean subset has 87 rows**, enough to report on but not enough for a tight
   confidence interval.

To measure it directly once a checkpoint is available:

```bash
alloybert evaluate --config configs/eval.yaml --checkpoint outputs/ys_cls/best_model.pt
python scripts/audit_splits.py --predictions reports/alloybert_predictions.csv
```

That prints accuracy separately for contaminated and uncontaminated rows. The gap between
those two figures *is* the memorisation effect.

### Label noise

19 descriptions carry contradictory labels — identical inputs, opposite classes — covering
43 rows (5.3%). These are alloys whose measured yield strength falls on both sides of the
391.62 MPa threshold in different sources, which is unremarkable for literature-aggregated
mechanical property data near a threshold.

No model can be right about both copies. Assuming a model gets one of each pair right, the
achievable ceiling is roughly **97.4%**. At 94.5%, AlloyBERT is closer to that ceiling than
the raw gap to 100% suggests.

### The fix

`scripts/prepare_ys_dataset.py --strategy group` groups rows by description before
splitting, so no description can straddle the boundary. Groups are shuffled and assigned
greedily against per-split quotas, which keeps the class balance close to the overall
balance without ever splitting a group.

The shipped splits are deliberately **not** replaced: they are what produced the numbers on
this page. Replacing them would invalidate the results without re-running training.
`tests/test_data_integrity.py::TestKnownLeakage` pins the contamination at its measured
value so the situation cannot quietly change.

## Reproducing

```bash
pip install -e ".[all]"

alloybert train    --config configs/finetune_ys_cls.yaml
alloybert evaluate --config configs/eval.yaml --checkpoint outputs/ys_cls/best_model.pt
alloybert benchmark --include-transformer reports/alloybert_predictions.csv
```

Training was done on Apple Silicon (MPS), batch size 4, 20 epochs, ~35 minutes.
Exact numbers will vary slightly across hardware: MPS and CUDA differ in floating-point
reduction order, which is enough to flip a borderline prediction or two.

## Honest summary

- Language-model representations gave a **small, consistent edge** over tabular baselines
  on this task — about 1–2 accuracy points, two to three predictions on a 163-sample split.
- That edge costs roughly four orders of magnitude more parameters, and it has not been
  shown to survive a clean split.
- The **most valuable result of the project was the audit**, not the leaderboard: a
  benchmark with 46.6% test contamination and 5.3% contradictory labels was measuring
  something other than what it claimed.
