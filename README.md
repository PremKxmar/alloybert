<div align="center">

# AlloyBERT

**Do language-model representations beat tabular features for alloy property prediction?**

A reproducible benchmark that fine-tunes RoBERTa on natural-language descriptions of
refractory alloys and puts it head-to-head with the shallow models it is supposed to replace.

[![CI](https://github.com/PremKxmar/alloybert/actions/workflows/ci.yml/badge.svg)](https://github.com/PremKxmar/alloybert/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.31+-yellow.svg)](https://huggingface.co/docs/transformers)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

[Results](#results) · [Quickstart](#quickstart) · [How it works](#how-it-works) · [What I found](#the-finding-that-matters-most) · [Architecture](#architecture)

</div>

---

## The question

Predicting whether a refractory alloy will have high or low yield strength is normally a
tabular problem: fourteen elemental fractions and a test temperature go into a random
forest, and a number comes out. That works, but the model has no idea that tungsten melts
at 3422 °C or that BCC and HCP structures deform differently. Every one of those columns
is an anonymous float.

A language model does know those things, because it was pretrained on text that talks
about them. **AlloyBERT tests whether that latent domain knowledge is worth anything** —
by rewriting each alloy as a sentence, fine-tuning RoBERTa on it, and comparing against
the tabular models on the identical held-out split.

```
Composition vector                          Alloy description
──────────────────                          ─────────────────
W    0.90                                   "Test temperature: 1000 K.
Nb   0.10                                    Solidus temperature: 3700 K.
Hf   0.00               ───────────▶         The alloy contains W, Nb.
Test temp  1000.0                            Tungsten (W) at 90 atomic percent;
Solidus    3700.0                            atomic number 74, Young's modulus 411 GPa,
                                             BCC structure, melting point 3422 °C.
14 anonymous floats                          Niobium (Nb) at 10 atomic percent; ..."

  → Random Forest                              → RoBERTa-base + classification head
```

---

## Results

Binary yield-strength classification (threshold: dataset median, 391.62 MPa),
163 held-out alloys, identical split for every model.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Log-loss | Brier |
|---|---|---|---|---|---|---|---|
| **AlloyBERT** (RoBERTa-base, text) | **0.9448** | **0.9500** | 0.9383 | **0.9441** | n/a¹ | n/a¹ | n/a¹ |
| MLP (Keras, dropout 0.3) | 0.9325 | 0.9487 | 0.9136 | 0.9308 | 0.9857 | 0.1500 | 0.0463 |
| Random Forest (300 trees) | 0.9264 | 0.9259 | **0.9259** | 0.9259 | 0.9840 | 0.1781 | 0.0511 |
| Majority class | 0.5031 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.6931 | 0.2500 |

<sub>¹ The original run persisted only the confusion matrix, not per-sample probabilities, so the
threshold-free metrics cannot be recovered for it. `alloybert evaluate` now writes
`reports/alloybert_predictions.csv` on every run precisely so this gap does not recur.</sub>

<table>
<tr>
<td width="50%"><img src="reports/figures/alloybert_confusion_matrix.png" alt="AlloyBERT confusion matrix" width="100%"></td>
<td width="50%"><img src="reports/figures/alloybert_confusion_matrix_normalized.png" alt="Row-normalised confusion matrix" width="100%"></td>
</tr>
</table>

**The honest reading:** AlloyBERT wins by 1.2 points over the MLP and 1.8 over the random
forest. On 163 samples one flipped prediction is worth 0.6 points, so that margin is
roughly two to three predictions wide. It is a real but *modest* edge — and it costs 125M
parameters against the random forest's few thousand. The interesting result is not the
leaderboard position; it is what the audit below turned up.

---

## The finding that matters most

While building the data-integrity tests, I audited the splits and found the benchmark was
measuring less than it claimed:

```
$ make audit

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

The source table records **repeat measurements of the same alloy at the same test
temperature**. Since the description is generated from composition and temperature alone,
those rows serialise to byte-identical strings. A plain stratified shuffle scattered them
across the split boundary, so **46.6% of the test set was memorisable rather than
predictable**. Every accuracy in the table above — for all four models equally — is
optimistic by an unknown amount.

Worse, 19 descriptions carry *contradictory* labels: identical inputs, opposite classes.
No model can be right about both, which caps achievable accuracy around 97.4%.

What this repository does about it:

- **`scripts/audit_splits.py`** quantifies duplication, contamination and label noise for
  any split directory, and runs in CI on every push so the numbers cannot silently drift.
- **`scripts/prepare_ys_dataset.py --strategy group`** rebuilds the splits grouping by
  description, so no description can straddle the boundary. It reports `✓ no description
  appears on both sides` when it succeeds.
- **`tests/test_data_integrity.py`** pins the contamination of the shipped splits at its
  measured value, so any change to the data shows up as a failing test rather than as a
  quietly different accuracy.
- The original splits are **kept as-is**, because they are what produced the numbers above.
  Replacing them would have invalidated the results without re-running training.

Finding this was worth more than the 1.2-point win. Details in [`docs/results.md`](docs/results.md).

---

## Quickstart

```bash
git clone https://github.com/PremKxmar/alloybert.git
cd alloybert

# Metric suite, data audit, CLI — no deep-learning stack needed
pip install -e .

# Everything, including torch and transformers
pip install -e ".[all]"
```

```bash
make audit                     # duplication / leakage / label-noise report
make test                      # 99 tests, no GPU required
make train                     # fine-tune RoBERTa (configs/finetune_ys_cls.yaml)
make evaluate                  # metrics, confusion matrices, reliability diagram
make benchmark                 # shallow baselines head to head
make explain                   # token attribution for one prediction
```

Every target is also a CLI subcommand:

```bash
alloybert train    --config configs/finetune_ys_cls.yaml --epochs 20
alloybert evaluate --config configs/eval.yaml --checkpoint outputs/ys_cls/best_model.pt
alloybert benchmark --include-transformer reports/alloybert_predictions.csv
alloybert explain  --text "Test temperature: 1200 K. The alloy contains W, Ta. ..."
```

`make help` lists every target with a description.

---

## How it works

### 1. Serialisation — the actual idea

[`src/alloybert/data/text.py`](src/alloybert/data/text.py) turns a row into a sentence. Two
decisions matter more than they look:

**Trace filtering.** The source table encodes "absent" as `1e-6`, not `0`. Naively
serialising every column produces `Rhenium at 0.0001 atomic percent` fourteen times per
alloy — the two elements that actually matter drown in noise. Compositions at or below
`1e-4` are dropped, and the survivors are named in descending order of abundance so the
dominant element appears first.

**Domain-fact injection.** Each named element carries its atomic number, weight, Young's
modulus, crystal structure and melting point. This is the whole bet: it hands the model
the physics that a composition vector cannot express. Carbon's modulus is stored as `None`
and rendered as "varies by allotrope" rather than a fabricated number.

Three verbosity levels (`rich`, `compact`, `minimal`) make the contribution of the injected
knowledge measurable rather than assumed.

### 2. Model

RoBERTa-base encoder + a dropout-and-linear head over the pooled `<s>` representation
([`src/alloybert/models/alloybert.py`](src/alloybert/models/alloybert.py)). The same encoder
serves classification and regression; only the head changes. That is what makes an optional
masked-language-modelling stage on unlabelled descriptions reusable as a warm start —
`load_pretrained` transfers overlapping tensors and drops the MLM head.

### 3. Training

- **Selection on validation loss, not accuracy.** With 82 validation alloys, one flipped
  prediction moves accuracy by 1.2 points; accuracy-based selection would mostly sample noise.
- **Weight decay withheld from biases and LayerNorm gains** — standard for transformer
  fine-tuning, and easy to get wrong when you write the optimiser by hand.
- **Learning rate 1e-5.** 3e-5 and above diverged on 568 training samples.
- **Gradient clipping at 1.0**, seeds pinned across Python/NumPy/Torch, cuDNN determinism on.

### 4. Evaluation

The metric suite ([`src/alloybert/evaluation/metrics.py`](src/alloybert/evaluation/metrics.py))
is written in **pure NumPy, no scikit-learn**, for three reasons: the transformer and the
shallow baselines then go through byte-identical scoring code; the suite is unit-testable
without a deep-learning stack; and the edge cases are handled explicitly rather than
inherited.

Those edge cases are the point:

| Case | What this implementation does |
|---|---|
| Tied prediction scores in ROC-AUC | Mann-Whitney U with **average ranks** — a tied pair counts as half a win |
| Only one class present | Returns `nan`, not the misleading `0.5` a naive implementation gives |
| `log_loss` with a confident wrong answer | Clipped to `1e-15`, so it is large but finite instead of `inf` |
| No positive predictions | Precision/recall/F1 return `0.0`, not `nan` |

Alongside accuracy and F1, every model reports **ROC-AUC, log-loss, Brier score and expected
calibration error**. Materials screening is a decision problem: a model that is 90% accurate
but claims 99% confidence sends the wrong candidates to the furnace. `alloybert evaluate`
writes a reliability diagram on every run.

### 5. Interpretability

A 94% accurate black box is not useful to a metallurgist.
[`src/alloybert/interpretability/attribution.py`](src/alloybert/interpretability/attribution.py)
combines two complementary signals — last-layer `<s>` attention, and the L2 norm of
`d(logit)/d(embedding)` per token — into a ranking you can check against known
strengthening mechanisms:

```
$ alloybert explain --checkpoint outputs/ys_cls/best_model.pt

PREDICTION
----------
class 1  |  p(class 0)=0.0287, p(class 1)=0.9713

token                  attn  saliency  combined  bar
──────────────────────────────────────────────────────────────
ĠTungsten            0.9124    0.8817    0.8971  |██████████████████████  |
Ġ3422                0.7733    0.8402    0.8068  |███████████████████     |
ĠBCC                 0.6910    0.7264    0.7087  |█████████████████       |
Ġ411                 0.6002    0.6788    0.6395  |███████████████         |

SUMMARY
-------
The model keyed on Tungsten, 3422, BCC and 411.
```

<sub>Illustrative output format; run the command against your own checkpoint for real numbers.</sub>

---

## Architecture

```
alloybert/
├── src/alloybert/
│   ├── config.py               Typed, validated experiment definitions
│   ├── runtime.py              Seeding and device resolution
│   ├── cli.py                  train / evaluate / benchmark / explain
│   ├── data/
│   │   ├── text.py             ★ Alloy → sentence serialisation
│   │   ├── datasets.py         MLM and supervised torch datasets
│   │   └── loaders.py          Format-agnostic split loading
│   ├── models/alloybert.py     RoBERTa encoder + swappable head
│   ├── training/
│   │   ├── loops.py            Epoch loops for both stages
│   │   ├── optim.py            Loss, AdamW with decay groups, schedule
│   │   └── trainer.py          Orchestration and checkpointing
│   ├── evaluation/
│   │   ├── metrics.py          ★ Pure-NumPy metric suite
│   │   ├── report.py           Figures, CSVs, benchmark tables
│   │   └── runner.py           Checkpoint scoring
│   ├── baselines/shallow.py    LR, RF, GBM, SVM, MLP on the same metrics
│   └── interpretability/       Attention + gradient token attribution
├── configs/                    One YAML fully describes one run
├── scripts/
│   ├── prepare_ys_dataset.py   Group-aware split construction
│   └── audit_splits.py         ★ Leakage and label-noise audit
├── tests/                      99 tests, no GPU required
├── notebooks/                  Baseline development notebooks
├── reports/                    Committed metrics and figures
└── docs/                       Methodology, results, architecture
```

### Design decisions worth defending

**Unknown config keys are errors, not warnings.** A silent typo — `learning_rate` where the
schema says `lr` — is the bug that costs a day of GPU time and produces a plausible-looking
result. [`from_dict`](src/alloybert/config.py) rejects unrecognised keys at both levels of
the schema, and there is a test for each.

**Optional dependencies are genuinely optional.** `alloybert.data.__init__` exposes the
torch-dependent classes lazily, so `from alloybert.data import record_to_text` works on a
machine without torch. That is why CI's test matrix runs in seconds across three Python
versions instead of installing the transformer stack three times.

**A run directory is self-describing.** `Trainer` writes the resolved config and the full
epoch history next to the checkpoint, and the checkpoint embeds its config. You can tell
what produced a set of weights six months later.

**Reproducibility is enforced, not documented.** Seeds are pinned across Python, NumPy and
Torch; cuDNN determinism is on; the scaler in every shallow baseline is fit on the training
split only, because fitting it on the full table leaks evaluation statistics into training
and inflates every number downstream.

---

## Dataset

Refractory-alloy yield-strength measurements (RAYS), 813 rows after dropping missing
targets: 14 elemental fractions, test temperature, solidus temperature, and yield strength
in MPa. Labels are `YS > median(YS) = 391.62 MPa`, which keeps the classes balanced within
one sample and makes accuracy an honest headline number.

| Split | Rows | Unique descriptions | Positive rate |
|---|---|---|---|
| train | 568 | 399 | 50.0% |
| val | 82 | 79 | 50.0% |
| test | 163 | 141 | 49.7% |

Processed splits are committed under `data/processed/ys_binary/` so results are reproducible
without redistributing the source table. See [`data/README.md`](data/README.md) for
provenance and regeneration.

---

## Limitations

Stated plainly, because a benchmark that hides these is not a benchmark:

1. **Test-set contamination.** 46.6% of test rows repeat a training description. All four
   models are affected equally, so the *ranking* is more trustworthy than the absolute
   numbers — but the numbers are inflated. The group-aware splitter is in the repo; the
   re-run is not, because it requires retraining.
2. **The dataset is small.** 813 rows and 529 unique alloys. Differences under ~2 points on
   163 test samples are within noise of each other.
3. **Single seed.** Every number comes from `seed=42`. Confidence intervals over multiple
   seeds would be the honest next step.
4. **Threshold-free metrics missing for the transformer.** The original run saved only a
   confusion matrix. Fixed going forward, not retroactively.
5. **Binary, not regression.** Thresholding at the median discards magnitude. The head
   supports regression (`task_type: regression`); it has not been benchmarked here.
6. **Domain facts are hand-curated.** The values in `ELEMENT_FACTS` are conventional
   room-temperature figures, not measurements from the source dataset.

---

## Roadmap

- [ ] Re-run all four models on group-aware splits and report both sets of numbers
- [ ] 5-seed runs with confidence intervals
- [ ] Ablate the verbosity levels to isolate what the injected domain facts contribute
- [ ] Domain-adaptive MLM pretraining and its effect on the fine-tuned result
- [ ] Regression benchmark against the same baselines
- [ ] Multi-property heads (ultimate tensile strength, elongation, Young's modulus)

---

## Development

```bash
make install-dev     # package + pytest + ruff
make test            # 99 tests
make test-cov        # with coverage
make lint            # ruff check + format --check
make format          # apply fixes
```

CI runs lint, the test matrix across Python 3.9/3.10/3.11, the data audit and a CLI smoke
test on every push.

---

## Citation

The text-representation approach follows the AlloyBERT line of work on transformer models
for alloy property prediction. This repository is an independent reimplementation and
benchmark; see [`docs/methodology.md`](docs/methodology.md) for the specific
correspondences and where it diverges.

```bibtex
@software{alloybert_benchmark,
  author = {Prem Kumar},
  title  = {AlloyBERT: Benchmarking Language-Model Representations for
            Alloy Property Prediction},
  year   = {2026},
  url    = {https://github.com/PremKxmar/alloybert}
}
```

---

## Acknowledgements

Developed as a semester-7 machine learning and deep learning project. The masked-language
pretraining and text-serialisation approach builds on published AlloyBERT work; the
benchmark harness, metric suite, data audit and tooling in this repository are my own.

<!--
If teammates contributed to the original coursework version of this project,
credit them here by name — it costs nothing and it is the right thing to do.
-->

## License

[MIT](LICENSE)
