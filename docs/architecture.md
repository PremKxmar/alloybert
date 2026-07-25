# Architecture

How the pieces fit together, and why the seams are where they are.

## Pipeline

```
 data/raw/ys_clean.csv
         │
         │  scripts/prepare_ys_dataset.py
         │  ├─ threshold at median YS  ──────────▶  YS_Class ∈ {0, 1}
         │  ├─ record_to_text()        ──────────▶  natural-language description
         │  └─ group-aware split       ──────────▶  no description crosses a boundary
         ▼
 data/processed/ys_binary/{train,val,test}.pkl
         │
         ├──────────────────────────────┬──────────────────────────────┐
         │                              │                              │
    text column                    text column                  numeric columns
         │                              │                              │
         ▼                              ▼                              ▼
  PretrainDataset                FinetuneDataset               baselines/shallow.py
  (15% MLM masking)              (text → label)                (LR, RF, GBM, SVM, MLP)
         │                              │                              │
         ▼                              ▼                              │
  RobertaForMaskedLM              AlloyBERT                            │
  (optional stage)          (RoBERTa + linear head)                    │
         │                              │                              │
         └────── load_pretrained ───────┤                              │
                                        │                              │
                                        ▼                              ▼
                                  logits (N, 2)              probabilities (N,)
                                        │                              │
                                        └──────────────┬───────────────┘
                                                       ▼
                                       evaluation/metrics.py  ← one scoring path
                                                       │
                                    ┌──────────────────┼──────────────────┐
                                    ▼                  ▼                  ▼
                          confusion matrices   reliability diagram   benchmark.csv
                                                                     benchmark.md
```

The single most important property of this diagram: **both branches converge on the same
metric code**. The transformer and the shallow baselines are scored by byte-identical
functions, so no part of the reported gap can come from differing metric conventions.

## Module responsibilities

| Module | Owns | Deliberately does not own |
|---|---|---|
| `config.py` | Schema, validation, YAML I/O | Any knowledge of models or data |
| `runtime.py` | Seeding, device resolution | Anything task-specific |
| `data/text.py` | Alloy → sentence | Tokenisation, torch |
| `data/datasets.py` | Tokenisation, masking, tensor shapes | File formats, batching |
| `data/loaders.py` | File formats, DataLoader assembly | Tensor semantics |
| `models/alloybert.py` | Architecture, checkpoint I/O | Training procedure |
| `training/optim.py` | Loss, optimiser groups, schedule | Loop structure |
| `training/loops.py` | One epoch of anything | Checkpointing, logging policy |
| `training/trainer.py` | Orchestration, selection, artefacts | Numerical detail |
| `evaluation/metrics.py` | All scoring, pure NumPy | I/O, plotting |
| `evaluation/report.py` | Figures, CSVs, tables | Scoring |
| `baselines/shallow.py` | Estimator specs and fitting | Scoring, I/O |
| `interpretability/` | Attribution | Model construction |

## Key seams

### Torch is an optional dependency

`alloybert.data.__init__` exposes the torch-dependent classes through a module-level
`__getattr__` rather than importing them eagerly. `from alloybert.data import
record_to_text` therefore works on a machine with no deep-learning stack installed.

This is not a cosmetic choice. It is why:

- CI's test matrix runs in seconds across three Python versions instead of installing torch
  three times.
- `make audit` works on any laptop.
- The metric suite can be unit-tested against closed-form answers with no GPU anywhere.

The same discipline applies inside functions: `create_model` imports `transformers` in its
body, not at module scope.

### Config validation happens once, at the boundary

`load_config` is the only place YAML becomes a Python object, and it rejects unknown keys
at both levels of the schema. Everything downstream receives a validated
`ExperimentConfig` and can read attributes without defensive `.get()` calls.

The alternative — passing dicts around and defaulting at each use site — is how
`learning_rate` silently becomes a no-op when the schema says `lr`.

### `steps_per_epoch` flows data → scheduler

The linear schedule needs the total number of training steps, which is only known after
the DataLoader exists. `load_data` writes `config.steps_per_epoch`, and `build_scheduler`
raises a pointed error if it is still zero:

> `total_training_steps is 0 — call load_data() before building the scheduler`

A silently wrong schedule (decaying to zero after one step, or never decaying) produces a
model that trains but underperforms, with nothing in the logs to explain it.

### Predictions are persisted, not just metrics

`alloybert evaluate` writes per-sample probabilities to
`reports/alloybert_predictions.csv`. Everything downstream — the benchmark table, the
contamination analysis, any future re-analysis — reads that file rather than requiring a
GPU re-run.

This exists because the original project saved only a confusion matrix, which made its
ROC-AUC, log-loss and Brier permanently unrecoverable. `tests/test_report.py` asserts that
re-scoring from the CSV reproduces the original metrics exactly.

## Extension points

**A new property (UTS, elongation, Young's modulus).** Point `target_column` at the new
column and set `num_labels` or `task_type`. No code change.

**A different encoder.** `create_model` names `roberta-base` in one place. Swapping in
SciBERT or MatBERT is a one-line change plus a tokenizer path in the config.

**A new baseline.** Add a `BaselineSpec` to the `BASELINES` dict in `baselines/shallow.py`.
It is picked up by `run_benchmark` and scored by the shared metric suite automatically.

**A new metric.** Add the function to `evaluation/metrics.py` and a field to
`ClassificationReport`. Every model — transformer and shallow alike — gains it at once,
which is the payoff for the single scoring path.

**A new serialisation style.** Add a verbosity level to `record_to_text`. The three existing
levels exist precisely so that the value of the injected domain knowledge is measurable
rather than assumed.

## Testing strategy

99 tests, none requiring a GPU.

| File | Covers |
|---|---|
| `test_config.py` | Defaults, validation, unknown-key rejection, YAML round-trip, every shipped config |
| `test_metrics.py` | Closed-form answers, tie handling, single-class inputs, numerical stability |
| `test_text.py` | Trace filtering, ordering, verbosity levels, missing columns, determinism |
| `test_report.py` | Figures are written, predictions round-trip, benchmark table is well-formed |
| `test_data_integrity.py` | Split sizes, schema, balance, and the pinned contamination figures |
| `test_datasets.py` | Masking, dtypes, padding — via a stub tokenizer, skipped without torch |

Two choices worth noting:

**A stub tokenizer.** `test_datasets.py` uses a deterministic `FakeTokenizer` rather than
downloading `roberta-base`. Dataset logic — masking, dtype selection, padding alignment —
is testable without network access or a 500MB download.

**Data integrity is a test, not a script.** The splits ship with the repository, so their
properties are asserted on every push. Silent data corruption is the failure mode that
invalidates a benchmark without anything looking broken.
