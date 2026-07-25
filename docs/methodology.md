# Methodology

Why each choice was made, and what the alternative would have cost.

## 1. Problem framing

The RAYS table gives yield strength as a continuous value in MPa. This project predicts a
**binary** high/low label instead, thresholded at the dataset median (391.62 MPa).

Regression is the more natural framing and the model supports it
(`task_type: regression`). Binary classification was chosen because it makes the
transformer-versus-tabular comparison legible: accuracy, F1 and ROC-AUC are directly
comparable across model families in a way that RMSE on differently-scaled targets is not.
The cost is real — thresholding discards magnitude, and an alloy at 392 MPa is treated as
identical to one at 1200 MPa.

The median rather than a fixed engineering threshold keeps the classes balanced within one
sample. With an imbalanced split, a 94% accuracy would be far less informative.

## 2. Text serialisation

Implemented in [`src/alloybert/data/text.py`](../src/alloybert/data/text.py). This is the
part of the pipeline that determines whether the whole premise works.

### Trace filtering

The source table encodes "element absent" as values around `1e-6` rather than exact zero —
an artefact of how the compositions were normalised. Serialising every column naively
produces fourteen clauses per alloy, twelve of which say a variant of "Rhenium at 0.0001
atomic percent". The two elements that actually define the alloy are buried.

`TRACE_THRESHOLD = 1e-4` drops them. The threshold sits two orders of magnitude above the
noise floor and well below any deliberate addition, and is exposed as a parameter so the
choice can be revisited. `tests/test_text.py` asserts both that the noise is filtered and
that a real 2% addition survives.

### Ordering

Surviving elements are named in descending order of abundance. Transformers are not
order-invariant, and a consistent, meaningful order gives the model a stable structure to
learn against. Column order — the alternative — is arbitrary with respect to the chemistry.

### Domain-fact injection

Each named element carries atomic number, atomic weight, Young's modulus, crystal structure
and melting point. This is the central bet of the approach: a composition vector cannot
express that tungsten melts at 3422 °C or that BCC and HCP structures deform by different
mechanisms, but a pretrained language model has seen text that does.

Values are conventional room-temperature figures from standard references, hand-curated in
`ELEMENT_FACTS`. They are *not* measurements from the source dataset — a limitation stated
in the README. Carbon's Young's modulus is stored as `None` and rendered as "varies by
allotrope" rather than assigned a fabricated number, since it depends entirely on allotrope.

### Verbosity levels

Three levels make the contribution of the injected knowledge measurable:

| Level | Output |
|---|---|
| `rich` | Full domain facts per element (default; used for all reported results) |
| `compact` | Element name and fraction only |
| `minimal` | `W composition: 0.9.` — the bare key-value form |

Comparing `rich` against `minimal` isolates what the domain facts are worth, separately
from what natural-language framing alone is worth. That ablation is on the roadmap.

## 3. Model

RoBERTa-base (125M parameters) with a dropout-and-linear head over the pooled `<s>`
representation.

**Why RoBERTa rather than a materials-specific model?** The premise under test is that
*general* pretraining on English carries useful latent chemistry. Starting from
MatBERT or SciBERT would confound that with domain-specific pretraining and make the
result harder to interpret.

**Why the pooler output rather than mean-pooled tokens?** RoBERTa's pooler is trained
during pretraining and gives a single sentence-level vector, which matches the task: one
alloy, one label. Mean pooling is a reasonable alternative and is untested here.

**Shared encoder, swappable head.** Classification and regression differ only in the head's
output dimension and the loss. This is what makes the optional masked-language-modelling
stage useful: `load_pretrained` transfers every overlapping tensor and drops the MLM head,
so an encoder adapted on unlabelled alloy descriptions can warm-start supervised training.

## 4. Training

| Choice | Value | Reasoning |
|---|---|---|
| Learning rate | `1e-5` | 3e-5 and above diverged on 568 samples |
| Batch size | 4 | Memory-bound at 512 tokens on the development hardware |
| Epochs | 20 | Validation loss plateaus well before this |
| Optimiser | AdamW | Decoupled weight decay, standard for transformer fine-tuning |
| Weight decay | 0.01, excluding biases and LayerNorm gains | Decaying those shrinks them toward zero with no regularising benefit |
| Schedule | Linear decay, no warmup | Warmup matters more at larger batch sizes |
| Gradient clipping | 1.0 | Cheap insurance against a single bad batch |
| Max length | 512 | `rich` descriptions of multi-element alloys approach this |

### Model selection on validation loss

Checkpoints are selected by **validation loss**, not validation accuracy.

With 82 validation alloys, one flipped prediction moves accuracy by 1.22 points. Selecting
on accuracy would mostly be sampling that noise. Loss is continuous and responds to
confidence changes that have not yet crossed the decision boundary, which makes it a far
lower-variance selection signal on a split this small.

### Reproducibility

`set_seed` pins Python's `random`, NumPy, Torch and `PYTHONHASHSEED`, and enables cuDNN
determinism (at some throughput cost — the right trade for a benchmark whose entire point
is comparability). `Trainer` writes the resolved config and full epoch history next to the
checkpoint, and the checkpoint embeds its own config.

Exact reproduction across hardware is still not guaranteed: MPS and CUDA differ in
floating-point reduction order, which is enough to flip a borderline prediction.

## 5. Baselines

Five shallow models in [`src/alloybert/baselines/shallow.py`](../src/alloybert/baselines/shallow.py) —
logistic regression, random forest, gradient boosting, RBF SVM and an MLP — plus a
majority-class floor.

**Feature parity is the point.** The baselines read the same 15 columns the descriptions are
generated from: 14 elemental fractions plus test temperature. Any gap between them and the
transformer is attributable to the *representation*, not to extra information. Giving the
baselines engineered features (mixing entropy, valence-electron concentration, atomic-size
mismatch) would likely narrow the gap considerably, and is a fair criticism of this design.

**Scalers are fit on the training split only.** Fitting on the full table leaks evaluation
statistics into training and inflates every downstream number. This is easy to get wrong
and impossible to detect from the results alone.

**The majority-class baseline is included** so the gains are honest. At 50.31% it
establishes what "no model at all" achieves.

## 6. Metrics

Written in pure NumPy rather than delegating to scikit-learn
([`src/alloybert/evaluation/metrics.py`](../src/alloybert/evaluation/metrics.py)):

1. The transformer and the shallow baselines then go through **byte-identical** scoring
   code, so no discrepancy can come from differing conventions.
2. The suite is **unit-testable without a deep-learning stack**, which is why CI's test
   matrix runs in seconds.
3. Edge cases are handled **explicitly** rather than inherited.

The edge cases, each with a test:

- **ROC-AUC with ties.** Computed by Mann-Whitney U with average ranks, so a tied pair
  counts as half a win. Verified against brute-force pair counting on 200 random samples.
- **ROC-AUC with one class present.** Returns `nan`. A naive implementation returns `0.5`,
  which reads as "no better than chance" when the truth is "undefined".
- **Log-loss with a confidently wrong prediction.** Probabilities clipped to `1e-15`, so
  the score is large but finite instead of `inf`.
- **Precision/recall/F1 with no positive predictions.** Returns `0.0`, not `nan`.

### Calibration

ROC-AUC and accuracy both ignore whether predicted probabilities mean anything. Materials
screening is a decision problem — a model that is 90% accurate but claims 99% confidence
sends the wrong candidates to the furnace — so **Brier score** and **expected calibration
error** are reported alongside, and `alloybert evaluate` writes a reliability diagram on
every run.

## 7. Interpretability

Two complementary attribution signals, combined with equal weight by default:

**Attention.** Last-layer attention from the pooled `<s>` position, averaged over heads.
Shows where the sentence-level representation draws from. Cheap, but attention weights are
a contested proxy for importance.

**Gradient saliency.** The L2 norm of `d(logit[predicted]) / d(embedding)` per token.
Gradients are taken with respect to `inputs_embeds` because token ids are discrete and
carry no gradient. Measures local sensitivity, which is a different question from where
attention flows.

Neither is sufficient alone; agreement between them is more informative than either. Both
are min-max normalised before combining, and special tokens are stripped so `<s>` does not
dominate the ranking.

## 8. Relationship to published AlloyBERT work

This repository is an **independent reimplementation and benchmark**, not a reproduction of
published results.

Shared with the published approach:
- Serialising alloy records into natural-language descriptions
- Fine-tuning a RoBERTa encoder on those descriptions
- Optional masked-language-modelling adaptation on unlabelled descriptions

Where it diverges:
- **Binary classification** at the median rather than regression on the continuous target
- **A head-to-head benchmark** against five shallow baselines under feature parity, which
  is the actual research question here
- **A pure-NumPy metric suite** with calibration metrics alongside discrimination
- **A data-quality audit** as a first-class output — the 46.6% contamination finding
  documented in [`results.md`](results.md)
- **Token attribution** combining attention and gradient saliency

The engineering — config system, training harness, metric suite, audit tooling, test suite
and CLI — is original to this repository.
