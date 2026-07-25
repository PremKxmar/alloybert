# Notebooks

Exploratory work that preceded the packaged pipeline. Kept for provenance — the numbers
they produced are the baseline figures reported in
[`../docs/results.md`](../docs/results.md).

| Notebook | What it does |
|---|---|
| `01_random_forest_baseline.ipynb` | Derives the binary label at the median YS, builds the numeric feature table, fits a random forest |
| `02_mlp_baseline.ipynb` | Keras MLP with dropout, full metric readout including ROC-AUC, log-loss and Brier |

## These are not the source of truth

The packaged equivalents in [`../src/alloybert/baselines/`](../src/alloybert/baselines/) are
what you should run:

```bash
alloybert benchmark --data data/raw/ys_clean.csv
```

The packaged version differs in ways that matter:

- It scores every model through the **same** pure-NumPy metric suite, so the transformer
  and the baselines cannot diverge on metric conventions.
- It fits scalers on the **training split only**. The notebooks are less careful about this.
- It adds a **majority-class floor**, so the reported gains are honest.
- It is **tested and linted** in CI.

The notebooks are retained because they document how the baselines were arrived at, not
because they should be rerun.
