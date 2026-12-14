# Contributing

## Roles and ownership

| Area | Owner | Paths |
|---|---|---|
| Data cleaning, windows, RFM + behavioural features, splits | Member A | `scripts/00_clean_raw.py`, `scripts/01_build_real_data.py`, `data/splits/`, `docs/Dataset_Provenance.md`, `docs/DATA_DICTIONARY.md` |
| Traditional modelling, CV, statistical diagnostics | Member B | `src/modelling/`, `outputs/modelling/` |
| RFM clustering, cluster features, PyTorch MLP | Member C | `src/clustering/`, `src/prediction/`, `src/evaluation/`, `outputs/clustering/`, `outputs/mlp/` |

Do not overwrite another member's module. If a change touches shared inputs
(`data/splits/`, the target definition, the observation/prediction windows), open an
issue first — every committed number depends on them.

## Ground rules

1. **No leakage.** Scaler, imputer, K-Means, SMOTE and hyper-parameter search are fitted
   on the training split (or inside training folds) only. Validation chooses the
   configuration; the test split is evaluated once.
2. **Committed outputs are evidence.** Files under `outputs/` back the numbers in
   `README.md` and in the third project report. Regenerating them is fine; silently
   editing them is not.
3. **Keep the split sizes stable** — 1,902 / 408 / 408 customers, zero overlap.
4. The notebooks in `notebooks/legacy_synthetic_data/` ran on the earlier synthetic
   dataset that turned out to carry no usable signal (AUC ≈ 0.5). They stay for history
   and must not be used to justify any result.

## Workflow

```bash
pip install -r requirements.txt
pytest -q                      # fast: checks committed artefacts against the report
python scripts/run_all.py      # full pipeline, re-runs models then the tests
```

`scripts/run_all.py --skip-modelling` skips Member B's 54-configuration matrix when you
only touched clustering or the MLP code.

## Adding an experiment

- Put reusable logic in `src/<area>/`, not in a notebook.
- Write outputs into the matching `outputs/<area>/` folder, with a machine-readable
  summary (`metrics.json`, `*.csv`) next to any figure.
- Extend the tests in `tests/` so the new artefact and its headline number are checked.
- Update `README.md` if the result changes a number quoted there.

## Commit messages

```
feat: add ...     # new code or outputs
fix: correct ...  # bug fix
test: cover ...   # tests only
docs: update ...  # README / docs
chore: tidy ...   # paths, dependencies, cleanup
```
