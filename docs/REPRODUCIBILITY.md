# Reproducibility

## Source dataset

The project uses the UCI Online Retail II dataset:
<https://archive.ics.uci.edu/dataset/502/online+retail+ii>

Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository.
<https://doi.org/10.24432/C5CG6D> — CC BY 4.0.

## Split definition

The model inputs are customer-level train/validation/test CSVs produced by Member A's
pipeline and committed under `data/splits/`.

- Observation window: 2010-12-01 → 2011-06-01 (predictors only)
- Prediction window: 2011-06-01 → 2011-12-10 (target only)
- Population: customers with at least one purchase in the observation window
- Split: 70 / 15 / 15, stratified, **zero customer overlap**
- Sizes: 1,902 / 408 / 408 customers; positive rate 0.7087 / 0.7083 / 0.7108

The cleaned transaction file contains 5,878 customers, more than the 2,718 in the
prediction cohort, because the cohort is restricted to customers active in the
observation window.

## Environment

| Item | Value used for the committed results |
|---|---|
| Python | 3.13.3 |
| torch | 2.15.0+cpu |
| scikit-learn | 1.8 |
| pandas / numpy | 3.0 / 2.2 |
| seeds | 42 everywhere (`SEED`, `torch.manual_seed`, K-Means `random_state`) |

Install with `pip install -r requirements.txt` (the default PyPI torch wheel is fine;
CPU-only is enough for these models).

## Rebuild from the raw workbook

1. Download `online_retail_II.xlsx` and put it in the repository root, then run
   `python scripts/00_clean_raw.py`, then `python scripts/01_build_real_data.py`.
2. The scripts write `train_70.csv`, `val_15.csv`, `test_15.csv` straight into
   `data/splits/`, plus the SMOTE-scaled training copy used by Member B — see
   `docs/Dataset_Provenance.md` for the exact rules. Never feed the SMOTE-expanded CSV to
   K-Means.

## Re-run the whole workflow

```bash
pip install -r requirements.txt
python scripts/run_all.py                 # clustering → MLP → Member B matrix → pytest
python scripts/run_all.py --skip-modelling
```

Individual steps:

```bash
python -m src.clustering.run_clustering --data-dir data/splits --output-dir outputs/clustering --mode rfm
python -m src.prediction.mlp --data-dir outputs/clustering --output-dir outputs/mlp
python src/modelling/01_audit.py
python src/modelling/02_recluster.py
python src/modelling/03_experiment_matrix.py
pytest -q
```

## Expected artefacts

| Step | Output | Headline values |
|---|---|---|
| clustering | `outputs/clustering/` | K = 2; 641 / 1,261 customers; silhouette 0.4432; repurchase 90.95% / 60.67% |
| MLP ablation | `outputs/mlp/` | test ROC-AUC 0.704 / 0.728 / 0.696 / 0.709 / 0.735 |
| Member B matrix | `outputs/modelling/` | 54 configurations; selected test AUC 0.7207 (CI 0.6706–0.7700) |

`pytest -q` checks every one of those numbers against the committed files, so a
successful run is evidence that the repository and the report still agree.

## Verification log

**2026-12-14** — full re-run on a clean clone (Python 3.13, torch 2.15 CPU):

- clustering reproduced `selected_k = 2`, 641 / 1,261, 90.95% / 60.67%, silhouette
  0.4432 byte-for-byte in `run_summary.json`
- all five MLP ablations reproduced `metrics.json` exactly (no key differs; ablation
  table identical, max |Δ| = 0.0)
- Member B's audit and re-clustering reproduced their committed tables; the
  54-configuration matrix was re-run from the same splits
- `pytest -q` → 39 passed

**2026-12-14 (later)** — Member A's delivery was merged: the data scripts now live in
`scripts/` and write into `data/splits/` (their hard-coded `C:\Users\Lenovo\...` output path
was removed in favour of `--input-dir` / `--output-dir`), and
`data/splits/train_70_smote_scaled.csv` was added. Re-running the scaler + SMOTE step from
the committed `train_70.csv` reproduces that file exactly: 2,696 × 24, 50/50 label balance,
max |Δ| = 5e-15 over 23 numeric columns.

The two upstream steps (`00_clean_raw.py`, `01_build_real_data.py`) were **not** re-executed
here because the 43.5 MB `online_retail_II.xlsx` is not committed; the committed splits are
the inputs every other check starts from. Test suite after the merge: **45 passed**.

## Provenance cautions

- `AvgDaysBetweenOrders` is computed from distinct active purchase dates, not
  invoice-to-invoice intervals.
- `Monetary` is the sum of positive sales lines after the supplied cleaning; do not
  describe it as revenue net of returns.
- Cluster features improve predictive ranking only marginally (≈ +0.005 CV AUC); their
  main contribution is interpretable customer profiles.
