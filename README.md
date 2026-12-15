# User-Centric Clustering and Repeat Purchase Prediction

Customer-level repeat-purchase prediction on **UCI Online Retail II**: segment customers with
leakage-safe K-Means, then test whether behavioural features and cluster-derived features improve
a supervised repurchase classifier.

- **Wang Shiyu (Member A)** — data cleaning, observation/prediction windows, RFM + 20 behavioural features, splits
- **Ren Tianyi (Member B)** — traditional modelling: 54-configuration experiment matrix, CV, bootstrap, permutation, McNemar
- **Wang Meiyi (Member C)** — RFM K-Means segmentation, cluster features, PyTorch MLP ablations

📄 **Final two-page report:** [`docs/reports/final/Final_Project_Report.pdf`](docs/reports/final/Final_Project_Report.pdf)
— its figures are rebuilt from `outputs/` by `docs/reports/final/make_figs.py`, and
`tests/test_final_report.py` fails if the PDF drifts from the committed numbers.

## Dataset and protocol

| Item | Value |
|---|---|
| Source | [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), Chen (2012), DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), CC BY 4.0 |
| Cleaned transactions | 805,549 rows, 5,878 customers |
| Observation window | 2010-12-01 → 2011-06-01 (predictors only) |
| Prediction window | 2011-06-01 → 2011-12-10 (target only) |
| Modelling cohort | 2,718 customers active in the observation window |
| Splits | 1,902 train / 408 validation / 408 test, stratified, **zero customer overlap**, ≈71% positive |
| Leakage rules | imputer, scaler, K-Means, SMOTE and hyper-parameter search fitted on training data (or inside training folds) only; validation selects the configuration; test is evaluated once |

## Results

### Customer segmentation (Member C)

K-Means on log1p-transformed, standardised RFM, fitted on training customers only.
`K = 2` selected out of `K = 2…8` with a minimum 5% cluster-size rule (training silhouette 0.4432).

| Cluster | Customers | Observed repurchase rate |
|---|---|---|
| 0 (recent / frequent / higher spend) | 641 | 90.95% |
| 1 (lower activity) | 1,261 | 60.67% |

Descriptive association, not a causal effect. Cross-space ARI between RFM and behavioural clustering is 0.488.

### MLP feature ablations (Member C, test set, single run, seed 42)

| # | Feature set | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| 01 | RFM | 0.704 | 0.866 |
| 02 | RFM + 20 behavioural | 0.728 | 0.873 |
| 03 | RFM + cluster ID | 0.696 | 0.856 |
| 04 | RFM + centroid distances | 0.709 | 0.865 |
| 05 | RFM + behavioural + distances | **0.735** | **0.879** |

### Traditional models (Member B, 54 configurations)

6 feature sets × 3 learners (logistic regression, random forest, torch MLP) × 3 imbalance treatments
(none, class weighting, SMOTE inside training folds).

| Configuration | CV AUC | Validation AUC | Test AUC (95% CI) | Test F1 |
|---|---|---|---|---|
| RFM · LR · none | 0.738 | 0.737 | 0.702 (0.647–0.753) | 0.818 |
| RFM + 20 behavioural · LR · none | 0.747 | 0.738 | 0.726 (0.676–0.774) | 0.809 |
| + cluster distances · MLP · SMOTE (selected) | 0.730 | 0.761 | **0.7207** (0.6706–0.7700) | 0.694 |
| all-positive baseline | — | — | 0.500 | 0.831 |

> Because the positive rate is ≈71%, an all-positive classifier already reaches F1 ≈ 0.831.
> Read ROC-AUC and PR-AUC alongside balanced accuracy; F1 alone is not informative here.
> The selected validation AUC (0.761) drops to 0.721 on test, so the test figure is the estimate to quote.

## Repository layout

```
├── README.md
├── requirements.txt
├── data/
│   └── splits/                 # train_70 / val_15 / test_15 + SMOTE-scaled training copy
├── src/
│   ├── clustering/             # leakage-safe RFM K-Means + profiling (Member C)
│   ├── prediction/             # PyTorch MLP and the five ablations (Member C)
│   ├── evaluation/             # majority-class baseline (Member C)
│   └── modelling/              # 54-configuration experiment matrix (Member B)
├── outputs/
│   ├── clustering/             # cluster assignments, profiles, curves, report
│   ├── mlp/                    # per-ablation metrics, histories, predictions
│   └── modelling/              # CV/validation/test tables, figures, diagnostics
├── notebooks/
│   ├── 04_mlp_advanced_model.ipynb
│   └── legacy_synthetic_data/  # first-pass notebooks, superseded (kept for history)
├── scripts/
│   ├── 00_clean_raw.py         # raw workbook -> cleaned transactions (Member A)
│   ├── 01_build_real_data.py   # features, label, 70/15/15 splits (Member A)
│   ├── run_all.py              # one-command reproduction of the whole workflow
│   └── README.md
├── docs/
│   ├── CONTRIBUTING.md
│   ├── DATA_DICTIONARY.md
│   ├── Dataset_Provenance.md
│   ├── MEMBER_C_METHODS.md
│   ├── REPRODUCIBILITY.md
│   └── reports/
│       ├── final/              # the two-page submission: PDF, HTML source, figures
│       └── *.pdf               # progress reports and Member A's paragraph drafts
├── tests/
└── .gitignore
```

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt          # torch: CPU wheel is enough
pytest -q
```

Clustering (Member C):

```bash
python -m src.clustering.run_clustering --data-dir data/splits --output-dir outputs/clustering --mode rfm
```

MLP ablations (Member C) — consumes the clustered splits written above:

```bash
python -m src.prediction.mlp --data-dir outputs/clustering --output-dir outputs/mlp
```

Traditional experiment matrix (Member B):

```bash
python src/modelling/01_audit.py
python src/modelling/02_recluster.py
python src/modelling/03_experiment_matrix.py
```

Rebuilding the splits from the raw workbook is documented in `docs/Dataset_Provenance.md`
(`scripts/00_clean_raw.py`, then `scripts/01_build_real_data.py`).

### One command for the whole workflow

```bash
python scripts/run_all.py                  # clustering → MLP ablations → Member B matrix → pytest
python scripts/run_all.py --skip-modelling # skip the 54-configuration matrix
python scripts/run_all.py --only tests     # just re-check the committed artefacts
```

## Tests

`pytest -q` re-checks the committed artefacts against the numbers in this README and in the
third project report, without retraining anything:

| Test module | What it pins down |
|---|---|
| `tests/test_data_splits.py` | 1,902 / 408 / 408 customers, zero overlap, binary target, ≈71% positives, no missing model features |
| `tests/test_clustering_outputs.py` | `K = 2`, 641 / 1,261 customers, 90.95% / 60.67% repurchase rates, silhouette 0.4432, 5% cluster-size rule, leakage guards recorded in metadata |
| `tests/test_mlp_ablations.py` | five feature sets, the reported test ROC-AUC / PR-AUC per ablation, validation-selected threshold, probability outputs for all 408 test customers, best configuration = RFM + behaviour + distances |
| `tests/test_modelling_outputs.py` | 6 feature sets × 3 learners × 3 imbalance treatments = 54 configurations, the selected configuration (test AUC 0.7207, CI 0.6706–0.7700), the all-positive baseline |
| `tests/test_data_pipeline.py` | SMOTE training copy (2,696 × 24, balanced, label last), permutation-null mean 0.503, audit summary 0.747 / p = 0.010 |
| `tests/test_final_report.py` | the submitted PDF is exactly two pages, prints the repository link, keeps the five required sections and quotes numbers that trace back to `outputs/` |
| `tests/test_repository_consistency.py` | layout, documentation, legacy-notebook isolation, README numbers and run commands, dependency list |

## Environment used for the committed results

- Python 3.13.3, `torch` 2.15.0 (CPU), scikit-learn 1.8, pandas 3.0, numpy 2.2 — all seeds fixed at 42
- Clustering and the five MLP ablations are deterministic on CPU; `scripts/run_all.py`
  reproduces the committed `outputs/` files (verified 2026-12-14: identical `metrics.json`
  and `run_summary.json`, max |Δ| = 0.0 across the ablation table)

Contribution rules and the workflow for adding experiments are in `docs/CONTRIBUTING.md`.

## Notes

- `notebooks/legacy_synthetic_data/` holds the first-pass notebooks, which ran on an earlier
  synthetic dataset (AUC ≈ 0.5, three clusters). They are kept for history only and are **not**
  the source of any number in this README or in the third project report.
- Cluster features add a small, non-conclusive gain for prediction (≈ +0.005 CV AUC). Their main
  value is interpretable customer profiles for targeting, not a better classifier.
- Model outputs under `outputs/` are committed on purpose so the reported numbers can be inspected
  without re-running the pipeline.
