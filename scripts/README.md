# Data stage (Member A)

Builds the customer-level modelling table used by every downstream experiment:
cleaning → observation/prediction windows → RFM + 20 behavioural features → stratified 70/15/15 split.

## Commands

Run from the repository root, with the raw workbook in the current directory:

```bash
python scripts/00_clean_raw.py                        # online_retail_II.xlsx -> retail_clean.csv
python scripts/01_build_real_data.py --output-dir data/splits   # -> data/splits/*.csv
```

`01_build_real_data.py` reads `retail_clean.csv` from `--input-dir` (default: the current
directory) and writes into `--output-dir` (default: `data/splits`). Both scripts use a fixed
random seed. Standardisation and SMOTE are fitted on the training split only; validation and
test are never resampled or refitted.

## Outputs (`data/splits/`)

| File | Rows | Meaning |
|---|---|---|
| `train_70.csv` | 1,902 | Training customers (70%) |
| `val_15.csv` | 408 | Validation customers (15%), used to choose configurations |
| `test_15.csv` | 408 | Held-out customers (15%), evaluated once |
| `train_70_smote_scaled.csv` | 2,696 | Training set only: SMOTE-balanced, standardised — a derived artefact, **not** a split |

Columns: `CustomerID`, `Repurchase_Label`, the three RFM columns and 20 behavioural features.
In `train_70_smote_scaled.csv` the label is the **last** column and there is no customer ID —
select features and label **by column name, never by position**, and never feed this file to
K-Means or to any leakage-sensitive step.

## Key facts

- Observation window 2010-12-01 → 2011-06-01 (predictors only); prediction window
  2011-06-01 → 2011-12-10 (label only).
- 805,549 valid transactions from 5,878 customers; the prediction cohort is 2,718 customers
  active in the observation window.
- Stratified 70/15/15 split, zero customer overlap, zero missing values, zero duplicate IDs,
  repurchase rate ≈ 0.71 in every subset.

Dataset source, citation, cleaning rules and the verified numbers are in
[`docs/Dataset_Provenance.md`](../docs/Dataset_Provenance.md).
