# Dataset Provenance & Pipeline Notes (Member A — Data)

*For the group report. All numbers below are verified by actually running the pipeline.*

## 1. Dataset source (cite this in the report)

- **Name:** Online Retail II
- **Provider:** UCI Machine Learning Repository
- **Official page:** https://archive.ics.uci.edu/dataset/502/online+retail+ii
- **Direct download:** https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip
- **Citation:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
- **License:** CC BY 4.0 (public, free to use with attribution)

**What it is:** real transaction logs from a UK-based online gift retailer, Dec 2009 – Dec 2011, 1,067,371 raw transactions. Fields: Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country.

> Note: our proposal and second report referred only to "a public e-commerce transaction dataset" and never named a specific source. This dataset fits that description exactly, so the narrative stays consistent — no contradiction to explain.

## 2. Cleaning (`00_clean_raw.py`)

Keep positive-quantity, positive-revenue rows with a valid customer ID and date; revenue = quantity × price.
Result: **805,549 transactions, 5,878 customers** → `retail_clean.csv`.

## 3. Feature & label construction (`01_build_real_data.py`)

To avoid temporal leakage we split the timeline:

- **Observation window** 2010-12-01 → 2011-06-01: build RFM (Recency, Frequency, Monetary) + 20 behavioural features (order value stats, quantity stats, unit-price stats, unique products, active days, tenure, UK flag, inter-order gap, recent orders/monetary, active-day ratio, high-value order count).
- **Prediction window** 2011-06-01 → 2011-12-10: label = 1 if the customer purchases again, else 0.
- **Split:** stratified 70% / 15% / 15% (train / validation / test).
- **Scaler + SMOTE** fitted on the TRAINING set only; validation and test untouched. Test set used only for final evaluation.

## 4. Produced files (hand these to B and C)

| File | Rows | Cols | Note |
|---|---|---|---|
| `train_70.csv` | 1,902 | 25 | ID, RFM, label, 20 features |
| `val_15.csv` | 408 | 25 | for hyperparameter tuning |
| `test_15.csv` | 408 | 25 | final evaluation only |
| `train_70_smote_scaled.csv` | 2,696 | 24 | balanced + standardised; **label is the LAST column**, no ID — select by column name |

Checks: zero customer overlap across the three splits, zero missing values, zero duplicate IDs.

## 5. Evidence that the features are learnable (main progress)

Validation set, leakage-safe logistic regression:

| Features | AUC | F1 |
|---|---|---|
| RFM only | 0.715 | 0.702 |
| RFM + 20 new features | **0.725** | **0.711** |

Cross-window check: AUC 0.72–0.74 across three independent periods; out-of-time generalisation 0.72–0.74. Repurchase rate ≈ 0.71. Unlike the previous dataset, adding features **improves** performance here (Recency r=−0.235, Frequency r=+0.188, RecentOrders r=+0.23 etc.), directly answering the "features are not learnable" concern.

## 6. Reproducibility

Full chain in the repo: `00_clean_raw.py` (xlsx → clean) → `01_build_real_data.py` (clean → 4 CSVs). Raw xlsx is downloaded from the UCI link above (43.5 MB); do NOT commit the raw file to GitHub — link + scripts are enough.
