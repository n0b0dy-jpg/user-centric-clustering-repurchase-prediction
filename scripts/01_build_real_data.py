"""
Member A - data pipeline on the real UCI Online Retail II dataset.
Observation window: 2010-12-01 .. 2011-06-01  -> RFM + behavioural features
Prediction window : 2011-06-01 .. 2011-12-10  -> repurchase label (0/1)
Split 70/15/15 stratified; scaler and SMOTE fitted on TRAIN only.
"""
import argparse, os
import pandas as pd, numpy as np, warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from imblearn.over_sampling import SMOTE
warnings.filterwarnings("ignore")

SEED = 42
OBS_START = pd.Timestamp("2010-12-01")
OBS_END = pd.Timestamp("2011-06-01")
PRED_END = pd.Timestamp("2011-12-10")

parser = argparse.ArgumentParser(description="Build features and the 70/15/15 split.")
parser.add_argument("--input-dir", default=".",
                    help="folder holding retail_clean.csv (default: current directory)")
parser.add_argument("--output-dir", default=os.path.join("data", "splits"),
                    help="folder for train_70 / val_15 / test_15 / SMOTE copy")
args = parser.parse_args()

SRC = os.path.join(args.input_dir, "retail_clean.csv")
OUT = args.output_dir
os.makedirs(OUT, exist_ok=True)

o = pd.read_csv(SRC, parse_dates=["InvoiceDate"])
obs = o[(o.InvoiceDate >= OBS_START) & (o.InvoiceDate < OBS_END)].copy()
pred = o[(o.InvoiceDate >= OBS_END) & (o.InvoiceDate <= PRED_END)].copy()

g = obs.groupby("CustomerID")
f = pd.DataFrame(index=g.size().index)
# --- base RFM ---
f["Recency"] = (OBS_END - g["InvoiceDate"].max()).dt.days
f["Frequency"] = g["Invoice"].nunique()
f["Monetary"] = g["Revenue"].sum()
f = f[(f.Frequency >= 1) & f.Monetary.notna()]

# --- invoice-level behaviour ---
inv = obs.groupby(["CustomerID", "Invoice"]).agg(
    amt=("Revenue", "sum"), qty=("Quantity", "sum"), lines=("StockCode", "nunique")
).reset_index()
ig = inv.groupby("CustomerID")
f["AvgOrderValue"] = ig["amt"].mean()
f["MonetaryStd"] = ig["amt"].std().fillna(0.0)
f["MaxOrderValue"] = ig["amt"].max()
f["MedianOrderValue"] = ig["amt"].median()
f["TotalQuantity"] = ig["qty"].sum()
f["AvgQuantity"] = ig["qty"].mean()
f["QtyStd"] = ig["qty"].std().fillna(0.0)
f["ProductsPerOrder"] = ig["lines"].mean()

# --- line-level behaviour ---
f["AvgUnitPrice"] = g["Price"].mean()
f["UnitPriceStd"] = g["Price"].std().fillna(0.0)
f["MaxUnitPrice"] = g["Price"].max()
f["UniqueProducts"] = g["StockCode"].nunique()
f["ActiveDays"] = g["InvoiceDate"].apply(lambda s: s.dt.normalize().nunique())
f["TenureDays"] = (OBS_END - g["InvoiceDate"].min()).dt.days
f["IsUK"] = g["Country"].apply(lambda s: (s == "United Kingdom").mean())

def avg_gap(s):
    d = s.dt.normalize().drop_duplicates().sort_values()
    v = d.diff().dt.days.dropna()
    return v.mean() if len(v) else 0.0
f["AvgDaysBetweenOrders"] = g["InvoiceDate"].apply(avg_gap).fillna(0.0)

recent = obs[obs.InvoiceDate >= OBS_END - pd.DateOffset(months=2)]
f["RecentOrders"] = recent.groupby("CustomerID")["Invoice"].nunique().reindex(f.index).fillna(0)
f["RecentMonetary"] = recent.groupby("CustomerID")["Revenue"].sum().reindex(f.index).fillna(0.0)
f["ActiveDayRatio"] = f["ActiveDays"] / f["TenureDays"].clip(lower=1)
q75 = inv["amt"].quantile(0.75)
f["HighValueOrders"] = inv[inv.amt > q75].groupby("CustomerID").size().reindex(f.index).fillna(0)

f["Repurchase_Label"] = f.index.isin(set(pred.CustomerID.unique())).astype(int)
f = f.reset_index().rename(columns={"index": "CustomerID"})
f = f.replace([np.inf, -np.inf], np.nan).fillna(0.0)

RFM = ["Recency", "Frequency", "Monetary"]
NEW = [c for c in f.columns if c not in ["CustomerID"] + RFM + ["Repurchase_Label"]]
LABEL = "Repurchase_Label"
# put columns in a stable order: ID, RFM, label, then new features
f = f[["CustomerID"] + RFM + [LABEL] + NEW]

idx = np.arange(len(f))
y = f[LABEL]
tr_i, tmp_i = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
va_i, te_i = train_test_split(tmp_i, test_size=0.50, stratify=y.iloc[tmp_i], random_state=SEED)
train = f.iloc[tr_i].reset_index(drop=True)
val = f.iloc[va_i].reset_index(drop=True)
test = f.iloc[te_i].reset_index(drop=True)

for name, df in [("train_70", train), ("val_15", val), ("test_15", test)]:
    df.to_csv(os.path.join(OUT, name + ".csv"), index=False)

# scaler + SMOTE on TRAIN ONLY
scaler = StandardScaler().fit(train[RFM + NEW])
tr_scaled = train.copy()
tr_scaled[RFM + NEW] = scaler.transform(train[RFM + NEW])
k = max(1, min(5, int(min(train[LABEL].sum(), len(train) - train[LABEL].sum())) - 1))
Xr, yr = SMOTE(random_state=SEED, k_neighbors=k).fit_resample(tr_scaled[RFM + NEW], tr_scaled[LABEL])
smote = pd.DataFrame(Xr, columns=RFM + NEW)
smote[LABEL] = yr
smote.to_csv(os.path.join(OUT, "train_70_smote_scaled.csv"), index=False)

# ---- evidence ----
print("=== produced files ===")
for n in ["train_70.csv", "val_15.csv", "test_15.csv", "train_70_smote_scaled.csv"]:
    print(" ", n)
print()
print("=== split statistics ===")
for name, df in [("train", train), ("val", val), ("test", test)]:
    print(f"{name:6s} rows={len(df):5d}  pos_rate={df[LABEL].mean():.4f}  features={len(RFM)+len(NEW)}")
print()
ids = [set(train.CustomerID), set(val.CustomerID), set(test.CustomerID)]
print("overlap train/val:", len(ids[0] & ids[1]), "| train/test:", len(ids[0] & ids[2]), "| val/test:", len(ids[1] & ids[2]))
print("missing values:", int(f.isna().sum().sum()), "| duplicate IDs:", int(f.CustomerID.duplicated().sum()))
print()
print("=== label-feature correlation (train) ===")
for c in RFM + NEW:
    print(f"{c:24s} r={np.corrcoef(train[c], train[LABEL])[0,1]:+.4f}")
print()
print("=== baseline check (validation, leakage-safe) ===")
sc = StandardScaler().fit(train[RFM])
m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc.transform(train[RFM]), train[LABEL])
p = m.predict_proba(sc.transform(val[RFM]))[:, 1]
print(f"RFM only   val AUC={roc_auc_score(val[LABEL],p):.3f}  F1={f1_score(val[LABEL],m.predict(sc.transform(val[RFM]))):.3f}")
sc2 = StandardScaler().fit(train[RFM + NEW])
m2 = LogisticRegression(max_iter=1000, class_weight="balanced").fit(sc2.transform(train[RFM + NEW]), train[LABEL])
p2 = m2.predict_proba(sc2.transform(val[RFM + NEW]))[:, 1]
print(f"RFM+{len(NEW)}new val AUC={roc_auc_score(val[LABEL],p2):.3f}  F1={f1_score(val[LABEL],m2.predict(sc2.transform(val[RFM + NEW]))):.3f}")
print()
print(f"SMOTE: {len(train)} -> {len(smote)} rows, pos_rate {train[LABEL].mean():.3f} -> {smote[LABEL].mean():.3f}")
print("new feature count:", len(NEW), "| new features:", NEW)
