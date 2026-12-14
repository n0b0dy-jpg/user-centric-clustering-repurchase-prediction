"""
common.py — 共享工具（基于 A 的新数据集：UCI Online Retail II 客户级表）

职责：数据加载与校验、特征集、指标与统计检验、交叉验证执行器、模型管线。
协议：scaler / SMOTE / 超参 / KMeans 全部只在训练集（或训练折）上 fit。
"""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    f1_score, roc_auc_score, accuracy_score,
    precision_score, recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

warnings.filterwarnings("ignore")

SEED = 42
TARGET = "Repurchase_Label"
ID = "CustomerID"
RFM = ["Recency", "Frequency", "Monetary"]

# A 的 20 个行为特征（顺序与 CSV 一致）
BEHAV = [
    "AvgOrderValue", "MonetaryStd", "MaxOrderValue", "MedianOrderValue",
    "TotalQuantity", "AvgQuantity", "QtyStd", "ProductsPerOrder",
    "AvgUnitPrice", "UnitPriceStd", "MaxUnitPrice", "UniqueProducts",
    "ActiveDays", "TenureDays", "IsUK", "AvgDaysBetweenOrders",
    "RecentOrders", "RecentMonetary", "ActiveDayRatio", "HighValueOrders",
]

SPLITS = ["train", "val", "test"]
FILES = {"train": "train_70.csv", "val": "val_15.csv", "test": "test_15.csv"}


# ------------------------------------------------------------------ 数据
def find_data_dir(start: Path | None = None) -> Path:
    here = Path(start or Path.cwd()).resolve()
    for cand in [here, here / "data" / "splits", here.parent,
                 here.parent / "data" / "splits", here.parent.parent,
                 here.parent.parent / "data" / "splits",
                 here.parent.parent / "新", here / "新"]:
        if (cand / FILES["train"]).exists():
            return cand
    raise FileNotFoundError(
        "找不到 train_70.csv。把本文件夹放在 新/ 下，或让三个 CSV 与脚本同目录。"
    )


def load_splits(data_dir: Path | None = None, verbose: bool = True) -> dict[str, pd.DataFrame]:
    """读取三个划分并做完整性校验。CustomerID 在不同文件里可能是 13652.0 这种浮点写法。"""
    data_dir = Path(data_dir) if data_dir else find_data_dir()
    out: dict[str, pd.DataFrame] = {}

    for name in SPLITS:
        path = data_dir / FILES[name]
        df = pd.read_csv(path, encoding="utf-8-sig")
        df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]

        need = [ID, *RFM, TARGET, *BEHAV]
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise ValueError(f"{path.name} 缺少列: {missing}")

        df[ID] = pd.to_numeric(df[ID], errors="coerce")
        if df[ID].isna().any():
            raise ValueError(f"{path.name} 存在非法 CustomerID")
        df[ID] = df[ID].round().astype("int64")

        for c in [*RFM, TARGET, *BEHAV]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if df[[*RFM, TARGET, *BEHAV]].isna().any().any():
            raise ValueError(f"{path.name} 存在缺失值")
        if df[ID].duplicated().any():
            raise ValueError(f"{path.name} 存在重复 CustomerID")

        out[name] = df

    ids = {n: set(out[n][ID]) for n in SPLITS}
    overlap = (len(ids["train"] & ids["val"]), len(ids["train"] & ids["test"]),
               len(ids["val"] & ids["test"]))
    if any(overlap):
        raise ValueError(f"检测到跨划分客户重叠（train/val, train/test, val/test）= {overlap}")

    if verbose:
        print(f"数据目录: {data_dir}")
        for n in SPLITS:
            df = out[n]
            print(f"  {n:5s} rows={len(df):5d}  pos_rate={df[TARGET].mean():.4f}  cols={df.shape[1]}")
        print("  校验通过：无缺失、ID 唯一、三个划分无客户重叠")
    return out


# ------------------------------------------------------------------ 特征集
def build_feature_sets(merged: pd.DataFrame, cluster_spaces: list[str]) -> dict[str, list[str]]:
    """RFM / 全特征 / 各聚类空间的 one-hot 与质心距离。"""
    fs = {"RFM": list(RFM), "RFM+BEHAV": RFM + BEHAV}
    for space in cluster_spaces:
        onehot = [c for c in merged.columns if f"{space}_cl_cluster_onehot_" in c]
        dist = [c for c in merged.columns if f"{space}_cl_dist_" in c]
        if onehot:
            fs[f"+CL_{space.upper()}_ONEHOT"] = RFM + BEHAV + onehot
        if dist:
            fs[f"+CL_{space.upper()}_DIST"] = RFM + BEHAV + dist
    return fs


# ------------------------------------------------------------------ 指标
def scores(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    return {
        "F1": f1_score(y_true, pred, zero_division=0),
        "AUC": roc_auc_score(y_true, proba),
        "Acc": accuracy_score(y_true, pred),
        "Prec": precision_score(y_true, pred, zero_division=0),
        "Rec": recall_score(y_true, pred, zero_division=0),
    }


def bootstrap_ci(y_true, proba, threshold: float = 0.5,
                 n_boot: int = 1000, seed: int = SEED, metric: str = "F1") -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        if metric == "F1":
            vals.append(f1_score(y_true[idx], (proba[idx] >= threshold).astype(int), zero_division=0))
        elif metric == "AUC":
            vals.append(roc_auc_score(y_true[idx], proba[idx]))
        else:
            vals.append(accuracy_score(y_true[idx], (proba[idx] >= threshold).astype(int)))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar(y_true, pred_a, pred_b) -> dict:
    y_true = np.asarray(y_true).astype(int)
    a, b = np.asarray(pred_a).astype(int), np.asarray(pred_b).astype(int)
    ok_a, ok_b = a == y_true, b == y_true
    n01 = int(np.sum(ok_a & ~ok_b))
    n10 = int(np.sum(~ok_a & ok_b))
    if n01 + n10 == 0:
        return {"n01": n01, "n10": n10, "p_value": 1.0}
    from scipy.stats import binomtest
    return {"n01": n01, "n10": n10,
            "p_value": float(binomtest(n01, n01 + n10, 0.5, alternative="two-sided").pvalue)}


def best_threshold(y_true, proba, metric: str = "F1", lo: float = 0.05, hi: float = 0.95):
    grid = np.linspace(lo, hi, 91)
    best_t, best_v = 0.5, -1.0
    for t in grid:
        v = scores(y_true, proba, threshold=t)[metric]
        if v > best_v:
            best_t, best_v = float(t), v
    return best_t, best_v


# ------------------------------------------------------------------ 预处理与管线
class SignedLog1p(TransformerMixin, BaseEstimator):
    """符号保持的 log1p：处理 Monetary / 金额 / 数量类长尾特征；无 fit 参数，不产生泄漏。"""

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.sign(X) * np.log1p(np.abs(X))


def build_pipeline(kind: str, params: dict | None = None, imbalance: str = "none",
                   seed: int = SEED, prep: str = "log", scaler: str = "standard"):
    """
    kind: 'lr' | 'rf' | 'mlp'
    imbalance: 'none' | 'class_weight' | 'smote'
    prep: 'log'（符号 log1p + 标准化）| 'raw'（只标准化）
    """
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE
    from sklearn.preprocessing import StandardScaler, QuantileTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    params = dict(params or {})
    steps = []
    if prep == "log":
        steps.append(("log", SignedLog1p()))
    if scaler == "quantile":
        steps.append(("scaler", QuantileTransformer(output_distribution="normal",
                                                    n_quantiles=100, random_state=seed)))
    else:
        steps.append(("scaler", StandardScaler()))
    if imbalance == "smote":
        steps.append(("smote", SMOTE(random_state=seed, k_neighbors=5)))

    cw = "balanced" if imbalance == "class_weight" else None

    if kind == "lr":
        clf = LogisticRegression(max_iter=3000, random_state=seed, class_weight=cw, **params)
    elif kind == "rf":
        base = dict(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed)
        base.update(params)
        clf = RandomForestClassifier(class_weight=cw, **base)
    elif kind == "mlp":
        from mlp_torch import TorchMLP
        clf = TorchMLP(seed=seed, use_pos_weight=(imbalance == "class_weight"), **params)
    else:
        raise ValueError(f"未知模型: {kind}")

    return ImbPipeline(steps + [("clf", clf)])


def cv_evaluate(kind: str, params: dict | None, imbalance: str,
                X: pd.DataFrame, y: pd.Series, n_splits: int = 5, n_repeats: int = 2,
                seed: int = SEED, prep: str = "log", scaler: str = "standard") -> pd.DataFrame:
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        pipe = build_pipeline(kind, params, imbalance, seed=seed + i, prep=prep, scaler=scaler)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        proba = pipe.predict_proba(X.iloc[te])[:, 1]
        row = scores(y.iloc[te].values, proba)
        row["fold"] = i
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_cv(fold_df: pd.DataFrame) -> dict[str, float]:
    return {"F1_mean": fold_df["F1"].mean(), "F1_std": fold_df["F1"].std(),
            "AUC_mean": fold_df["AUC"].mean(), "AUC_std": fold_df["AUC"].std(),
            "Acc_mean": fold_df["Acc"].mean()}


# ------------------------------------------------------------------ 输出
def output_dir(sub: str = "") -> Path:
    """Results directory inside the repository (``outputs/modelling``), not next to the code."""
    here = Path(globals().get("__file__", Path.cwd())).resolve().parent
    root = next((p for p in [here, here.parent, here.parent.parent]
                 if (p / "outputs").is_dir() and (p / "src").is_dir()), here)
    out = root / "outputs" / "modelling" / sub
    out.mkdir(parents=True, exist_ok=True)
    return out


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.bbox"] = "tight"
    return plt


def md_table(df: pd.DataFrame, digits: int = 4) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)
