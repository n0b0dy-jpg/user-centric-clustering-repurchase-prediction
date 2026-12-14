"""Leakage-safe K-Means utilities for customer segmentation."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ID_COL = "CustomerID"
LABEL_COL = "Repurchase_Label"
RFM_FEATURES = ["Recency", "Frequency", "Monetary"]

@dataclass
class ClusteringArtifacts:
    feature_cols: list[str]
    scaler: StandardScaler
    model: KMeans
    selected_k: int
    selection_table: pd.DataFrame
    log1p_features: bool = False

def get_feature_columns(df: pd.DataFrame, mode: str = "rfm") -> list[str]:
    excluded = {ID_COL, LABEL_COL, "Cluster_ID"}
    numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c not in excluded]
    if mode == "rfm":
        missing = [c for c in RFM_FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required RFM columns: {missing}")
        return RFM_FEATURES.copy()
    if mode == "extended":
        return numeric
    raise ValueError("mode must be 'rfm' or 'extended'")

def select_k(X: np.ndarray, k_values=range(2, 9), random_state: int = 42,
             silhouette_sample_size: int = 1500, min_cluster_share: float = 0.05) -> pd.DataFrame:
    rows = []
    for k in k_values:
        if k >= len(X):
            continue
        model = KMeans(n_clusters=k, random_state=random_state, n_init=30)
        labels = model.fit_predict(X)
        # Silhouette can be expensive; sample deterministically for larger data.
        sample_size = min(silhouette_sample_size, len(X))
        sil = silhouette_score(X, labels, sample_size=sample_size,
                               random_state=random_state) if len(np.unique(labels)) > 1 else np.nan
        shares = np.bincount(labels) / len(labels)
        rows.append({"k": k, "inertia": float(model.inertia_), "silhouette": float(sil),
                     "min_cluster_share": float(shares.min()),
                     "meets_min_cluster_share": bool(shares.min() >= min_cluster_share)})
    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Could not evaluate any candidate k.")
    return result

def fit_clustering(train: pd.DataFrame, mode: str = "rfm", k_min: int = 2,
                   k_max: int = 8, fixed_k: int | None = None,
                   random_state: int = 42) -> ClusteringArtifacts:
    feature_cols = get_feature_columns(train, mode)
    X_train = train[feature_cols].replace([np.inf, -np.inf], np.nan)
    if X_train.isna().any().any():
        bad = X_train.columns[X_train.isna().any()].tolist()
        raise ValueError(f"Missing/non-finite values in clustering features: {bad}")

    log1p_features = (mode == "rfm")
    if log1p_features:
        if (X_train < 0).any().any():
            raise ValueError("RFM log1p transform requires non-negative features.")
        X_train = np.log1p(X_train)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)  # fit on train only
    table = select_k(X_scaled, range(k_min, k_max + 1), random_state=random_state)
    eligible = table[table["meets_min_cluster_share"]]
    if fixed_k is None and eligible.empty:
        raise ValueError("No candidate K satisfies the 5% minimum cluster-size guard.")
    selected_k = int(fixed_k if fixed_k is not None else
                     eligible.loc[eligible["silhouette"].idxmax(), "k"])
    model = KMeans(n_clusters=selected_k, random_state=random_state, n_init=30)
    model.fit(X_scaled)
    return ClusteringArtifacts(feature_cols, scaler, model, selected_k, table, log1p_features)

def attach_cluster_features(df: pd.DataFrame, artifacts: ClusteringArtifacts) -> pd.DataFrame:
    """Assign clusters and distances using train-fitted scaler/centroids."""
    X = df[artifacts.feature_cols].replace([np.inf, -np.inf], np.nan)
    if X.isna().any().any():
        raise ValueError("Validation/test clustering features contain missing/non-finite values.")
    if artifacts.log1p_features:
        if (X < 0).any().any():
            raise ValueError("RFM log1p transform requires non-negative features.")
        X = np.log1p(X)
    X_scaled = artifacts.scaler.transform(X)
    labels = artifacts.model.predict(X_scaled)
    distances = artifacts.model.transform(X_scaled)
    result = df.copy()
    result["Cluster_ID"] = labels.astype(int)
    for i in range(artifacts.selected_k):
        result[f"Cluster_Distance_{i}"] = distances[:, i]
    result["Cluster_Distance_Min"] = distances.min(axis=1)
    return result

def save_artifacts(artifacts: ClusteringArtifacts, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"scaler": artifacts.scaler, "model": artifacts.model,
         "feature_cols": artifacts.feature_cols, "selected_k": artifacts.selected_k,
         "log1p_features": artifacts.log1p_features},
        output / "kmeans_pipeline.joblib"
    )
    artifacts.selection_table.to_csv(output / "k_selection_metrics.csv", index=False)
    metadata = {
        "feature_cols": artifacts.feature_cols,
        "selected_k": artifacts.selected_k,
        "random_state": int(artifacts.model.random_state),
        "fit_scope": "train split only",
        "feature_transform": "log1p" if artifacts.log1p_features else "none",
        "minimum_cluster_share_guard": 0.05,
        "label_excluded": True,
        "customer_id_excluded": True
    }
    (output / "clustering_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
