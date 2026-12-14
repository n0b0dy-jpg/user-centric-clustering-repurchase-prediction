"""Cluster profiles and plots. Profiles use original feature units."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def build_cluster_profile(train_clustered: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    agg = train_clustered.groupby("Cluster_ID")[feature_cols].mean()
    agg.insert(0, "Customer_Count", train_clustered.groupby("Cluster_ID").size())
    if "Repurchase_Label" in train_clustered.columns:
        agg["Repurchase_Rate"] = train_clustered.groupby("Cluster_ID")["Repurchase_Label"].mean()
    return agg.reset_index()

def make_plots(selection: pd.DataFrame, train_clustered: pd.DataFrame,
               feature_cols: list[str], output_dir: str | Path, random_state: int = 42):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Elbow and silhouette curves
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(selection["k"], selection["inertia"], marker="o", label="Inertia")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia")
    ax1.set_title("K-Means Elbow Curve")
    ax1.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "elbow_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(selection["k"], selection["silhouette"], marker="o")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Silhouette Score by K")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / "silhouette_curve.png", dpi=180)
    plt.close(fig)

    # PCA is for visualization only; it does not determine the K-Means fit.
    X = train_clustered[feature_cols].to_numpy()
    from sklearn.preprocessing import StandardScaler
    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=train_clustered["Cluster_ID"],
                    cmap="tab10", s=16, alpha=.7)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Customer Segments (PCA projection; train split)")
    fig.colorbar(sc, ax=ax, label="Cluster ID")
    fig.tight_layout()
    fig.savefig(out / "cluster_pca_train.png", dpi=180)
    plt.close(fig)

    # Standardized cluster means heatmap, for comparing profiles across scales.
    means = train_clustered.groupby("Cluster_ID")[feature_cols].mean()
    z = (means - means.mean(axis=0)) / means.std(axis=0).replace(0, 1)
    fig, ax = plt.subplots(figsize=(max(9, len(feature_cols)*.45), 5))
    im = ax.imshow(z.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-2.5, vmax=2.5)
    ax.set_yticks(range(len(z.index)), [f"Cluster {i}" for i in z.index])
    ax.set_xticks(range(len(feature_cols)), feature_cols, rotation=75, ha="right", fontsize=8)
    ax.set_title("Cluster Profile Heatmap (standardized mean)")
    fig.colorbar(im, ax=ax, label="Relative feature level (z-score)")
    fig.tight_layout()
    fig.savefig(out / "cluster_profile_heatmap.png", dpi=180)
    plt.close(fig)
