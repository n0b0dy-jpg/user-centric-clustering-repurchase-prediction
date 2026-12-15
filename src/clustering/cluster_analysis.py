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
               feature_cols: list[str], output_dir: str | Path, random_state: int = 42,
               artifacts=None):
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
    # Project the SAME log1p + standardised space the K-Means model was fitted on,
    # otherwise raw Monetary outliers dominate PC1 and squash the plot.
    from sklearn.preprocessing import StandardScaler
    if artifacts is not None:
        raw = train_clustered[feature_cols]
        X = artifacts.scaler.transform(np.log1p(raw) if artifacts.log1p_features else raw)
    else:
        X = StandardScaler().fit_transform(train_clustered[feature_cols])
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X)
    labels = train_clustered["Cluster_ID"].to_numpy()
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(7, 5))
    for cid in sorted(np.unique(labels)):
        mask = labels == cid
        share = 100 * mask.mean()
        rate = 100 * train_clustered.loc[mask, "Repurchase_Label"].mean()
        ax.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=.6,
                   color=cmap(int(cid) % 10),
                   label=f"Cluster {cid}: n={int(mask.sum()):,} ({share:.0f}%), "
                         f"repurchase {rate:.1f}%")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% of variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% of variance)")
    ax.set_title("Customer segments in the fitted log1p-RFM space (train)")
    ax.grid(alpha=.2)
    ax.legend(frameon=False, fontsize=8, loc="best")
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
