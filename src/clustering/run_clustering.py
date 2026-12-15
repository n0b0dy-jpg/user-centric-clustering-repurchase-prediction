"""Run leakage-safe customer clustering from A's customer-level CSV splits.

Example:
python -m src.clustering.run_clustering --data-dir data/splits --output-dir outputs/clustering --mode rfm
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from .kmeans import fit_clustering, attach_cluster_features, save_artifacts
from .cluster_analysis import build_cluster_profile, make_plots

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="outputs/clustering")
    parser.add_argument("--mode", choices=["rfm", "extended"], default="rfm",
                        help="rfm is the interpretable primary analysis; extended is a comparison.")
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--k", type=int, default=None, help="Optional fixed k; otherwise best silhouette.")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    data_dir, out = Path(args.data_dir), Path(args.output_dir)
    train = pd.read_csv(data_dir / "train_70.csv")
    val = pd.read_csv(data_dir / "val_15.csv")
    test = pd.read_csv(data_dir / "test_15.csv")

    artifacts = fit_clustering(train, mode=args.mode, k_min=args.k_min,
                               k_max=args.k_max, fixed_k=args.k,
                               random_state=args.random_state)
    train_out = attach_cluster_features(train, artifacts)
    val_out = attach_cluster_features(val, artifacts)
    test_out = attach_cluster_features(test, artifacts)

    out.mkdir(parents=True, exist_ok=True)
    train_out.to_csv(out / "train_clustered.csv", index=False)
    val_out.to_csv(out / "val_clustered.csv", index=False)
    test_out.to_csv(out / "test_clustered.csv", index=False)

    profile = build_cluster_profile(train_out, artifacts.feature_cols)
    profile.to_csv(out / "cluster_profile_train.csv", index=False)
    # Outcome rates are descriptive only; they never enter scaler/K-Means fitting.
    outcome_rows = []
    for split_name, frame in [("train", train_out), ("validation", val_out), ("test", test_out)]:
        for cluster_id, group in frame.groupby("Cluster_ID"):
            outcome_rows.append({
                "split": split_name,
                "Cluster_ID": int(cluster_id),
                "customer_count": int(len(group)),
                "repurchase_rate": float(group["Repurchase_Label"].mean())
            })
    pd.DataFrame(outcome_rows).to_csv(out / "cluster_outcome_summary.csv", index=False)
    save_artifacts(artifacts, out)
    make_plots(artifacts.selection_table, train_out, artifacts.feature_cols, out,
               args.random_state, artifacts=artifacts)

    summary = {
        "mode": args.mode, "selected_k": artifacts.selected_k,
        "train_rows": len(train_out), "validation_rows": len(val_out), "test_rows": len(test_out),
        "cluster_counts_train": train_out["Cluster_ID"].value_counts().sort_index().to_dict(),
        "repurchase_rates_train_by_cluster": train_out.groupby("Cluster_ID")["Repurchase_Label"].mean().round(4).to_dict(),
        "validation_customer_overlap": len(set(train["CustomerID"]) & set(val["CustomerID"])),
        "test_customer_overlap": len(set(train["CustomerID"]) & set(test["CustomerID"])),
        "fit_scope": "KMeans and StandardScaler fitted on train only"
    }
    import json
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Outputs saved to: {out.resolve()}")

if __name__ == "__main__":
    main()
