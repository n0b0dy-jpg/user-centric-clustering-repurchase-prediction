"""Small PyTorch MLP for customer repurchase prediction.

All preprocessing is fitted on the training split only. Validation is used for
early stopping and threshold selection; the test split is used once for final
reporting. The target and CustomerID are never model inputs.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, average_precision_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

LABEL = "Repurchase_Label"
RFM = ["Recency", "Frequency", "Monetary"]
BEHAVIOR = [
    "AvgOrderValue", "MonetaryStd", "MaxOrderValue", "MedianOrderValue",
    "TotalQuantity", "AvgQuantity", "QtyStd", "ProductsPerOrder",
    "AvgUnitPrice", "UnitPriceStd", "MaxUnitPrice", "UniqueProducts",
    "ActiveDays", "TenureDays", "IsUK", "AvgDaysBetweenOrders",
    "RecentOrders", "RecentMonetary", "ActiveDayRatio", "HighValueOrders",
]
EXPERIMENTS = {
    "01_rfm": RFM,
    "02_rfm_behavior": RFM + BEHAVIOR,
    "03_rfm_cluster_id": RFM + ["Cluster_ID"],
    "04_rfm_cluster_distances": RFM + ["Cluster_Distance_0", "Cluster_Distance_1",
                                      "Cluster_Distance_Min"],
    "05_rfm_behavior_cluster_distances": RFM + BEHAVIOR + [
        "Cluster_Distance_0", "Cluster_Distance_1", "Cluster_Distance_Min"
    ],
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLP(nn.Module):
    def __init__(self, input_dim: int, dropout: float = 0.20):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


def prepare_features(frame: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Build numeric matrix; encode cluster ID as one-hot rather than ordinal."""
    missing = [c for c in feature_cols if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    base_cols = [c for c in feature_cols if c != "Cluster_ID"]
    matrix = frame[base_cols].astype(float).replace([np.inf, -np.inf], np.nan)
    if matrix.isna().any().any():
        bad = matrix.columns[matrix.isna().any()].tolist()
        raise ValueError(f"Missing/non-finite model features: {bad}")
    arrays = [matrix.to_numpy(dtype=np.float32)]
    if "Cluster_ID" in feature_cols:
        cluster_ids = frame["Cluster_ID"].astype(int)
        # Stable two-cluster encoding for this project; fail loudly if changed.
        ids = sorted(cluster_ids.unique().tolist())
        if not set(ids).issubset({0, 1}):
            raise ValueError(f"Unexpected cluster IDs {ids}; update one-hot encoding.")
        arrays.append(np.column_stack([(cluster_ids == i).astype(float) for i in [0, 1]]).astype(np.float32))
    return np.concatenate(arrays, axis=1)


def choose_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 181)
    scores = [f1_score(y_true, probabilities >= t, zero_division=0) for t in thresholds]
    best = max(scores)
    # If tied, prefer the threshold closest to 0.5 for a less extreme operating point.
    candidates = [t for t, s in zip(thresholds, scores) if abs(s - best) < 1e-12]
    threshold = float(min(candidates, key=lambda t: abs(t - 0.5)))
    return threshold, float(best)


def metric_dict(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc_average_precision": float(average_precision_score(y_true, probs)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def train_one(name: str, feature_cols: list[str], train: pd.DataFrame,
              val: pd.DataFrame, test: pd.DataFrame, out_dir: Path,
              seed: int, epochs: int, patience: int, batch_size: int,
              learning_rate: float) -> dict:
    seed_everything(seed)
    X_train_raw = prepare_features(train, feature_cols)
    X_val_raw = prepare_features(val, feature_cols)
    X_test_raw = prepare_features(test, feature_cols)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw).astype(np.float32)
    X_val = scaler.transform(X_val_raw).astype(np.float32)
    X_test = scaler.transform(X_test_raw).astype(np.float32)
    y_train = train[LABEL].to_numpy(dtype=np.float32)
    y_val = val[LABEL].to_numpy(dtype=np.int64)
    y_test = test[LABEL].to_numpy(dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(X_train.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=generator)
    Xv = torch.from_numpy(X_val).to(device)

    best_auc = -np.inf
    best_state = None
    best_epoch = 0
    wait = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(Xv)).cpu().numpy()
        val_auc = float(roc_auc_score(y_val, val_probs))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_roc_auc": val_auc})
        if val_auc > best_auc + 1e-5:
            best_auc = val_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is None:
        raise RuntimeError(f"Training did not produce a checkpoint for {name}.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(Xv)).cpu().numpy()
        Xt = torch.from_numpy(X_test).to(device)
        test_probs = torch.sigmoid(model(Xt)).cpu().numpy()

    threshold, val_best_f1 = choose_threshold(y_val, val_probs)
    val_metrics = metric_dict(y_val, val_probs, threshold)
    test_metrics = metric_dict(y_test, test_probs, threshold)

    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state, "input_dim": X_train.shape[1],
                "feature_cols": feature_cols, "seed": seed}, exp_dir / "model.pt")
    joblib.dump(scaler, exp_dir / "feature_scaler.joblib")
    pd.DataFrame(history).to_csv(exp_dir / "training_history.csv", index=False)
    pd.DataFrame({"y_true": y_val, "probability": val_probs}).to_csv(
        exp_dir / "validation_predictions.csv", index=False)
    pd.DataFrame({"y_true": y_test, "probability": test_probs}).to_csv(
        exp_dir / "test_predictions.csv", index=False)

    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "experiment": name, "features": feature_cols,
            "input_dimension_after_encoding": int(X_train.shape[1]),
            "best_epoch": best_epoch, "best_validation_roc_auc": best_auc,
            "validation_best_f1_for_threshold_selection": val_best_f1,
            "validation_metrics_at_selected_threshold": val_metrics,
            "test_metrics_at_validation_selected_threshold": test_metrics,
            "device": str(device), "seed": seed,
            "protocol": "scaler fit on train; early stopping on validation ROC-AUC; threshold selected on validation F1; test evaluated once",
        }, f, indent=2)

    pd.DataFrame(history).plot(x="epoch", y=["train_loss", "val_roc_auc"], secondary_y="val_roc_auc",
                               title=f"{name} training history", figsize=(8, 4))
    plt.tight_layout()
    plt.savefig(exp_dir / "training_history.png", dpi=160)
    plt.close()

    return {
        "experiment": name,
        "feature_count_before_cluster_onehot": len(feature_cols),
        "best_epoch": best_epoch,
        "validation_roc_auc": val_metrics["roc_auc"],
        "validation_pr_auc": val_metrics["pr_auc_average_precision"],
        "validation_f1": val_metrics["f1"],
        "test_roc_auc": test_metrics["roc_auc"],
        "test_pr_auc": test_metrics["pr_auc_average_precision"],
        "test_f1": test_metrics["f1"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "threshold_from_validation": threshold,
    }


def main():
    parser = argparse.ArgumentParser(description="Run five MLP feature ablations.")
    parser.add_argument("--data-dir", default="outputs/clustering")
    parser.add_argument("--output-dir", default="outputs/mlp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.output_dir)
    train = pd.read_csv(data_dir / "train_clustered.csv")
    val = pd.read_csv(data_dir / "val_clustered.csv")
    test = pd.read_csv(data_dir / "test_clustered.csv")
    for name, frame in [("train", train), ("validation", val), ("test", test)]:
        if LABEL not in frame:
            raise ValueError(f"{name} split is missing {LABEL}")
        if frame["CustomerID"].duplicated().any():
            raise ValueError(f"Duplicate CustomerID found in {name} split.")
    if set(train.CustomerID) & set(val.CustomerID) or set(train.CustomerID) & set(test.CustomerID):
        raise ValueError("Customer overlap across train and holdout splits detected.")

    results = []
    for name, features in EXPERIMENTS.items():
        print(f"Training {name} with {len(features)} declared features...")
        results.append(train_one(name, features, train, val, test, out_dir,
                                 args.seed, args.epochs, args.patience,
                                 args.batch_size, args.learning_rate))
    table = pd.DataFrame(results)
    table.to_csv(out_dir / "ablation_results.csv", index=False)
    table.to_json(out_dir / "ablation_results.json", orient="records", indent=2)
    print("\nAblation summary:")
    print(table.to_string(index=False))
    print(f"\nSaved results to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
