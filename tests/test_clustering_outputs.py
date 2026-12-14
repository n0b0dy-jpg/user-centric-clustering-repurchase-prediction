"""Checks on Member C's leakage-safe RFM clustering artefacts.

Everything asserted here is quoted in section 4 of the third project report:
K = 2 selected under the 5% cluster-size rule, training silhouette 0.4432,
clusters of 641 / 1,261 customers with observed repurchase rates 90.95% / 60.67%.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from conftest import CLUSTERING, SPLITS

REPORTED_SILHOUETTE = 0.44316136622507957


def test_all_expected_outputs_exist():
    for name in [
        "train_clustered.csv", "val_clustered.csv", "test_clustered.csv",
        "cluster_profile_train.csv", "cluster_outcome_summary.csv",
        "k_selection_metrics.csv", "run_summary.json", "clustering_metadata.json",
    ]:
        assert (CLUSTERING / name).exists(), name


def test_k_equals_two_and_respects_the_cluster_size_rule(run_summary):
    assert run_summary["selected_k"] == 2
    counts = run_summary["cluster_counts_train"]
    assert list(counts.values()) == [641, 1261]
    smallest = min(counts.values())
    assert smallest / sum(counts.values()) >= 0.05


def test_reported_repurchase_rates_per_cluster(run_summary):
    rates = run_summary["repurchase_rates_train_by_cluster"]
    assert rates["0"] == pytest.approx(0.9095, abs=5e-4)
    assert rates["1"] == pytest.approx(0.6067, abs=5e-4)


def test_silhouette_matches_the_report():
    metrics = pd.read_csv(CLUSTERING / "k_selection_metrics.csv")
    row = metrics.loc[metrics["k"] == 2].iloc[0]
    assert row["silhouette"] == pytest.approx(REPORTED_SILHOUETTE, abs=5e-6)
    assert bool(row["meets_min_cluster_share"]) is True


def test_selected_k_is_the_best_feasible_silhouette():
    metrics = pd.read_csv(CLUSTERING / "k_selection_metrics.csv")
    feasible = metrics[metrics["meets_min_cluster_share"] == True]  # noqa: E712
    best_k = int(feasible.loc[feasible["silhouette"].idxmax(), "k"])
    assert best_k == 2


def test_metadata_records_the_leakage_guards():
    meta = json.loads((CLUSTERING / "clustering_metadata.json").read_text(encoding="utf-8"))
    assert meta["fit_scope"] == "train split only"
    assert meta["feature_transform"] == "log1p"
    assert meta["minimum_cluster_share_guard"] == pytest.approx(0.05)
    assert meta["label_excluded"] is True
    assert meta["customer_id_excluded"] is True
    assert meta["feature_cols"] == ["Recency", "Frequency", "Monetary"]


def test_clustered_splits_carry_cluster_and_distance_columns():
    for split in ("train", "val", "test"):
        frame = pd.read_csv(CLUSTERING / f"{split}_clustered.csv")
        assert "Cluster_ID" in frame
        assert "Cluster_Distance_Min" in frame
        for j in range(2):
            assert f"Cluster_Distance_{j}" in frame
        assert frame["Cluster_ID"].isin([0, 1]).all()
        assert (frame["Cluster_Distance_Min"] >= 0).all()


def test_clustered_splits_keep_the_original_customers():
    for split in ("train", "val", "test"):
        clustered = pd.read_csv(CLUSTERING / f"{split}_clustered.csv")
        original = pd.read_csv(SPLITS / f"{split}_15.csv" if split != "train" else SPLITS / "train_70.csv")
        assert set(clustered["CustomerID"]) == set(original["CustomerID"])


def test_outcome_summary_matches_the_split_sizes(run_summary):
    outcome = pd.read_csv(CLUSTERING / "cluster_outcome_summary.csv")
    train = outcome[outcome["split"] == "train"].set_index("Cluster_ID")["customer_count"]
    assert train.to_dict() == {0: 641, 1: 1261}
    assert outcome[outcome["split"] == "validation"]["customer_count"].sum() == run_summary["validation_rows"]
    assert outcome[outcome["split"] == "test"]["customer_count"].sum() == run_summary["test_rows"]
