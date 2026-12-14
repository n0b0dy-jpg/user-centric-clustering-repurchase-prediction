"""Member C's PyTorch MLP feature preparation and five-way ablation."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from conftest import BEHAVIOUR, MLP, RFM

from src.prediction.mlp import EXPERIMENTS, prepare_features

# Test ROC-AUC / PR-AUC as quoted in section 4 of the third project report.
REPORTED = {
    "01_rfm": (0.704, 0.866),
    "02_rfm_behavior": (0.728, 0.873),
    "03_rfm_cluster_id": (0.696, 0.856),
    "04_rfm_cluster_distances": (0.709, 0.865),
    "05_rfm_behavior_cluster_distances": (0.735, 0.879),
}


def test_target_and_customer_id_are_not_model_features():
    frame = pd.DataFrame({
        "CustomerID": [1, 2],
        "Repurchase_Label": [0, 1],
        "Recency": [10, 20],
        "Frequency": [1, 2],
        "Monetary": [100.0, 200.0],
    })
    X = prepare_features(frame, RFM)
    assert X.shape == (2, 3)


def test_five_experiments_are_defined_with_the_reported_feature_sets():
    assert list(EXPERIMENTS) == list(REPORTED)
    assert EXPERIMENTS["01_rfm"] == RFM
    assert EXPERIMENTS["02_rfm_behavior"] == RFM + BEHAVIOUR
    assert EXPERIMENTS["03_rfm_cluster_id"] == RFM + ["Cluster_ID"]
    assert "Cluster_Distance_Min" in EXPERIMENTS["05_rfm_behavior_cluster_distances"]


def test_every_experiment_has_a_complete_output_directory():
    for name in REPORTED:
        folder = MLP / name
        assert folder.is_dir(), name
        for artefact in [
            "metrics.json", "training_history.csv", "validation_predictions.csv",
            "test_predictions.csv", "training_history.png", "model.pt",
            "feature_scaler.joblib",
        ]:
            assert (folder / artefact).exists(), f"{name}/{artefact}"


def test_metrics_match_the_report(experiment_metrics):
    assert set(experiment_metrics) == set(REPORTED)
    for name, (auc, pr_auc) in REPORTED.items():
        test_metrics = experiment_metrics[name]["test_metrics_at_validation_selected_threshold"]
        assert test_metrics["roc_auc"] == pytest.approx(auc, abs=1e-3), name
        assert test_metrics["pr_auc_average_precision"] == pytest.approx(pr_auc, abs=1e-3), name


def test_protocol_is_leakage_safe(experiment_metrics):
    for name, metrics in experiment_metrics.items():
        assert metrics["seed"] == 42, name
        assert "scaler fit on train" in metrics["protocol"]
        assert experiments_protocol_has_no_smote(metrics), name


def experiments_protocol_has_no_smote(metrics: dict) -> bool:
    """The MLP ablation is reported as a separate experiment without SMOTE."""
    return "SMOTE" not in metrics["protocol"] and "smote" not in metrics["protocol"]


def test_selected_threshold_comes_from_validation(experiment_metrics):
    for name, metrics in experiment_metrics.items():
        chosen = metrics["validation_metrics_at_selected_threshold"]
        assert chosen["threshold"] == pytest.approx(
            metrics["test_metrics_at_validation_selected_threshold"]["threshold"]
        ), name


def test_predictions_are_probabilities_over_the_held_out_customers(experiment_metrics):
    for name in REPORTED:
        preds = pd.read_csv(MLP / name / "test_predictions.csv")
        assert len(preds) == 408, name
        assert preds["probability"].between(0, 1).all(), name


def test_ablation_table_is_complete_and_ranks_the_reported_winner(ablation_table):
    assert len(ablation_table) == 5
    assert set(ablation_table["experiment"]) == set(REPORTED)
    winner = ablation_table.loc[ablation_table["test_roc_auc"].idxmax(), "experiment"]
    assert winner == "05_rfm_behavior_cluster_distances"
    assert ablation_table["test_roc_auc"].max() == pytest.approx(0.735, abs=1e-3)


def test_ablation_report_quotes_the_same_numbers():
    text = (MLP / "MLP_ABLATION_REPORT.md").read_text(encoding="utf-8")
    for value in ("0.704", "0.735", "0.879"):
        assert value in text, value
