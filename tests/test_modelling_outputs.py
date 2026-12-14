"""Member B's 54-configuration experiment matrix and its committed result tables."""
from __future__ import annotations

import pandas as pd
import pytest

from conftest import MODELLING, SPLITS

FEATURE_SETS = {
    "RFM", "RFM+BEHAV", "+CL_RFM_ONEHOT", "+CL_RFM_DIST",
    "+CL_BEHAV_ONEHOT", "+CL_BEHAV_DIST",
}
LEARNERS = {"lr", "rf", "mlp"}
TREATMENTS = {"none", "class_weight", "smote"}


def test_the_matrix_covers_six_feature_sets_three_learners_three_treatments():
    cv = pd.read_csv(MODELLING / "cv_matrix.csv")
    assert len(cv) == 54
    assert set(cv["feature_set"]) == FEATURE_SETS
    assert set(cv["model"]) == LEARNERS
    assert set(cv["imbalance"]) == TREATMENTS
    assert len(cv.drop_duplicates(["feature_set", "model", "imbalance"])) == 54


def test_validation_matrix_has_the_same_configurations():
    cv = pd.read_csv(MODELLING / "cv_matrix.csv")
    val = pd.read_csv(MODELLING / "val_matrix.csv")
    keys_cv = set(map(tuple, cv[["feature_set", "model", "imbalance"]].to_numpy()))
    keys_val = set(map(tuple, val[["feature_set", "model", "imbalance"]].to_numpy()))
    assert keys_cv == keys_val


def test_exactly_one_winner_is_reported():
    test = pd.read_csv(MODELLING / "test_results.csv")
    winners = test[test["role"] == "winner"]
    assert len(winners) == 1
    row = winners.iloc[0]
    assert row["feature_set"] == "+CL_RFM_DIST"
    assert row["model"] == "mlp"
    assert row["imbalance"] == "smote"


def test_reported_winner_scores_and_interval():
    test = pd.read_csv(MODELLING / "test_results.csv")
    row = test[test["role"] == "winner"].iloc[0]
    assert row["AUC"] == pytest.approx(0.7207, abs=1e-4)
    assert row["AUC_lo"] == pytest.approx(0.6706, abs=1e-4)
    assert row["AUC_hi"] == pytest.approx(0.7700, abs=1e-4)
    assert row["val_AUC"] == pytest.approx(0.7609, abs=1e-4)
    assert row["F1"] == pytest.approx(0.6937, abs=1e-4)


def test_rfm_reference_and_behaviour_gain_match_the_report():
    test = pd.read_csv(MODELLING / "test_results.csv")
    rfm = test[(test["role"] == "reference") & (test["feature_set"] == "RFM")
               & (test["model"] == "lr") & (test["imbalance"] == "none")].iloc[0]
    behav = test[(test["role"] == "reference") & (test["feature_set"] == "RFM+BEHAV")
                 & (test["model"] == "lr") & (test["imbalance"] == "none")].iloc[0]
    assert rfm["AUC"] == pytest.approx(0.7015, abs=1e-4)
    assert behav["AUC"] == pytest.approx(0.7260, abs=1e-4)


def test_all_positive_baseline_is_reported():
    test = pd.read_csv(MODELLING / "test_results.csv")
    trivial = test[test["role"] == "trivial_all_positive"]
    assert len(trivial) == 1
    assert trivial.iloc[0]["AUC"] == pytest.approx(0.5)
    assert trivial.iloc[0]["F1"] == pytest.approx(0.8309, abs=1e-4)


def test_split_statistics_match_the_committed_splits():
    stats = pd.read_csv(MODELLING / "split_stats.csv").set_index("split")
    for split, filename in [("train", "train_70.csv"), ("val", "val_15.csv"), ("test", "test_15.csv")]:
        frame = pd.read_csv(SPLITS / filename, encoding="utf-8-sig")
        assert int(stats.loc[split, "rows"]) == len(frame)
        assert int(stats.loc[split, "positives"]) == int(frame["Repurchase_Label"].sum())
        assert stats.loc[split, "pos_rate"] == pytest.approx(frame["Repurchase_Label"].mean(), abs=1e-4)


def test_expected_figures_and_tables_are_present():
    for name in [
        "B_results_tables.md", "cv_matrix.csv", "val_matrix.csv", "test_results.csv",
        "hyperparam_screening.csv", "audit_summary.csv", "feature_importance_rf.csv",
        "permutation_null.csv", "high_corr_pairs.csv", "univariate_signal.csv",
    ]:
        assert (MODELLING / name).exists(), name
    figures = list((MODELLING / "figures").glob("*.png"))
    assert len(figures) >= 8
