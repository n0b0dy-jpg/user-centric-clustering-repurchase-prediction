"""Claims about the data stage that the report quotes (Member A's paragraphs)."""
from __future__ import annotations

import pandas as pd
import pytest

from conftest import MODELLING, ROOT, SPLITS


def test_smote_training_copy_is_the_reported_size_and_shape():
    frame = pd.read_csv(SPLITS / "train_70_smote_scaled.csv")
    assert frame.shape == (2696, 24)
    assert "CustomerID" not in frame.columns
    assert frame.columns[-1] == "Repurchase_Label"


def test_smote_copy_balances_the_training_label():
    frame = pd.read_csv(SPLITS / "train_70_smote_scaled.csv")
    assert frame["Repurchase_Label"].mean() == pytest.approx(0.5, abs=0.01)


def test_smote_copy_keeps_the_feature_names_of_the_raw_splits():
    raw = pd.read_csv(SPLITS / "train_70.csv", encoding="utf-8-sig")
    smote = pd.read_csv(SPLITS / "train_70_smote_scaled.csv")
    expected = {c for c in raw.columns if c != "CustomerID"}
    assert set(smote.columns) == expected
    assert smote.columns[-1] == "Repurchase_Label"


def test_permutation_test_quotes_the_null_mean_in_the_report():
    perm = pd.read_csv(MODELLING / "permutation_null.csv")
    assert len(perm) == 100
    assert perm["AUC"].mean() == pytest.approx(0.503, abs=2e-3)


def test_permutation_p_value_matches_the_report():
    stats = pd.read_csv(MODELLING / "audit_summary.csv", index_col=0)["value"]
    assert float(stats.loc["cv_auc_full"]) == pytest.approx(0.747, abs=1e-3)
    assert float(stats.loc["perm_p_auc"]) == pytest.approx(0.010, abs=5e-4)


def test_data_scripts_live_where_the_report_says_they_do():
    for relative in ["scripts/00_clean_raw.py", "scripts/01_build_real_data.py",
                     "docs/Dataset_Provenance.md"]:
        assert (ROOT / relative).stat().st_size > 0, relative
