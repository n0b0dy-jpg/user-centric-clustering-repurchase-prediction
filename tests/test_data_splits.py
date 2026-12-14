"""Integrity of the customer-level splits (Member A's deliverable)."""
from __future__ import annotations

import pandas as pd

from conftest import BEHAVIOUR, RFM

EXPECTED_ROWS = {"train": 1902, "val": 408, "test": 408}


def test_split_sizes_match_the_reported_cohort(splits):
    actual = {name: len(frame) for name, frame in splits.items()}
    assert actual == EXPECTED_ROWS, actual
    assert sum(actual.values()) == 2718


def test_required_columns_are_present(splits):
    required = ["CustomerID", "Repurchase_Label", *RFM, *BEHAVIOUR]
    for name, frame in splits.items():
        missing = [c for c in required if c not in frame.columns]
        assert not missing, f"{name} is missing {missing}"


def test_no_customer_appears_in_two_splits(splits):
    ids = {name: set(frame["CustomerID"]) for name, frame in splits.items()}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]


def test_customer_ids_are_unique_within_each_split(splits):
    for name, frame in splits.items():
        assert not frame["CustomerID"].duplicated().any(), name


def test_target_is_binary_and_balanced_as_reported(splits):
    for name, frame in splits.items():
        assert set(frame["Repurchase_Label"].unique()) <= {0, 1}, name
        rate = frame["Repurchase_Label"].mean()
        assert 0.65 <= rate <= 0.75, f"{name} positive rate {rate:.4f}"


def test_model_features_have_no_missing_values(splits):
    features = RFM + BEHAVIOUR
    for name, frame in splits.items():
        assert not frame[features].isna().any().any(), name
        assert pd.api.types.is_numeric_dtype(frame[features].to_numpy().dtype)


def test_leaky_columns_are_not_part_of_the_feature_block(splits):
    features = RFM + BEHAVIOUR
    for forbidden in ("CustomerID", "Repurchase_Label"):
        assert forbidden not in features
