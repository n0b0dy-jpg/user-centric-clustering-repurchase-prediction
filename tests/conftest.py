"""Shared fixtures for the repository test-suite.

The tests are intentionally data-driven: they re-check the numbers quoted in the
third project report against the artefacts committed under ``outputs/``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SPLITS = ROOT / "data" / "splits"
SPLIT_FILES = {"train": "train_70.csv", "val": "val_15.csv", "test": "test_15.csv"}
CLUSTERING = ROOT / "outputs" / "clustering"
MLP = ROOT / "outputs" / "mlp"
MODELLING = ROOT / "outputs" / "modelling"

RFM = ["Recency", "Frequency", "Monetary"]
BEHAVIOUR = [
    "AvgOrderValue", "MonetaryStd", "MaxOrderValue", "MedianOrderValue",
    "TotalQuantity", "AvgQuantity", "QtyStd", "ProductsPerOrder",
    "AvgUnitPrice", "UnitPriceStd", "MaxUnitPrice", "UniqueProducts",
    "ActiveDays", "TenureDays", "IsUK", "AvgDaysBetweenOrders",
    "RecentOrders", "RecentMonetary", "ActiveDayRatio", "HighValueOrders",
]


def _read_split(name: str) -> pd.DataFrame:
    return pd.read_csv(SPLITS / SPLIT_FILES[name], encoding="utf-8-sig")


@pytest.fixture(scope="session")
def splits() -> dict[str, pd.DataFrame]:
    return {name: _read_split(name) for name in ("train", "val", "test")}


@pytest.fixture(scope="session")
def run_summary() -> dict:
    return json.loads((CLUSTERING / "run_summary.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def ablation_table() -> pd.DataFrame:
    return pd.read_csv(MLP / "ablation_results.csv")


@pytest.fixture(scope="session")
def experiment_metrics() -> dict[str, dict]:
    out = {}
    for path in sorted(MLP.glob("*/metrics.json")):
        out[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    return out
