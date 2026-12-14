"""Simple majority-class reference metrics; not a replacement for Member B's models."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/splits")
    p.add_argument("--output", default="outputs/majority_baseline.json")
    a = p.parse_args()
    test = pd.read_csv(Path(a.data_dir) / "test_15.csv")
    y = test["Repurchase_Label"].astype(int)
    pred = [int(y.mean() >= 0.5)] * len(y)
    result = {
        "baseline": "majority_class",
        "test_prevalence": float(y.mean()),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "note": "Reference only; predicts the majority class for every test customer."
    }
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
if __name__ == "__main__":
    main()
