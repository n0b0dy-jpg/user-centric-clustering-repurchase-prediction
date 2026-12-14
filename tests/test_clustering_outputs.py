from pathlib import Path
import pandas as pd

def test_cluster_outputs_exist_and_have_expected_columns():
    base = Path("outputs/clustering")
    for split in ["train", "val", "test"]:
        frame = pd.read_csv(base / f"{split}_clustered.csv")
        assert "CustomerID" in frame
        assert "Repurchase_Label" in frame
        assert "Cluster_ID" in frame
        assert "Cluster_Distance_Min" in frame
        assert frame["Cluster_ID"].isin([0, 1]).all()

def test_no_customer_overlap_between_splits():
    base = Path("data/splits")
    train = set(pd.read_csv(base / "train_70.csv")["CustomerID"])
    val = set(pd.read_csv(base / "val_15.csv")["CustomerID"])
    test = set(pd.read_csv(base / "test_15.csv")["CustomerID"])
    assert not train & val
    assert not train & test
    assert not val & test
