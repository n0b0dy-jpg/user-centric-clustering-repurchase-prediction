import pandas as pd
from src.prediction.mlp import prepare_features, RFM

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
