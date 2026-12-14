# Member C — MLP Ablation Results

## Experimental setup

Five MLP feature configurations were trained with the same compact architecture and training protocol. The scaler was fitted on the training set only. Validation ROC-AUC controlled early stopping, and the classification threshold was selected to maximize validation F1. The selected threshold was then applied to the test set.

The MLP experiments did not use SMOTE. The test split was not used for early stopping, feature selection, or threshold selection.

## Results

| Experiment | Validation ROC-AUC | Test ROC-AUC | Test PR-AUC (AP) | Test F1 | Test balanced accuracy | Validation-selected threshold |
|---|---:|---:|---:|---:|---:|---:|
| 01_rfm | 0.739 | 0.704 | 0.866 | 0.831 | 0.500 | 0.495 |
| 02_rfm_behavior | 0.749 | 0.728 | 0.873 | 0.824 | 0.556 | 0.490 |
| 03_rfm_cluster_id | 0.738 | 0.696 | 0.856 | 0.831 | 0.500 | 0.180 |
| 04_rfm_cluster_distances | 0.747 | 0.709 | 0.865 | 0.827 | 0.520 | 0.435 |
| 05_rfm_behavior_cluster_distances | 0.757 | 0.735 | 0.879 | 0.824 | 0.575 | 0.485 |

## Majority-class reference

The test positive-class prevalence is **0.711**. A classifier that predicts every test customer as positive obtains:
- Accuracy: 0.711
- F1: 0.831
- Balanced accuracy: 0.500
- Recall: 1.000

This shows why accuracy and F1 alone can be misleading in this dataset. ROC-AUC, PR-AUC, and balanced accuracy should be considered together.

## Interpretation

- Adding the 20 behavioral features improved test ROC-AUC from the RFM-only MLP's 0.704 to 0.728.
- Adding cluster ID to RFM did **not** improve test ROC-AUC over RFM alone in this run.
- Adding centroid distances to RFM gave only a small difference relative to RFM alone.
- The full behavioral-feature model with centroid distances achieved the highest test ROC-AUC (0.735) and PR-AUC (0.879) in this single run. The improvement over RFM + behavior alone is modest and should not be presented as conclusive evidence that clustering improves prediction.

## Limitations

1. This is one fixed-seed run on one train/validation/test split. Report the result as an exploratory comparison, not a statistically conclusive finding.
2. The MLP is a neural baseline; compare it with Member B's Logistic Regression / Random Forest models using the same split and consistent metrics before drawing a final model-selection conclusion.
3. The test F1 values are close to the majority-class reference because the positive class is common. Balanced accuracy and ranking metrics provide important additional context.
4. No SMOTE or class weighting is used in these primary MLP ablations. Imbalance-handling strategies can be added as a separate controlled experiment, not mixed into the feature ablation.
5. A threshold chosen to maximize validation F1 is an operating-point choice; it does not change ROC-AUC or PR-AUC.

## Reproduce

```bash
python -m src.clustering.run_clustering --data-dir data/splits --output-dir outputs/clustering --mode rfm
python -m src.prediction.mlp --data-dir outputs/clustering --output-dir outputs/mlp --seed 42
python -m src.evaluation.baselines --data-dir data/splits --output outputs/majority_baseline.json
```

Detailed per-experiment metrics, checkpoints, scalers, predictions, and training curves are saved under `outputs/mlp/`.
