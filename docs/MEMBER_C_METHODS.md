# Member C — Methods and Experimental Protocol

## 1. Customer segmentation

The primary segmentation uses three interpretable RFM variables: Recency, Frequency, and Monetary. Each variable is transformed with `log1p` and standardized. K-Means is fitted on the original training customers only. Candidate values of K range from 2 to 8; candidates with a cluster smaller than 5% of the training sample are excluded before selecting the highest silhouette score.

`CustomerID` and `Repurchase_Label` are not clustering inputs. Validation and test customers are assigned to the nearest training-fitted centroid. The generated features are `Cluster_ID`, `Cluster_Distance_0`, `Cluster_Distance_1`, and `Cluster_Distance_Min`.

## 2. MLP prediction

A compact feed-forward neural network is trained with two hidden layers (64 and 32 units), ReLU activations, dropout, AdamW, and binary cross-entropy with logits. This modest architecture is intended for the relatively small customer-level sample.

The five planned feature ablations are:
1. RFM
2. RFM + 20 behavioral features
3. RFM + Cluster ID
4. RFM + cluster-centroid distances
5. RFM + behavioral features + cluster-centroid distances

Cluster ID is one-hot encoded; it is not treated as an ordinal numeric measurement. The distance experiment includes the distances to each of the two centroids and the minimum distance.

## 3. Leakage prevention

- K-Means and its scaler are fitted only on the training split.
- The MLP feature scaler is fitted only on the training split.
- The validation split controls early stopping (validation ROC-AUC) and selects the probability threshold (validation F1).
- The test split is not used for feature selection, hyperparameter tuning, early stopping, or threshold selection. It is evaluated after each experiment has been fixed.
- CustomerID and Repurchase_Label are excluded from model inputs.
- The primary MLP experiments use the original imbalanced training distribution. SMOTE is not applied in these experiments.

## 4. Metrics

Report ROC-AUC and average precision (PR-AUC) as threshold-independent ranking metrics. Also report F1, precision, recall, balanced accuracy, and the confusion matrix at the threshold selected on validation. Because the positive class is common in this dataset, accuracy alone is not sufficient.

## 5. Interpretation

The clustering analysis describes groups of customers with different RFM patterns and observed repurchase rates. These differences do not establish causality. The ablation study tests whether cluster labels or centroid distances add predictive value beyond the original customer features. A gain on one split should be interpreted cautiously; repeated seeds or cross-validation would be needed for stronger claims.
