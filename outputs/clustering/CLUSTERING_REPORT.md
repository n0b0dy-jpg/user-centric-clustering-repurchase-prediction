# Member C — Phase 1 Clustering Results

## Scope
Primary experiment: K-Means on RFM (`Recency`, `Frequency`, `Monetary`).
CustomerID and Repurchase_Label are excluded from the clustering input. RFM features are log1p-transformed and standardized. Both transforms and K-Means are fitted on the original training split only. Validation/test customers are assigned using the fitted training pipeline.

## K selection
The candidate K range was 2–8. The selection criterion is the highest training silhouette score among solutions where every cluster contains at least 5% of training customers.

Selected K = 2:
- Silhouette = 0.4432
- K=3 silhouette = 0.3550
- K=4 silhouette = 0.3591

This guard avoids choosing a solution that obtains an artificially high silhouette by isolating a tiny group of extreme customers.

## Training cluster profiles
| Cluster | Customers | Mean Recency (days) | Mean Frequency | Mean Monetary | Repurchase rate |
|---|---:|---:|---:|---:|---:|
| 0 | 641 | 21.39 | 5.47 | 3142.14 | 90.95% |
| 1 | 1261 | 83.34 | 1.33 | 443.16 | 60.67% |

Interpretation:
- Cluster 0: more recent, more frequent, higher-spending customers; substantially higher observed repurchase rate.
- Cluster 1: less recent, lower-frequency, lower-spending customers; lower observed repurchase rate, though still a majority repurchase.

## Split stability (descriptive outcome analysis)
| Split | Cluster 0 repurchase rate | Cluster 1 repurchase rate |
|---|---:|---:|
| Train | 90.95% | 60.67% |
| Validation | 91.37% | 60.22% |
| Test | 90.40% | 62.54% |

The pattern is consistent across all three splits. Validation/test labels were used only for post-hoc descriptive summaries, not to fit clustering or select K.

## Outputs
- `train_clustered.csv`, `val_clustered.csv`, `test_clustered.csv`: original rows plus Cluster_ID, per-centroid distances, and minimum distance.
- `cluster_profile_train.csv`: cluster means in original units.
- `cluster_outcome_summary.csv`: repurchase rates by split and cluster (descriptive only).
- `k_selection_metrics.csv`: inertia, silhouette, and cluster-size guard.
- `kmeans_pipeline.joblib`: fitted scaler and K-Means model.
- `elbow_curve.png`, `silhouette_curve.png`, `cluster_pca_train.png`, `cluster_profile_heatmap.png`.

## Important interpretation limits
1. The cluster IDs are arbitrary labels; Cluster 0 is not inherently "better" than Cluster 1.
2. Cluster separation is not proof of causal effects.
3. This two-cluster RFM result is a baseline segmentation, not yet evidence that clustering improves prediction. That requires the planned ablation study comparing RFM / behavior features / cluster ID / cluster distances under the same downstream classifier and evaluation protocol.
4. The `extended` 23-feature clustering mode is not part of this validated primary result and should be treated as a separate exploratory experiment.

## Reproduce
From the project root:
```bash
pip install -r requirements.txt
python -m src.clustering.run_clustering --data-dir data/splits --output-dir outputs/clustering --mode rfm
```
