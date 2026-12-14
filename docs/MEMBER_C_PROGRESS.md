# Member C Progress

## Completed
- Leakage-safe RFM K-Means clustering (train-only fit).
- Cluster assignment and centroid-distance features for train/validation/test.
- Cluster profiles, outcome summaries, K-selection metrics, and figures.
- Five PyTorch MLP feature ablations.
- Train-only MLP scaling, validation-based early stopping and threshold selection.
- Majority-class reference metrics.
- Methodology, data dictionary, provenance, integration notes, and tests.

## Current results
- K-Means selected K=2; training silhouette = 0.4432.
- MLP ablation results: `outputs/mlp/ablation_results.csv`.
- Written interpretation: `outputs/mlp/MLP_ABLATION_REPORT.md`.
- Automated checks: 3 passed.

## Remaining team integration
- Merge Member B's LR/RF baseline metrics into the final comparison table.
- Confirm the team repository's existing directory conventions before merging.
- Consider repeated seeds or cross-validation if time permits.
