# Reproducibility and Repository Data

## Source dataset
The project uses the UCI Online Retail II dataset:
https://archive.ics.uci.edu/dataset/502/online+retail+ii

Original dataset citation:
Chen, D. (2012). Online Retail II. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D

The UCI dataset is distributed under CC BY 4.0. Retain attribution and check the source page for current terms before redistribution.

## Supplied split definition
The project inputs are customer-level train/validation/test CSV files created by the data-preparation pipeline contributed by Member A.

- Observation window: 2010-12-01 through 2011-06-01
- Prediction window: 2011-06-01 through 2011-12-10
- Customer population: customers with at least one purchase in the observation window
- Split: 70% train, 15% validation, 15% test, stratified by target
- Current split sizes: 1,902 / 408 / 408 customers

The broader cleaned transaction data contains more unique customers than the 2,718 customers in these prediction splits. This is because the modeling cohort is restricted to customers active in the observation window; the two counts refer to different populations.

## Rebuild
1. Install dependencies.
2. Ensure the three customer-level split files are present in `data/splits/`.
3. Run clustering.
4. Run the five MLP ablations.

The clustering outputs are generated from the original train/validation/test splits. Do not use the SMOTE-expanded CSV as an input to K-Means.

## Provenance caution
The feature `AvgDaysBetweenOrders` in the supplied pipeline is based on distinct active purchase dates, not necessarily invoice-to-invoice intervals. The `Monetary` feature is based on positive sales lines after the supplied cleaning process. Preserve these definitions when describing the current results; do not silently relabel them.
