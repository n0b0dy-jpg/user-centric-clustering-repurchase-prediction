Member A — Data contributions to the final project report
==========================================================
Paste-ready text. Sections map to the five required report items. Numbers are aligned with
the final versions of Member B and Member C; do not revert to the earlier optimistic figures.

---

[1. Project overview — data-side problem]

Our project predicts whether a customer will purchase again from transaction behaviour, and
tests whether unsupervised segmentation adds predictive value beyond standard RFM features.
The dataset is a decisive part of the problem statement: an earlier synthetic dataset had a
repurchase label statistically independent of every behavioural feature (AUC near 0.50 across
many time-window definitions), which made the prediction task unlearnable. We therefore moved
to a genuine transaction dataset so that repeat purchases are real customer decisions, while
keeping the pipeline and model design unchanged.

[2. Complete pipeline — data stage]

We use Online Retail II, a public real-world transaction dataset from the UCI Machine Learning
Repository (Chen, 2012; DOI 10.24432/C5CG6D, CC BY 4.0). From 1,067,371 raw transactions we
retain 805,549 valid records from 5,878 customers after removing non-positive quantities,
non-positive revenue and missing customer IDs. To prevent temporal leakage we split the
timeline: a 2010-12-01 to 2011-06-01 observation window builds RFM (Recency, Frequency,
Monetary) plus 20 behavioural features, and a 2011-06-01 to 2011-12-10 prediction window
defines the binary repurchase label. Customers are split 70/15/15 by stratified sampling
(1,902 / 408 / 408; repurchase rate about 0.71 in all three), with zero customer overlap
across sets. Standardisation and SMOTE are fitted on the training split only; validation is
used for configuration and the test set is reserved exclusively for final evaluation.

[3. Final results and evidence — data evidence]

The data stage produced 23 customer-level features with no missing values, no duplicate IDs
and no cross-split overlap; the original RFM columns were preserved unchanged. Training-only
SMOTE balances the training set from 1,902 to 2,696 rows (positive rate 0.71 to 0.50). On this
data the final selected model reaches test ROC-AUC 0.721 (95% bootstrap CI 0.671-0.770) on 408
unseen customers, well above the 0.50 chance level. A label-permutation test on the
cross-validated models confirms the signal is real (observed 0.747 vs null mean 0.503,
p = 0.010). Full reproduction
assets are in the public repository: scripts/00_clean_raw.py, scripts/01_build_real_data.py,
the four data splits, docs/Dataset_Provenance.md, and a README with run instructions.

[4. Difficulties encountered and how they were addressed]

First, the original synthetic dataset had a random repurchase label: no feature engineering or
window resizing could raise AUC above chance, so we switched to a real transaction dataset
rather than report a meaningless result. Second, the repurchase rate is about 71%, so a trivial
all-positive classifier obtains F1 = 0.831 and beats several real models on F1; we therefore
report AUC, PR-AUC and balanced accuracy alongside F1 and keep threshold selection on the
validation set only. Third, leakage risk was controlled by a strict observation/prediction
time split and by fitting scalers, SMOTE and K-Means inside training folds only.

[5. What we learned from the project]

A label is only as good as the question it encodes: when the label is independent of the
features, no amount of modelling can recover signal, so we learned to audit label-feature
dependence before investing in experiments. We learned to treat leakage as a design constraint
rather than a cleanup step, fitting every learned transformation on training data only. We also
learned that adding features does not guarantee improvement: the 20 behavioural features raise
cross-validated AUC by only about 0.007 (fold SD 0.015; McNemar p = 0.057), so most of their
information is already contained in RFM, and segmentation proved more useful for profiling
than for prediction. Finally, under class imbalance a single metric such as F1 can be
misleading, and robust conclusions require confidence intervals, permutation tests and
held-out evaluation.

---
Reporting notes (internal — do not paste into the submission):
- The number to quote for the final model is test AUC 0.721 (CI 0.671-0.770), NOT the earlier
  0.715->0.725 or any validation-only peak; those figures conflict with B/C's final audit.
- Section 3's repo-link sentence is satisfied by github_repo/README.md once it is pushed; the
  link must be a real, openable URL, otherwise the whole group report fails requirement 3.
- Sections 4 and 5 are shared narrative: coordinate with B/C so the same point is not repeated
  three times in a two-page report.
