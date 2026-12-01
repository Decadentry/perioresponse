# Changelog

## 1.0.0 - 2026-12-01
First public release.
- Evaluation ladder: apparent, out-of-bag, repeated stratified CV, Harrell bootstrap optimism correction,
  leave-one-centre-out.
- Metrics: AUROC, AUPRC, F1, accuracy, Brier, calibration intercept and slope, bootstrap CIs, decision curves,
  AUROC CI planning for external validation.
- Importance: impurity, held-out group permutation, drop-group refits.
- Models: Random Forest with the hyperparameters reported by Feher et al. (2025), logistic regression,
  gradient boosting, SVM, KNN.
- OPT trial demonstration (download script, site-count recovery, sensitivity analyses), CLI
  `demo | opt | evaluate | plan`, tests on Python 3.10-3.12.
