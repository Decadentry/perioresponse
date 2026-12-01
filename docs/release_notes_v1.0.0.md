First public release of **perioresponse**, an evaluation ladder for periodontal treatment-response prediction models.

- Ladder: apparent, out-of-bag, repeated stratified CV, Harrell bootstrap optimism, leave-one-centre-out (per centre, per-centre mean, pooled).
- Calibration intercept/slope, bootstrap CIs, decision curves, paired AUROC comparison, external-validation CI planning.
- Importance: impurity, held-out group permutation, drop-group refit.
- Models: Random Forest with the hyperparameters reported by Feher et al. (J Periodontol 2025, doi:10.1002/JPER.24-0737), logistic, gradient boosting, SVM, KNN.
- Reproducible demonstration on the public OPT periodontal therapy trial (4 US centres; download script, data not redistributed).
- Technical note (PDF) attached.

Independent implementation on different data; not a re-analysis of the source study. Research and education use only; not a medical device.
