# perioresponse - specification

## Problem
Feher et al. (J Periodontol 2025;96(11):1199-1212, doi:10.1002/JPER.24-0737) trained a Random Forest on 18
baseline demographic, clinical, microbiological and treatment-related features of 414 patients from South American
RCTs to predict whether a patient reaches the clinical endpoint "at most 4 sites with probing pocket depth (PPD)
>= 5 mm" one year after periodontal treatment. They report internal AUROC 0.93 (evaluated on the training data),
an out-of-bag (OOB) score of 0.71, and external AUROC 0.76 on 78 patients from North America/Europe.
The raw RCT data are not public and no code is public.

## What the paper does (in our words)
Patient-level features engineered from site-level charts; binary endpoint at a 50% threshold; Random Forest
(200 trees, max depth 5, 10 features per split, max 20 leaves, >= 8 samples per leaf, >= 10 per split);
benchmarks XGBoost/SVM/KNN; metrics AUROC, AUPRC, F1, OOB score, calibration-in-the-large, calibration slope,
decision curves; impurity-based feature importance grouped by feature family; partial dependence.

## What we add (the edges)
1. An open, tested Python package and CLI that runs the same workflow on any patient-level CSV with declared
   feature groups.
2. An evaluation ladder that separates apparent (training-data) performance from honest estimates:
   apparent -> OOB -> repeated stratified cross-validation -> Harrell bootstrap optimism correction ->
   leave-one-centre-out external validation.
3. Calibration (intercept, slope with bootstrap CIs), Brier score, decision-curve net benefit.
4. Importance three ways: impurity (as in the paper), permutation on held-out folds, and drop-group refits.
5. Precision planning for external validation: expected 95% CI width of AUROC versus external sample size.
6. A public demonstration on the OPT trial (Obstetrics and Periodontal Therapy; NCT00066131), the only public
   periodontal RCT data set we found with clinical, microbiological, treatment and demographic baseline variables,
   four centres and a post-treatment periodontal chart.

## Data and licence
OPT public-use person-level data (Hodges & Michalowicz, DRUM doi:10.13020/D6KW2D; distributed by the TSHS
teaching portal and the MIT-licensed R package medicaldata). Downloaded by scripts/download_opt.py, never
committed. Acknowledgement statement requested by the OPT Study Group is reproduced in the README.

Adaptations (stated everywhere): pregnant women, mechanical therapy (scaling and root planing) vs delayed therapy,
no antibiotics, outcome at visit 5 (29-32 weeks gestation, roughly 3-4 months after baseline) instead of 1 year,
7 plaque species (qPCR) instead of 40 (checkerboard), site counts recovered from the published percentages
(number of examined sites inferred from the common denominator of %PD>=4, %PD>=5 and %BOP).

## Metrics
AUROC, AUPRC, F1 at 0.5, accuracy, Brier, calibration intercept and slope, net benefit; bootstrap 95% CIs.

## Acceptance criteria
- `pip install -e .` then `perioresponse demo` runs on synthetic data without downloads.
- Tests pass on Python 3.10-3.12; ruff clean.
- All numbers in README/tech note come from results/*.json.

## Repo
Name: perioresponse. One line: "Evaluation ladder for periodontal treatment-response models: apparent vs
out-of-bag vs cross-validated vs leave-one-centre-out, with calibration and decision curves (OPT trial demo)."
Topics: dental-ai, oral-health, periodontology, periodontitis, prediction-model, random-forest, calibration,
external-validation, tripod-ai, reproducibility.
