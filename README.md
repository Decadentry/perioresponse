# perioresponse

[![tests](https://github.com/Decadentry/perioresponse/actions/workflows/tests.yml/badge.svg)](https://github.com/Decadentry/perioresponse/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24758742.svg)](https://doi.org/10.5281/zenodo.24758742)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue.svg)](pyproject.toml)

**An evaluation ladder for periodontal treatment-response prediction models.**
`perioresponse` runs a treatment-response classifier through an *evaluation ladder*: apparent (training-data)
performance, out-of-bag, repeated cross-validation, bootstrap optimism correction and leave-one-centre-out
external validation, with calibration, decision curves, three kinds of feature importance and sample-size
planning for external validation. It ships a reproducible demonstration on the public OPT periodontal therapy
trial (4 US centres).

> **Research and education use only. Not a medical device.** Do not use it to make decisions about patients.

The workflow follows the study design of Feher et al., *Machine learning-assisted prediction of clinical responses
to periodontal treatment*, J Periodontol 2025;96(11):1199-1212,
[doi:10.1002/JPER.24-0737](https://doi.org/10.1002/JPER.24-0737). That study's data and code are not public;
this is an **independent implementation** (no code reused) applied to a **different, public data set**, so its
numbers are not a re-analysis of the paper and are not directly comparable with it. The authors have not reviewed
or endorsed this tool.

## Quickstart

```bash
pip install git+https://github.com/Decadentry/perioresponse
perioresponse demo                       # synthetic data, no download, about 30 s
perioresponse plan --auc 0.76 --prevalence 0.41 --n 78 200 500
```

Your own patient-level CSV (one row per patient, binary 0/1 outcome):

```bash
perioresponse evaluate mydata.csv --outcome endpoint --features n_deep_sites,bop_pct,treated \
    --centre site --model rf_paper --out results.json
```

Reproduce the OPT analysis (about 10 minutes on 2 CPU cores):

```bash
git clone https://github.com/Decadentry/perioresponse && cd perioresponse
pip install -e ".[data,figures]"
python scripts/download_opt.py          # writes data/opt.csv (not redistributed here)
python experiments/run_opt.py           # writes results/*.json and docs/figures/*.png
perioresponse opt data/opt.csv          # quick ladder for the paper-configured Random Forest
perioresponse opt data/opt.csv --exclude-baseline-endpoint   # only patients not at the endpoint at baseline
```

CLI defaults are lighter than the published analysis (`--repeats 5 --boot 50`; `experiments/run_opt.py` uses
10 CV repeats and 100 bootstrap replicates). `evaluate` needs numeric features, a 0/1 outcome and at least 10
patients in each outcome class; leave-one-centre-out runs only when `--centre` is given.

## What it does

| Rung | What it estimates |
|---|---|
| Apparent | performance on the data used for fitting (optimistic) |
| Out-of-bag (Random Forest) | each patient scored only by trees that did not see them |
| Repeated stratified 5-fold CV | 10 repeats, metrics on pooled out-of-fold predictions |
| Bootstrap optimism correction | Harrell's method (Harrell et al. 1996; Steyerberg et al. 2001) |
| Leave-one-centre-out | train on the other centres, test on the held-out centre; reported per centre, as the mean of per-centre AUROCs, and pooled |

Metrics: AUROC, AUPRC, F1 and accuracy at 0.5, Brier score, calibration intercept and slope (logistic
recalibration), bootstrap 95% CIs, decision-curve net benefit (Vickers and Elkin 2006).
Importance: mean decrease in impurity (as reported in the paper), held-out permutation by feature group, and
drop-group refits. Paired comparison: AUROC difference between two models on the same patients with a paired
bootstrap 95% CI. Planning: expected 95% CI half-width of an external AUROC (Hanley and McNeil 1982).

Models: `rf_paper` (the paper's reported Random Forest hyperparameters: 200 trees, depth 5, 10 features per
split, 20 leaves, >= 8 per leaf, >= 10 per split), `logistic`, `gradient_boosting` (scikit-learn histogram
gradient boosting, in place of XGBoost), `svm` (Platt-scaled), `knn` (fixed settings, no tuning).

## OPT demonstration

**Data.** Obstetrics and Periodontal Therapy (OPT) trial public-use data (Michalowicz et al., NEJM 2006;
Hodges and Michalowicz, DRUM [doi:10.13020/D6KW2D](https://doi.org/10.13020/D6KW2D)): pregnant women with
periodontitis randomised to scaling and root planing during pregnancy or after delivery, 4 centres
(KY, MN, MS, NY).

**Mapping to the paper's design** (all differences are deliberate and listed):

| | Feher et al. 2025 | perioresponse on OPT |
|---|---|---|
| Endpoint | <= 4 sites with PPD >= 5 mm at 1 year | <= 4 sites with PD >= 5 mm at visit 5 (29-32 weeks' gestation, about 3-4 months after baseline) |
| Demographic | age, sex | age, Black, Hispanic (all participants female) |
| Clinical | sites PPD <5 / >=5, CAL <5 / >=5, %BoP, %plaque | sites PD <5 / >=5, CAL <3 / >=3, %BOP, plaque index |
| Microbiological | 7 complexes, 40 species (checkerboard) | red complex, orange complex, *A. actinomycetemcomitans* (7 species, qPCR, log10) |
| Treatment | metronidazole dose, amoxicillin dose, antibiotic days | treated during pregnancy (randomised arm), treatment hours, local anaesthesia (the last two are recorded during therapy; a sensitivity analysis keeps the randomised arm only) |
| External test | 78 patients, other continents | each of 4 centres held out in turn |

Site counts are not in the public file, only percentages of examined sites. `perioresponse` recovers the number
of examined sites as the common integer denominator of %PD>=4, %PD>=5 and %BOP (multiples of 6 preferred), then
converts percentages to counts (falling back to the two PD percentages when %BOP has another denominator).
A denominator was recovered for all 823 baseline and all 659 reported visit-5 charts; it was unique for 671 and
542 of them, and a sensitivity analysis restricted to unambiguous charts is reported below.

**Cohort** (`results/opt_cohort.json`). 823 enrolled; 659 with a visit-5 chart; 320 with complete features
(microbiology was measured in a subsample), 181 reaching the endpoint (57%); 15 features; 139 patients in the
smaller outcome class, i.e. 9.3 per feature. 130 of 320 (41%) already met the endpoint at baseline. Endpoint rate:
70% treated during pregnancy (n = 149) vs 44% control (n = 171). Complete-case selection changed endpoint rates
within centres (NY 57% of all with an outcome vs 73% in the complete cases; MN 26% vs 19%), so analyses without
microbiology on all 659 are reported as well.

**Evaluation ladder, AUROC** (`results/opt_ladder.json`; per-centre mean = mean of the 4 held-out-centre AUROCs):

| Model | Apparent | Out-of-bag | 5-fold CV (10x) | Bootstrap-corrected | Leave-one-centre-out pooled | per-centre mean |
|---|---|---|---|---|---|---|
| RF, paper configuration | 0.959 | 0.882 | 0.882 | 0.918 | 0.859 | 0.817 |
| Gradient boosting | 0.997 | - | 0.871 | 0.958 | 0.829 | 0.786 |
| Logistic regression | 0.903 | - | 0.872 | 0.879 | 0.823 | 0.766 |
| SVM | 0.948 | - | 0.864 | 0.903 | 0.812 | 0.791 |
| KNN | 0.871 | - | 0.837 | 0.836 | 0.797 | 0.782 |
| **One feature: baseline sites with PD >= 5 mm (logistic)** | 0.882 | - | 0.875 | 0.883 | 0.858 | 0.826 |

Random Forest, paper configuration: apparent accuracy 0.881 vs out-of-bag accuracy 0.822; calibration slope 1.76
on the training data vs 1.01 out-of-fold (mean over 10 CV repeats; range 0.98-1.04) and 1.03 pooled
leave-one-centre-out (bootstrap 95% CI 0.82-1.31). Held-out centres: KY 0.781 (95% CI 0.635-0.899),
MN 0.707 (0.563-0.848), MS 0.874 (0.778-0.943), NY 0.908 (0.825-0.969); per-centre calibration slopes 0.59 to 1.99.

![AUROC by evaluation rung](docs/figures/ladder_auroc.png)

**Random Forest vs one feature, paired** (AUROC difference RF minus one-feature logistic, paired bootstrap 95% CI;
`paired_rf_minus_single_feature` in `results/opt_ladder.json` and `results/opt_sensitivity.json`):

| Cohort | n (events) | CV | Leave-one-centre-out pooled | per-centre mean difference |
|---|---|---|---|---|
| Main (complete cases) | 320 (181) | +0.009 (-0.013 to 0.028) | +0.000 (-0.025 to 0.027) | -0.008 |
| Unambiguous site counts only | 221 (126) | -0.002 (-0.026 to 0.022) | -0.008 (-0.044 to 0.026) | -0.045 |
| Randomised arm as the only treatment feature | 320 (181) | +0.004 (-0.015 to 0.021) | +0.003 (-0.020 to 0.029) | -0.011 |
| Not at endpoint at baseline | 190 (62) | +0.066 (0.010 to 0.122) | +0.057 (0.002 to 0.109) | -0.010 |
| No microbiology, all with outcome | 659 (353) | +0.037 (0.019 to 0.056) | +0.028 (0.007 to 0.048) | +0.011 |
| No microbiology, not at endpoint at baseline | 422 (141) | +0.086 (0.040 to 0.132) | +0.101 (0.051 to 0.148) | -0.017 |

In the last cohort the per-centre differences ranged from +0.109 (MN, 95% CI 0.045 to 0.173) to -0.246
(MS, -0.425 to -0.071).

**Importance** (`results/opt_importance.json`). Impurity importance by group: clinical 0.766,
microbiological 0.117, treatment 0.101, demographic 0.016 (baseline sites with PD >= 5 mm alone 0.561).
Held-out drop in CV AUROC (full model 0.882): permuting the group: clinical 0.298, treatment 0.029,
microbiological 0.006, demographic -0.001; refitting without the group: clinical 0.128, treatment 0.022,
microbiological -0.001, demographic -0.002. Impurity shares and AUROC drops are on different scales, but both
held-out measures give the microbiological group almost no weight where impurity gives it 0.117
(Strobl et al. 2007 describe impurity bias towards continuous features).

![Importance three ways](docs/figures/importance.png)

**Calibration and decision curves** (`results/opt_calibration.json`). Here a "positive" prediction means
*reaching* the endpoint, and "all" means assuming every patient will. At a threshold of 0.5 the net benefit of the
out-of-fold predictions is 0.381 vs 0.131 for assuming every patient reaches the endpoint.

![Calibration and decision curves](docs/figures/calibration_dca.png)

**External-validation precision** (`results/opt_precision.json`). For AUROC 0.76 and 41% prevalence (the external
set of Feher et al., Table 1: 32 of 78 reached the endpoint), the expected 95% CI half-width is +/-0.112 with
78 patients, +/-0.070 with 200 and +/-0.044 with 500; about 389 patients are needed for +/-0.05.

### What this means (and what it does not)

1. On OPT, apparent performance overstates out-of-sample discrimination for every flexible model
   (Random Forest 0.959 apparent vs 0.882 CV; calibration slope 1.76 vs 1.01). The out-of-bag estimate matched
   CV (0.882 vs 0.882), so for a Random Forest the out-of-bag metrics, not training-data metrics, are the
   internal estimate to report.
2. Harrell's bootstrap correction stayed optimistic for the tree ensembles (Random Forest 0.918, gradient boosting
   0.958 vs 0.882 and 0.871 by CV), most likely because bootstrap samples repeat patients, which flexible models
   fit closely.
3. With all patients, the multivariable models matched but did not beat one baseline feature (sites with
   PD >= 5 mm); 41% of patients already met the endpoint at baseline. Among patients not at the endpoint at
   baseline - the treatment-response question proper - the Random Forest was better in CV and pooled
   leave-one-centre-out (+0.066 and +0.057 AUROC; +0.086 and +0.101 without microbiology on 422 patients), but
   not on the mean of per-centre AUROCs, and the gain changed sign between centres. Pooled leave-one-centre-out
   AUROC partly rewards separating centres with different event rates (MN 19% vs 70-74% elsewhere), so the
   per-centre values are the stricter test.
4. These are OPT results only (pregnant women, mechanical therapy, short follow-up). They say nothing directly
   about the paper's model, cohort or 1-year outcome.

## Limitations

Different population, therapy, follow-up and microbiology panel from the source paper; complete-case analysis
(320 of 659 with an outcome, driven by the microbiology subsample; it shifts within-centre endpoint rates, see
the no-microbiology analyses); two treatment features recorded during therapy; site counts recovered from rounded
percentages (ambiguous for some charts; sensitivity analysis provided); no hyperparameter tuning; centres are
US sites of one trial, so leave-one-centre-out is a weaker test than validation on another population;
bootstrap CIs do not account for model-refitting variability.

## Intended use

Teaching and methods research on prediction-model evaluation in periodontology; auditing a treatment-response
model before claiming internal or external validity. Not for clinical decision-making. Reporting items are mapped
to TRIPOD+AI in [docs/TRIPOD_AI.md](docs/TRIPOD_AI.md).

## Data acknowledgement

We thank the OPT Study Group for collecting these data and making them publically available. See N Engl J Med
2006;355:1885-94 for a full listing of the Study Group. The OPT Study was funded by a grant (UO1 DE014338) from
the National Institute of Dental and Craniofacial Research. The data are downloaded by script from the R package
`medicaldata` (MIT licence) and are not redistributed in this repository.

## How to cite

Boustani Hezarani H. perioresponse: an evaluation ladder for periodontal treatment-response prediction models
(v1.0.0). Decadentry; 2026. doi:10.5281/zenodo.24758742 (all versions: doi:10.5281/zenodo.24758741).

Technical note (5 pages, PDF): [docs/technical_note.pdf](docs/technical_note.pdf), also on Zenodo:
doi:[10.5281/zenodo.24758778](https://doi.org/10.5281/zenodo.24758778).

Please also cite the source study: Feher B, de Souza Oliveira EH, Mendes Duarte P, Werdich AA, Giannobile WV,
Feres M. Machine learning-assisted prediction of clinical responses to periodontal treatment.
J Periodontol. 2025;96(11):1199-1212. doi:10.1002/JPER.24-0737.

## References

- Feres M, et al. Proposal of a clinical endpoint for periodontal trials: the treat-to-target approach.
  J Int Acad Periodontol. 2020;22(2):41-53. PMID 32224549.
- Michalowicz BS, et al. Treatment of periodontal disease and the risk of preterm birth. N Engl J Med.
  2006;355(18):1885-94. doi:10.1056/NEJMoa062249.
- Harrell FE, Lee KL, Mark DB. Multivariable prognostic models. Stat Med. 1996;15(4):361-87.
- Steyerberg EW, et al. Internal validation of predictive models. J Clin Epidemiol. 2001;54(8):774-81.
  doi:10.1016/S0895-4356(01)00341-9.
- Van Calster B, et al. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17:230.
  doi:10.1186/s12916-019-1466-7.
- Vickers AJ, Elkin EB. Decision curve analysis. Med Decis Making. 2006;26(6):565-74.
  doi:10.1177/0272989X06295361.
- Hanley JA, McNeil BJ. The meaning and use of the area under a ROC curve. Radiology. 1982;143(1):29-36.
- Strobl C, et al. Bias in random forest variable importance measures. BMC Bioinformatics. 2007;8:25.
  doi:10.1186/1471-2105-8-25.
- Collins GS, et al. TRIPOD+AI statement. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378.

## Licence

MIT, (c) 2026 Hossein Boustani Hezarani / Decadentry. See [LICENSE](LICENSE).
