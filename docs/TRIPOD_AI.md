# TRIPOD+AI mapping (OPT demonstration)

Collins GS, et al. BMJ 2024;385:e078378. Items addressed by this repository for the OPT demonstration.
This is a methods demonstration, not a model intended for use.

| Item | Where |
|---|---|
| Title/abstract: development + validation, outcome, population | README "OPT demonstration" |
| Background and objectives | docs/SPEC.md; README introduction |
| Source of data, dates, setting | README "Data"; scripts/download_opt.py (OPT trial, 4 US centres; dates in Michalowicz et al. 2006) |
| Eligibility | OPT trial eligibility; complete-case rule in `build_cohort` (outcome + all 15 features) |
| Outcome definition and timing | <= 4 sites PD >= 5 mm at visit 5 (29-32 weeks' gestation); `engineer_opt` |
| Predictors (definition, timing, blinding) | baseline features in `FEATURE_GROUPS`; treatment variables are post-randomisation, pre-outcome |
| Sample size | 320 analysed, 181 events, 15 features, 139 in the smaller class = 9.3 per feature (results/opt_cohort.json) |
| Missing data | complete-case; flow in results/opt_cohort.json; sensitivity without microbiology on all 659 with an outcome |
| Analytical methods | models.py (fixed hyperparameters), evaluate.py (ladder) |
| Class imbalance | none applied (56% events) |
| Fairness | per-centre results reported; race/ethnicity are features, subgroup performance by race not reported (limitation) |
| Model output | probability; threshold 0.5 for F1/accuracy |
| Training vs evaluation data | apparent vs OOB vs CV vs leave-one-centre-out |
| Performance measures with CIs | AUROC, AUPRC, F1, Brier, calibration intercept/slope, bootstrap 95% CIs |
| Model updating | not done |
| Participant flow | results/opt_cohort.json |
| Limitations | README "Limitations" |
| Usability / implementation | not intended for use; research and education only |
| Funding / conflicts | none |
| Code and data availability | this repository (MIT); data by script from public-use sources |
