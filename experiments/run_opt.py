"""Full OPT analysis -> results/*.json and docs/figures/*.png.

Run: python scripts/download_opt.py && python experiments/run_opt.py
CPU only; about 10-15 minutes on 2 cores.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from perioresponse.cli import _jsonable
from perioresponse.data import FEATURE_GROUPS, build_cohort, engineer_opt, load_opt_csv
from perioresponse.evaluate import (
    apparent,
    cross_validated,
    full_ladder,
    heldout_group_importance,
    impurity_importance,
    leave_one_centre_out,
    paired_auroc_difference,
)
from perioresponse.metrics import all_metrics, auroc_ci_halfwidth, bootstrap_ci, net_benefit
from perioresponse.models import MODEL_NAMES

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
SEED = 2026
REPEATS = 10
BOOT = 100


def dump(name: str, obj) -> None:
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(_jsonable(obj), indent=2))
    print("wrote", name, flush=True)


def paired_comparison(X, y, centres) -> dict:
    """RF (paper config.) minus one-feature logistic, same patients: CV (repeat-averaged out-of-fold
    probabilities) and leave-one-centre-out (per centre and pooled), paired bootstrap 95% CIs."""
    X1 = X[["n_sites_pd_ge5"]]
    p_rf = cross_validated("rf_paper", X, y, n_repeats=REPEATS, seed=SEED)["oof_mean_probability"]
    p_1 = cross_validated("logistic", X1, y, n_repeats=REPEATS, seed=SEED)["oof_mean_probability"]
    lo_rf = leave_one_centre_out("rf_paper", X, y, centres, seed=SEED, n_boot=10)["probabilities"]
    lo_1 = leave_one_centre_out("logistic", X1, y, centres, seed=SEED, n_boot=10)["probabilities"]
    out = {
        "cv": paired_auroc_difference(y, p_rf, p_1, seed=SEED),
        "loco_pooled": paired_auroc_difference(y, lo_rf, lo_1, seed=SEED),
        "loco_per_centre": {},
    }
    for c in sorted(set(centres)):
        m = centres == c
        if 0 < y[m].sum() < m.sum():
            out["loco_per_centre"][c] = paired_auroc_difference(y[m], lo_rf[m], lo_1[m], seed=SEED)
    d = [v["difference"] for v in out["loco_per_centre"].values()]
    out["loco_mean_per_centre_difference"] = float(np.mean(d))
    return out


def main(csv: str = "data/opt.csv") -> None:
    eng = engineer_opt(load_opt_csv(ROOT / csv))
    main_c = build_cohort(eng)
    X, y = main_c.xy()
    centres = main_c.frame["centre"].to_numpy()

    # 1. cohort and site-count recovery
    with_v5 = eng[eng["V5_n_sites"].notna()]
    cohort = {
        "flow_main": main_c.flow,
        "flow_unambiguous": build_cohort(eng, require_unambiguous=True).flow,
        "flow_not_at_endpoint_at_baseline": build_cohort(eng, exclude_baseline_endpoint=True).flow,
        "site_count_recovery": {
            "baseline_recovered": int(eng["BL_n_sites"].notna().sum()),
            "baseline_unambiguous": int(eng["BL_n_unambiguous"].sum()),
            "visit5_recovered": int(with_v5.shape[0]),
            "visit5_unambiguous": int(eng["V5_n_unambiguous"].sum()),
            "enrolled": int(len(eng)),
            "visit5_pd5_reported": int(load_opt_csv(ROOT / csv)["V5..PD.5"].replace("", np.nan).notna().sum()),
            "baseline_sites_median": float(eng["BL_n_sites"].median()),
            "baseline_minus_visit5_sites_median_abs": float(
                (eng["BL_n_sites"] - eng["V5_n_sites"]).abs().median()
            ),
        },
        "by_centre": {
            c: {"n": int((centres == c).sum()), "events": int(y[centres == c].sum())}
            for c in sorted(set(centres))
        },
        "endpoint_rate_by_arm": {
            "treated": float(y[X["treated"].to_numpy() == 1].mean()),
            "control": float(y[X["treated"].to_numpy() == 0].mean()),
            "n_treated": int((X["treated"] == 1).sum()),
            "n_control": int((X["treated"] == 0).sum()),
        },
        "baseline_at_endpoint_rate": float(main_c.frame["baseline_at_endpoint"].mean()),
        "events_per_variable_smaller_class": float(min(y.sum(), len(y) - y.sum()) / X.shape[1]),
        "complete_case_endpoint_rate_by_centre": {
            c: {
                "all_with_outcome": float(eng.loc[(eng["centre"] == c) & eng["endpoint_reached"].notna(), "endpoint_reached"].mean()),
                "complete_case": float(y[centres == c].mean()),
            }
            for c in sorted(set(centres))
        },
        "endpoint_rate_all_with_outcome": float(eng["endpoint_reached"].mean()),
    }
    dump("opt_cohort.json", cohort)

    # 2. evaluation ladder, all models
    ladders = {}
    for m in MODEL_NAMES:
        ladders[m] = full_ladder(m, X, y, centres, seed=SEED, n_repeats=REPEATS, n_boot_optimism=BOOT)
        print(m, "done", flush=True)
    # single-feature reference: baseline number of sites with PD >= 5 mm, logistic regression
    X1 = X[["n_sites_pd_ge5"]]
    ladders["single_feature_logistic"] = full_ladder(
        "logistic", X1, y, centres, seed=SEED, n_repeats=REPEATS, n_boot_optimism=BOOT
    )
    ladders["paired_rf_minus_single_feature"] = paired_comparison(X, y, centres)
    dump("opt_ladder.json", ladders)

    # 3. sensitivity cohorts (paper model)
    no_micro = {g: f for g, f in FEATURE_GROUPS.items() if g != "microbiological"}
    arm_only = {**FEATURE_GROUPS, "treatment": ["treated"]}
    sens = {}
    for key, kw in {
        "unambiguous_site_counts": {"require_unambiguous": True},
        "not_at_endpoint_at_baseline": {"exclude_baseline_endpoint": True},
        "no_microbiology_all_with_outcome": {"groups": no_micro},
        "no_microbiology_not_at_endpoint_at_baseline": {"groups": no_micro, "exclude_baseline_endpoint": True},
        "randomised_arm_only_treatment_feature": {"groups": arm_only},
    }.items():
        c = build_cohort(eng, **kw)
        Xs, ys = c.xy()
        cs = c.frame["centre"].to_numpy()
        sens[key] = {
            "rf_paper": full_ladder("rf_paper", Xs, ys, cs, seed=SEED, n_repeats=REPEATS, n_boot_optimism=BOOT),
            "single_feature_logistic": full_ladder(
                "logistic", Xs[["n_sites_pd_ge5"]], ys, cs, seed=SEED, n_repeats=REPEATS, n_boot_optimism=BOOT
            ),
            "flow": c.flow,
            "paired_rf_minus_single_feature": paired_comparison(Xs, ys, cs),
        }
        print(key, "done", flush=True)
    dump("opt_sensitivity.json", sens)

    # 4. importance three ways
    rf = apparent("rf_paper", X, y, SEED)["model"]
    imp = {
        "impurity": impurity_importance(rf, main_c.groups, main_c.features),
        "heldout": heldout_group_importance(
            "rf_paper", X, y, main_c.groups, n_repeats=5, n_perm=5, seed=SEED
        ),
    }
    dump("opt_importance.json", imp)

    # 5. calibration + decision curves from out-of-sample predictions
    cv = cross_validated("rf_paper", X, y, n_repeats=REPEATS, seed=SEED)
    p_cv = cv["oof_mean_probability"]
    lo = leave_one_centre_out("rf_paper", X, y, centres, seed=SEED, n_boot=1000)
    p_lo = lo["probabilities"]
    p_app = rf.predict_proba(X)[:, 1]
    th = np.round(np.arange(0.05, 0.96, 0.05), 2)
    bins = np.linspace(0, 1, 11)

    def cal_table(p):
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        return [
            {"bin": i, "n": int((idx == i).sum()), "mean_p": float(p[idx == i].mean()), "obs": float(y[idx == i].mean())}
            for i in range(10)
            if (idx == i).sum() > 0
        ]

    cal = {
        "apparent": {"metrics": all_metrics(y, p_app), "table": cal_table(p_app)},
        "cv_mean_oof": {"metrics": all_metrics(y, p_cv), "ci": bootstrap_ci(y, p_cv, seed=SEED), "table": cal_table(p_cv)},
        "leave_one_centre_out": {"metrics": all_metrics(y, p_lo), "ci": bootstrap_ci(y, p_lo, seed=SEED), "table": cal_table(p_lo)},
        "decision_curve_cv": net_benefit(y, p_cv, th),
        "decision_curve_loco": net_benefit(y, p_lo, th),
        "decision_curve_apparent": net_benefit(y, p_app, th),
    }
    dump("opt_calibration.json", cal)

    # 6. precision planning for external validation
    plan = {
        "paper_external": {  # Feher et al. 2025, Table 1: external set 78 patients, 32 reached the endpoint
            "auc": 0.76,
            "prevalence": 32 / 78,
            "n": 78,
            "halfwidth": auroc_ci_halfwidth(0.76, 78, 32 / 78),
        },
        "curve": {
            str(n): auroc_ci_halfwidth(0.76, n, 32 / 78) for n in (50, 78, 100, 150, 200, 300, 500, 1000)
        },
        "n_for_halfwidth_0.05": next(n for n in range(10, 5000) if auroc_ci_halfwidth(0.76, n, 32 / 78) <= 0.05),
        "opt_centres": {
            c: auroc_ci_halfwidth(
                max(0.5, lo["per_centre"][c]["auroc"]), lo["per_centre"][c]["n"], lo["per_centre"][c]["events"] / lo["per_centre"][c]["n"]
            )
            for c in lo["per_centre"]
        },
    }
    dump("opt_precision.json", plan)

    try:
        import matplotlib

        matplotlib.use("Agg")
        make_figures(ladders, imp, cal)
    except ImportError:  # pragma: no cover
        print("matplotlib not installed; skipping figures")


def make_figures(ladders, imp, cal) -> None:
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})

    # ladder figure
    names = ["rf_paper", "gradient_boosting", "logistic", "svm", "knn", "single_feature_logistic"]
    labels = ["RF (paper config.)", "Grad. boosting", "Logistic", "SVM", "KNN", "1-feature logistic"]
    rungs = [
        ("Apparent", lambda r: r["apparent"]["auroc"]),
        ("Out-of-bag", lambda r: r.get("oob", {}).get("auroc", np.nan)),
        ("5-fold CV (10 repeats)", lambda r: r["cv"]["auroc"]["mean"]),
        ("Bootstrap-corrected", lambda r: r["bootstrap_optimism"]["corrected"]["auroc"]),
        ("Leave-one-centre-out, pooled", lambda r: r["leave_one_centre_out"]["pooled"]["auroc"]),
        ("Leave-one-centre-out, per-centre mean", lambda r: r["leave_one_centre_out"]["auroc_mean_per_centre"]),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    w = 0.13
    xs = np.arange(len(names))
    colors = ["#2a6f97", "#61a5c2", "#a9d6e5", "#e9c46a", "#e76f51", "#9b2226"]
    for i, (rn, f) in enumerate(rungs):
        ax.bar(xs + (i - 2.5) * w, [f(ladders[n]) for n in names], w, label=rn, color=colors[i])
    ax.set_xticks(xs, labels, rotation=15)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("AUROC")
    ax.legend(ncol=3, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    ax.set_title("OPT trial: AUROC by evaluation rung")
    fig.tight_layout()
    fig.savefig(FIG / "ladder_auroc.png", dpi=200)
    plt.close(fig)

    # importance figure
    groups = list(imp["impurity"]["group"].keys())
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    axs[0].barh(groups, [imp["impurity"]["group"][g] for g in groups], color="#2a6f97")
    axs[0].set_title("Impurity (sum = 1)")
    axs[1].barh(groups, [imp["heldout"]["permutation_auroc_drop"][g] for g in groups], color="#e9c46a")
    axs[1].set_title("Held-out permutation\n(AUROC drop)")
    axs[2].barh(groups, [imp["heldout"]["refit_auroc_drop"][g] for g in groups], color="#e76f51")
    axs[2].set_title("Drop-group refit\n(AUROC drop)")
    for a in axs[1:]:
        a.set_yticklabels([])
        a.axvline(0, color="k", lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "importance.png", dpi=200)
    plt.close(fig)

    # calibration + DCA
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for key, lab, col in [
        ("apparent", "Apparent", "#2a6f97"),
        ("cv_mean_oof", "5-fold CV", "#e9c46a"),
        ("leave_one_centre_out", "Leave-one-centre-out", "#e76f51"),
    ]:
        t = cal[key]["table"]
        axs[0].plot([r["mean_p"] for r in t], [r["obs"] for r in t], "o-", ms=3, label=lab, color=col)
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.6)
    axs[0].set_xlabel("Predicted probability")
    axs[0].set_ylabel("Observed proportion")
    axs[0].set_title("Calibration (deciles of risk)")
    axs[0].legend(fontsize=7)
    dc = cal["decision_curve_loco"]
    axs[1].plot(dc["threshold"], dc["model"], color="#e76f51", label="RF, leave-one-centre-out")
    dc2 = cal["decision_curve_cv"]
    axs[1].plot(dc2["threshold"], dc2["model"], color="#e9c46a", label="RF, 5-fold CV (mean of 10 repeats)")
    axs[1].plot(dc["threshold"], dc["treat_all"], "k:", label="All reach endpoint")
    axs[1].plot(dc["threshold"], dc["treat_none"], "k-", lw=0.5, label="None")
    axs[1].set_ylim(-0.05, 0.65)
    axs[1].set_xlabel("Threshold probability")
    axs[1].set_ylabel("Net benefit")
    axs[1].set_title("Decision curves")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "calibration_dca.png", dpi=200)
    plt.close(fig)
    print("figures written", flush=True)


def figures_only() -> None:
    """Redraw figures from results/*.json without re-running the analysis."""
    import matplotlib

    matplotlib.use("Agg")
    load = lambda n: json.loads((RES / n).read_text())  # noqa: E731
    make_figures(load("opt_ladder.json"), load("opt_importance.json"), load("opt_calibration.json"))


if __name__ == "__main__":
    if sys.argv[1:] == ["--figures-only"]:
        figures_only()
    else:
        main(*sys.argv[1:])
