"""Command-line interface: ``perioresponse demo | evaluate | opt | plan``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .data import OUTCOME, build_cohort, engineer_opt, load_opt_csv, synthetic_cohort
from .evaluate import full_ladder
from .metrics import auroc_ci_halfwidth
from .models import MODEL_NAMES

DISCLAIMER = "Research and education use only. Not a medical device."


def _fmt(res: dict) -> str:
    rows = [("apparent (training data)", res["apparent"])]
    if "oob" in res:
        rows.append(("out-of-bag", res["oob"]))
    cv = {k: v["mean"] for k, v in res["cv"].items()}
    rows.append(("repeated 5-fold CV (mean)", cv))
    rows.append(("bootstrap optimism-corrected", res["bootstrap_optimism"]["corrected"]))
    if "leave_one_centre_out" in res:
        rows.append(("leave-one-centre-out (pooled)", res["leave_one_centre_out"]["pooled"]))
    lines = [f"{'estimate':32s} {'AUROC':>6s} {'AUPRC':>6s} {'F1':>6s} {'Brier':>6s} {'slope':>6s}"]
    for name, m in rows:
        lines.append(
            f"{name:32s} {m['auroc']:6.3f} {m['auprc']:6.3f} {m['f1']:6.3f} {m['brier']:6.3f} "
            f"{m['cal_slope']:6.2f}"
        )
    return "\n".join(lines)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


MIN_EVENTS_PER_CLASS = 10


def _run(
    cohort, model: str, repeats: int, boot: int, seed: int, out: str | None, use_centre: bool = True
) -> int:
    if repeats < 1 or boot < 1:
        raise ValueError("--repeats and --boot must be >= 1")
    X, y = cohort.xy()
    n_min = int(min(y.sum(), len(y) - y.sum()))
    if n_min < MIN_EVENTS_PER_CLASS:
        raise ValueError(
            f"need at least {MIN_EVENTS_PER_CLASS} patients in each outcome class (smallest class: {n_min})"
        )
    centres = cohort.frame["centre"].astype(str).to_numpy() if use_centre else None
    if centres is not None and len(np.unique(centres)) < 2:
        print("note: only one centre - leave-one-centre-out skipped")
        centres = None
    res = full_ladder(model, X, y, centres, seed=seed, n_repeats=repeats, n_boot_optimism=boot)
    res["flow"] = cohort.flow
    print(f"n={len(y)} events={int(y.sum())} features={X.shape[1]} model={model}")
    print(_fmt(res))
    lo = res.get("leave_one_centre_out")
    if lo:
        print(f"leave-one-centre-out mean of per-centre AUROC: {lo['auroc_mean_per_centre']:.3f}")
        if lo["unscorable_centres"]:
            bad = ", ".join(lo["unscorable_centres"])
            print(f"note: centres with one outcome class (AUROC undefined): {bad}")
    print(DISCLAIMER)
    if out:
        Path(out).write_text(json.dumps(_jsonable(res), indent=2, allow_nan=False))
        print(f"wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="perioresponse", description=__doc__)
    ap.add_argument("--version", action="version", version=f"perioresponse {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", default="rf_paper", choices=MODEL_NAMES)
        p.add_argument("--repeats", type=int, default=5, help="CV repeats")
        p.add_argument("--boot", type=int, default=50, help="bootstrap optimism replicates")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", help="write results JSON here")

    p = sub.add_parser("demo", help="run the ladder on synthetic data (no download)")
    p.add_argument("--n", type=int, default=300)
    common(p)

    p = sub.add_parser("opt", help="run the ladder on the OPT trial CSV (scripts/download_opt.py)")
    p.add_argument("csv")
    p.add_argument("--unambiguous-only", action="store_true")
    p.add_argument("--exclude-baseline-endpoint", action="store_true")
    common(p)

    p = sub.add_parser("evaluate", help="run the ladder on your own patient-level CSV")
    p.add_argument("csv")
    p.add_argument("--outcome", required=True, help="binary outcome column (0/1)")
    p.add_argument("--features", required=True, help="comma-separated feature columns")
    p.add_argument("--centre", help="centre/site column for leave-one-centre-out")
    common(p)

    p = sub.add_parser("plan", help="expected 95%% CI half-width of AUROC for an external test set")
    p.add_argument("--auc", type=float, required=True)
    p.add_argument("--prevalence", type=float, required=True)
    p.add_argument("--n", type=int, nargs="+", required=True)

    a = ap.parse_args(argv)
    try:
        if a.cmd == "demo":
            if a.n < 40:
                raise ValueError("--n must be >= 40")
            return _run(synthetic_cohort(a.n, seed=a.seed), a.model, a.repeats, a.boot, a.seed, a.out)
        if a.cmd == "opt":
            eng = engineer_opt(load_opt_csv(a.csv))
            coh = build_cohort(
                eng,
                require_unambiguous=a.unambiguous_only,
                exclude_baseline_endpoint=a.exclude_baseline_endpoint,
            )
            return _run(coh, a.model, a.repeats, a.boot, a.seed, a.out)
        if a.cmd == "evaluate":
            src = pd.read_csv(a.csv)
            feats = [f.strip() for f in a.features.split(",") if f.strip()]
            missing = [c for c in feats + [a.outcome] + ([a.centre] if a.centre else []) if c not in src]
            if missing:
                raise ValueError(f"columns not found: {', '.join(missing)}")
            if a.outcome in feats:
                raise ValueError(f"outcome column {a.outcome!r} is also listed as a feature (leakage)")
            if a.centre and a.centre in feats:
                raise ValueError(f"centre column {a.centre!r} is also listed as a feature")
            nonnum = [c for c in feats if not pd.api.types.is_numeric_dtype(src[c])]
            if nonnum:
                raise ValueError(f"non-numeric feature columns (encode them first): {', '.join(nonnum)}")
            df = src[feats].copy()
            df[OUTCOME] = src[a.outcome]
            vals = set(pd.unique(df[OUTCOME].dropna()))
            if not vals <= {0, 1}:
                raise ValueError("outcome must be coded 0/1")
            if a.centre:
                df["centre"] = src[a.centre]
                df = df[df["centre"].notna()]
            df["baseline_at_endpoint"] = 0.0
            coh = build_cohort(df, groups={"features": feats})
            if coh.flow["analysed"] < 20:
                raise ValueError("fewer than 20 complete cases")
            return _run(coh, a.model, a.repeats, a.boot, a.seed, a.out, use_centre=bool(a.centre))
        if a.cmd == "plan":
            if not (0.5 <= a.auc < 1 and 0 < a.prevalence < 1):
                raise ValueError("need 0.5 <= auc < 1 and 0 < prevalence < 1")
            if min(a.n) < 10:
                raise ValueError("--n values must be >= 10")
            print(f"AUROC {a.auc}, prevalence {a.prevalence}: expected 95% CI (Hanley-McNeil)")
            for n in a.n:
                h = auroc_ci_halfwidth(a.auc, n, a.prevalence)
                print(f"  n={n:5d}: {a.auc - h:.3f} to {min(1.0, a.auc + h):.3f} (+/- {h:.3f})")
            return 0
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
