"""The evaluation ladder: apparent -> out-of-bag -> cross-validation -> bootstrap optimism ->
leave-one-centre-out, plus feature-importance analyses."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .metrics import all_metrics, bootstrap_ci
from .models import make_model

LADDER_KEYS = ("auroc", "auprc", "f1", "accuracy", "brier", "cal_intercept", "cal_slope")


def _proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def apparent(name: str, X: pd.DataFrame, y: np.ndarray, seed: int = 0) -> dict[str, Any]:
    """Fit on all data and evaluate on the same data (what 'internal testing' on training data shows)."""
    m = make_model(name, X.shape[1], seed).fit(X, y)
    p = _proba(m, X)
    out = all_metrics(y, p)
    if name == "rf_paper":
        oob_p = m.oob_decision_function_[:, 1]
        ok = ~np.isnan(oob_p)
        out_oob = all_metrics(y[ok], oob_p[ok])
        out_oob["oob_score_accuracy"] = float(m.oob_score_)
        return {"apparent": out, "oob": out_oob, "model": m}
    return {"apparent": out, "model": m}


def cross_validated(
    name: str, X: pd.DataFrame, y: np.ndarray, n_splits: int = 5, n_repeats: int = 10, seed: int = 0
) -> dict[str, Any]:
    """Repeated stratified k-fold: metrics on pooled out-of-fold predictions per repeat."""
    per_repeat = []
    pooled_p = np.zeros((n_repeats, len(y)))
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        p = np.zeros(len(y))
        for tr, te in skf.split(X, y):
            m = make_model(name, X.shape[1], seed + r).fit(X.iloc[tr], y[tr])
            p[te] = _proba(m, X.iloc[te])
        pooled_p[r] = p
        per_repeat.append(all_metrics(y, p))
    summary = {
        k: {
            "mean": float(np.mean([d[k] for d in per_repeat])),
            "min": float(np.min([d[k] for d in per_repeat])),
            "max": float(np.max([d[k] for d in per_repeat])),
        }
        for k in LADDER_KEYS
    }
    return {"summary": summary, "oof_mean_probability": pooled_p.mean(axis=0)}


def bootstrap_optimism(
    name: str, X: pd.DataFrame, y: np.ndarray, n_boot: int = 100, seed: int = 0
) -> dict[str, Any]:
    """Harrell's bootstrap optimism correction (Steyerberg, Clinical Prediction Models, ch. 17)."""
    rng = np.random.default_rng(seed)
    app = all_metrics(y, _proba(make_model(name, X.shape[1], seed).fit(X, y), X))
    opt = {k: [] for k in LADDER_KEYS}
    n = len(y)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].sum() in (0, n):
            continue
        m = make_model(name, X.shape[1], seed + b + 1).fit(X.iloc[idx], y[idx])
        boot = all_metrics(y[idx], _proba(m, X.iloc[idx]))
        orig = all_metrics(y, _proba(m, X))
        for k in LADDER_KEYS:
            opt[k].append(boot[k] - orig[k])
    mean_opt = {k: float(np.nanmean(v)) for k, v in opt.items()}
    corrected = {k: float(app[k] - mean_opt[k]) for k in LADDER_KEYS}
    return {"apparent": app, "optimism": mean_opt, "corrected": corrected, "n_boot": n_boot}


def leave_one_centre_out(
    name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    centres: np.ndarray,
    seed: int = 0,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Train on all other centres, test on the held-out centre (external validation by centre)."""
    out: dict[str, Any] = {"per_centre": {}}
    p_all = np.full(len(y), np.nan)
    for c in sorted(np.unique(centres)):
        te = centres == c
        tr = ~te
        m = make_model(name, X.shape[1], seed).fit(X[tr], y[tr])
        p = _proba(m, X[te])
        p_all[te] = p
        res = all_metrics(y[te], p)
        res["train_n"] = int(tr.sum())
        res["ci"] = bootstrap_ci(y[te], p, n_boot=n_boot, seed=seed)
        out["per_centre"][str(c)] = res
    out["pooled"] = all_metrics(y, p_all)
    aucs = [v["auroc"] for v in out["per_centre"].values() if not np.isnan(v["auroc"])]
    out["unscorable_centres"] = [
        k for k, v in out["per_centre"].items() if np.isnan(v["auroc"])
    ]  # one outcome class only
    # The pooled AUROC mixes predictions of separately trained models and rewards separating
    # centres with different event rates; the mean of per-centre AUROCs does not.
    out["auroc_mean_per_centre"] = float(np.mean(aucs)) if aucs else float("nan")
    out["auroc_range"] = [float(np.min(aucs)), float(np.max(aucs))] if aucs else [float("nan")] * 2
    out["probabilities"] = p_all
    return out


def impurity_importance(model, groups: dict[str, list[str]], features: list[str]) -> dict[str, Any]:
    """Mean-decrease-in-impurity importances (as reported in the paper), per feature and per group."""
    imp = dict(zip(features, map(float, model.feature_importances_), strict=True))
    return {"feature": imp, "group": {g: float(sum(imp[f] for f in fs)) for g, fs in groups.items()}}


def heldout_group_importance(
    name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: dict[str, list[str]],
    n_splits: int = 5,
    n_repeats: int = 5,
    n_perm: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Two held-out importance measures per feature group.

    * permutation: drop in out-of-fold AUROC when the group's columns are permuted jointly in the
      test fold (model unchanged);
    * drop-group refit: drop in cross-validated AUROC when the model is retrained without the group.
    """
    rng = np.random.default_rng(seed)
    perm = {g: [] for g in groups}
    refit = {g: [] for g in groups}
    full = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        p_full = np.zeros(len(y))
        p_perm = {g: np.zeros((n_perm, len(y))) for g in groups}
        p_drop = {g: np.zeros(len(y)) for g in groups}
        for tr, te in skf.split(X, y):
            m = make_model(name, X.shape[1], seed + r).fit(X.iloc[tr], y[tr])
            Xte = X.iloc[te]
            p_full[te] = _proba(m, Xte)
            for g, cols in groups.items():
                for k in range(n_perm):
                    Xp = Xte.copy()
                    order = rng.permutation(len(te))
                    Xp[cols] = Xte[cols].to_numpy()[order]
                    p_perm[g][k, te] = _proba(m, Xp)
                keep = [c for c in X.columns if c not in cols]
                md = make_model(name, len(keep), seed + r).fit(X.iloc[tr][keep], y[tr])
                p_drop[g][te] = _proba(md, Xte[keep])
        a_full = roc_auc_score(y, p_full)
        full.append(a_full)
        for g in groups:
            perm[g].append(a_full - np.mean([roc_auc_score(y, p_perm[g][k]) for k in range(n_perm)]))
            refit[g].append(a_full - roc_auc_score(y, p_drop[g]))
    return {
        "cv_auroc_full": float(np.mean(full)),
        "permutation_auroc_drop": {g: float(np.mean(v)) for g, v in perm.items()},
        "refit_auroc_drop": {g: float(np.mean(v)) for g, v in refit.items()},
        "refit_auroc_drop_range": {g: [float(np.min(v)), float(np.max(v))] for g, v in refit.items()},
    }


def full_ladder(
    name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    centres: np.ndarray | None = None,
    seed: int = 0,
    n_repeats: int = 10,
    n_boot_optimism: int = 100,
) -> dict[str, Any]:
    """Run every rung of the ladder for one model and return a JSON-serialisable dict."""
    a = apparent(name, X, y, seed)
    res: dict[str, Any] = {"model": name, "apparent": a["apparent"]}
    if "oob" in a:
        res["oob"] = a["oob"]
    res["cv"] = cross_validated(name, X, y, n_repeats=n_repeats, seed=seed)["summary"]
    res["bootstrap_optimism"] = bootstrap_optimism(name, X, y, n_boot=n_boot_optimism, seed=seed)
    if centres is not None and len(np.unique(centres)) > 1:
        lo = leave_one_centre_out(name, X, y, np.asarray(centres), seed=seed, n_boot=500)
        lo.pop("probabilities")
        res["leave_one_centre_out"] = lo
    return res


def paired_auroc_difference(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """AUROC(a) - AUROC(b) on the same patients with a paired percentile bootstrap 95% CI."""
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    diff = float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b))
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() in (0, len(y)):
            continue
        boots.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    return {
        "difference": diff,
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "n": int(len(y)),
    }
