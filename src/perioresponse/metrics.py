"""Discrimination, calibration and clinical-usefulness metrics."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _fit_logistic(x: np.ndarray | None, y: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Maximum-likelihood logistic regression with an offset (intercept + optional slope)."""
    k = 1 if x is None else 2

    def nll(beta: np.ndarray) -> float:
        eta = offset + beta[0] + (0 if x is None else beta[1] * x)
        return float(np.sum(np.logaddexp(0, eta) - y * eta))

    def grad(beta: np.ndarray) -> np.ndarray:
        eta = offset + beta[0] + (0 if x is None else beta[1] * x)
        r = expit(eta) - y
        g = [r.sum()]
        if x is not None:
            g.append((r * x).sum())
        return np.array(g)

    res = minimize(nll, np.zeros(k), jac=grad, method="BFGS")
    return res.x


def calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Slope of logit(p) in a logistic recalibration model (ideal 1)."""
    lp = _logit(np.asarray(p, float))
    return float(_fit_logistic(lp, np.asarray(y, float), np.zeros_like(lp))[1])


def calibration_intercept(y: np.ndarray, p: np.ndarray) -> float:
    """Calibration-in-the-large: intercept with logit(p) as offset (ideal 0)."""
    lp = _logit(np.asarray(p, float))
    return float(_fit_logistic(None, np.asarray(y, float), lp)[0])


def all_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """AUROC, AUPRC, F1, accuracy at ``threshold``, Brier, calibration intercept/slope, O/E."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    pred = (p >= threshold).astype(int)
    out = {
        "n": int(len(y)),
        "events": int(y.sum()),
        "auroc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
        "auprc": float(average_precision_score(y, p)) if y.sum() > 0 else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, p)),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(y.mean()),
    }
    if 0 < y.sum() < len(y):
        out["cal_intercept"] = calibration_intercept(y, p)
        out["cal_slope"] = calibration_slope(y, p)
    else:
        out["cal_intercept"] = out["cal_slope"] = float("nan")
    return out


def bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    keys: tuple[str, ...] = ("auroc", "auprc", "f1", "brier", "cal_intercept", "cal_slope"),
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, list[float]]:
    """Percentile bootstrap CIs (patients resampled) for the chosen metrics."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    vals: dict[str, list[float]] = {k: [] for k in keys}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], p[idx]
        if yb.sum() in (0, n):
            continue
        m = all_metrics(yb, pb)
        for k in keys:
            vals[k].append(m[k])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))] for k, v in vals.items()}


def net_benefit(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> dict[str, list[float]]:
    """Decision-curve net benefit of the model, treat-all and treat-none."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    n = len(y)
    prev = y.mean()
    model, all_ = [], []
    for t in thresholds:
        w = t / (1 - t)
        pos = p >= t
        tp = np.sum(pos & (y == 1))
        fp = np.sum(pos & (y == 0))
        model.append(float(tp / n - fp / n * w))
        all_.append(float(prev - (1 - prev) * w))
    return {
        "threshold": [float(t) for t in thresholds],
        "model": model,
        "treat_all": all_,
        "treat_none": [0.0] * len(thresholds),
    }


def auroc_ci_halfwidth(auc: float, n: int, prevalence: float, alpha: float = 0.05) -> float:
    """Expected half-width of a Wald 95% CI for AUROC (Hanley and McNeil 1982 variance)."""
    n1 = max(1, round(n * prevalence))
    n0 = max(1, n - n1)
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n0 - 1) * (q2 - auc**2)) / (n1 * n0)
    return float(norm.ppf(1 - alpha / 2) * np.sqrt(max(var, 0.0)))
