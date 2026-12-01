import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from perioresponse.metrics import (
    all_metrics,
    auroc_ci_halfwidth,
    bootstrap_ci,
    calibration_intercept,
    calibration_slope,
    net_benefit,
)


def _sim(n=4000, slope=1.0, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    lp = rng.normal(0, 1.5, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-lp))).astype(int)
    p = 1 / (1 + np.exp(-(lp / slope + shift)))
    return y, p


def test_perfectly_calibrated():
    y, p = _sim()
    assert calibration_slope(y, p) == pytest.approx(1.0, abs=0.08)
    assert calibration_intercept(y, p) == pytest.approx(0.0, abs=0.08)


def test_overfit_predictions_have_slope_below_one():
    y, p = _sim(slope=0.5)  # predictions twice as extreme
    assert calibration_slope(y, p) == pytest.approx(0.5, abs=0.06)


def test_intercept_detects_overprediction():
    y, p = _sim(shift=1.0)
    assert calibration_intercept(y, p) == pytest.approx(-1.0, abs=0.12)


def test_all_metrics_matches_sklearn():
    y, p = _sim(500)
    m = all_metrics(y, p)
    assert m["auroc"] == pytest.approx(roc_auc_score(y, p))
    assert m["n"] == 500 and 0 <= m["brier"] <= 1


def test_single_class_gives_nan():
    m = all_metrics(np.ones(10), np.linspace(0.1, 0.9, 10))
    assert np.isnan(m["auroc"]) and np.isnan(m["cal_slope"])


def test_bootstrap_ci_contains_point():
    y, p = _sim(400, seed=2)
    ci = bootstrap_ci(y, p, n_boot=200)
    a = all_metrics(y, p)["auroc"]
    assert ci["auroc"][0] < a < ci["auroc"][1]


def test_net_benefit_hand_example():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.4, 0.6, 0.1])
    nb = net_benefit(y, p, np.array([0.5]))
    # TP=1, FP=1, n=4, w=1 -> 0.25-0.25 = 0
    assert nb["model"][0] == pytest.approx(0.0)
    assert nb["treat_all"][0] == pytest.approx(0.5 - 0.5)


def test_auroc_halfwidth_shrinks_with_n():
    h78 = auroc_ci_halfwidth(0.76, 78, 0.41)
    h500 = auroc_ci_halfwidth(0.76, 500, 0.41)
    assert h500 < h78
    assert 0.08 < h78 < 0.14
