import numpy as np
import pytest

from perioresponse.data import synthetic_cohort
from perioresponse.evaluate import (
    apparent,
    bootstrap_optimism,
    cross_validated,
    full_ladder,
    heldout_group_importance,
    impurity_importance,
    leave_one_centre_out,
)
from perioresponse.models import MODEL_NAMES, make_model


@pytest.fixture(scope="module")
def coh():
    return synthetic_cohort(240, seed=5)


def test_paper_rf_hyperparameters():
    m = make_model("rf_paper", 18)
    assert (m.n_estimators, m.max_depth, m.max_features) == (200, 5, 10)
    assert (m.max_leaf_nodes, m.min_samples_leaf, m.min_samples_split) == (20, 8, 10)
    assert make_model("rf_paper", 4).max_features == 4


def test_unknown_model():
    with pytest.raises(ValueError):
        make_model("xgb", 3)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_fit_and_predict(name, coh):
    X, y = coh.xy()
    p = make_model(name, X.shape[1]).fit(X, y).predict_proba(X)[:, 1]
    assert p.shape == y.shape and np.all((p >= 0) & (p <= 1))


def test_apparent_exceeds_oob_and_cv(coh):
    X, y = coh.xy()
    a = apparent("rf_paper", X, y)
    cv = cross_validated("rf_paper", X, y, n_repeats=2)
    assert a["apparent"]["auroc"] > a["oob"]["auroc"]
    assert a["apparent"]["auroc"] > cv["summary"]["auroc"]["mean"]
    assert 0 < a["oob"]["oob_score_accuracy"] <= 1


def test_optimism_positive_for_rf(coh):
    X, y = coh.xy()
    r = bootstrap_optimism("rf_paper", X, y, n_boot=8)
    assert r["optimism"]["auroc"] > 0
    assert r["corrected"]["auroc"] < r["apparent"]["auroc"]


def test_loco_holds_out_each_centre(coh):
    X, y = coh.xy()
    c = coh.frame["centre"].to_numpy()
    r = leave_one_centre_out("logistic", X, y, c, n_boot=50)
    assert set(r["per_centre"]) == set(np.unique(c))
    for k, v in r["per_centre"].items():
        assert v["n"] == (c == k).sum() and v["train_n"] == len(y) - v["n"]
    assert not np.isnan(r["probabilities"]).any()


def test_importance_shapes(coh):
    X, y = coh.xy()
    m = apparent("rf_paper", X, y)["model"]
    imp = impurity_importance(m, coh.groups, coh.features)
    assert sum(imp["group"].values()) == pytest.approx(1.0)
    h = heldout_group_importance("logistic", X, y, coh.groups, n_repeats=1, n_perm=2)
    assert set(h["refit_auroc_drop"]) == set(coh.groups)
    # the synthetic outcome depends strongly on clinical features
    assert h["permutation_auroc_drop"]["clinical"] > h["permutation_auroc_drop"]["demographic"]


def test_full_ladder_keys(coh):
    X, y = coh.xy()
    r = full_ladder("logistic", X, y, coh.frame["centre"].to_numpy(), n_repeats=1, n_boot_optimism=3)
    assert {"apparent", "cv", "bootstrap_optimism", "leave_one_centre_out"} <= set(r)
    assert "oob" not in r


def test_loco_reports_mean_and_unscorable():
    c = synthetic_cohort(200, seed=7)
    X, y = c.xy()
    centres = c.frame["centre"].to_numpy().copy()
    y = y.copy()
    y[centres == "C0"] = 1  # one class in C0
    r = leave_one_centre_out("logistic", X, y, centres, n_boot=20)
    assert r["unscorable_centres"] == ["C0"]
    assert not np.isnan(r["auroc_mean_per_centre"])


def test_paired_auroc_difference():
    from perioresponse.evaluate import paired_auroc_difference

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    good = y + rng.normal(0, 0.5, 300)
    bad = rng.normal(0, 1, 300)
    r = paired_auroc_difference(y, good, bad, n_boot=300)
    assert r["difference"] > 0.3 and r["ci95"][0] > 0
    same = paired_auroc_difference(y, good, good, n_boot=50)
    assert same["difference"] == 0 and same["ci95"] == [0.0, 0.0]
