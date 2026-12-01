import numpy as np
import pandas as pd
import pytest

from perioresponse.data import (
    FEATURE_GROUPS,
    OUTCOME,
    build_cohort,
    candidate_denominators,
    engineer_opt,
    recover_site_count,
    synthetic_cohort,
)


def test_candidate_denominators_exact():
    # 9/168, 30/168, 81/168
    p = [9 / 168 * 100, 30 / 168 * 100, 81 / 168 * 100]
    assert 168 in candidate_denominators([round(v, 3) for v in p])


def test_recover_prefers_multiple_of_six():
    p = [round(3 / 56 * 100, 3), round(10 / 56 * 100, 3)]  # fits 56, 112, 168
    n, unique = recover_site_count(p)
    assert n == 168 and unique


def test_recover_flags_ambiguous_multiples_of_six():
    p = [round(1 / 54 * 100, 3), round(2 / 54 * 100, 3)]  # fits 54, 108, 162
    n, unique = recover_site_count(p)
    assert n == 162 and not unique


def test_recover_nan_and_empty():
    assert np.isnan(recover_site_count([np.nan])[0])
    assert candidate_denominators([]) == []


def test_recover_no_fit():
    n, unique = recover_site_count([41.7], max_n=10)
    assert np.isnan(n) and not unique


def _fake_opt(n=12):
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        sites = 168 if i % 2 else 162
        k4, k5, kb = rng.integers(5, 40), rng.integers(0, 12), rng.integers(20, 120)
        v5 = rng.integers(0, 10)
        rows.append(
            {
                "PID": str(100000 + i), "Clinic": ["KY", "MN", "MS", "NY"][i % 4],
                "Group": "T" if i % 3 else "C", "Age": str(20 + i), "Black": "Yes", "Hisp": "No ",
                "BL..PD.4": round(k4 / sites * 100, 3), "BL..PD.5": round(k5 / sites * 100, 3),
                "BL..BOP": round(kb / sites * 100, 3),
                "V5..PD.4": round((v5 + 6) / sites * 100, 3), "V5..PD.5": round(v5 / sites * 100, 3),
                "V5..BOP": round(50 / sites * 100, 3),
                "BL..CAL.2": round(61 / sites * 100, 3), "BL..CAL.3": round(20 / sites * 100, 3),
                "BL.Pl.I": 1.1, "BL.PG": 10.0, "BL.TD": 5.0, "BL.TF": 0.0, "BL.PI": 1.0, "BL.CR": 2.0,
                "BL.FN": 3.0, "BL.AA": 0.0, "Tx.time": "1.5" if i % 3 else "", "Local.anes": "Yes",
            }
        )
    return pd.DataFrame(rows), rows


def test_engineer_opt_counts_and_outcome():
    raw, rows = _fake_opt()
    eng = engineer_opt(raw)
    for i, r in enumerate(rows):
        sites = 168 if i % 2 else 162
        assert eng.loc[i, "BL_n_sites"] == sites
        assert eng.loc[i, "n_sites_pd_ge5"] == round(r["BL..PD.5"] * sites / 100)
        k5v = round(r["V5..PD.5"] * sites / 100)
        assert eng.loc[i, OUTCOME] == float(k5v <= 4)
        assert eng.loc[i, "n_sites_cal_ge3"] == 20 and eng.loc[i, "n_sites_cal_lt3"] == sites - 20
    controls = eng[eng["treated"] == 0]
    assert (controls["tx_hours"] == 0).all() and (controls["local_anaesthesia"] == 0).all()
    assert eng["black"].eq(1).all() and eng["hispanic"].eq(0).all()


def test_build_cohort_flow():
    raw, _ = _fake_opt()
    raw.loc[0, "V5..PD.5"] = np.nan
    raw.loc[0, "V5..PD.4"] = np.nan
    raw.loc[0, "V5..BOP"] = np.nan
    coh = build_cohort(engineer_opt(raw))
    assert coh.flow["enrolled"] == 12 and coh.flow["with_outcome"] == 11
    X, y = coh.xy()
    assert list(X.columns) == [f for g in FEATURE_GROUPS.values() for f in g]
    assert set(np.unique(y)) <= {0, 1}


def test_synthetic_cohort_shape():
    c = synthetic_cohort(120, seed=3)
    X, y = c.xy()
    assert X.shape == (120, 15) and 0 < y.mean() < 1
    assert c.frame["centre"].nunique() == 3


@pytest.mark.parametrize("seed", [0, 1])
def test_synthetic_is_deterministic(seed):
    a = synthetic_cohort(50, seed=seed).frame
    b = synthetic_cohort(50, seed=seed).frame
    pd.testing.assert_frame_equal(a, b)
