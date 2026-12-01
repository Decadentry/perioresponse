import json

import numpy as np
import pandas as pd

from perioresponse.cli import main
from perioresponse.data import synthetic_cohort


def test_demo_writes_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["demo", "--n", "150", "--repeats", "1", "--boot", "3", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["flow"]["analysed"] == 150
    assert "Not a medical device" in capsys.readouterr().out


def test_evaluate_own_csv(tmp_path):
    f = synthetic_cohort(120, seed=2).frame
    f = f.rename(columns={"endpoint_reached": "y", "centre": "site"})
    p = tmp_path / "d.csv"
    f.to_csv(p, index=False)
    rc = main(["evaluate", str(p), "--outcome", "y", "--features", "n_sites_pd_ge5,treated",
               "--centre", "site", "--model", "logistic", "--repeats", "1", "--boot", "2"])
    assert rc == 0


def test_evaluate_errors(tmp_path, capsys):
    p = tmp_path / "d.csv"
    pd.DataFrame({"a": np.arange(30), "y": [0, 1, 2] * 10}).to_csv(p, index=False)
    assert main(["evaluate", str(p), "--outcome", "y", "--features", "a"]) == 2
    assert "0/1" in capsys.readouterr().err
    assert main(["evaluate", str(p), "--outcome", "y", "--features", "zz"]) == 2
    assert main(["evaluate", str(tmp_path / "missing.csv"), "--outcome", "y", "--features", "a"]) == 2


def test_plan(capsys):
    assert main(["plan", "--auc", "0.76", "--prevalence", "0.41", "--n", "78", "500"]) == 0
    out = capsys.readouterr().out
    assert "n=   78" in out
    assert main(["plan", "--auc", "1.2", "--prevalence", "0.4", "--n", "10"]) == 2


def _csv(tmp_path, df, name="x.csv"):
    p = tmp_path / name
    df.to_csv(p, index=False)
    return str(p)


def _base(n=120, seed=4):
    f = synthetic_cohort(n, seed=seed).frame
    return f.rename(columns={"endpoint_reached": "y"})


ARGS = ["--outcome", "y", "--features", "n_sites_pd_ge5,treated", "--model", "logistic",
        "--repeats", "1", "--boot", "2"]


def test_existing_centre_column_not_used_without_flag(tmp_path, capsys):
    p = _csv(tmp_path, _base())  # has a 'centre' column
    assert main(["evaluate", p, *ARGS]) == 0
    assert "leave-one-centre-out" not in capsys.readouterr().out


def test_centre_flag_with_existing_centre_column(tmp_path, capsys):
    f = _base()
    f["site"] = f["centre"]
    assert main(["evaluate", _csv(tmp_path, f), *ARGS, "--centre", "site"]) == 0
    assert "leave-one-centre-out" in capsys.readouterr().out


def test_missing_centre_values_dropped(tmp_path):
    f = _base()
    f.loc[:4, "centre"] = np.nan
    assert main(["evaluate", _csv(tmp_path, f), *ARGS, "--centre", "centre"]) == 0


def test_one_class_and_few_events_rejected(tmp_path, capsys):
    f = _base()
    f["y"] = 1
    assert main(["evaluate", _csv(tmp_path, f), *ARGS]) == 2
    f = _base(40)
    f["y"] = 0
    f.loc[:2, "y"] = 1
    assert main(["evaluate", _csv(tmp_path, f, "b.csv"), *ARGS]) == 2
    assert "each outcome class" in capsys.readouterr().err


def test_outcome_as_feature_and_strings_rejected(tmp_path, capsys):
    f = _base()
    f["grade"] = "low"
    p = _csv(tmp_path, f)
    assert main(["evaluate", p, "--outcome", "y", "--features", "y,treated"]) == 2
    assert "leakage" in capsys.readouterr().err
    assert main(["evaluate", p, "--outcome", "y", "--features", "grade"]) == 2
    assert "non-numeric" in capsys.readouterr().err


def test_json_has_no_nan(tmp_path):
    f = _base(200)
    f.loc[f["centre"] == "C0", "y"] = 1
    out = tmp_path / "r.json"
    assert main(["evaluate", _csv(tmp_path, f), *ARGS, "--centre", "centre", "--out", str(out)]) == 0
    txt = out.read_text()
    assert "NaN" not in txt
    json.loads(txt)


def test_bad_run_sizes(capsys):
    assert main(["demo", "--repeats", "0"]) == 2
    assert main(["plan", "--auc", "0.7", "--prevalence", "0.4", "--n", "0"]) == 2
