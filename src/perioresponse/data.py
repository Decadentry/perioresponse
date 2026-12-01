"""Data loading and feature engineering.

The OPT public-use person-level file reports periodontal summaries as percentages of examined sites
(for example ``%PD>=5``). The clinical endpoint used by Feher et al. (2025) is a *count*
("at most 4 sites with PPD >= 5 mm"), so we recover the number of examined sites per visit as the
common integer denominator of the reported percentages and convert percentages back to counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

#: Feature families, mirroring the four groups in Feher et al. (2025).
FEATURE_GROUPS: dict[str, list[str]] = {
    "demographic": ["age", "black", "hispanic"],
    "clinical": [
        "n_sites_pd_lt5",
        "n_sites_pd_ge5",
        "n_sites_cal_lt3",
        "n_sites_cal_ge3",
        "pct_bop",
        "plaque_index",
    ],
    "microbiological": ["log_red_complex", "log_orange_complex", "log_aa"],
    "treatment": ["treated", "tx_hours", "local_anaesthesia"],
}

OUTCOME = "endpoint_reached"
CENTRE = "centre"

MAX_SITES = 168  # 28 teeth x 6 sites, third molars excluded in OPT


def candidate_denominators(
    percents: list[float], max_n: int = MAX_SITES, tol: float = 0.02
) -> list[int]:
    """Return every site count ``n`` (1..max_n) for which all percentages are k/n * 100.

    Parameters
    ----------
    percents:
        Percentages (0-100) that share one denominator. NaN values are ignored.
    max_n:
        Largest possible number of examined sites.
    tol:
        Tolerance on ``p * n / 100`` being an integer (OPT rounds to 3 decimals).
    """
    vals = [float(p) for p in percents if p is not None and not np.isnan(p)]
    if not vals:
        return []
    out = []
    for n in range(1, max_n + 1):
        if all(abs(v * n / 100.0 - round(v * n / 100.0)) < tol for v in vals):
            out.append(n)
    return out


def recover_site_count(percents: list[float], max_n: int = MAX_SITES) -> tuple[float, bool]:
    """Recover the number of examined sites from percentages that share it.

    Full-mouth charts record 6 sites per tooth, so multiples of 6 are preferred; among the
    remaining candidates the largest is returned (a smaller candidate would mean an implausibly
    small dentition for the same proportions). The flag is ``True`` when exactly one
    multiple-of-6 candidate exists (unambiguous recovery).

    Returns ``(nan, False)`` when no denominator fits.
    """
    cands = candidate_denominators(percents, max_n=max_n)
    if not cands:
        return float("nan"), False
    m6 = [n for n in cands if n % 6 == 0]
    pool = m6 or cands
    return float(max(pool)), len(m6) == 1


def _yes(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip().str.lower()
    out = s.map({"yes": 1.0, "y": 1.0, "no": 0.0, "n": 0.0})
    return out.astype(float)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype("string").str.strip().replace({".": None, "": None}), errors="coerce")


@dataclass
class Cohort:
    """Engineered patient-level table plus bookkeeping."""

    frame: pd.DataFrame
    groups: dict[str, list[str]] = field(default_factory=lambda: dict(FEATURE_GROUPS))
    flow: dict[str, int] = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return [f for g in self.groups.values() for f in g]

    def xy(self) -> tuple[pd.DataFrame, np.ndarray]:
        return self.frame[self.features], self.frame[OUTCOME].to_numpy().astype(int)


def engineer_opt(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the OPT person-level table (medicaldata/TSHS column names) into model features.

    Column names follow the R ``medicaldata::opt`` object (for example ``BL..PD.5``).
    """
    df = pd.DataFrame(index=raw.index)
    df["pid"] = raw["PID"].astype(str)
    df[CENTRE] = raw["Clinic"].astype(str).str.strip()
    df["age"] = _num(raw["Age"])
    df["black"] = _yes(raw["Black"]).fillna(0.0)
    df["hispanic"] = _yes(raw["Hisp"]).fillna(0.0)

    for vis in ("BL", "V5"):
        pd_cols = [f"{vis}..PD.4", f"{vis}..PD.5", f"{vis}..BOP"]
        rec = []
        for _, r in raw.iterrows():
            n_, u_ = recover_site_count([_f(r[c]) for c in pd_cols])
            if np.isnan(n_):  # %BOP occasionally has its own denominator: retry with PD columns only
                n_, u_ = recover_site_count([_f(r[c]) for c in pd_cols[:2]])
                u_ = False
            rec.append((n_, u_))
        n = np.array([x[0] for x in rec], dtype=float)
        pct5 = _num(raw[f"{vis}..PD.5"]).to_numpy()
        k5 = np.round(pct5 * n / 100.0)
        # If no denominator fits but even a full 168-site chart would give <= 4 deep sites,
        # the count is <= 4 whatever the denominator: keep it (as an upper bound) for the endpoint.
        bound = np.round(pct5 * MAX_SITES / 100.0)
        fill = np.isnan(n) & ~np.isnan(pct5) & (pct5 * MAX_SITES / 100.0 < 4.5)
        k5 = np.where(fill, bound, k5)
        df[f"{vis}_n_sites"] = n
        df[f"{vis}_n_unambiguous"] = [x[1] for x in rec]
        df[f"{vis}_k_pd_ge5"] = k5
        df[f"{vis}_k_pd_ge5_bounded"] = fill

    cal_cols = ["BL..CAL.2", "BL..CAL.3"]
    # CAL is charted at the same sites as PD, occasionally with a few sites missing, so the CAL
    # denominator is the largest candidate not exceeding the PD denominator (fallback: PD denominator).
    cal_n = []
    for (_, r), n_pd in zip(raw.iterrows(), df["BL_n_sites"].to_numpy(), strict=True):
        cands = candidate_denominators([_f(r[c]) for c in cal_cols])
        ok = [n for n in cands if not np.isnan(n_pd) and n <= n_pd]
        cal_n.append(float(max(ok)) if ok else n_pd)
    cal_n = np.array(cal_n, dtype=float)
    k_cal3 = np.round(_num(raw["BL..CAL.3"]).to_numpy() * cal_n / 100.0)

    df["n_sites_pd_ge5"] = df["BL_k_pd_ge5"]
    df["n_sites_pd_lt5"] = df["BL_n_sites"] - df["BL_k_pd_ge5"]
    df["n_sites_cal_ge3"] = k_cal3
    df["n_sites_cal_lt3"] = cal_n - k_cal3
    df["pct_bop"] = _num(raw["BL..BOP"])
    df["plaque_index"] = _num(raw["BL.Pl.I"])

    def logc(*cols: str) -> np.ndarray:
        tot = sum(_num(raw[c]).to_numpy() for c in cols)
        return np.log10(tot + 1.0)

    df["log_red_complex"] = logc("BL.PG", "BL.TD", "BL.TF")
    df["log_orange_complex"] = logc("BL.PI", "BL.CR", "BL.FN")
    df["log_aa"] = logc("BL.AA")

    treated = raw["Group"].astype(str).str.strip().eq("T").astype(float)
    df["treated"] = treated
    df["tx_hours"] = np.where(treated == 1, _num(raw["Tx.time"]).fillna(0.0), 0.0)
    df["local_anaesthesia"] = np.where(treated == 1, _yes(raw["Local.anes"]).fillna(0.0), 0.0)

    df[OUTCOME] = np.where(df["V5_k_pd_ge5"].isna(), np.nan, (df["V5_k_pd_ge5"] <= 4).astype(float))
    df["baseline_at_endpoint"] = (df["BL_k_pd_ge5"] <= 4).astype(float)
    return df


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def build_cohort(
    engineered: pd.DataFrame,
    groups: dict[str, list[str]] | None = None,
    require_unambiguous: bool = False,
    exclude_baseline_endpoint: bool = False,
) -> Cohort:
    """Apply the complete-case rule of the paper (patients with all features and the outcome)."""
    groups = dict(groups or FEATURE_GROUPS)
    feats = [f for g in groups.values() for f in g]
    flow = {"enrolled": len(engineered)}
    df = engineered[engineered[OUTCOME].notna()]
    flow["with_outcome"] = len(df)
    df = df.dropna(subset=feats)
    flow["complete_features"] = len(df)
    if require_unambiguous:
        df = df[df["BL_n_unambiguous"].astype(bool) & df["V5_n_unambiguous"].astype(bool)]
        flow["unambiguous_site_counts"] = len(df)
    if exclude_baseline_endpoint:
        df = df[df["baseline_at_endpoint"] == 0]
        flow["not_at_endpoint_at_baseline"] = len(df)
    flow["analysed"] = len(df)
    flow["events"] = int(df[OUTCOME].sum())
    return Cohort(frame=df.reset_index(drop=True), groups=groups, flow=flow)


def load_opt_csv(path: str | Path) -> pd.DataFrame:
    """Read the OPT CSV written by ``scripts/download_opt.py``."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=["", "NA", "NaN"])


def synthetic_cohort(n: int = 300, n_centres: int = 3, seed: int = 0) -> Cohort:
    """Synthetic patient-level data with the same feature layout (for demos and tests).

    The outcome depends on baseline deep sites, treatment and a centre shift, so that
    apparent performance is optimistic and leave-one-centre-out is harder than cross-validation.
    """
    rng = np.random.default_rng(seed)
    centre = rng.integers(0, n_centres, n)
    shift = np.linspace(-0.6, 0.6, n_centres)[centre]
    n_sites = rng.choice([144, 150, 156, 162, 168], n).astype(float)
    k5 = rng.poisson(np.exp(rng.normal(2.0, 0.9, n)))
    k5 = np.minimum(k5, n_sites)
    cal3 = np.minimum(n_sites, k5 + rng.poisson(15, n))
    treated = rng.integers(0, 2, n).astype(float)
    red = rng.normal(5.5, 1.2, n) + 0.01 * k5
    lin = 1.2 - 0.09 * k5 + 1.0 * treated - 0.25 * (red - 5.5) + shift + rng.normal(0, 0.8, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-lin))).astype(float)
    df = pd.DataFrame(
        {
            "pid": [f"S{i:04d}" for i in range(n)],
            CENTRE: [f"C{c}" for c in centre],
            "age": rng.normal(26, 5, n).round(),
            "black": rng.integers(0, 2, n).astype(float),
            "hispanic": rng.integers(0, 2, n).astype(float),
            "n_sites_pd_ge5": k5,
            "n_sites_pd_lt5": n_sites - k5,
            "n_sites_cal_ge3": cal3,
            "n_sites_cal_lt3": n_sites - cal3,
            "pct_bop": np.clip(rng.normal(65, 18, n), 0, 100),
            "plaque_index": np.clip(rng.normal(1.1, 0.4, n), 0, 3),
            "log_red_complex": red,
            "log_orange_complex": rng.normal(6.0, 1.0, n),
            "log_aa": np.abs(rng.normal(1.0, 1.5, n)),
            "treated": treated,
            "tx_hours": treated * np.abs(rng.normal(1.5, 0.6, n)),
            "local_anaesthesia": treated * rng.integers(0, 2, n),
            OUTCOME: y,
            "BL_n_unambiguous": True,
            "V5_n_unambiguous": True,
            "baseline_at_endpoint": (k5 <= 4).astype(float),
        }
    )
    return build_cohort(df)
