"""
H3.3 groupings of the dynamic test loans (design fixed 11 December 2026, commit 8640e04;
research_design.tex RQ3 H3.3, CONTEXT.md Section 23). Inputs only: nothing here reads an
outcome or a prediction.

  size        the 50 test-period states ranked by number of test loans, cut into thirds of
              states (ascending: 17 small, 17 medium, 16 large)                    [decision 39]
  conditions  12-month change in the loan's state unemployment rate at issue,
              UR(M-1) - UR(M-13), cached FRED {ST}UR levels (publication rule, current
              vintage; DC = DCUR, as in build_state_mev.py). Grouping variable only.
              Terciles of the test loans: cut-points = empirical 1/3 and 2/3 quantiles
              (inverted CDF, so each is an observed value); a loan at a cut-point goes to the
              lower group, so tied values always share a group.                    [decision 43]
              Fallback: terciles only if every group holds >= 20% of the test loans; otherwise
              a median split, above the median vs at/below it.                     [decision 44]

The test rows are read from dynamic/data_state_mev_pub/test_<k>.csv (the same rows, in the
same order, as every prediction file); loan_status is never read here.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.common import state_mev as SM  # noqa: E402

DYN = REPO / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts" / "dynamic"
TEST_DIR = DYN / "data_state_mev_pub"
FRED_DIR = REPO / "dissertation" / "data" / "state_mev" / "raw" / "fred"
N_WINDOWS = 35

SIZE_LABELS = ["small", "medium", "large"]
COND_TERCILE_LABELS = ["strongest improvement", "middle", "weakest improvement or worsening"]
COND_MEDIAN_LABELS = ["at or below median", "above median"]
MIN_TERCILE_SHARE = 0.20
# Headline contrasts (decisions 45, 51): group A - group B of the gain.
SIZE_CONTRAST = ("small", "large")
COND_CONTRAST = {"terciles": ("weakest improvement or worsening", "strongest improvement"),
                 "median": ("above median", "at or below median")}


def load_test_keys(test_dir=TEST_DIR, n_windows=N_WINDOWS):
    """Window, id, state and issue month of every test row, in file order (no outcome column)."""
    parts = []
    for k in range(n_windows):
        f = Path(test_dir) / f"test_{k}.csv"
        head = pd.read_csv(f, nrows=0).columns
        dummies = [c for c in head if c.startswith(SM.STATE_DUMMY_PREFIX)]
        d = pd.read_csv(f, usecols=dummies + ["id", "issue_d"])
        parts.append(pd.DataFrame({
            "window": k, "id": d["id"].to_numpy(),
            "state": SM.state_from_dummies(d),
            "issue_month": pd.PeriodIndex(pd.to_datetime(d["issue_d"], format="%b-%Y"), freq="M")}))
    return pd.concat(parts, ignore_index=True)


def load_ur_levels(states, fred_dir=FRED_DIR):
    """{state: Series of UR levels indexed by Period[M]} from the cached FRED {ST}UR files."""
    out = {}
    for s in sorted(set(states)):
        d = pd.read_csv(Path(fred_dir) / f"{s}UR.csv")
        out[s] = pd.Series(d["value"].to_numpy(float), index=pd.PeriodIndex(d["date"], freq="M"))
    return out


def ur_change_12m(states, issue_months, levels=None, fred_dir=FRED_DIR):
    """UR(M-1) - UR(M-13) per loan, rounded to 6 decimals (FRED gives one decimal, so equal
    changes compare equal). Raises on a missing state or month."""
    states = np.asarray(states)
    months = pd.PeriodIndex(issue_months, freq="M")
    levels = levels if levels is not None else load_ur_levels(states, fred_dir)
    out = np.empty(len(states))
    for s in np.unique(states):
        m = states == s
        lv = levels[s]
        now, ago = months[m] - 1, months[m] - 13
        if not (now.isin(lv.index).all() and ago.isin(lv.index).all()):
            raise KeyError(f"{s}UR lacks a month between {ago.min()} and {now.max()}")
        out[m] = lv.loc[now].to_numpy() - lv.loc[ago].to_numpy()
    if np.isnan(out).any():
        raise ValueError("NaN unemployment change")
    return np.round(out, 6)


def size_groups(states):
    """Per-loan size group and {group: [states]} (decision 39)."""
    counts = pd.Series(states).value_counts().sort_values(kind="stable")      # ascending
    thirds = np.array_split(counts.index.to_numpy(), 3)
    of = {st: name for name, sts in zip(SIZE_LABELS, thirds) for st in sts}
    return pd.Series(states).map(of).to_numpy(), {n: sorted(s) for n, s in zip(SIZE_LABELS, thirds)}


def condition_groups(x):
    """Per-loan conditions group, the rule applied and the cut-points (decisions 43, 44)."""
    x = np.asarray(x, float)
    c1, c2 = np.quantile(x, [1 / 3, 2 / 3], method="inverted_cdf")
    g = np.where(x <= c1, COND_TERCILE_LABELS[0],
                 np.where(x <= c2, COND_TERCILE_LABELS[1], COND_TERCILE_LABELS[2]))
    shares = {lab: float((g == lab).mean()) for lab in COND_TERCILE_LABELS}
    if min(shares.values()) >= MIN_TERCILE_SHARE:
        return g, {"rule": "terciles", "cuts": [float(c1), float(c2)], "tercile_shares": shares}
    med = float(np.median(x))
    g = np.where(x > med, COND_MEDIAN_LABELS[1], COND_MEDIAN_LABELS[0])
    return g, {"rule": "median", "cuts": [med], "tercile_shares": shares, "tercile_cuts": [float(c1), float(c2)]}


def build_groups(keys, fred_dir=FRED_DIR):
    """Add ur_chg_12m, size and conditions columns to load_test_keys() output."""
    keys = keys.copy()
    keys["ur_chg_12m"] = ur_change_12m(keys["state"].to_numpy(), keys["issue_month"], fred_dir=fred_dir)
    keys["size"], size_states = size_groups(keys["state"].to_numpy())
    keys["conditions"], cond_info = condition_groups(keys["ur_chg_12m"].to_numpy())
    return keys, size_states, cond_info
