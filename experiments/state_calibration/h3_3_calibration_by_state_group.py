"""
H3.3: does the calibration gain from state MEVs differ between groups of states, while the
placebo gain does not? (design fixed 11 December 2026, commit 8640e04; research_design.tex RQ3
H3.3, CONTEXT.md Section 23; it supersedes the 8 December sign-of-monthly-change grouping.)
No new model fits.

Predictions (dynamic design, 35 test windows, 173,500 test loans, the six configurations):
  LR, RF  no MEVs        dynamic/predictions_refactar or dynamic/_archive/predictions_refactar
                         (technique = sampler)
          state MEVs     technique <sampler>_state_mev_pub
          placebo        technique <sampler>_state_mev_placebo_pub
  MLP     Step 2 (no MEVs), Step 4apub, Step 4aplacebo from mlp_experiments_gpu2026/
          (falls back to mlp_experiments/ if the gpu2026 folder is absent)
Prediction files carry no key: row i of window k is row i of dynamic/data_state_mev_pub/test_<k>.csv
(id, issue_d, state dummies). check_prediction_alignment.py compares the true labels row by row first,
and the script stops if any file fails.

Groupings (h3_3_groups.py, inputs only):
  size        50 test-period states in thirds of states: small (17) / medium (17) / large (16)
  conditions  terciles of UR(M-1) - UR(M-13) (cached FRED {ST}UR): strongest improvement / middle /
              weakest improvement or worsening; median split if a tercile holds < 20% of loans.
              (Input check 2026-12-11: terciles apply, cuts -1.0 / -0.7, shares 41.7/25.4/32.9%.)

Metrics (lower is better): Brier, |CITL|, |calibration slope - 1| (logistic recalibration of y on
logit p). Gain of a run in a group = metric(no-MEV) - metric(run); positive = run better calibrated.

Headline tests (decisions 45, 51), the BH family (decision 52):
  size        gain(small) - gain(large)
  conditions  gain(weakest improvement or worsening) - gain(strongest improvement)
              (median split: gain(above median) - gain(at or below median))
  for the state-MEV and the placebo runs, per model x configuration x metric: 2 x 3 x 6 x 3 x 2
  = 216 tests. Paired cluster bootstrap over the 35 test windows: ONE matrix of window draws (1,000
  resamples, seed 935) shared by every test, so all comparisons are paired. Two-sided percentile
  p = 2 min(P(r <= 0), P(r >= 0)), floored at 1/B. Expected direction (reported): positive.
Support (decision 50, Elena 2026-12-11): per grouping and model, supported if at least one state-MEV
  difference has q < 0.05 (either direction; direction reported) and none of the 18 placebo
  differences of that grouping and model has q < 0.05.
Secondary, outside the family (decisions 46, 50): within-group gains (unadjusted p); per-state gains
  with states with < 100 test defaults pooled within their Census division (then region), a
  random-effects meta-regression (REML, Knapp-Hartung) of gain on log(test loans per unit), and
  forest plots. No temporal grouping, no thirds-of-loans sensitivity, no confusion matrices.

Outputs (results/experiments/h3_3_state_calibration/):
  group_metrics.csv     metrics per model, configuration, variant, grouping and group
  within_group.csv      gains per group, 95% CI, unadjusted p (secondary)
  headline.csv          differences in gain, 95% CI, p, BH q, direction (the BH family)
  decision.csv          decision 50 per grouping and model
  units.csv, unit_gains.csv, meta_regression.csv, forest_<model>_<metric>.png   (decision 46)
  alignment/alignment_h3_3_inputs.csv   the row-alignment check of the files used
  README.md

Usage (repo root):
    python experiments/state_calibration/h3_3_calibration_by_state_group.py
    python experiments/state_calibration/h3_3_calibration_by_state_group.py --n-boot 200   # quicker check
Tests (synthetic predictions only): python experiments/tests/test_h3_3_state_calibration.py
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_prediction_alignment as A  # noqa: E402
import h3_3_groups as G  # noqa: E402

REPO = G.REPO
DYN = G.DYN
MLP_ROOT = REPO / "dynamic_and_static" / "ANN_classification_scripts" / "mlp_extension"
OUT = REPO / "results" / "experiments" / "h3_3_state_calibration"
N_WINDOWS = G.N_WINDOWS
SAMPLERS = ["baseline", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2"]
MODELS = ["LR", "RF", "MLP"]
VARIANTS = {"none": "", "state": "_state_mev_pub", "placebo": "_state_mev_placebo_pub"}
MLP_STEPS = {"none": "step2_optuna", "state": "step4a_state_mev_pub", "placebo": "step4a_state_mev_placebo_pub"}
CLASSIFIERS = {"Logistic Regression": "LR", "Random Forest": "RF"}
METRICS = ["abs_citl", "abs_slope_minus_1", "brier"]
EPS = 1e-15
MIN_UNIT_DEFAULTS = 100
PAT = re.compile(r"^train_\d+_test_(?P<w>\d+)_(?P<clf>Logistic Regression|Random Forest)_(?P<tech>.+)_predictions$")

# Census divisions and regions (US Census Bureau; DC in South Atlantic).
DIVISIONS = {
    "New England": ("Northeast", ["CT", "ME", "MA", "NH", "RI", "VT"]),
    "Middle Atlantic": ("Northeast", ["NJ", "NY", "PA"]),
    "East North Central": ("Midwest", ["IL", "IN", "MI", "OH", "WI"]),
    "West North Central": ("Midwest", ["IA", "KS", "MN", "MO", "NE", "ND", "SD"]),
    "South Atlantic": ("South", ["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV"]),
    "East South Central": ("South", ["AL", "KY", "MS", "TN"]),
    "West South Central": ("South", ["AR", "LA", "OK", "TX"]),
    "Mountain": ("West", ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY"]),
    "Pacific": ("West", ["AK", "CA", "HI", "OR", "WA"]),
}


# --------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------
def _lrrf_files(clf, tech):
    found = {}
    for folder in (DYN / "_archive" / "predictions_refactar", DYN / "predictions_refactar"):   # later wins
        if not folder.exists():
            continue
        for f in folder.glob(f"train_*_test_*_{clf}_{tech}_predictions.csv"):
            m = PAT.match(f.stem)
            if m and m.group("tech") == tech:
                found[int(m.group("w"))] = f
    return found


def prediction_files():
    """{(model, sampler, variant): [35 files in window order]} for complete runs, and the MLP root."""
    found = {}
    for clf, model in CLASSIFIERS.items():
        for s in SAMPLERS:
            for v, suf in VARIANTS.items():
                files = _lrrf_files(clf, s + suf)
                if sorted(files) == list(range(N_WINDOWS)):
                    found[(model, s, v)] = [files[k] for k in range(N_WINDOWS)]
    gpu = "mlp_experiments_gpu2026"            # tagged rerun out-root (CONTEXT.md Section 21)
    root = MLP_ROOT / (gpu if (MLP_ROOT / gpu).is_dir() else "mlp_experiments")
    for s in SAMPLERS:
        for v, step in MLP_STEPS.items():
            files = [root / step / s / f"window_{k}" / "final_test_predictions.csv" for k in range(N_WINDOWS)]
            if all(f.is_file() for f in files):
                found[("MLP", s, v)] = files
    return found, root


def load_predictions(files_by_run, out_dir, test_dir=G.TEST_DIR):
    """{(model, sampler, variant): (y, p)}, rows in test-file order. Runs the alignment check on every
    file first and stops (SystemExit) if one fails."""
    A.require_aligned([f for files in files_by_run.values() for f in files],
                      Path(out_dir) / "alignment" / "alignment_h3_3_inputs.csv", test_dir)
    runs = {}
    for key, files in files_by_run.items():
        y_col, p_col = (("y_Actual", "y_Predicted_probability") if key[0] == "MLP" else ("test", "pred_prob"))
        d = [pd.read_csv(f, usecols=[y_col, p_col]) for f in files]
        runs[key] = (np.concatenate([x[y_col].to_numpy() for x in d]),
                     np.concatenate([x[p_col].to_numpy(float) for x in d]))
    return runs


def load_labels():
    return np.concatenate([pd.read_csv(G.TEST_DIR / f"test_{k}.csv", usecols=["loan_status"])["loan_status"]
                           .to_numpy() for k in range(N_WINDOWS)]).astype(float)


# --------------------------------------------------------------------------
# Bootstrap metrics: every replicate is a vector of window multiplicities, so all group sums are
# (windows x groups) cell sums weighted by the replicate's counts.
# --------------------------------------------------------------------------
def window_draws(n_windows, n_boot, seed):
    """(n_boot, n_windows) multiplicities of a cluster bootstrap over the windows."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_windows, n_windows), minlength=n_windows)
                     for _ in range(n_boot)]).astype(float)


class Cells:
    """Rows indexed by (window, group) cell; replicate weights act on windows."""

    def __init__(self, window, group_codes, n_groups, n_windows):
        self.W, self.G = n_windows, n_groups
        self.cell = np.asarray(window) * n_groups + np.asarray(group_codes)
        self.size = n_windows * n_groups

    def sums(self, v):
        return np.bincount(self.cell, weights=v, minlength=self.size).reshape(self.W, self.G)


SLOPE_MAX_ITER = 50       # Newton iterations per replicate
SLOPE_MAX_HALVE = 40      # step halvings per iteration
SLOPE_GTOL = 1e-10        # settled when |gradient| / (weighted loans in the group) < this, both coefficients
SLOPE_RCOND = 1e-12       # Hessian treated as singular when det / (h00 * h11) < this


def fit_slopes(cells, x, y, w, N, beta_start):
    """Calibration intercept and slope per group for one weight row w (W,): logistic regression of y on
    x = logit(p), all groups at once. Newton-Raphson with step halving: a step is taken only if it does
    not increase the group's weighted negative log-likelihood. A group is settled only when its
    gradient, divided by its weighted number of loans, is below SLOPE_GTOL for both coefficients.
    A group with no defaults or only defaults (no finite maximum-likelihood slope), a singular Hessian,
    a non-finite step, a step halving that finds no decrease or no settling within SLOPE_MAX_ITER
    iterations gives NaN, never a value. Returns (beta (G, 2), settled (G,) bool)."""
    gidx = cells.cell % cells.G
    beta = beta_start.copy()
    D = w @ cells.sums(y)                  # weighted defaults: with none, or only defaults, no finite slope
    active = (N > 0) & (D > 0) & (D < N)   # not yet settled and not failed
    settled = np.zeros(cells.G, bool)

    def nll(b):                            # weighted negative log-likelihood per group
        eta = b[gidx, 0] + b[gidx, 1] * x
        return w @ cells.sums(np.logaddexp(0, eta) - y * eta)

    f = nll(beta)
    for _ in range(SLOPE_MAX_ITER):
        eta = beta[gidx, 0] + beta[gidx, 1] * x
        mu = special.expit(eta)
        v = mu * (1 - mu)
        res = y - mu
        g0, g1 = w @ cells.sums(res), w @ cells.sums(res * x)
        with np.errstate(invalid="ignore", divide="ignore"):
            small = np.maximum(np.abs(g0), np.abs(g1)) / N < SLOPE_GTOL
        newly = active & small
        settled |= newly
        active &= ~newly
        if not active.any():
            break
        h00, h01, h11 = w @ cells.sums(v), w @ cells.sums(v * x), w @ cells.sums(v * x * x)
        det = h00 * h11 - h01 ** 2
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            singular = ~(det > SLOPE_RCOND * h00 * h11) | ~np.isfinite(det)
            s = np.stack([(h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det], axis=1)
        bad = active & (singular | ~np.isfinite(s).all(axis=1))
        active &= ~bad
        t = np.where(active, 1.0, 0.0)
        todo = active.copy()               # groups still looking for a step that does not increase nll
        f_new = f.copy()
        for _ in range(SLOPE_MAX_HALVE):
            trial = beta + np.where(todo, t, 0.0)[:, None] * np.nan_to_num(s)
            with np.errstate(over="ignore", invalid="ignore"):
                ft = nll(trial)
            ok = todo & np.isfinite(ft) & (ft <= f + 1e-12 * np.abs(f))
            beta[ok], f_new[ok] = trial[ok], ft[ok]
            todo &= ~ok
            if not todo.any():
                break
            t = np.where(todo, t / 2, t)
        active &= ~todo                    # no decrease found: failed
        f = f_new
    beta_out = np.where(settled[:, None], beta, np.nan)
    return beta_out, settled


def metrics_all(cells, y, p, wmat):
    """Metrics (len(METRICS), R, G) for each weight row of wmat (R, W). Brier and CITL from cell
    sums; the slope from fit_slopes per replicate, all groups at once, warm-started from the point
    estimate (row 0). A group whose slope fit does not settle gets NaN for |slope - 1|."""
    pc = np.clip(p, EPS, 1 - EPS)
    x = np.log(pc / (1 - pc))
    n, sy, sp, sq = (cells.sums(np.ones_like(y)), cells.sums(y), cells.sums(p), cells.sums((p - y) ** 2))
    N = wmat @ n
    with np.errstate(invalid="ignore", divide="ignore"):
        citl = np.abs(wmat @ sp - wmat @ sy) / N
        brier = (wmat @ sq) / N
    slope = np.full(N.shape, np.nan)
    start = np.zeros((cells.G, 2))
    start[:, 1] = 1.0
    for r in range(wmat.shape[0]):
        beta, settled = fit_slopes(cells, x, y, wmat[r], N[r], start)
        slope[r] = beta[:, 1]
        if r == 0:                         # row 0 = the point estimate: warm start for the replicates
            start = np.where(settled[:, None], beta, start)
    return np.stack([citl, np.abs(slope - 1), brier])


def p_two_sided(r, n_boot):
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return np.nan
    return max(min(1.0, 2 * min((r <= 0).mean(), (r >= 0).mean())), 1 / n_boot)


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1], start=1):
        prev = min(prev, p[i] * n / (n - rank + 1))
        q[i] = prev
    return q


# --------------------------------------------------------------------------
# Pooled per-state units (decision 46)
# --------------------------------------------------------------------------
def make_units(defaults_by_state, min_defaults=MIN_UNIT_DEFAULTS):
    """{unit name: [states]}: a state with >= min_defaults test defaults is its own unit; the others
    are pooled within their Census division, adding the division's smallest remaining state until
    the pool reaches min_defaults; a division that still falls short is pooled within its region
    (and, failing that, merged into the region's smallest unit)."""
    d = pd.Series(defaults_by_state).astype(float)
    present = set(d.index)
    units, region_left = {}, {}
    for div, (region, sts) in DIVISIONS.items():
        sts = sorted([s for s in sts if s in present], key=lambda s: (d[s], s))
        alone = [s for s in sts if d[s] >= min_defaults]
        pool = [s for s in sts if d[s] < min_defaults]
        while pool and d[pool].sum() < min_defaults and alone:
            pool.append(alone.pop(0))
        for s in alone:
            units[s] = [s]
        if pool and d[pool].sum() >= min_defaults:
            units[f"{div} (pooled)"] = sorted(pool)
        elif pool:
            region_left.setdefault(region, []).extend(pool)
    for region, pool in region_left.items():
        if d[pool].sum() >= min_defaults:
            units[f"{region} (pooled)"] = sorted(pool)
        else:
            reg_states = {s for r, (rg, sts) in DIVISIONS.items() if rg == region for s in sts}
            cand = [u for u, sts in units.items() if set(sts) <= reg_states] or list(units)   # else national
            if not cand:
                units[f"{region} (pooled)"] = sorted(pool)
                continue
            tgt = min(cand, key=lambda u: d[units[u]].sum())
            units[f"{tgt} + {region} remainder"] = sorted(units.pop(tgt) + pool)
    short = [u for u, sts in units.items() if d[sts].sum() < min_defaults]
    while short and len(units) > 1:                       # last resort: merge into the smallest other unit
        u = short[0]
        tgt = min((v for v in units if v != u), key=lambda v: d[units[v]].sum())
        units[f"{tgt} + {u}"] = sorted(units.pop(tgt) + units.pop(u))
        short = [v for v, sts in units.items() if d[sts].sum() < min_defaults]
    missing = present - {s for sts in units.values() for s in sts}
    if missing:
        raise ValueError(f"States not in any Census division: {sorted(missing)}")
    return units


def meta_regression(gain, se, logn):
    """Random-effects meta-regression gain ~ 1 + log(n): REML tau^2, Knapp-Hartung SE (t, k-2 df)."""
    ok = np.isfinite(gain) & np.isfinite(se) & (se > 0)
    yv, v, X = gain[ok], se[ok] ** 2, np.column_stack([np.ones(ok.sum()), logn[ok]])
    k = len(yv)
    if k < 4:
        return {"k": k}

    def fit(t2):
        w = 1 / (v + t2)
        XtWX = X.T @ (X * w[:, None])
        b = np.linalg.solve(XtWX, X.T @ (w * yv))
        return w, XtWX, b

    def nll(t2):
        w, XtWX, b = fit(t2)
        r = yv - X @ b
        return 0.5 * (np.sum(np.log(v + t2)) + np.linalg.slogdet(XtWX)[1] + np.sum(w * r * r))

    upper = max(10 * np.var(yv), 1e-12)
    t2 = optimize.minimize_scalar(nll, bounds=(0, upper), method="bounded").x
    if nll(0.0) <= nll(t2):
        t2 = 0.0
    w, XtWX, b = fit(t2)
    r = yv - X @ b
    qkh = np.sum(w * r * r) / (k - 2)
    se_b = np.sqrt(np.diag(qkh * np.linalg.inv(XtWX)))
    tcrit = stats.t.ppf(0.975, k - 2)
    return {"k": k, "tau2": t2, "intercept": b[0], "slope_log_n": b[1], "se_slope": se_b[1],
            "ci_low": b[1] - tcrit * se_b[1], "ci_high": b[1] + tcrit * se_b[1],
            "p": 2 * stats.t.sf(abs(b[1] / se_b[1]), k - 2)}


# --------------------------------------------------------------------------
# Analysis (no file I/O: called by main() and by the synthetic tests)
# --------------------------------------------------------------------------
def analyse(groups, y, runs, n_boot=1000, seed=935, log=print):
    """groups: DataFrame with window, state, size, conditions (+ rule in attrs['cond_rule']).
    runs: {(model, sampler, variant): p}. Returns a dict of DataFrames."""
    rule = groups.attrs.get("cond_rule", "terciles")
    order = {"size": G.SIZE_LABELS,
             "conditions": G.COND_TERCILE_LABELS if rule == "terciles" else G.COND_MEDIAN_LABELS}
    contrast = {"size": G.SIZE_CONTRAST, "conditions": G.COND_CONTRAST[rule]}
    win = groups["window"].to_numpy()
    n_win = int(win.max()) + 1
    wmat = np.vstack([np.ones(n_win), window_draws(n_win, n_boot, seed)])     # row 0 = point

    defaults = pd.Series(y, index=groups["state"].to_numpy()).groupby(level=0).sum()
    units = make_units(defaults)
    unit_of = {s: u for u, sts in units.items() for s in sts}
    unit_names = sorted(units, key=lambda u: (groups["state"].isin(units[u]).sum(), u))
    order["unit"] = unit_names
    groups = groups.assign(unit=groups["state"].map(unit_of))

    cells = {g: Cells(win, pd.Categorical(groups[g], categories=order[g]).codes, len(order[g]), n_win)
             for g in order}
    for g in order:
        if (pd.Categorical(groups[g], categories=order[g]).codes < 0).any():
            raise ValueError(f"unlabelled rows in grouping {g}")

    gm_rows, wg_rows, hd_rows, ug_rows, mr_rows = [], [], [], [], []
    for model in MODELS:
        for s in SAMPLERS:
            if (model, s, "none") not in runs:
                continue
            M = {v: {g: metrics_all(cells[g], y, runs[(model, s, v)], wmat) for g in order}
                 for v in VARIANTS if (model, s, v) in runs}
            log(f"  {model} {s}: variants {sorted(M)}")
            for v, byg in M.items():
                for g in ("size", "conditions"):
                    for j, lab in enumerate(order[g]):
                        m = (groups[g] == lab).to_numpy()
                        gm_rows.append({"model": model, "sampler": s, "variant": v, "grouping": g, "group": lab,
                                        "n_loans": int(m.sum()), "n_defaults": int(y[m].sum()),
                                        **{met: byg[g][i, 0, j] for i, met in enumerate(METRICS)}})
            for v in ("state", "placebo"):
                if v not in M:
                    continue
                gain = {g: M["none"][g] - M[v][g] for g in order}          # (metric, R, G)
                for g in ("size", "conditions"):
                    for j, lab in enumerate(order[g]):
                        for i, met in enumerate(METRICS):
                            r = gain[g][i, 1:, j]
                            wg_rows.append({"model": model, "sampler": s, "run": v, "grouping": g, "group": lab,
                                            "metric": met, "gain": gain[g][i, 0, j],
                                            "ci_low": np.nanpercentile(r, 2.5), "ci_high": np.nanpercentile(r, 97.5),
                                            "p_unadjusted": p_two_sided(r, n_boot),
                                            "n_nan_draws": int(np.isnan(r).sum())})
                    a, b = (order[g].index(c) for c in contrast[g])
                    for i, met in enumerate(METRICS):
                        dd = gain[g][i, :, a] - gain[g][i, :, b]
                        r = dd[1:]
                        hd_rows.append({"model": model, "sampler": s, "run": v, "grouping": g,
                                        "contrast": f"{contrast[g][0]} - {contrast[g][1]}", "metric": met,
                                        "diff_gain": dd[0], "ci_low": np.nanpercentile(r, 2.5),
                                        "ci_high": np.nanpercentile(r, 97.5), "p_boot": p_two_sided(r, n_boot),
                                        "n_nan_draws": int(np.isnan(r).sum())})
                gu = gain["unit"]
                for i, met in enumerate(METRICS):
                    se = np.nanstd(gu[i, 1:, :], axis=0, ddof=1)
                    for j, u in enumerate(unit_names):
                        ug_rows.append({"model": model, "sampler": s, "run": v, "metric": met, "unit": u,
                                        "gain": gu[i, 0, j], "se_boot": se[j],
                                        "ci_low": np.nanpercentile(gu[i, 1:, j], 2.5),
                                        "ci_high": np.nanpercentile(gu[i, 1:, j], 97.5),
                                        "n_nan_draws": int(np.isnan(gu[i, 1:, j]).sum())})
                    logn = np.log([groups["unit"].eq(u).sum() for u in unit_names])
                    mr_rows.append({"model": model, "sampler": s, "run": v, "metric": met,
                                    **meta_regression(gu[i, 0, :], se, logn)})

    hd = pd.DataFrame(hd_rows)
    if hd.empty:
        raise SystemExit("No complete no-MEV / state / placebo set found: run the H3.2 runs first.")
    n_nan = int(hd["n_nan_draws"].sum())
    log(f"NaN bootstrap draws over the {len(hd)} headline tests: {n_nan}")
    if n_nan:
        log(f"WARNING: {int((hd['n_nan_draws'] > 0).sum())} headline test(s) have NaN draws (a group empty in a "
            f"draw, or a slope fit that did not settle); their p-values use fewer than {n_boot} draws. "
            "See n_nan_draws in headline.csv.")
    hd["q_bh"] = bh(hd["p_boot"])
    hd["significant"] = hd["q_bh"] < 0.05
    hd["direction"] = np.where(hd["diff_gain"] > 0, "expected", np.where(hd["diff_gain"] < 0, "opposite", "zero"))
    dec = []
    for (g, model), sub in hd.groupby(["grouping", "model"], sort=False):
        st, pl = sub[sub["run"] == "state"], sub[sub["run"] == "placebo"]
        n_st, n_pl = int(st["significant"].sum()), int(pl["significant"].sum())
        dirs = sorted(set(st.loc[st["significant"], "direction"]))
        dec.append({"grouping": g, "model": model, "n_state_tests": len(st), "n_placebo_tests": len(pl),
                    "state_significant": n_st, "state_significant_directions": ",".join(dirs) or "-",
                    "placebo_significant": n_pl,
                    "complete": len(st) == 3 * len(SAMPLERS) and len(pl) == 3 * len(SAMPLERS),
                    "supported": n_st > 0 and n_pl == 0})
    units_df = pd.DataFrame([{"unit": u, "states": ",".join(units[u]), "n_states": len(units[u]),
                              "n_loans": int(groups["unit"].eq(u).sum()),
                              "n_defaults": int(y[groups["unit"].eq(u).to_numpy()].sum())} for u in unit_names])
    return {"group_metrics": pd.DataFrame(gm_rows), "within_group": pd.DataFrame(wg_rows), "headline": hd,
            "decision": pd.DataFrame(dec), "units": units_df, "unit_gains": pd.DataFrame(ug_rows),
            "meta_regression": pd.DataFrame(mr_rows)}


def forest_plots(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ug, units = res["unit_gains"], res["units"]
    labels = [f"{u} ({n:,})" for u, n in zip(units["unit"], units["n_loans"])]
    ypos = np.arange(len(units))
    for (model, met), sub in ug.groupby(["model", "metric"], sort=False):
        samplers = [s for s in SAMPLERS if s in set(sub["sampler"])]
        fig, axes = plt.subplots(1, len(samplers), figsize=(2.3 * len(samplers) + 2, 0.22 * len(units) + 1.5),
                                 sharey=True, squeeze=False)
        for ax, s in zip(axes[0], samplers):
            for v, off, col, face in (("state", 0.15, "#3b6fb6", "#3b6fb6"), ("placebo", -0.15, "#8a8a8a", "white")):
                d = sub[(sub["sampler"] == s) & (sub["run"] == v)].set_index("unit").reindex(units["unit"])
                ax.errorbar(d["gain"], ypos + off, xerr=[d["gain"] - d["ci_low"], d["ci_high"] - d["gain"]],
                            fmt="o", ms=3, color=col, mfc=face, lw=0.8, label="state MEVs" if v == "state" else v)
            ax.axvline(0, color="#444444", lw=0.6)
            ax.set_title(s, fontsize=8)
            ax.tick_params(labelsize=6)
        axes[0][0].set_yticks(ypos)
        axes[0][0].set_yticklabels(labels, fontsize=6)
        axes[0][0].legend(fontsize=6, loc="lower left")
        fig.suptitle(f"{model}: gain in {met} by state unit (no-MEV minus run; units by test loans)", fontsize=9)
        fig.tight_layout()
        fig.savefig(Path(out) / f"forest_{model}_{met}.png", dpi=180)
        plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=935)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    keys, size_states, cond_info = G.build_groups(G.load_test_keys())
    keys.attrs["cond_rule"] = cond_info["rule"]
    y = load_labels()
    files, mlp_root = prediction_files()
    runs_raw = load_predictions(files, args.out)          # alignment guard first
    print(f"{len(keys):,} test loans; conditions rule: {cond_info['rule']} {cond_info['cuts']}; "
          f"complete runs: {len(runs_raw)} (MLP from {mlp_root.name})")
    runs = {}
    for k, (yy, p) in runs_raw.items():          # every prediction file must line up with the test files
        if len(yy) != len(keys) or not (yy.astype(int) == y.astype(int)).all():
            raise SystemExit(f"{k}: labels do not match the test files row by row")
        runs[k] = p

    res = analyse(keys, y, runs, args.n_boot, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, df in res.items():
        df.to_csv(args.out / f"{name}.csv", index=False)
    forest_plots(res, args.out)
    dec, hd = res["decision"], res["headline"]
    lines = ["# H3.3: calibration gain by groups of states (design of 11 December 2026, commit 8640e04)", "",
             f"Test loans: {len(keys):,} (35 dynamic test windows). Bootstrap: {args.n_boot} resamples of the "
             f"windows, seed {args.seed}, one draw matrix shared by all tests. BH family: {len(hd)} headline "
             f"tests (216 when every run is present). MLP predictions from `{mlp_root.name}/`.", "",
             f"Conditions rule: {cond_info['rule']}, cut-points {cond_info['cuts']}.",
             "Size thirds: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in size_states.items()), "",
             "Gain = metric(no-MEV) - metric(run), positive = better. Headline = difference in gain between "
             "the contrasted groups; expected direction positive.", "",
             "Decision 50 (supported = some state-MEV difference with q < 0.05, either direction, and no placebo "
             "difference of that grouping and model with q < 0.05):", "", dec.to_string(index=False), "",
             "Secondary (not deciding support): within_group.csv (unadjusted), unit_gains.csv, "
             "meta_regression.csv, forest_*.png. Units (>= 100 test defaults): see units.csv."]
    (args.out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(dec.to_string(index=False))
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
