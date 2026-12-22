"""
Part 1 -- RQ2 H2.3: does the credit quality of the borrower pool at
origination move with MEVs, beyond the platform's growth trend?

EDA only, no classifier. Output: results/experiments/resolved_holdout/rq2_composition/

Population: every loan issued 2007-06 to 2016-12 in the raw LoanStats files,
ALL statuses (Current and Late included): composition at origination does not
depend on the outcome. Main analysis excludes the "Does not meet the credit
policy" loans; the sensitivity analysis keeps them.

Steps:
  1. Monthly composition series by issue month: loans, mean/median FICO
     (mid-point of fico_range_low/high), grade shares A-G, mean DTI, mean
     interest rate, share of 60-month loans, mean loan amount, median income.
     Months with < 100 loans are flagged and left out of the regressions.
  2. MEVs: the 13 national series, transformed as CONTEXT.md 13.1 (cached
     table), lagged 1 month, plus the raw UNRATE level.
  3. OLS y_t = a + b * MEV_(t-1) + ns(t, df=3) + e_t, Newey-West (HAC, 6 lags)
     standard errors, over 2010-01 to 2016-12. Robustness: first differences
     (dy_t = a + b * dMEV_(t-1) + e_t, HAC 6 lags). Benjamini-Hochberg across
     all tests of one specification and population. Effective n = months.
  4. Figures; a state-by-month panel function prepared but disabled (H4.3 flag).

Run (PowerShell, OneDrive stopped, from the repo root):
  & C:\\Users\\User\\anaconda3\\envs\\p2p-dissertation\\python.exe experiments\\resolved_holdout\\part1_composition.py
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C   # noqa: E402
import st_plot as sp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger("part1")
POLICY_PREFIX = "Does not meet the credit policy. Status:"
GRADES = list("ABCDEFG")
RAW_COLS = ["id", "issue_d", "term", "loan_status", "fico_range_low", "fico_range_high", "grade",
            "dti", "int_rate", "loan_amnt", "annual_inc", "addr_state"]

# Composition series used in the regressions, with a readable label.
SERIES_LABELS = {
    "n_loans": "Number of loans",
    "fico_mean": "Mean FICO",
    "fico_median": "Median FICO",
    **{f"grade_{g}_share": f"Share grade {g}" for g in GRADES},
    "dti_mean": "Mean DTI",
    "int_rate_mean": "Mean interest rate (%)",
    "share_60m": "Share 60-month loans",
    "loan_amnt_mean": "Mean loan amount",
    "annual_inc_median": "Median annual income",
}
# The "main" series shown in the thesis table and in the grid figure.
MAIN_SERIES = ["fico_mean", "grade_A_share", "grade_B_share", "grade_D_share", "dti_mean",
               "int_rate_mean", "share_60m", "loan_amnt_mean", "annual_inc_median"]


def setup_logging(out):
    """Log to the console and to rq2_composition/part1_composition.log."""
    out.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(out / "part1_composition.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


# --------------------------------------------------------------------------
# 1. Data and monthly composition series
# --------------------------------------------------------------------------
def load_raw(cfg):
    """Raw LoanStats loans issued in the configured range, all statuses, with parsed columns."""
    raw, _ = C.stc.load_raw_loanstats(usecols=RAW_COLS)
    raw = raw.drop_duplicates("id")
    raw["issue_month"] = C.to_month(raw["issue_d"])
    lo, hi = (C.period(x) for x in cfg["composition"]["issue_range"])
    raw = raw[(raw["issue_month"] >= lo) & (raw["issue_month"] <= hi)].copy()
    raw["policy"] = raw["loan_status"].astype(str).str.startswith(POLICY_PREFIX)
    raw["term_months"] = C.stc.term_to_months(raw["term"]).values
    raw["fico_mid"] = (raw["fico_range_low"] + raw["fico_range_high"]) / 2.0
    raw["int_rate_num"] = pd.to_numeric(raw["int_rate"].astype(str).str.strip().str.rstrip("%"), errors="coerce")
    for c in ("dti", "loan_amnt", "annual_inc"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    return raw


def monthly_composition(df, min_loans):
    """One row per issue month with the composition series (means ignore missing values)."""
    g = df.groupby("issue_month")
    out = pd.DataFrame({
        "n_loans": g.size(),
        "fico_mean": g["fico_mid"].mean(),
        "fico_median": g["fico_mid"].median(),
        "dti_mean": g["dti"].mean(),
        "int_rate_mean": g["int_rate_num"].mean(),
        "share_60m": g["term_months"].apply(lambda s: (s == 60).mean()),
        "loan_amnt_mean": g["loan_amnt"].mean(),
        "annual_inc_median": g["annual_inc"].median(),
    })
    shares = pd.crosstab(df["issue_month"], df["grade"], normalize="index").reindex(columns=GRADES, fill_value=0)
    for gr in GRADES:
        out[f"grade_{gr}_share"] = shares[gr]
    out["below_min_loans"] = out["n_loans"] < min_loans
    out.index.name = "issue_month"
    return out


def missing_report(df):
    """Missing values per composition input column (for the README)."""
    cols = ["fico_mid", "grade", "dti", "int_rate_num", "loan_amnt", "annual_inc"]
    return {c: int(df[c].isna().sum()) for c in cols}


# --------------------------------------------------------------------------
# 2. MEVs (cached tables; lag applied by shifting the month index)
# --------------------------------------------------------------------------
def _publication_timing(cfg):
    """True when MEVs follow the publication rule (config mev.timing, default since 2026-12-08)."""
    return cfg["mev"].get("timing", "lag") == "publication"


def load_mevs(cfg):
    """Transformed national MEVs + raw levels of composition.level_series.

    Publication timing: indexed by ISSUE month, each series taken from the latest period published
    by that month (merge_mevs.load_mev_by_issue_month; same table as arm C). Lag timing (pre-
    2026-12-08): indexed by MEV month, the lag is applied later by lagged_mevs."""
    if _publication_timing(cfg):
        import merge_mevs   # on sys.path via common.py (classification_scripts/)
        tr = merge_mevs.load_mev_by_issue_month("transformed")
        raw = merge_mevs.load_mev_by_issue_month("raw")
        for s in cfg["composition"]["level_series"]:
            tr[f"{s}_level"] = raw[s]
        tr.attrs["keyed_by"] = "issue_month"
        return tr

    def _read(key):
        t = pd.read_csv(C.repo_path(cfg["inputs"][key]))
        t = t.rename(columns={t.columns[0]: "month"})
        t["month"] = pd.PeriodIndex(t["month"], freq="M")
        return t.set_index("month")
    tr = _read("mev_transformed_csv")
    raw = _read("mev_raw_csv")
    for s in cfg["composition"]["level_series"]:
        tr[f"{s}_level"] = raw[s]
    return tr


def mevs_at(mev, months, cfg):
    """MEV values used for composition (issue) month t. Publication timing: the table is already
    keyed by issue month (leakage guard checked when it was loaded). Lag timing: month t - lag."""
    if mev.attrs.get("keyed_by") == "issue_month":
        out = mev.reindex(months)
        out.index = months
        return out
    return lagged_mevs(mev, months, int(cfg["composition"]["mev_lag_months"]))


def lagged_mevs(mev, months, lag):
    """MEV value used for composition month t is the value of month t - lag (leakage guard checked)."""
    src = months - lag
    assert (src < months).all(), "MEV month must be strictly before the issue month"
    out = mev.reindex(src)
    out.index = months
    return out


# --------------------------------------------------------------------------
# 3. Regressions
# --------------------------------------------------------------------------
def spline_basis(n, df):
    """Natural cubic regression spline of the month index (patsy cr, centred so it is
    not collinear with the intercept). Returns an (n, df) array."""
    t = np.arange(n, dtype=float)
    basis = np.asarray(patsy.dmatrix(f"cr(t, df={df}, constraints='center') - 1", {"t": t}))
    assert basis.shape[1] == df and np.linalg.matrix_rank(basis) == df
    return basis


def fit_one(y, x, trend, hac_lags):
    """OLS of y on [1, x, trend] with Newey-West SEs. Returns a dict for x's coefficient."""
    ok = y.notna().values & x.notna().values
    cols = [np.ones(ok.sum()), x.values[ok]]
    X = np.column_stack(cols + ([trend[ok]] if trend is not None else []))
    res = sm.OLS(y.values[ok], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    lo, hi = res.conf_int()[1]
    sd_x, sd_y = np.std(x.values[ok], ddof=1), np.std(y.values[ok], ddof=1)
    # Collinearity diagnostic: how much of the MEV the trend already explains. Close to 1
    # means b is identified only from small deviations of the MEV around its own trend,
    # so b and b_std are unstable (typical for the UNRATE level, which falls smoothly).
    if trend is not None:
        r2_trend = sm.OLS(x.values[ok], np.column_stack([np.ones(ok.sum()), trend[ok]])).fit().rsquared
    else:
        r2_trend = np.nan
    return {"b": res.params[1], "se_hac": res.bse[1], "ci_low": lo, "ci_high": hi, "p": res.pvalues[1],
            "b_std": res.params[1] * sd_x / sd_y if sd_y > 0 else np.nan,  # SDs of y per SD of the MEV
            "r2": res.rsquared, "r2_mev_on_trend": r2_trend, "n_months": int(ok.sum())}


def run_regressions(comp, mev, cfg, population):
    """All series x MEV regressions, levels (with spline trend) and first differences."""
    cc = cfg["composition"]
    lo, hi = (C.period(x) for x in cc["regression_window"])
    win = comp[(comp.index >= lo) & (comp.index <= hi) & ~comp["below_min_loans"]]
    months = pd.PeriodIndex(win.index, freq="M")
    X = mevs_at(mev, months, cfg)
    trend = spline_basis(len(win), int(cc["spline_df"]))
    rows = []
    for s in SERIES_LABELS:
        y = win[s].reset_index(drop=True)
        for m in X.columns:
            x = X[m].reset_index(drop=True)
            # Levels with the spline trend (main specification)
            rows.append({"population": population, "spec": "levels_spline_trend", "series": s, "mev": m,
                         **fit_one(y, x, trend, cc["hac_lags"])})
            # First differences (robustness): dy_t on dMEV_(t-1), constant only
            rows.append({"population": population, "spec": "first_differences", "series": s, "mev": m,
                         **fit_one(y.diff(), x.diff(), None, cc["hac_lags"])})
    res = pd.DataFrame(rows)
    # Benjamini-Hochberg across all tests of one specification and population.
    res["p_bh"] = np.nan
    for _, idx in res.groupby(["population", "spec"]).groups.items():
        res.loc[idx, "p_bh"] = multipletests(res.loc[idx, "p"], method="fdr_bh")[1]
    res["window"] = f"{lo}..{hi}"
    return res, len(win)


# --------------------------------------------------------------------------
# 4. Figures
# --------------------------------------------------------------------------
def _x(comp):
    return pd.PeriodIndex(comp.index, freq="M").to_timestamp()


def fig_fico_grades(comp, mev, cfg, path):
    """Mean FICO and grade shares by month against the UNRATE level (lag 1)."""
    lo = C.period(cfg["composition"]["regression_window"][0])
    months = pd.PeriodIndex(comp.index, freq="M")
    unrate = mevs_at(mev, months, cfg)["UNRATE_level"]
    x = _x(comp)
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    ax = axes[0]
    sp.style_ax(ax)
    ok = ~comp["below_min_loans"].values
    ax.plot(x, np.where(ok, comp["fico_mean"].values, np.nan), color=sp.SERIES[0], linewidth=1.8,
            label="Mean FICO (left)")
    ax.scatter(x[~ok], comp["fico_mean"].values[~ok], facecolors="none", edgecolors=sp.HOLLOW, s=12,
               label="< 100 loans")
    ax.set_ylabel("FICO", fontsize=8, color=sp.INK2)
    ax2 = ax.twinx()
    ax2.plot(x, unrate.values, color=sp.INK2, linewidth=1.2, linestyle="--", label="UNRATE level, lag 1 (right)")
    ax2.set_ylabel("Unemployment rate (%)", fontsize=8, color=sp.INK2)
    ax2.tick_params(colors=sp.MUTED, labelsize=8)
    for s in ("top",):
        ax2.spines[s].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="lower right")
    ax.axvline(lo.to_timestamp(), color=sp.AXIS, linewidth=1)
    ax.set_title("Mean FICO at origination and the unemployment rate", fontsize=9, color=sp.INK, loc="left")
    ax = axes[1]
    sp.style_ax(ax)
    bottom = np.zeros(len(comp))
    for i, g in enumerate(GRADES):
        v = comp[f"grade_{g}_share"].values
        ax.fill_between(x, bottom, bottom + v, color=sp.SERIES[i], alpha=0.85, linewidth=0, label=g)
        bottom = bottom + v
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of loans", fontsize=8, color=sp.INK2)
    ax2 = ax.twinx()
    ax2.plot(x, unrate.values, color=sp.INK, linewidth=1.2, linestyle="--")
    ax2.set_ylabel("Unemployment rate (%)", fontsize=8, color=sp.INK2)
    ax2.tick_params(colors=sp.MUTED, labelsize=8)
    ax.legend(fontsize=7, frameon=False, ncol=7, loc="upper left", bbox_to_anchor=(0, 1.12))
    ax.set_title("Grade mix (A at the bottom) and the unemployment rate (dashed)", fontsize=9, color=sp.INK,
                 loc="left", pad=18)
    sp.year_axis(axes[-1])
    sp.footnote(fig, "All issued loans (all statuses), credit-policy loans excluded. Vertical line: start of the "
                     "regression window (2010-01). Hollow markers: months with < 100 loans.")
    sp.save(fig, path)


def fig_grid(comp, mev, cfg, path):
    """Grid of the main composition series with the UNRATE level (lag 1) overlaid."""
    months = pd.PeriodIndex(comp.index, freq="M")
    unrate = mevs_at(mev, months, cfg)["UNRATE_level"]
    x = _x(comp)
    ok = ~comp["below_min_loans"].values
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True)
    for ax, s in zip(axes.ravel(), MAIN_SERIES):
        sp.style_ax(ax)
        # NaN where < 100 loans, so the line breaks instead of bridging excluded months
        ax.plot(x, np.where(ok, comp[s].values, np.nan), color=sp.SERIES[0], linewidth=1.4)
        ax2 = ax.twinx()
        ax2.plot(x, unrate.values, color=sp.INK2, linewidth=1, linestyle="--")
        ax2.tick_params(colors=sp.MUTED, labelsize=7)
        ax2.spines["top"].set_visible(False)
        ax.set_title(SERIES_LABELS[s], fontsize=8.5, color=sp.INK, loc="left")
        sp.year_axis(ax)
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    sp.footnote(fig, "Solid: composition series by issue month (months with >= 100 loans). Dashed, right axis: "
                     "unemployment rate level, lagged 1 month. All issued loans, credit-policy loans excluded.")
    fig.tight_layout()
    sp.save(fig, path)


def fig_heatmap(res, path):
    """Standardised coefficients (levels + spline trend, main population); dots mark BH p < 0.05."""
    r = res[(res["population"] == "main") & (res["spec"] == "levels_spline_trend")]
    piv = r.pivot(index="series", columns="mev", values="b_std").reindex(index=list(SERIES_LABELS))
    sig = r.pivot(index="series", columns="mev", values="p_bh").reindex(index=list(SERIES_LABELS)) < 0.05
    fig, ax = plt.subplots(figsize=(10, 6.5))
    lim = np.nanmax(np.abs(piv.values))
    im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=60, ha="right", fontsize=7.5, color=sp.INK2)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([SERIES_LABELS[s] for s in piv.index], fontsize=7.5, color=sp.INK2)
    yy, xx = np.where(sig.values)
    ax.scatter(xx, yy, s=10, color=sp.INK, marker="o")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("SDs of the series per SD of the MEV", fontsize=8, color=sp.INK2)
    cb.ax.tick_params(labelsize=7, colors=sp.MUTED)
    ax.set_title("H2.3: composition on MEV (lag 1) with a spline trend, 2010-01 to 2016-12", fontsize=9,
                 color=sp.INK, loc="left")
    sp.footnote(fig, "Dots: Benjamini-Hochberg adjusted p < 0.05 (Newey-West SEs, 6 lags). Effective sample size "
                     "= number of months (84).")
    sp.save(fig, path)


# --------------------------------------------------------------------------
# State-by-month panel (H2.3 state version): runs when state_mev.enabled is true
# --------------------------------------------------------------------------
def state_panel(raw, state_mev_long, cfg):
    """State x month composition means regressed on state MEVs with two-way fixed effects
    (state + month dummies) and standard errors clustered by state.

    state_mev_long: DataFrame with columns state, month (Period, the MEV month already
    lagged to the issue month), and one column per state MEV series.
    """
    sm_cfg = cfg["state_mev"]
    if not sm_cfg["enabled"]:
        raise SystemExit("H4.3 on hold: state MEV set not finalised (state_mev.enabled is false); "
                         "state-by-month panel not run.")
    if not sm_cfg["series"]:
        raise SystemExit("H4.3 on hold: state_mev.series is empty.")
    lo, hi = (C.period(x) for x in cfg["composition"]["regression_window"])
    d = raw[~raw["policy"] & (raw["issue_month"] >= lo) & (raw["issue_month"] <= hi)]
    panel = d.groupby(["addr_state", "issue_month"]).agg(
        n_loans=("id", "size"), fico_mean=("fico_mid", "mean"), dti_mean=("dti", "mean"),
        int_rate_mean=("int_rate_num", "mean")).reset_index()
    panel = panel[panel["n_loans"] >= cfg["composition"]["min_loans_per_month"]]
    panel = panel.merge(state_mev_long.rename(columns={"state": "addr_state", "month": "issue_month"}),
                        on=["addr_state", "issue_month"], how="inner")
    rows = []
    for s in ("fico_mean", "dti_mean", "int_rate_mean"):
        for m in sm_cfg["series"]:
            sub = panel.dropna(subset=[s, m])
            X = pd.get_dummies(sub[["addr_state"]].astype(str), drop_first=True, dtype=float)
            X = X.join(pd.get_dummies(sub["issue_month"].astype(str), prefix="m", drop_first=True, dtype=float))
            X.insert(0, m, sub[m].values)
            X = sm.add_constant(X)
            res = sm.OLS(sub[s].values, X).fit(cov_type="cluster",
                                                cov_kwds={"groups": pd.factorize(sub["addr_state"])[0]})
            lo_ci, hi_ci = res.conf_int().loc[m]
            rows.append({"series": s, "state_mev": m, "b": res.params[m], "ci_low": lo_ci, "ci_high": hi_ci,
                         "p": res.pvalues[m], "n_cells": len(sub), "n_states": sub["addr_state"].nunique()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def main():
    cfg = C.load_config()
    cc = cfg["composition"]
    out = C.output_root(cfg) / "rq2_composition"
    setup_logging(out)

    raw = load_raw(cfg)
    counts = {"all_issued": len(raw), "credit_policy_loans": int(raw["policy"].sum()),
              "main_population": int((~raw["policy"]).sum()),
              "by_status": raw["loan_status"].value_counts().to_dict(),
              "missing_values_main": missing_report(raw[~raw["policy"]])}
    pol = raw.loc[raw["policy"], "issue_month"]
    counts["credit_policy_issue_range"] = f"{pol.min()}..{pol.max()}"
    log.info("Raw loans issued %s..%s: %d (credit-policy loans %d, %s); main population %d",
             *cc["issue_range"], counts["all_issued"], counts["credit_policy_loans"],
             counts["credit_policy_issue_range"], counts["main_population"])
    log.info("Missing values (main): %s", counts["missing_values_main"])

    mev = load_mevs(cfg)
    comps, results = {}, []
    for population, df in (("main", raw[~raw["policy"]]), ("incl_credit_policy", raw)):
        comp = monthly_composition(df, cc["min_loans_per_month"])
        comps[population] = comp
        out_c = comp.copy()
        out_c.index = out_c.index.astype(str)
        out_c.to_csv(out / f"composition_monthly_{population}.csv")
        res, n_months = run_regressions(comp, mev, cfg, population)
        results.append(res)
        counts[f"regression_months_{population}"] = n_months
        log.info("%s: %d months in total, %d with < %d loans; %d months in the regression window",
                 population, len(comp), int(comp["below_min_loans"].sum()), cc["min_loans_per_month"], n_months)
    res = pd.concat(results, ignore_index=True)
    res["series_label"] = res["series"].map(SERIES_LABELS)
    res.to_csv(out / "regressions.csv", index=False)
    counts["n_tests_per_family"] = int(len(SERIES_LABELS) * (len(mev.columns)))
    with open(out / "population_counts.json", "w", encoding="utf-8") as fh:
        json.dump(counts, fh, indent=2, default=str)

    # Figures
    fig_fico_grades(comps["main"], mev, cfg, out / "fico_grades_vs_unrate.png")
    fig_grid(comps["main"], mev, cfg, out / "composition_grid_vs_unrate.png")
    fig_heatmap(res, out / "coefficients_heatmap.png")

    # State-by-month panel (H2.3, state version): the five state MEVs of the shared
    # publication-timed table (experiments/common/state_mev.py), keyed by issue month.
    if cfg["state_mev"]["enabled"]:
        sys.path.insert(0, str(C.REPO_ROOT))
        from experiments.common import state_mev as SM
        long = SM.state_mev_long(SM.load_state_mev_table(C.repo_path(cfg["inputs"]["state_mev_csv"])))
        sp_res = state_panel(raw, long, cfg)
        # Benjamini-Hochberg over the 3 composition series x 5 state MEVs (one family)
        sp_res["p_bh"] = multipletests(sp_res["p"], method="fdr_bh")[1]
        sp_res.to_csv(out / "state_panel.csv", index=False)
        counts["state_panel_tests"] = int(len(sp_res))
        counts["state_panel_significant_bh_5pct"] = int((sp_res["p_bh"] < 0.05).sum())
        log.info("State-by-month panel: %d tests, %d significant after BH (5%%); state_panel.csv",
                 len(sp_res), counts["state_panel_significant_bh_5pct"])
        with open(out / "population_counts.json", "w", encoding="utf-8") as fh:
            json.dump(counts, fh, indent=2, default=str)
    else:
        log.info("State-by-month panel not run (state_mev.enabled = false).")

    write_readme(out, res, counts, cfg)
    log.info("Part 1 complete.")


def write_readme(out, res, counts, cfg):
    """rq2_composition/README.md with what was run, the results and the limitations."""
    cc = cfg["composition"]
    main = res[(res["population"] == "main") & (res["spec"] == "levels_spline_trend")]
    fd = res[(res["population"] == "main") & (res["spec"] == "first_differences")]
    inc = res[(res["population"] == "incl_credit_policy") & (res["spec"] == "levels_spline_trend")]
    sig = main[main["p_bh"] < 0.05].sort_values("p_bh")
    sig_fd = fd[fd["p_bh"] < 0.05].sort_values("p_bh")
    key = ["series", "mev"]
    both = sig.merge(sig_fd[key], on=key)

    def table(df, n=25):
        lines = ["| series | MEV | b | 95% CI | p | BH p | b (SD units) | R2 MEV on trend |",
                 "|---|---|---|---|---|---|---|---|"]
        for _, r in df.head(n).iterrows():
            lines.append(f"| {r['series_label']} | {r['mev']} | {r['b']:.4g} | [{r['ci_low']:.4g}, {r['ci_high']:.4g}] "
                         f"| {r['p']:.3g} | {r['p_bh']:.3g} | {r['b_std']:.2f} | {r['r2_mev_on_trend']:.2f} |")
        return "\n".join(lines)

    # Mean FICO on the UNRATE level, compared with Baumöhl et al. (2024). Written from the fitted sign.
    f = main[(main["series"] == "fico_mean") & (main["mev"] == "UNRATE_level")].iloc[0]
    direction = ("negative: mean FICO at origination is lower when unemployment is higher, which is the "
                 "opposite of the finding of Baumöhl et al. (2024), not a confirmation of it"
                 if f["b"] < 0 else
                 "positive: mean FICO at origination is higher when unemployment is higher, the same "
                 "direction as Baumöhl et al. (2024)")
    fico_text = (f"Mean FICO on the lagged unemployment rate level: b = {f['b']:.2f} FICO points per percentage "
                 f"point (95% CI {f['ci_low']:.2f} to {f['ci_high']:.2f}), raw p = {f['p']:.3f}, BH-adjusted "
                 f"p = {f['p_bh']:.3f}. The sign is {direction}. It is not significant after the BH correction, "
                 f"and the unemployment level is almost collinear with the trend (R2 = {f['r2_mev_on_trend']:.2f}).")

    r2t = main.groupby("mev")["r2_mev_on_trend"].first().sort_values(ascending=False)
    r2t_text = ", ".join(f"{m} {v:.2f}" for m, v in r2t.items())

    unr = main[main["mev"] == "UNRATE_level"].set_index("series")
    if _publication_timing(cfg):
        mev_timing_text = ("Each is the value published by the issue month (CSUSHPISA two months back, GDPC1 the "
                           "latest published quarter, the others one month back; table "
                           "`national_mev_by_issue_month.csv`). `MEV_(t-1)` below means this published value.")
    else:
        mev_timing_text = (f"All lagged {cc['mev_lag_months']} month (cached table `mev_transformed_monthly.csv`).")
    text = f"""# RQ2 H2.3: borrower composition at origination vs MEVs

Generated by `experiments/resolved_holdout/part1_composition.py`. EDA only, no classifier.

## What was run

- **Population:** every loan issued {cc['issue_range'][0]} to {cc['issue_range'][1]} in the raw LoanStats files,
  all statuses (Current and Late included): {counts['all_issued']:,} loans. Main analysis excludes the
  {counts['credit_policy_loans']:,} "Does not meet the credit policy" loans (issued {counts['credit_policy_issue_range']}),
  leaving {counts['main_population']:,}; the sensitivity analysis keeps them.
- **Series** (by issue month): {', '.join(SERIES_LABELS.values())}. FICO is the mid-point of
  `fico_range_low`/`fico_range_high`. Months with < {cc['min_loans_per_month']} loans are flagged and excluded
  from the regressions.
- **MEVs:** the 13 national series, transformed as CONTEXT.md 13.1, plus the raw unemployment rate level
  (`UNRATE_level`). {mev_timing_text}
- **Main specification:** OLS `y_t = a + b * MEV_(t-1) + ns(t, df={cc['spline_df']}) + e_t`, where `ns` is a natural
  cubic regression spline of the month index (absorbs platform growth and policy changes). Newey-West (HAC)
  standard errors with {cc['hac_lags']} lags.
- **Robustness:** first differences, `dy_t = a + b * dMEV_(t-1) + e_t` (HAC, {cc['hac_lags']} lags); and the
  population including credit-policy loans.
- **Window:** {cc['regression_window'][0]} to {cc['regression_window'][1]}. {cc['regression_window_reason']}
- **Multiple testing:** Benjamini-Hochberg across all {counts['n_tests_per_family']} tests
  ({len(SERIES_LABELS)} series x 14 MEVs) of one specification and population.
- **Effective sample size = number of months = {counts['regression_months_main']}** (not the number of loans).

## Results (main population, levels with spline trend)

{len(sig)} of {len(main)} tests have BH-adjusted p < 0.05; {len(sig_fd)} of {len(fd)} in first differences;
significant in both: {len(both)}. Including credit-policy loans: {int((inc['p_bh'] < 0.05).sum())} of {len(inc)}.

### Significant after BH (levels), sorted by adjusted p (first 25)

{table(sig)}

### Significant in both levels and first differences

{table(sig.merge(sig_fd[key], on=key)) if len(both) else 'None.'}

### Unemployment rate level (Baumöhl et al. relate FICO to it)

{fico_text}

{table(main[main['mev'] == 'UNRATE_level'].sort_values('p_bh'), n=len(SERIES_LABELS))}

All results: `regressions.csv` (columns `population`, `spec`, `series`, `mev`, `b`, `se_hac`, `ci_low`,
`ci_high`, `p`, `p_bh`, `b_std` = SDs of the series per SD of the MEV, `r2`, `n_months`).

## Files

- `composition_monthly_main.csv`, `composition_monthly_incl_credit_policy.csv`: monthly series.
- `regressions.csv`, `population_counts.json`, `part1_composition.log`.
- `fico_grades_vs_unrate.png`: mean FICO and grade shares by month against the unemployment rate level.
- `composition_grid_vs_unrate.png`: grid of the main series with the unemployment rate overlaid.
- `coefficients_heatmap.png`: standardised coefficients, BH-significant cells marked.

## Collinearity with the trend

R2 of each lagged MEV on the spline trend over the window: {r2t_text}.
Where this is close to 1 (the UNRATE level, which falls almost monotonically over 2010-2016), the coefficient
is identified only from small deviations of the MEV around its own trend: standardised coefficients above 1
and sign changes between specifications are symptoms of this, not evidence of a large effect. These cells
should be read with the first-difference results.

## Limitations

- One cycle only: about {counts['regression_months_main']} months (2010-2016), a period of steadily falling
  unemployment. A trend in an MEV and a platform trend are hard to separate; the spline absorbs smooth trends
  but leaves shorter swings, so a significant coefficient can still reflect timing coincidences.
- Platform policy changes (new grades, credit-policy changes, the 2012-2013 expansion of 60-month loans,
  interest-rate re-pricing) are not identified separately; they enter the trend or the residual.
- Monthly series are autocorrelated; HAC standard errors with 6 lags reduce but do not remove this concern.
- State-by-month panel (`state_panel.csv`): mean FICO, DTI and interest rate per state and issue month regressed
  on each of the five state MEVs with state and month fixed effects and SEs clustered by state; BH over the
  15 tests. Month fixed effects absorb every national movement, so only state-specific deviations are tested.
  Census-region CPI varies only across the four regions within a month, so its state-clustered standard error
  is optimistic (effectively four independent units); read its row with caution.
"""
    (out / "README.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
