"""
Part 5 -- vintage analysis using the Part 3 charge-off dates (EDA only, no model).

Output: results/experiments/short_term_analysis/05_vintage/
Populations are never pooled (full, static_train, static_test, dynamic).
Dates are monthly (+/-1 month); charge-off months are Part 3's primary
estimates (last payment + 1 + 5 months, capped at SNAPSHOT_MONTH).

  1. vintage_curves.csv / .png       cumulative charge-off share by months on book (3, 6, ..., 60) per
                                     issue quarter, cut at the last fully observable month on book
  2. fixed_horizon_by_quarter.csv / .png, fixed_horizon_by_month.csv
                                     charged off within 12 / 24 months of issue, eligible vintages only,
                                     against the existing-target default rate
  3. early_payoff_selection.csv / .png  prepaid Fully Paid share of included loans by quarter
  4. calendar_chargeoffs.csv, calendar_chargeoffs_vs_mev_{raw,transformed}.png
  5. mev_gap_summary.csv             MEV change between the value the models see at issue (published by the
                                     issue month; merge_mevs.load_mev_by_issue_month) and the charge-off month
  6. non_terminal_by_quarter.csv     raw non-terminal loans per issue quarter
  7. km_cif_by_vintage.csv, km_cif_curves.png, km_horizon_by_quarter.csv / .png  (approved 2026-11-07)
                                     population `all_issued` = the 578,331 terminal loans + the raw
                                     non-terminal loans, censored at SNAPSHOT_MONTH. Per issue quarter:
                                     Kaplan-Meier 1 - S(t) with payoffs censored (net risk) [5], and the
                                     Aalen-Johansen cumulative incidence of charge-off with payoff as a
                                     competing event (share of the vintage charged off by month t).
                                     Values flagged edge_affected when any of the charge-offs counted
                                     were capped at the snapshot.
  The 6m horizon (items 2 and 7) is uninformative by construction: under the 150-day convention no
  charge-off falls before month 6 on book, so it holds only never-paid and capped loans.

DENOMINATORS. The dataset keeps only loans that were terminal (Charged Off / Fully
Paid) at the snapshot. For every population the "included" denominator is the
loans in the population. For the FULL population only, an "issued" denominator is
also reported: all loans issued in the quarter, any status (raw LoanStats). Every
charge-off observed by the snapshot is in the data (raw "Charged Off" = target 1,
Part 2), so the issued-denominator curve is free of the terminal-only selection.
Caveat: 2007-2010 raw counts include 2,749 "Does not meet the credit policy"
loans that Ferreira dropped (761 of them charged off), Part 2b.

OBSERVABILITY CUT (item 1). chargeoff_month already includes the 5-month
charge-off lag (first missed payment + 5). A charge-off by month on book m is
observable for every loan of a vintage only if (last issue month of the
quarter) + m <= SNAPSHOT_MONTH; points beyond that are marked unobservable and
not drawn. Equivalently, the delinquency must have started by m - 5.

FIXED HORIZON (item 2), as specified: a vintage is eligible for horizon H if
issue month + H + CHARGEOFF_MONTHS_PRIMARY <= SNAPSHOT_MONTH (conservative: the
lag is counted on top of the horizon).

Run (PowerShell, OneDrive stopped; needs FRED_API_KEY and network for item 4/5):
  & C:\\Users\\User\\anaconda3\\envs\\p2p-dissertation\\python.exe "experiments\\Short term analysis\\part5_vintage.py"
"""

import importlib.util
import logging
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import short_term_common as stc
import st_plot as sp
from part3_chargeoff_date import derive_dates, DATE_ACCURACY, CHARGEOFF_MONTHS_PRIMARY

OUT = stc.RESULTS_DIR / "05_vintage"
log = logging.getLogger("part5")
MOB_GRID = list(range(3, 61, 3))     # months on book 3, 6, ..., 60
# 6m added 2026-11-07 (approved): eligible to ~2016-05, so it reaches into the 2016 vintages
# whose falling default rate the 12m horizon cannot cover.
HORIZONS = (6, 12, 24)
HORIZON_COLORS = {6: "#1baf7a", 12: "#2a78d6", 24: "#eb6834"}
# Survival analysis (item 7): a point is reported only while at least this many loans of the
# vintage are still at risk, so the tail of short-follow-up vintages is not over-read.
KM_MIN_AT_RISK = 100
# Horizons read off the survival curves. 9m added because, under the 150-day convention,
# no charge-off can fall before month 6 on book (issue + 1 + 5), so the 6m value only
# contains never-paid and capped loans; 9m is the shortest informative horizon and is
# estimable to 2016Q3.
KM_HORIZONS = (6, 9, 12, 24)
KM_HORIZON_COLORS = {6: "#1baf7a", 9: "#6250d6", 12: "#2a78d6", 24: "#eb6834"}
# A horizon value is marked edge-affected (drawn hollow) when more than this share of its
# charge-offs were capped at SNAPSHOT_MONTH. Capped charge-offs all sit at each issue month's
# last observable month (T = snapshot - issue), where few loans remain at risk, so even a
# small capped share inflates the estimate (2015Q2 at 24m: 9.3% capped, 12.2% vs ~9% for
# earlier vintages). Hence 0: ANY capped charge-off marks the value. Older vintages have none.
EDGE_CAPPED_SHARE = 0.0
POP_TITLES = {"full": "full (578,331)", "static_train": "static_train (20,240)",
              "static_test": "static_test (173,500)", "dynamic": "dynamic (198,740 unique)"}
# Sequential blue ramp (dataviz reference palette steps 250 -> 700) for vintage order.
VINTAGE_CMAP = LinearSegmentedColormap.from_list("vintage", ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
NON_TERMINAL = ["Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)", "Default"]


def setup_logging():
    OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(OUT / "part5_vintage.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def idx_to_period(i):
    """Integer month index -> monthly Period."""
    return pd.Period(year=int(i) // 12, month=int(i) % 12 + 1, freq="M")


def quarter_last_month_i(q):
    """'2015Q1' -> integer month index of the quarter's last month."""
    p = pd.Period(q, freq="Q").asfreq("M", how="end")
    return p.year * 12 + p.month - 1


def load_raw_issued():
    """All raw loans issued 2007-2016 (any status), with issue quarter/month and status."""
    raw, _ = stc.load_raw_loanstats(usecols=["id", "issue_d", "loan_status"])
    m = stc.to_month(raw["issue_d"])
    raw = raw[m.dt.year.between(2007, 2016)].copy()
    m = stc.to_month(raw["issue_d"])
    raw["issue_quarter"] = m.dt.asfreq("Q").astype(str)
    raw["issue_i"] = m.dt.year * 12 + m.dt.month - 1
    return raw


# ==========================================================================
# 1. Vintage curves
# ==========================================================================
def item1(df, pops, snap_i, issued_q):
    rows = []
    for pop, ids in pops.items():
        sub = df[df.id.isin(ids)]
        for q, g in sub.groupby("issue_quarter"):
            max_obs = snap_i - quarter_last_month_i(q)
            co_mob = g.loc[g.target == 1, "mob_at_chargeoff"].to_numpy()
            denoms = {"included": len(g)}
            if pop == "full":
                denoms["issued"] = int(issued_q.get(q, np.nan))
            for m in MOB_GRID:
                k = int((co_mob <= m).sum())
                for dname, d in denoms.items():
                    rows.append({"population": pop, "denominator": dname, "issue_quarter": q, "n_denominator": d,
                                 "mob": m, "n_chargedoff_by_mob": k, "cum_chargeoff_share": k / d,
                                 "max_observable_mob": max_obs, "observable": m <= max_obs,
                                 "below_min_loans": len(g) < sp.MIN_LOANS_PER_QUARTER})
    vc = pd.DataFrame(rows)
    vc["date_accuracy"] = DATE_ACCURACY
    vc.to_csv(OUT / "vintage_curves.csv", index=False)

    panels = [(p, "included") for p in pops] + [("full", "issued")]
    fig, axes = plt.subplots(1, len(panels), figsize=(22, 4.2), facecolor=sp.SURFACE)
    for ax, (pop, dname) in zip(axes, panels):
        sp.style_ax(ax)
        t = vc[(vc.population == pop) & (vc.denominator == dname) & vc.observable]
        quarters = sorted(t.issue_quarter.unique())
        for i, q in enumerate(quarters):
            tq = t[t.issue_quarter == q]
            small = tq.below_min_loans.iloc[0]
            color = sp.HOLLOW if small else VINTAGE_CMAP(i / max(len(quarters) - 1, 1))
            ax.plot(tq.mob, tq.cum_chargeoff_share, color=color, linewidth=0.8 if small else 1.4,
                    linestyle=":" if small else "-")
        # Direct labels for first and last drawn vintage.
        for q in (quarters[0], quarters[-1]) if quarters else ():
            tq = t[t.issue_quarter == q]
            ax.text(tq.mob.iloc[-1], tq.cum_chargeoff_share.iloc[-1], f" {q}", fontsize=7, color=sp.INK2, va="center")
        ax.set_xlim(0, 64)
        ax.set_title(f"{POP_TITLES[pop]}\ndenominator: {dname} loans", loc="left", fontsize=9, color=sp.INK)
        ax.set_xlabel("months on book", fontsize=8, color=sp.INK2)
    axes[0].set_ylabel("cumulative share charged off", fontsize=8, color=sp.INK2)
    sp.footnote(fig, "One line per issue quarter (light = early vintage, dark = late), cut at the last month on book "
                "fully observable before 2017-04 (charge-off month includes the 5-month lag). Dotted grey: < 100 "
                f"loans. 'included' = loans in the dataset (terminal by 2017-04, selected); 'issued' = all loans "
                f"issued, any status (full only; no terminal-only selection). {DATE_ACCURACY}.")
    fig.tight_layout()
    sp.save(fig, OUT / "vintage_curves.png")
    return vc


# ==========================================================================
# 2. Fixed-horizon charge-off rate
# ==========================================================================
def item2(df, pops, snap_i, issued_q, issued_m):
    last_elig = {H: snap_i - H - CHARGEOFF_MONTHS_PRIMARY for H in HORIZONS}
    for H in HORIZONS:
        df[f"chargeoff_{H}m"] = ((df.target == 1) & (df.mob_at_chargeoff <= H)).astype(int)
    q_rows, m_rows = [], []
    for pop, ids in pops.items():
        sub = df[df.id.isin(ids)].copy()
        for grain, key, rows in (("quarter", "issue_quarter", q_rows), ("month", "issue_month", m_rows)):
            for k, g in sub.groupby(key):
                last_i = quarter_last_month_i(k) if grain == "quarter" else int(g.issue_i.iloc[0])
                r = {"population": pop, key: k, "n_loans": len(g), "existing_default_rate": g.target.mean(),
                     "below_min_loans": len(g) < sp.MIN_LOANS_PER_QUARTER if grain == "quarter" else len(g) < 30}
                for H in HORIZONS:
                    elig = last_i <= last_elig[H]
                    r[f"eligible_{H}m"] = elig
                    r[f"chargeoff_{H}m_rate_included"] = g[f"chargeoff_{H}m"].mean() if elig else np.nan
                    if pop == "full":
                        n_iss = (issued_q if grain == "quarter" else issued_m).get(k, np.nan)
                        r[f"n_issued"] = n_iss
                        r[f"chargeoff_{H}m_rate_issued"] = g[f"chargeoff_{H}m"].sum() / n_iss if elig else np.nan
                rows.append(r)
    fq = pd.DataFrame(q_rows)
    fm = pd.DataFrame(m_rows)
    for t in (fq, fm):
        for H in HORIZONS:
            t[f"last_eligible_issue_month_{H}m"] = str(idx_to_period(last_elig[H]))
        t["date_accuracy"] = DATE_ACCURACY
    fq.to_csv(OUT / "fixed_horizon_by_quarter.csv", index=False)
    fm.to_csv(OUT / "fixed_horizon_by_month.csv", index=False)
    log.info("Last eligible issue month: %s", {H: str(idx_to_period(v)) for H, v in last_elig.items()})

    fig, axes = plt.subplots(1, 4, figsize=(18, 3.6), facecolor=sp.SURFACE)
    for ax, pop in zip(axes, pops):
        sp.style_ax(ax)
        sp.shade_censored(ax)
        t = fq[fq.population == pop]
        sp.quarter_line(ax, t.issue_quarter, t.existing_default_rate, t.n_loans, sp.INK2, "existing target (all time)")
        for H in HORIZONS:
            sp.quarter_line(ax, t.issue_quarter, t[f"chargeoff_{H}m_rate_included"], t.n_loans, HORIZON_COLORS[H],
                            f"within {H}m (included)")
            if pop == "full":
                ax.plot(sp.quarter_x(t.issue_quarter), t[f"chargeoff_{H}m_rate_issued"], color=HORIZON_COLORS[H],
                        linestyle="--", linewidth=1.5, label=f"within {H}m (issued)")
        ax.set_title(POP_TITLES[pop], loc="left", fontsize=10, color=sp.INK)
        ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93))
    axes[0].set_ylabel("charge-off rate", fontsize=8, color=sp.INK2)
    sp.footnote(fig, f"Fixed-horizon rates only for vintages with issue month + horizon + {CHARGEOFF_MONTHS_PRIMARY}-month "
                f"lag <= 2017-04 (last eligible issue month: 6m {idx_to_period(last_elig[6])}, 12m "
                f"{idx_to_period(last_elig[12])}, 24m {idx_to_period(last_elig[24])}). "
                "Dashed (full only): denominator = all issued loans, any status. "
                f"Hollow grey: < 100 loans. {DATE_ACCURACY}.")
    fig.tight_layout()
    sp.save(fig, OUT / "fixed_horizon_by_quarter.png")
    return fq, fm, last_elig


# ==========================================================================
# 3. Selection by early payoff
# ==========================================================================
def item3(df, pops, issued_q):
    rows = []
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.4), facecolor=sp.SURFACE)
    for ax, (pop, ids) in zip(axes, pops.items()):
        sub = df[df.id.isin(ids)]
        g = sub.groupby("issue_quarter")
        t = pd.DataFrame({
            "n_loans": g.size(),
            "share_prepaid_fully_paid": g.apply(lambda x: ((x.target == 0) & (x.prepaid == True)).mean()),
            "share_fully_paid_at_term": g.apply(lambda x: ((x.target == 0) & (x.prepaid == False)).mean()),
            "share_charged_off": g["target"].mean(),
            "median_life_prepaid": g.apply(lambda x: x.loc[(x.target == 0) & (x.prepaid == True), "actual_life_months"].median()),
            "share_60m": g["term_months"].apply(lambda s: (s == 60).mean()),
        }).reset_index()
        if pop == "full":
            t["n_issued_all_statuses"] = t["issue_quarter"].map(issued_q)
            t["share_included_of_issued"] = t["n_loans"] / t["n_issued_all_statuses"]
        t["below_min_loans"] = t["n_loans"] < sp.MIN_LOANS_PER_QUARTER
        t["censored_vintage"] = t["issue_quarter"].str[:4].astype(int).between(*sp.CENSORED_YEARS)
        t.insert(0, "population", pop)
        rows.append(t)
        sp.style_ax(ax)
        sp.shade_censored(ax)
        sp.quarter_line(ax, t.issue_quarter, t.share_prepaid_fully_paid, t.n_loans, sp.SERIES[2], "prepaid Fully Paid")
        sp.quarter_line(ax, t.issue_quarter, t.share_fully_paid_at_term, t.n_loans, sp.SERIES[0], "Fully Paid at term")
        sp.quarter_line(ax, t.issue_quarter, t.share_charged_off, t.n_loans, sp.SERIES[1], "Charged Off")
        if pop == "full":
            ax.plot(sp.quarter_x(t.issue_quarter), t.share_included_of_issued, color=sp.MUTED, linestyle="--",
                    linewidth=1.5, label="included / issued")
        ax.set_ylim(0, 1.02)
        ax.set_title(POP_TITLES[pop], loc="left", fontsize=10, color=sp.INK)
        ax.legend(fontsize=6.5, frameon=False, loc="center left")
    axes[0].set_ylabel("share of included loans", fontsize=8, color=sp.INK2)
    sp.footnote(fig, "Composition of the included loans of each issue quarter. Prepaid = Fully Paid with actual life < "
                "term - 1. Dashed (full only): included loans as a share of all loans issued. Hollow grey: < 100 loans. "
                f"Shaded 2015-16: censored vintages. {DATE_ACCURACY}.")
    fig.tight_layout()
    sp.save(fig, OUT / "early_payoff_selection.png")
    out = pd.concat(rows, ignore_index=True)
    out["date_accuracy"] = DATE_ACCURACY
    out.to_csv(OUT / "early_payoff_selection.csv", index=False)
    return out


# ==========================================================================
# 4/5. Calendar-time charge-offs and MEV gap
# ==========================================================================
def load_merge_mevs():
    """Imports merge_mevs.py from its CONTEXT.md location, or from the archive/ copy it was
    moved to (uncommitted move, 2026-11; content identical to HEAD, verified 2026-11-07)."""
    base = stc.REPO_ROOT / "dynamic_and_static" / "LR_RF_classification_scripts"
    for p in (base / "classification_scripts" / "merge_mevs.py", base / "archive" / "classification_scripts" / "merge_mevs.py"):
        if p.exists():
            spec = importlib.util.spec_from_file_location("merge_mevs", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, p
    raise FileNotFoundError("merge_mevs.py not found")


def mev_tables():
    """Raw and transformed monthly MEV tables READ from the cache in data/derived/, plus the
    publication-timed issue-month tables (the values the models see).

    Changed 2026-12-08: this function used to live-fetch FRED/Yahoo and OVERWRITE
    data/derived/mev_raw_monthly.csv and mev_transformed_monthly.csv. Those files are now the
    fixed inputs of the national MEV table used by every model (build_national_mev_by_issue_month.py,
    arm C of the resolved holdout, the dynamic merges), so they are only read here.
    GDPC1 in the monthly tables carries its own quarter's level / growth in every month
    (merge_mevs.load_cached_monthly_mev_tables)."""
    mm, path = load_merge_mevs()
    raw, trans = mm.load_cached_monthly_mev_tables()
    pub = {"raw": mm.load_mev_by_issue_month("raw"), "transformed": mm.load_mev_by_issue_month("transformed")}
    log.info("MEV tables (cached, via %s): %s months x %d series (%s to %s)", path, len(raw), raw.shape[1],
             raw.index.min(), raw.index.max())
    return raw, trans, pub


def item4(df, pops, raw, trans, snap):
    co = df[df.target == 1].copy()
    co["chargeoff_period"] = [idx_to_period(i) for i in co.chargeoff_month_i]
    rows = []
    for pop, ids in pops.items():
        g = co[co.id.isin(ids)].groupby("chargeoff_period")
        t = pd.DataFrame({"n_chargeoffs": g.size(), "n_capped_at_snapshot": g["flag_capped_primary"].sum()}).reset_index()
        t["n_chargeoffs_excl_capped"] = t.n_chargeoffs - t.n_capped_at_snapshot
        t.insert(0, "population", pop)
        rows.append(t)
    cal = pd.concat(rows, ignore_index=True)
    cal["chargeoff_month"] = cal.chargeoff_period.astype(str)
    cal = cal.drop(columns="chargeoff_period")
    cal["date_accuracy"] = DATE_ACCURACY
    cal.to_csv(OUT / "calendar_chargeoffs.csv", index=False)

    for kind, table in (("raw", raw), ("transformed", trans)):
        series = list(table.columns)
        n_panels = 4 + len(series)
        ncols = 4
        nrows = int(np.ceil(n_panels / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(18, 2.3 * nrows), facecolor=sp.SURFACE, sharex=True)
        axes = axes.ravel()
        lo, hi = pd.Timestamp("2007-01-01"), snap.to_timestamp() + pd.offsets.MonthEnd(0)
        for ax, pop in zip(axes[:4], pops):
            t = cal[cal.population == pop]
            sp.style_ax(ax)
            ax.bar(pd.PeriodIndex(t.chargeoff_month, freq="M").to_timestamp(), t.n_chargeoffs_excl_capped,
                   width=25, color=sp.SERIES[1])
            ax.set_title(f"charge-offs per month: {pop}", loc="left", fontsize=9, color=sp.INK)
        for ax, s in zip(axes[4:], series):
            sp.style_ax(ax)
            v = table[s]
            x = v.index.to_timestamp() if hasattr(v.index, "to_timestamp") else pd.to_datetime(v.index)
            keep = (x >= lo) & (x <= hi)
            ax.plot(x[keep], v[keep], color=sp.SERIES[0], linewidth=1.2)
            ax.set_title(f"{s} ({kind})", loc="left", fontsize=9, color=sp.INK)
        for ax in axes[n_panels:]:
            ax.set_visible(False)
        for ax in axes[:n_panels]:
            ax.set_xlim(lo, hi)
            sp.year_axis(ax)
        sp.footnote(fig, "Descriptive only. Top row: charge-offs by estimated calendar charge-off month (last payment + 6 "
                    "months), excluding loans capped at 2017-04 (counts in calendar_chargeoffs.csv). Counts reflect "
                    f"origination volume and the terminal-only selection, not a hazard rate. Other panels: monthly MEVs "
                    f"({kind}), cached tables via merge_mevs.py. {DATE_ACCURACY}.")
        fig.tight_layout()
        sp.save(fig, OUT / f"calendar_chargeoffs_vs_mev_{kind}.png")
    return cal


def item5(df, pops, raw, trans, snap, pub):
    """MEV change between origination and charge-off. Origin = the value the models see for the
    loan's issue month (publication timing: `pub`, keyed by issue month); end = the value for the
    charge-off month itself (monthly tables)."""
    co = df[df.target == 1].copy()
    co["issue_p"] = [idx_to_period(i) for i in co.issue_i]
    co["end_p"] = [idx_to_period(i) for i in co.chargeoff_month_i]
    rows = []
    span = trans.loc[(trans.index >= pd.Period("2007-01", "M")) & (trans.index <= snap)]
    span_raw = raw.loc[(raw.index >= pd.Period("2007-01", "M")) & (raw.index <= snap)]
    for s in trans.columns:
        sd_t = span[s].std()
        sd_r = span_raw[s].std()
        d_trans = trans[s].reindex(co.end_p).to_numpy() - pub["transformed"][s].reindex(co.issue_p).to_numpy()
        d_raw = raw[s].reindex(co.end_p).to_numpy() - pub["raw"][s].reindex(co.issue_p).to_numpy()
        for pop, ids in pops.items():
            mask = co.id.isin(ids).to_numpy()
            dt, dr = d_trans[mask], d_raw[mask]
            rows.append({
                "population": pop, "series": s, "n_chargeoffs": int(mask.sum()),
                "n_missing_mev": int(np.isnan(dt).sum()),
                "median_months_issue_to_chargeoff": float(np.median(co.loc[mask, "mob_at_chargeoff"] + 1)),
                "median_abs_change_raw": np.nanmedian(np.abs(dr)), "sd_monthly_raw_2007_snapshot": sd_r,
                "share_abs_change_raw_gt_1sd_raw": np.nanmean(np.abs(dr) > sd_r),
                "median_abs_change_transformed": np.nanmedian(np.abs(dt)),
                "sd_monthly_transformed_2007_snapshot": sd_t,
                "share_abs_change_transformed_gt_1sd": np.nanmean(np.abs(dt) > sd_t),
            })
    out = pd.DataFrame(rows)
    out["note"] = ("change = MEV(charge-off month) - MEV as published by the issue month (CSUSHPISA issue-2, GDPC1 "
                   "latest published quarter, others issue-1); SD over monthly values 2007-01 to SNAPSHOT_MONTH; "
                   + DATE_ACCURACY)
    out.to_csv(OUT / "mev_gap_summary.csv", index=False)
    log.info("MEV gap (full):\n%s", out[out.population == "full"][["series", "median_abs_change_raw",
             "share_abs_change_raw_gt_1sd_raw", "median_abs_change_transformed",
             "share_abs_change_transformed_gt_1sd"]].to_string(index=False))
    return out


# ==========================================================================
# 6. Non-terminal loans (count only)
# ==========================================================================
def item6(raw_issued):
    t = pd.crosstab(raw_issued.issue_quarter, raw_issued.loan_status)
    cols = [c for c in NON_TERMINAL if c in t.columns]
    out = t[cols].copy()
    out["n_non_terminal"] = out.sum(axis=1)
    out["n_issued_all_statuses"] = t.sum(axis=1)
    out["share_non_terminal"] = out.n_non_terminal / out.n_issued_all_statuses
    out = out.reset_index()
    out.to_csv(OUT / "non_terminal_by_quarter.csv", index=False)
    log.info("Non-terminal loans: %d in total; by year: %s", out.n_non_terminal.sum(),
             out.groupby(out.issue_quarter.str[:4]).n_non_terminal.sum().to_dict())
    return out


# ==========================================================================
# 7. Survival analysis per vintage, non-terminal loans added (approved 2026-11-07)
# ==========================================================================
def survival_tables(T, E, t_max):
    """Discrete-time (monthly) estimators for one vintage.

    T: months on book at event/censoring (int); E: 1 = charged off, 2 = paid off
    (Fully Paid, competing event), 0 = censored at SNAPSHOT_MONTH (non-terminal).
    Convention: at time t, loans with T >= t are at risk; events at t are counted
    before censorings at t.
    Returns a DataFrame indexed by t = 0..t_max with
      km_chargeoff     1 - KM survival, paid-off loans treated as CENSORED (net risk,
                       i.e. charge-off risk if nobody prepaid -- overstates the share
                       actually charged off when prepayment is common) [5]
      km_se            Greenwood standard error of km_chargeoff
      cif_chargeoff    Aalen-Johansen cumulative incidence of charge-off with payoff as a
                       COMPETING event = share of the vintage charged off by month t
      cif_paidoff      same for payoff
    """
    T = np.asarray(T, dtype=int)
    E = np.asarray(E, dtype=int)
    size = t_max + 1
    Tc = np.clip(T, 0, t_max + 1)
    exits = np.bincount(Tc, minlength=t_max + 2)[: t_max + 2]
    n_at_risk = (exits[::-1].cumsum()[::-1])[:size]                       # #(T >= t)
    d1 = np.bincount(T[(E == 1) & (T <= t_max)], minlength=size)[:size]
    d2 = np.bincount(T[(E == 2) & (T <= t_max)], minlength=size)[:size]
    c = np.bincount(T[(E == 0) & (T <= t_max)], minlength=size)[:size]
    with np.errstate(divide="ignore", invalid="ignore"):
        h1 = np.where(n_at_risk > 0, d1 / n_at_risk, 0.0)
        h2 = np.where(n_at_risk > 0, d2 / n_at_risk, 0.0)
        s_km = np.cumprod(1 - h1)                                          # payoff censored
        gw = np.cumsum(np.where(n_at_risk - d1 > 0, d1 / (n_at_risk * (n_at_risk - d1)), 0.0))
    s_all = np.cumprod(1 - h1 - h2)                                        # all-cause survival S(t)
    s_prev = np.concatenate([[1.0], s_all[:-1]])                           # S(t-)
    return pd.DataFrame({
        "t": np.arange(size), "n_at_risk": n_at_risk, "n_chargeoff": d1, "n_paidoff": d2, "n_censored": c,
        "km_chargeoff": 1 - s_km, "km_se": s_km * np.sqrt(gw),
        "cif_chargeoff": np.cumsum(s_prev * h1), "cif_paidoff": np.cumsum(s_prev * h2),
    })


def item7(df, raw_issued, snap_i, fq):
    """Kaplan-Meier and cumulative-incidence time-to-charge-off per issue quarter on the
    `all_issued` population = full (578,331 terminal loans) + raw non-terminal loans,
    censored at SNAPSHOT_MONTH. Not pooled with any other population."""
    term = df[["id", "issue_quarter", "issue_i", "target", "mob_at_chargeoff", "actual_life_months",
               "flag_capped_primary"]].copy()
    term["T"] = np.where(term.target == 1, term.mob_at_chargeoff, term.actual_life_months)
    term["E"] = np.where(term.target == 1, 1, 2)
    term["capped"] = term["flag_capped_primary"].astype(bool)
    nt = raw_issued[raw_issued.loan_status.isin(NON_TERMINAL)].copy()
    assert not nt.id.isin(term.id).any(), "non-terminal ids overlap the terminal dataset"
    nt["T"] = snap_i - nt.issue_i
    nt["E"] = 0
    nt["capped"] = False
    cols = ["id", "issue_quarter", "T", "E", "capped"]
    pop = pd.concat([term[cols], nt[cols]], ignore_index=True)
    assert (pop["T"] >= 0).all()
    n_cp = int(raw_issued.loan_status.astype(str).str.contains("credit policy").sum())
    log.info("all_issued: %d loans = %d terminal + %d non-terminal (%d credit-policy loans excluded)",
             len(pop), len(term), len(nt), n_cp)

    t_max = 60
    rows, horizon_rows = [], []
    for q, g in pop.groupby("issue_quarter"):
        tab = survival_tables(g["T"], g["E"], t_max)
        tab["reliable"] = tab.n_at_risk >= KM_MIN_AT_RISK
        tab.insert(0, "issue_quarter", q)
        tab.insert(1, "n_vintage", len(g))
        tab.insert(2, "n_non_terminal", int((g.E == 0).sum()))
        rows.append(tab[tab.t.isin(MOB_GRID + [1, 2])])
        hr = {"issue_quarter": q, "n_vintage": len(g), "n_non_terminal": int((g.E == 0).sum())}
        for H in KM_HORIZONS:
            r = tab.loc[tab.t == H].iloc[0]
            ev = g[(g.E == 1) & (g["T"] <= H)]
            hr[f"cif_chargeoff_{H}m"] = r.cif_chargeoff if r.reliable else np.nan
            hr[f"km_chargeoff_{H}m"] = r.km_chargeoff if r.reliable else np.nan
            hr[f"n_at_risk_{H}m"] = int(r.n_at_risk)
            hr[f"n_chargeoffs_le_{H}m"] = len(ev)
            hr[f"share_chargeoffs_capped_le_{H}m"] = ev.capped.mean() if len(ev) else np.nan
            hr[f"edge_affected_{H}m"] = bool(len(ev) and ev.capped.mean() > EDGE_CAPPED_SHARE)
        horizon_rows.append(hr)
    km = pd.concat(rows, ignore_index=True)
    km["population"] = "all_issued"
    km["date_accuracy"] = DATE_ACCURACY
    km.to_csv(OUT / "km_cif_by_vintage.csv", index=False)

    hz = pd.DataFrame(horizon_rows)
    full_q = fq[fq.population == "full"].set_index("issue_quarter")
    hz["existing_default_rate_full"] = hz.issue_quarter.map(full_q["existing_default_rate"])
    for H in HORIZONS:
        hz[f"fixed_horizon_{H}m_rate_issued_full"] = hz.issue_quarter.map(full_q[f"chargeoff_{H}m_rate_issued"])
    hz["population"] = "all_issued"
    hz["date_accuracy"] = DATE_ACCURACY
    hz.to_csv(OUT / "km_horizon_by_quarter.csv", index=False)

    # Curves: cumulative incidence (main) and KM (payoff censored), one line per vintage.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), facecolor=sp.SURFACE)
    for ax, col, title in ((axes[0], "cif_chargeoff", "Cumulative incidence of charge-off (payoff = competing event)"),
                           (axes[1], "km_chargeoff", "Kaplan-Meier 1 - S(t) (payoff censored: net risk)")):
        sp.style_ax(ax)
        quarters = sorted(km.issue_quarter.unique())
        for i, q in enumerate(quarters):
            tq = km[(km.issue_quarter == q) & km.reliable & km.t.isin(MOB_GRID)]
            small = tq.n_vintage.iloc[0] < sp.MIN_LOANS_PER_QUARTER if len(tq) else True
            color = sp.HOLLOW if small else VINTAGE_CMAP(i / max(len(quarters) - 1, 1))
            ax.plot(tq.t, tq[col], color=color, linewidth=0.8 if small else 1.4, linestyle=":" if small else "-")
            if q in (quarters[0], quarters[-1]) and len(tq):
                ax.text(tq.t.iloc[-1], tq[col].iloc[-1], f" {q}", fontsize=7, color=sp.INK2, va="center")
        ax.set_xlim(0, 64)
        ax.set_title(title, loc="left", fontsize=9, color=sp.INK)
        ax.set_xlabel("months on book", fontsize=8, color=sp.INK2)
    axes[0].set_ylabel("share of vintage", fontsize=8, color=sp.INK2)
    sp.footnote(fig, f"Population all_issued: the 578,331 terminal loans + {len(nt):,} non-terminal loans (Current, Late, "
                "In Grace Period, Default) censored at 2017-04; one line per issue quarter (light = early, dark = late), "
                f"drawn while >= {KM_MIN_AT_RISK} loans are at risk. Dotted grey: vintage < 100 loans. "
                f"{DATE_ACCURACY}.")
    fig.tight_layout()
    sp.save(fig, OUT / "km_cif_curves.png")

    # Fixed horizons by quarter from the cumulative incidence, against the existing target (full).
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=sp.SURFACE)
    sp.style_ax(ax)
    sp.shade_censored(ax)
    sp.quarter_line(ax, hz.issue_quarter, hz.existing_default_rate_full, hz.n_vintage, sp.INK2,
                    "existing target (full, all time)")
    for H in KM_HORIZONS:
        # Edge-affected points are passed n=0 so quarter_line draws them hollow grey.
        n_draw = hz.n_vintage.where(~hz[f"edge_affected_{H}m"], 0)
        sp.quarter_line(ax, hz.issue_quarter, hz[f"cif_chargeoff_{H}m"], n_draw, KM_HORIZON_COLORS[H],
                        f"charged off within {H}m (cumulative incidence)")
    ax.set_ylabel("share of vintage", fontsize=8, color=sp.INK2)
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93))
    sp.footnote(fig, f"all_issued population (terminal + non-terminal loans, censored at 2017-04). A quarter's value is "
                f"shown only if >= {KM_MIN_AT_RISK} loans are still at risk at that horizon. Hollow grey: vintage < 100 "
                "loans, OR some of the charge-offs counted were capped at 2017-04 (snapshot edge: biased upward). 6m contains only never-paid and capped loans (no charge-off can fall before month 6 "
                f"under the 150-day convention). Existing target = rate among the 578,331 terminal loans. {DATE_ACCURACY}.")
    fig.tight_layout()
    sp.save(fig, OUT / "km_horizon_by_quarter.png")
    log.info("Cumulative incidence by horizon (all_issued), 2012+:\n%s",
             hz[hz.issue_quarter >= "2012Q1"][["issue_quarter", "n_vintage", "n_non_terminal", "existing_default_rate_full"]
                                              + [f"cif_chargeoff_{H}m" for H in KM_HORIZONS]
                                              + [f"share_chargeoffs_capped_le_{H}m" for H in (9, 12)]].to_string(index=False))
    # Consistency check: where both exist, cumulative incidence must equal the issued-denominator
    # fixed-horizon rate (no censoring before the horizon for eligible vintages).
    for H in HORIZONS:
        both = hz[[f"cif_chargeoff_{H}m", f"fixed_horizon_{H}m_rate_issued_full"]].dropna()
        log.info("CIF vs issued fixed-horizon %dm: %d quarters, max abs diff %.2e", H, len(both),
                 (both.iloc[:, 0] - both.iloc[:, 1]).abs().max() if len(both) else np.nan)
    return km, hz


def main():
    setup_logging()
    clean = stc.load_clean_extra()
    snap = stc.snapshot_month(clean["last_pymnt_d"])
    snap_i = snap.year * 12 + snap.month - 1
    df = derive_dates(clean, snap)
    df["issue_month"] = stc.to_month(df["issue_d"]).astype(str)
    pops = stc.population_ids()
    raw_issued = load_raw_issued()
    issued_q = raw_issued.groupby("issue_quarter").size()
    issued_m = raw_issued.groupby(stc.to_month(raw_issued["issue_d"]).astype(str)).size()

    item1(df, pops, snap_i, issued_q)
    fq, _, _ = item2(df, pops, snap_i, issued_q, issued_m)
    item3(df, pops, issued_q)
    raw, trans, pub = mev_tables()
    item4(df, pops, raw, trans, snap)
    item5(df, pops, raw, trans, snap, pub)
    item6(raw_issued)
    item7(df, raw_issued, snap_i, fq)
    log.info("Part 5 done.")


if __name__ == "__main__":
    main()
