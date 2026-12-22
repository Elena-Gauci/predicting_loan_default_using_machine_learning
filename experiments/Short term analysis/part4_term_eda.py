"""
Part 4 -- EDA on the term variable (EDA only, no model).

Output: results/experiments/short_term_analysis/04_term_eda/
Every result is computed for each population separately (full, static_train,
static_test, dynamic) and never pooled across them. Quarters are the primary
grain; quarters with < MIN_LOANS_PER_QUARTER loans are kept in the csv
(`below_min_loans`) and drawn hollow/grey. Issue years 2015-2016 carry
`censored_vintage = True`: the dataset keeps only loans that reached a terminal
status by the 2017-04 snapshot, so those vintages are biased toward early events
(early charge-offs and early payoffs) and toward 36-month loans (CONTEXT.md 14.4).

  1. term_share_by_quarter.csv / .png        share of 60-month loans by issue quarter (+ counts, log)
  2. fp_life_by_quarter_term.csv / .png      Fully Paid actual life (median, IQR) by quarter x term
     prepay_share_by_quarter_term.csv / .png prepayment share of Fully Paid loans by quarter x term
  3. by_loan_type.csv, default_rate_by_grade_term.png
                                             term share, actual life, default rate by purpose,
                                             grade and loan_amnt quintile (edges from full)
  4. chargeoff_rate_by_quarter_term.csv / .png  charge-off rate by term x quarter
     chargeoff_timing_by_term.csv            mob_at_chargeoff by term; share within 12 / 24 months

Dates are monthly (+/-1 month); charge-off months are Part 3's estimates.

Run (PowerShell, OneDrive stopped):
  & C:\\Users\\User\\anaconda3\\envs\\p2p-dissertation\\python.exe "experiments\\Short term analysis\\part4_term_eda.py"
"""

import logging
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import short_term_common as stc
import st_plot as sp
from part3_chargeoff_date import derive_dates, DATE_ACCURACY

OUT = stc.RESULTS_DIR / "04_term_eda"
log = logging.getLogger("part4")
POP_TITLES = {"full": "full (578,331)", "static_train": "static_train (20,240)",
              "static_test": "static_test (173,500)", "dynamic": "dynamic (198,740 unique)"}


def setup_logging():
    OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(OUT / "part4_term_eda.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def add_quarter_flags(t):
    """below_min_loans and censored_vintage columns on a by-quarter table."""
    t["below_min_loans"] = t["n_loans"] < sp.MIN_LOANS_PER_QUARTER
    t["censored_vintage"] = t["issue_quarter"].str[:4].astype(int).between(*sp.CENSORED_YEARS)
    return t


def pop_axes(nrows=1, height=3.2):
    """One column per population (never pooled)."""
    fig, axes = plt.subplots(nrows, 4, figsize=(18, height * nrows), facecolor=sp.SURFACE, squeeze=False)
    return fig, axes


# ==========================================================================
# 1. Contractual term over time
# ==========================================================================
def issued_term_share():
    """60-month share among ALL loans issued per quarter (raw LoanStats, any status, 2007-2016).

    The dataset keeps only terminal loans; comparing with all issued loans shows
    how much the terminal-only selection distorts the term mix of each vintage.
    """
    raw, _ = stc.load_raw_loanstats(usecols=["id", "issue_d", "term"])
    m = stc.to_month(raw["issue_d"])
    raw = raw[m.dt.year.between(2007, 2016)].copy()
    raw["issue_quarter"] = stc.to_month(raw["issue_d"]).dt.asfreq("Q").astype(str)
    raw["term_months"] = stc.term_to_months(raw["term"])
    t = raw.groupby("issue_quarter").agg(n_issued_all_statuses=("id", "size"),
                                         share_60_issued_all_statuses=("term_months", lambda s: (s == 60).mean()))
    return t.reset_index()


def item1(df, pops):
    rows = []
    issued = issued_term_share()
    fig, axes = pop_axes(nrows=2, height=2.6)
    for j, (pop, ids) in enumerate(pops.items()):
        sub = df[df.id.isin(ids)]
        t = sub.groupby("issue_quarter").agg(n_loans=("id", "size"),
                                             n_60=("term_months", lambda s: int((s == 60).sum()))).reset_index()
        t["share_60"] = t["n_60"] / t["n_loans"]
        t = add_quarter_flags(t)
        t.insert(0, "population", pop)
        if pop == "full":
            # Issued mix (all statuses) is only meaningful against the full population.
            t = t.merge(issued, on="issue_quarter", how="left")
            t["share_included_of_issued"] = t["n_loans"] / t["n_issued_all_statuses"]
        rows.append(t)
        ax = axes[0, j]
        sp.style_ax(ax)
        sp.shade_censored(ax)
        sp.quarter_line(ax, t.issue_quarter, t.share_60, t.n_loans, sp.SERIES[1], "included (terminal) loans")
        if pop == "full":
            ax.plot(sp.quarter_x(t.issue_quarter), t.share_60_issued_all_statuses, color=sp.MUTED,
                    linewidth=1.5, linestyle="--", label="all issued loans (any status)")
            ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0, 0.9))
        ax.set_ylim(0, 0.6)
        ax.set_title(POP_TITLES[pop], loc="left", fontsize=10, color=sp.INK)
        if j == 0:
            ax.set_ylabel("share of 60-month loans", fontsize=8, color=sp.INK2)
        ax2 = axes[1, j]
        sp.style_ax(ax2)
        sp.shade_censored(ax2, label=False)
        ax2.bar(sp.quarter_x(t.issue_quarter), t.n_loans, width=70, color=sp.SERIES[0])
        ax2.set_yscale("log")
        sp.plain_log_axis(ax2)
        if j == 0:
            ax2.set_ylabel("loans per quarter (log)", fontsize=8, color=sp.INK2)
        ax2.sharex(ax)
    sp.footnote(fig, "Top: share of 60-month loans among loans included in the dataset (terminal status by 2017-04). "
                "Bottom: loans per issue quarter, log scale. Hollow grey: quarter with < 100 loans. "
                "Shaded 2015-16: censored vintages. Dashed (full only): 60-month share among ALL loans issued in the "
                "quarter (raw files, any status), to show how the terminal-only selection changes the term mix.")
    fig.tight_layout()
    sp.save(fig, OUT / "term_share_by_quarter.png")
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT / "term_share_by_quarter.csv", index=False)
    return out


# ==========================================================================
# 2. Actual loan life (Fully Paid) over time
# ==========================================================================
def item2(df, pops):
    life_rows, pre_rows = [], []
    fig_l, axes_l = pop_axes()
    fig_p, axes_p = pop_axes()
    for j, (pop, ids) in enumerate(pops.items()):
        fp = df[df.id.isin(ids) & (df.target == 0)]
        g = fp.groupby(["issue_quarter", "term_months"])
        t = g["actual_life_months"].describe(percentiles=[0.25, 0.5, 0.75])[["count", "25%", "50%", "75%"]]
        t = t.rename(columns={"count": "n_loans", "25%": "p25", "50%": "median", "75%": "p75"}).reset_index()
        t["prepay_share"] = g["prepaid"].mean().values
        t["median_life_prepaid"] = g.apply(lambda x: x.loc[x.prepaid == True, "actual_life_months"].median()).values
        t = add_quarter_flags(t)
        t.insert(0, "population", pop)
        t["date_accuracy"] = DATE_ACCURACY
        life_rows.append(t)
        for ax, ycol, ylab in ((axes_l[0, j], "median", "actual life, months (median, IQR band)"),
                               (axes_p[0, j], "prepay_share", "prepaid share of Fully Paid")):
            sp.style_ax(ax)
            sp.shade_censored(ax)
            for term in (36, 60):
                tt = t[t.term_months == term]
                band = (tt.p25, tt.p75) if ycol == "median" else None
                sp.quarter_line(ax, tt.issue_quarter, tt[ycol], tt.n_loans, sp.TERM_COLORS[term], f"{term} months", band)
            ax.set_title(POP_TITLES[pop], loc="left", fontsize=10, color=sp.INK)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=8, color=sp.INK2)
            # Legend in every panel (the two term lines converge, so end labels would collide).
            ax.legend(fontsize=7, frameon=False, loc="lower left")
    sp.footnote(fig_l, f"Fully Paid loans only. Actual life = last payment month - issue month ({DATE_ACCURACY}). "
                "Hollow grey: < 100 loans in that quarter and term. Shaded 2015-16: censored vintages - only loans "
                "that paid off by 2017-04 are included, so life is short by construction.")
    sp.footnote(fig_p, "Prepaid = actual life < term - 1 month, among Fully Paid loans. Shaded 2015-16: censored "
                "vintages (every included Fully Paid loan is a prepayment by construction).")
    for f, name in ((fig_l, "fp_life_by_quarter_term.png"), (fig_p, "prepay_share_by_quarter_term.png")):
        f.tight_layout()
        sp.save(f, OUT / name)
    out = pd.concat(life_rows, ignore_index=True)
    out.to_csv(OUT / "fp_life_by_quarter_term.csv", index=False)
    out[["population", "issue_quarter", "term_months", "n_loans", "prepay_share", "median_life_prepaid",
         "below_min_loans", "censored_vintage", "date_accuracy"]].to_csv(OUT / "prepay_share_by_quarter_term.csv", index=False)
    return out


# ==========================================================================
# 3. By loan type: purpose, grade, loan_amnt quintile
# ==========================================================================
def item3(df, pops):
    # Quintile edges from the FULL population, applied to every population.
    _, edges = pd.qcut(df["loan_amnt"], 5, retbins=True)
    edges[0], edges[-1] = -np.inf, np.inf
    df = df.copy()
    df["loan_amnt_band"] = pd.cut(df["loan_amnt"], edges, labels=[f"Q{i}" for i in range(1, 6)])
    edge_txt = ", ".join(f"{e:,.0f}" for e in edges[1:-1])
    rows = []
    for pop, ids in pops.items():
        sub = df[df.id.isin(ids)]
        for dim in ("purpose", "grade", "loan_amnt_band"):
            for term_grp, gsub in [("all", sub)] + [(t, x) for t, x in sub.groupby("term_months")]:
                g = gsub.groupby(dim, observed=True)
                t = pd.DataFrame({
                    "n_loans": g.size(),
                    "share_60": g["term_months"].apply(lambda s: (s == 60).mean()),
                    "default_rate": g["target"].mean(),
                    "n_defaults": g["target"].sum(),
                    "fp_median_life": g.apply(lambda x: x.loc[x.target == 0, "actual_life_months"].median()),
                    "fp_prepay_share": g.apply(lambda x: x.loc[x.target == 0, "prepaid"].astype(float).mean()),
                    "co_median_mob": g.apply(lambda x: x.loc[x.target == 1, "mob_at_chargeoff"].median()),
                }).reset_index().rename(columns={dim: "level"})
                t.insert(0, "term", term_grp)
                t.insert(0, "dimension", dim)
                t.insert(0, "population", pop)
                rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    out["loan_amnt_quintile_edges_full"] = edge_txt
    out["date_accuracy"] = DATE_ACCURACY
    out.to_csv(OUT / "by_loan_type.csv", index=False)

    # Figure: default rate by grade, 36 vs 60 months, per population.
    fig, axes = pop_axes()
    for j, pop in enumerate(pops):
        ax = axes[0, j]
        sp.style_ax(ax)
        t = out[(out.population == pop) & (out.dimension == "grade") & (out.term != "all")]
        for k, term in enumerate((36, 60)):
            tt = t[t.term == term].sort_values("level")
            x = np.arange(len(tt)) + (k - 0.5) * 0.36
            ax.bar(x, tt.default_rate, width=0.34, color=sp.TERM_COLORS[term], label=f"{term} months")
            ax.set_xticks(np.arange(len(tt)))
            ax.set_xticklabels(tt.level)
        ax.set_title(POP_TITLES[pop], loc="left", fontsize=10, color=sp.INK)
        if j == 0:
            ax.set_ylabel("charge-off rate (existing target)", fontsize=8, color=sp.INK2)
        if j == 3:
            ax.legend(fontsize=8, frameon=False)
    sp.footnote(fig, "Charge-off rate among included (terminal) loans, by grade and term. static_test / dynamic are "
                "2015-16 vintages (censored: rates biased low). Group sizes in by_loan_type.csv.")
    fig.tight_layout()
    sp.save(fig, OUT / "default_rate_by_grade_term.png")
    log.info("loan_amnt quintile edges (full): %s", edge_txt)
    return out


# ==========================================================================
# 4. Charge-off by term
# ==========================================================================
def item4(df, pops):
    rate_rows, timing_rows = [], []
    fig, axes = pop_axes()
    for j, (pop, ids) in enumerate(pops.items()):
        sub = df[df.id.isin(ids)]
        t = sub.groupby(["issue_quarter", "term_months"]).agg(
            n_loans=("id", "size"), n_defaults=("target", "sum"), default_rate=("target", "mean")).reset_index()
        t = add_quarter_flags(t)
        t.insert(0, "population", pop)
        rate_rows.append(t)
        ax = axes[0, j]
        sp.style_ax(ax)
        sp.shade_censored(ax)
        for term in (36, 60):
            tt = t[t.term_months == term]
            sp.quarter_line(ax, tt.issue_quarter, tt.default_rate, tt.n_loans, sp.TERM_COLORS[term], f"{term} months")
        ax.set_title(POP_TITLES[pop], loc="left", fontsize=10, color=sp.INK)
        if j == 0:
            ax.set_ylabel("charge-off rate (existing target)", fontsize=8, color=sp.INK2)
        if j == 3:
            ax.legend(fontsize=8, frameon=False, loc="lower left")
        # Timing of charge-offs by term (and all terms).
        co = sub[sub.target == 1]
        for term, g in [("all", co)] + [(tt_, x) for tt_, x in co.groupby("term_months")]:
            m = g["mob_at_chargeoff"]
            timing_rows.append({
                "population": pop, "term": term, "n_chargeoffs": len(g),
                "median_mob": m.median(), "p25_mob": m.quantile(0.25), "p75_mob": m.quantile(0.75),
                "share_within_12m": (m <= 12).mean(), "share_within_24m": (m <= 24).mean(),
                "share_within_12m_min_bound": (g["mob_at_chargeoff_min"] <= 12).mean(),
                "share_within_24m_min_bound": (g["mob_at_chargeoff_min"] <= 24).mean(),
                "n_capped_primary": int(g["flag_capped_primary"].sum()),
                "date_accuracy": DATE_ACCURACY,
            })
    sp.footnote(fig, "Charge-off rate (existing target) by issue quarter and term. Hollow grey: < 100 loans. "
                "Shaded 2015-16: censored vintages - the falling rate there is expected to reflect maturity "
                "censoring, not lower risk; tested with fixed-horizon rates in Part 5.")
    fig.tight_layout()
    sp.save(fig, OUT / "chargeoff_rate_by_quarter_term.png")
    rates = pd.concat(rate_rows, ignore_index=True)
    rates.to_csv(OUT / "chargeoff_rate_by_quarter_term.csv", index=False)
    timing = pd.DataFrame(timing_rows)
    timing.to_csv(OUT / "chargeoff_timing_by_term.csv", index=False)
    log.info("Charge-off timing by term:\n%s", timing.drop(columns="date_accuracy").to_string(index=False))
    return rates, timing


def main():
    setup_logging()
    clean = stc.load_clean_extra()
    snap = stc.snapshot_month(clean["last_pymnt_d"])
    df = derive_dates(clean, snap)
    pops = stc.population_ids()
    t1 = item1(df, pops)
    log.info("60-month share by population (all quarters): %s",
             {p: round(df[df.id.isin(ids)].term_months.eq(60).mean(), 4) for p, ids in pops.items()})
    item2(df, pops)
    item3(df, pops)
    item4(df, pops)
    log.info("Part 4 done.")


if __name__ == "__main__":
    main()
