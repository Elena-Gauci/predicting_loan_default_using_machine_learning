"""
Part 3 -- charge-off date and time-to-charge-off (EDA only, no model).

Output: results/experiments/short_term_analysis/03_chargeoff_date/

DATE ACCURACY: last_pymnt_d is a MONTH, so every derived date is a month,
accurate to about +/-1 month. This is stated in every output (README.md,
a `date_accuracy` column in every csv, and every figure's footnote).

Logic (charged-off loans, loan_status == 1), LendingClub policy [3]
(10-Q Q3-2016 Note 5: charged off after 120 and no later than 150 days past due,
earlier on bankruptcy notification):
  first_missed_due_month = last_pymnt_d + 1 month; issue_d + 1 month if no payment
  default_status_month   = first_missed_due_month + DEFAULT_STATUS_MONTHS
  chargeoff_month        = first_missed_due_month + CHARGEOFF_MONTHS_PRIMARY
  chargeoff_month_min/max: + CHARGEOFF_MONTHS_RANGE
  mob_at_chargeoff       = chargeoff_month - issue_d (months on book)
  share_of_term_elapsed  = mob_at_chargeoff / term_months
CAPPING (decision 2026-11-07): a derived month later than SNAPSHOT_MONTH is
impossible (the loan is already charged off in the snapshot). Such months are
capped at SNAPSHOT_MONTH and flagged, never dropped:
  flag_timing_inconsistent : even the 120-day lower bound is after the snapshot
                             (the 3,761 loans of Part 2 -- payment while delinquent
                             or early/bankruptcy charge-off)
  flag_capped_primary/min/max : that estimate was capped
Bankruptcies are charged off earlier [3] and cannot be identified in the data.

Fully Paid loans: actual_life_months = last_pymnt_d - issue_d;
prepaid = actual_life_months < term_months - 1.

Run (PowerShell, OneDrive stopped):
  & C:\\Users\\User\\anaconda3\\envs\\p2p-dissertation\\python.exe "experiments\\Short term analysis\\part3_chargeoff_date.py"
"""

import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import short_term_common as stc

OUT = stc.RESULTS_DIR / "03_chargeoff_date"
log = logging.getLogger("part3")

# ---- LendingClub definition constants [3] -----------------------------------
DEFAULT_STATUS_MONTHS = 4           # "Default" status at 121+ days past due
CHARGEOFF_MONTHS_RANGE = (4, 5)     # charged off at 120 to 150 days past due
CHARGEOFF_MONTHS_PRIMARY = 5        # policy's upper bound (150 days) as the primary estimate

DATE_ACCURACY = "monthly dates, +/-1 month"
BOUNDS = {"primary": "chargeoff_month", "min": "chargeoff_month_min", "max": "chargeoff_month_max"}

# Plot style: reference palette slots 1/2 (dataviz skill references/palette.md) for 36/60 months.
TERM_COLORS = {36: "#2a78d6", 60: "#eb6834"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


def setup_logging():
    """Console + file log, overwritten each run."""
    OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(OUT / "part3_chargeoff_date.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


# ---- month arithmetic on integer month indices (fast, exact) ----------------
def month_index(periods):
    """Monthly Period Series -> integer months since year 0 (NaN where missing)."""
    p = pd.Series(periods)
    # NaT periods do not yield NaN from .dt.year/.dt.month, so mask them explicitly.
    return (p.dt.year * 12 + p.dt.month - 1).astype("float").where(p.notna())


def index_to_str(idx):
    """Integer month index -> 'YYYY-MM' strings ('' where missing)."""
    idx = pd.Series(idx)
    out = pd.Series("", index=idx.index, dtype=object)
    ok = idx.notna()
    y = (idx[ok] // 12).astype(int)
    m = (idx[ok] % 12 + 1).astype(int)
    out[ok] = y.astype(str) + "-" + m.astype(str).str.zfill(2)
    return out


def derive_dates(clean, snap):
    """Adds every Part 3 derived column to the clean-file loans. Returns a new DataFrame.

    Used by Parts 3, 4 and 5 so the derivation lives in one place.
    """
    df = clean[["id", "issue_d", "term", "last_pymnt_d", "loan_status", "purpose", "grade", "loan_amnt",
                "funded_amnt", "total_rec_prncp", "recoveries", "last_pymnt_amnt", "installment"]].copy()
    df["term_months"] = stc.term_to_months(df["term"])
    df["target"] = (df["loan_status"] == "Charged Off").astype(int)
    issue_i = month_index(stc.to_month(df["issue_d"]))
    lastp_i = month_index(stc.to_month(df["last_pymnt_d"]))
    snap_i = snap.year * 12 + snap.month - 1
    df["issue_i"], df["last_pymnt_i"], df["snapshot_i"] = issue_i, lastp_i, snap_i
    df["maturity_i"] = issue_i + df["term_months"]
    df["no_payment"] = lastp_i.isna()
    df["flag_last_pymnt_after_maturity"] = lastp_i.notna() & (lastp_i > df["maturity_i"])
    df["flag_last_pymnt_before_issue"] = lastp_i.notna() & (lastp_i < issue_i)   # impossible
    co = df["target"] == 1

    # ---- charged-off loans ----
    fm = np.where(lastp_i.isna(), issue_i + 1, lastp_i + 1)
    df["first_missed_due_i"] = np.where(co, fm, np.nan)
    df["default_status_i"] = df["first_missed_due_i"] + DEFAULT_STATUS_MONTHS
    raw = {
        "chargeoff_month": df["first_missed_due_i"] + CHARGEOFF_MONTHS_PRIMARY,
        "chargeoff_month_min": df["first_missed_due_i"] + CHARGEOFF_MONTHS_RANGE[0],
        "chargeoff_month_max": df["first_missed_due_i"] + CHARGEOFF_MONTHS_RANGE[1],
    }
    df["flag_timing_inconsistent"] = co & (raw["chargeoff_month_min"] > snap_i)
    for bound, col in BOUNDS.items():
        df[f"flag_capped_{bound}"] = co & (raw[col] > snap_i)
        df[col + "_i"] = np.minimum(raw[col], snap_i).where(co)              # capped at SNAPSHOT_MONTH
        df[f"mob_at_chargeoff{'' if bound == 'primary' else '_' + bound}"] = df[col + "_i"] - issue_i
    df["default_status_i"] = np.minimum(df["default_status_i"], snap_i).where(co)
    df["share_of_term_elapsed"] = df["mob_at_chargeoff"] / df["term_months"]
    df["flag_chargeoff_after_maturity"] = co & (df["chargeoff_month_i"] > df["maturity_i"])
    df["flag_impossible"] = df["flag_last_pymnt_before_issue"] | (co & (df["mob_at_chargeoff"] <= 0))

    # ---- fully paid loans ----
    fp = df["target"] == 0
    df["actual_life_months"] = (lastp_i - issue_i).where(fp)
    df["prepaid"] = (df["actual_life_months"] < df["term_months"] - 1).where(fp)
    df["flag_impossible"] |= fp & (df["actual_life_months"] < 0)
    df["issue_year"] = (issue_i // 12).astype(int)
    df["issue_quarter"] = stc.to_month(df["issue_d"]).dt.asfreq("Q").astype(str)
    return df


def describe(s):
    """Median, IQR and deciles of a numeric Series."""
    s = s.dropna()
    q = s.quantile([0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9]) if len(s) else pd.Series(dtype=float)
    d = {"n": len(s), "mean": s.mean() if len(s) else np.nan}
    for k, v in q.items():
        d[f"p{int(round(k * 100))}"] = v
    d["median"] = d.get("p50", np.nan)
    d["iqr"] = d.get("p75", np.nan) - d.get("p25", np.nan)
    return d


def summaries(df, pops):
    """mob_at_chargeoff summary per population x (all / term / issue year) x bound."""
    rows, sens = [], []
    co = df[df.target == 1]
    for pop, ids in pops.items():
        sub = co[co.id.isin(ids)]
        groups = [("all", "all", sub)] + [("term_months", t, g) for t, g in sub.groupby("term_months")] + \
                 [("issue_year", y, g) for y, g in sub.groupby("issue_year")]
        for gtype, gval, g in groups:
            med = {}
            for bound in BOUNDS:
                col = "mob_at_chargeoff" if bound == "primary" else f"mob_at_chargeoff_{bound}"
                d = describe(g[col])
                med[bound] = d["median"]
                rows.append({"population": pop, "group_type": gtype, "group": gval, "bound": bound, **d,
                             "n_capped": int(g[f"flag_capped_{bound}"].sum()),
                             "n_timing_inconsistent": int(g["flag_timing_inconsistent"].sum()),
                             "median_share_of_term_elapsed": g["share_of_term_elapsed"].median()
                             if bound == "primary" else np.nan,
                             "date_accuracy": DATE_ACCURACY})
            sens.append({"population": pop, "group_type": gtype, "group": gval, "n": len(g),
                         "median_mob_min": med["min"], "median_mob_primary": med["primary"],
                         "median_mob_max": med["max"], "delta_primary_minus_min": med["primary"] - med["min"],
                         "delta_max_minus_min": med["max"] - med["min"], "date_accuracy": DATE_ACCURACY})
    return pd.DataFrame(rows), pd.DataFrame(sens)


def flags_summary(df, pops):
    """Counts of every flag per population and class (flagged rows are kept, reported here)."""
    rows = []
    flags = ["no_payment", "flag_timing_inconsistent", "flag_capped_primary", "flag_capped_min",
             "flag_capped_max", "flag_last_pymnt_after_maturity", "flag_chargeoff_after_maturity",
             "flag_last_pymnt_before_issue", "flag_impossible"]
    for pop, ids in pops.items():
        sub = df[df.id.isin(ids)]
        for cls, g in sub.groupby("loan_status"):
            rows.append({"population": pop, "loan_status": cls, "n": len(g),
                         **{f: int(g[f].fillna(False).astype(bool).sum()) for f in flags},
                         "n_prepaid": int(g["prepaid"].fillna(False).astype(bool).sum()) if cls == "Fully Paid" else np.nan,
                         "date_accuracy": DATE_ACCURACY})
    return pd.DataFrame(rows)


def plot_histograms(df, pops, snap):
    """Histogram of mob_at_chargeoff by term, one figure per population (2 panels: 36 / 60 months)."""
    co = df[df.target == 1]
    for pop, ids in pops.items():
        sub = co[co.id.isin(ids)]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False, facecolor=SURFACE)
        for ax, term in zip(axes, (36, 60)):
            g = sub[sub.term_months == term]["mob_at_chargeoff"]
            bins = np.arange(0.5, term + 12 + 1.5, 1)  # one bar per month on book
            ax.hist(g, bins=bins, color=TERM_COLORS[term], edgecolor=SURFACE, linewidth=0.6)
            ax.axvline(term, color=MUTED, linewidth=1, linestyle="--")
            ax.text(term, ax.get_ylim()[1] * 0.97, " contractual term", color=INK2, fontsize=8, va="top")
            if len(g):
                ax.axvline(g.median(), color=INK, linewidth=1)
                ax.text(g.median(), ax.get_ylim()[1] * 0.88, f" median {g.median():.0f}", color=INK, fontsize=8, va="top")
            ax.set_title(f"{term}-month loans (n = {len(g):,})", color=INK, fontsize=10, loc="left")
            ax.set_xlabel("months on book at charge-off (primary estimate, 150 days past due)", color=INK2, fontsize=8)
            ax.set_ylabel("charged-off loans", color=INK2, fontsize=8)
            ax.set_facecolor(SURFACE)
            ax.grid(axis="y", color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#c3c2b7")
            ax.tick_params(colors=MUTED, labelsize=8)
        fig.suptitle(f"Months on book at charge-off, by term: {pop}", color=INK, fontsize=11, x=0.01, ha="left")
        fig.text(0.01, -0.02, f"Dates are monthly ({DATE_ACCURACY}). Charge-off month = last payment + 1 + 5 months, "
                 f"capped at SNAPSHOT_MONTH {snap}. Later vintages are right-censored (only early charge-offs "
                 "observed). Bankruptcies (earlier charge-off) not identifiable.", fontsize=7, color=INK2, wrap=True)
        fig.tight_layout()
        fig.savefig(OUT / f"mob_at_chargeoff_hist_{pop}.png", dpi=150, bbox_inches="tight", facecolor=SURFACE)
        plt.close(fig)


def main():
    setup_logging()
    clean = stc.load_clean_extra()
    snap = stc.snapshot_month(clean["last_pymnt_d"])
    log.info("SNAPSHOT_MONTH = %s", snap)
    df = derive_dates(clean, snap)
    pops = stc.population_ids()

    # Per-loan files (date columns written as YYYY-MM strings).
    co = df[df.target == 1].copy()
    out = co[["id", "issue_d", "term_months", "last_pymnt_d", "no_payment"]].copy()
    for name in ["first_missed_due", "default_status"]:
        out[f"{name}_month"] = index_to_str(co[f"{name}_i"]).values
    for col in BOUNDS.values():
        out[col] = index_to_str(co[col + "_i"]).values
    for c in ["mob_at_chargeoff", "mob_at_chargeoff_min", "mob_at_chargeoff_max", "share_of_term_elapsed",
              "flag_timing_inconsistent", "flag_capped_primary", "flag_capped_min", "flag_capped_max",
              "flag_last_pymnt_after_maturity", "flag_chargeoff_after_maturity", "flag_impossible"]:
        out[c] = co[c].values
    # Booleans as 0/1 and integer months to keep the tracked file small.
    for c in out.columns:
        if out[c].dtype == bool:
            out[c] = out[c].astype(int)
    for c in ["mob_at_chargeoff", "mob_at_chargeoff_min", "mob_at_chargeoff_max"]:
        out[c] = out[c].astype(int)
    out["share_of_term_elapsed"] = out["share_of_term_elapsed"].round(4)
    out["date_accuracy"] = DATE_ACCURACY
    out.to_csv(OUT / "chargeoff_dates.csv", index=False)

    # Fully Paid per-loan life: large (461,007 rows) and regenerable, so written to the
    # untracked data tree, not to results/ (the summaries in Parts 4/5 are tracked).
    fp = df[df.target == 0]
    fp_out = fp[["id", "issue_d", "term_months", "last_pymnt_d", "actual_life_months", "prepaid",
                 "flag_last_pymnt_after_maturity", "flag_impossible"]].copy()
    fp_out["actual_life_months"] = fp_out["actual_life_months"].astype(int)
    for c in ["prepaid", "flag_last_pymnt_after_maturity", "flag_impossible"]:
        fp_out[c] = fp_out[c].astype(bool).astype(int)
    fp_out["date_accuracy"] = DATE_ACCURACY
    (stc.ST_DATA_DIR / "derived").mkdir(parents=True, exist_ok=True)
    fp_out.to_csv(stc.ST_DATA_DIR / "derived" / "fully_paid_life.csv", index=False)

    summ, sens = summaries(df, pops)
    summ.to_csv(OUT / "mob_at_chargeoff_summary.csv", index=False)
    sens.to_csv(OUT / "chargeoff_bound_sensitivity.csv", index=False)
    flags = flags_summary(df, pops)
    flags.to_csv(OUT / "flags_summary.csv", index=False)
    plot_histograms(df, pops, snap)

    log.info("Flags:\n%s", flags.drop(columns="date_accuracy").to_string(index=False))
    log.info("mob_at_chargeoff (primary), all / by term:\n%s",
             summ[(summ.bound == "primary") & summ.group_type.isin(["all", "term_months"])]
             [["population", "group_type", "group", "n", "median", "p25", "p75", "p10", "p90", "n_capped"]].to_string(index=False))
    log.info("Part 3 done.")


if __name__ == "__main__":
    main()
