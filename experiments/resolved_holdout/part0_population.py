"""
Part 0 -- population, cutoff, split and targets for the resolved temporal holdout.

Output: results/experiments/resolved_holdout/00_population/ (tracked) and the
population table experiments/resolved_holdout/data/population_targets.csv
(untracked; read by run.py prep and by the evaluation).

Steps (numbering as in the task prompt):
  1. Source: the 70% intermediate file (id, issue_d, 133 borrower features +
     loan_status). Check that every loan issued up to the cutoff is in the 70%
     partition (max issue_d of the 70% file, min issue_d of the 30% file).
  2. Term: joined by id from p2p_lendingclub_clean.csv; 36-month loans kept.
  3. Cutoff: SNAPSHOT_MONTH = max last_pymnt_d; CUTOFF = SNAPSHOT - 36 - 5.
     Derived, then compared with the expected values in config.yaml.
  4. Cutoff check in the raw LoanStats files (all statuses): share of loans
     resolved (Fully Paid / Charged Off) by issue month, 36- and 60-month
     loans. Hard stop if any 36-month month up to the cutoff is < 99.9%.
  5. Targets: y_default, y_early12 (+ _min / _max bounds) from Part 3 of the
     short-term analysis (chargeoff_dates.csv). Hard stop unless every
     charged-off loan has exactly one mob_at_chargeoff.
  6. Non-feature columns: checked with common.feature_columns.
  7. Split: primary (train to 2012-12, test 2013-01 to the cutoff); the
     sensitivity split is only described, not used.
  8. Report: population_summary.csv / .md.

Run (PowerShell, OneDrive stopped, from the repo root):
  & C:\\Users\\User\\anaconda3\\envs\\p2p-dissertation\\python.exe experiments\\resolved_holdout\\part0_population.py
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C   # noqa: E402  (also puts the short-term folder on sys.path)
import st_plot as sp  # noqa: E402  (shared plot style of the short-term analysis)
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger("part0")

RESOLVED_STATUSES = {"Fully Paid", "Charged Off"}
POLICY_PREFIX = "Does not meet the credit policy. Status:"


def setup_logging(out):
    """Log to the console and to 00_population/part0_population.log."""
    out.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(out / "part0_population.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


# --------------------------------------------------------------------------
# Step 4: cutoff check in the raw files
# --------------------------------------------------------------------------
def raw_resolved_share(cfg):
    """Resolved share by issue month and term, from the raw LoanStats files (all statuses).

    'Does not meet the credit policy. Status:X' loans (2007-2010 only) are kept
    in a separate count: the modelling data dropped them (CONTEXT.md 17.4), so
    the main share excludes them; `share_resolved_incl_policy` includes them.
    """
    raw, dropped = C.stc.load_raw_loanstats(usecols=["id", "issue_d", "term", "loan_status"])
    raw = raw.drop_duplicates("id")
    raw["issue_month"] = C.to_month(raw["issue_d"])
    lo, hi = (C.period(x) for x in cfg["population"]["raw_check_issue_range"])
    raw = raw[(raw["issue_month"] >= lo) & (raw["issue_month"] <= hi)].copy()
    raw["term_months"] = C.stc.term_to_months(raw["term"]).values
    status = raw["loan_status"].astype(str).str.strip()
    raw["policy"] = status.str.startswith(POLICY_PREFIX)
    raw["status_clean"] = status.str.replace(POLICY_PREFIX, "", regex=False)
    raw["resolved"] = raw["status_clean"].isin(RESOLVED_STATUSES)

    rows = []
    for (term, m), g in raw.groupby(["term_months", "issue_month"]):
        main = g[~g["policy"]]
        rows.append({
            "term_months": term, "issue_month": str(m),
            "n_issued": len(main), "n_fully_paid": int((main["status_clean"] == "Fully Paid").sum()),
            "n_charged_off": int((main["status_clean"] == "Charged Off").sum()),
            "n_resolved": int(main["resolved"].sum()),
            "share_resolved": main["resolved"].mean() if len(main) else np.nan,
            "n_policy_loans": int(g["policy"].sum()),
            "share_resolved_incl_policy": g["resolved"].mean(),
        })
    log.info("Raw files: %d loans issued %s..%s (footer/separator lines dropped: %s)",
             len(raw), lo, hi, {k: len(v) for k, v in dropped.items()})
    return pd.DataFrame(rows), raw


def plot_resolved_share(tab, cutoff, out_png):
    """Share resolved by issue month for 36- and 60-month loans, cutoff marked."""
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, term in zip(axes, (36, 60)):
        t = tab[tab["term_months"] == term]
        x = pd.PeriodIndex(t["issue_month"], freq="M").to_timestamp()
        sp.style_ax(ax)
        ax.plot(x, 100 * t["share_resolved"], color=sp.TERM_COLORS[term], linewidth=1.8)
        small = t["n_issued"] < 100
        ax.scatter(x[small.values], 100 * t.loc[small, "share_resolved"], facecolors="none",
                   edgecolors=sp.HOLLOW, s=14, zorder=3, label="< 100 loans issued")
        own_cut = cutoff if term == 36 else cutoff - 24   # the same rule for 60-month loans
        ax.axvline(own_cut.to_timestamp(), color=sp.INK2, linewidth=1, linestyle="--")
        ax.text(own_cut.to_timestamp(), 5, f"  cutoff {own_cut}", fontsize=7, color=sp.INK2)
        ax.set_ylim(0, 102)
        ax.set_ylabel("% resolved", fontsize=8, color=sp.INK2)
        ax.set_title(f"{term}-month loans: share Fully Paid or Charged Off by the snapshot",
                     fontsize=9, color=sp.INK, loc="left")
        if small.any():
            ax.legend(fontsize=7, frameon=False, loc="lower left")
    sp.year_axis(axes[-1])
    sp.footnote(fig, "Raw LoanStats files, all statuses, 'Does not meet the credit policy' loans excluded. "
                     "Cutoff = snapshot - term - 5 months (150-day charge-off rule).")
    sp.save(fig, out_png)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    cfg = C.load_config()
    pop_cfg = cfg["population"]
    out = C.output_root(cfg) / "00_population"
    setup_logging(out)
    checks = {}

    # ---- 1. Source (70% file): ids, issue month, target; feature count from the header
    src = C.repo_path(cfg["inputs"]["source_csv"])
    header = pd.read_csv(src, nrows=0).columns.tolist()
    feat_cols = C.feature_columns(header)
    n_addr = sum(c.startswith("addr_state_") for c in feat_cols)
    log.info("Source 70%% file: %d columns, %d borrower features (%d addr_state_* dummies) + "
             "id, issue_d, loan_status", len(header), len(feat_cols), n_addr)
    checks["n_source_columns"] = len(header)
    checks["n_borrower_features"] = len(feat_cols)
    checks["n_addr_state_dummies"] = n_addr
    df = pd.read_csv(src, usecols=[C.ID_COL, C.ISSUE_D_COL, C.TARGET_COL])
    df[C.ID_COL] = df[C.ID_COL].astype(np.int64)
    df["issue_month"] = C.to_month(df[C.ISSUE_D_COL])
    first_month = df["issue_month"].min()
    checks["source_rows"] = len(df)
    checks["source_issue_min"] = str(first_month)
    checks["source_issue_max"] = str(df["issue_month"].max())

    # ---- 3. Snapshot and cutoff (derived; the config values are only checks)
    clean = C.stc.load_clean_extra(extra_cols=["term", "last_pymnt_d"])
    snapshot = C.stc.snapshot_month(clean["last_pymnt_d"])
    cutoff = C.derive_cutoff(snapshot, cfg)
    log.info("SNAPSHOT_MONTH = %s (max last_pymnt_d); CUTOFF_MONTH = %s - %d - %d = %s",
             snapshot, snapshot, pop_cfg["term_months"], pop_cfg["chargeoff_lag_months"], cutoff)
    if str(snapshot) != pop_cfg["expected_snapshot_month"] or str(cutoff) != pop_cfg["expected_cutoff_month"]:
        raise SystemExit(f"STOP: derived snapshot/cutoff {snapshot}/{cutoff} differ from the expected "
                         f"{pop_cfg['expected_snapshot_month']}/{pop_cfg['expected_cutoff_month']}")
    checks["snapshot_month"] = str(snapshot)
    checks["cutoff_month"] = str(cutoff)

    # ---- 1 (cont.). Every loan issued up to the cutoff is in the 70% partition
    p30 = pd.read_csv(C.repo_path(cfg["inputs"]["source_csv_30"]), usecols=[C.ISSUE_D_COL])
    min30 = C.to_month(p30[C.ISSUE_D_COL]).min()
    log.info("70%% file issue range %s..%s; 30%% file starts %s", first_month, df["issue_month"].max(), min30)
    if not (min30 > cutoff and df["issue_month"].max() > cutoff):
        raise SystemExit(f"STOP: the 30% partition starts at {min30}, not after the cutoff {cutoff}")
    checks["partition30_issue_min"] = str(min30)

    # ---- 2. Term by id from the clean file; 36-month loans only
    clean_ids = clean[["id", "term"]].drop_duplicates("id")
    if len(clean_ids) != len(clean):
        raise SystemExit("STOP: duplicate ids in p2p_lendingclub_clean.csv")
    df = df.merge(clean_ids, on="id", how="left", validate="one_to_one")
    if df["term"].isna().any():
        raise SystemExit(f"STOP: {int(df['term'].isna().sum())} loans without a term in the clean file")
    df["term_months"] = C.stc.term_to_months(df["term"]).values
    up_to_cut = df[df["issue_month"] <= cutoff]
    checks["n_issued_up_to_cutoff_all_terms"] = len(up_to_cut)
    checks["n_60m_up_to_cutoff"] = int((up_to_cut["term_months"] == 60).sum())
    pop = up_to_cut[up_to_cut["term_months"] == pop_cfg["term_months"]].copy()
    log.info("Loans issued %s..%s in the 70%% file: %d (36m: %d, 60m: %d)", first_month, cutoff,
             len(up_to_cut), len(pop), checks["n_60m_up_to_cutoff"])

    # ---- 4. Cutoff check in the raw files
    share, raw = raw_resolved_share(cfg)
    share.to_csv(out / "resolved_share_by_issue_month_all_terms.csv", index=False)
    s36 = share[share["term_months"] == 36].drop(columns="term_months")
    s60 = share[share["term_months"] == 60].drop(columns="term_months")
    s36.to_csv(out / "resolved_share_by_issue_month_36m.csv", index=False)
    s60.to_csv(out / "resolved_share_by_issue_month_60m.csv", index=False)
    plot_resolved_share(share, cutoff, out / "resolved_share_by_issue_month.png")
    s36p = s36.assign(m=pd.PeriodIndex(s36["issue_month"], freq="M"))
    up = s36p[s36p["m"] <= cutoff]
    min_share = up["share_resolved"].min()
    pooled_up = up["n_resolved"].sum() / up["n_issued"].sum()
    log.info("36m raw: min monthly resolved share up to %s = %.5f (%s); pooled = %.5f",
             cutoff, min_share, up.loc[up["share_resolved"].idxmin(), "issue_month"], pooled_up)
    for m in ("2013-11", "2013-12", "2014-01", "2014-02", "2014-03", "2014-04", "2014-05"):
        r = s36p[s36p["issue_month"] == m]
        if len(r):
            log.info("  36m %s: %.4f resolved (%d of %d)", m, r["share_resolved"].iloc[0],
                     r["n_resolved"].iloc[0], r["n_issued"].iloc[0])
    if min_share < pop_cfg["min_resolved_share_up_to_cutoff"]:
        raise SystemExit(f"STOP: a 36-month issue month up to the cutoff has resolved share {min_share:.5f} "
                         f"< {pop_cfg['min_resolved_share_up_to_cutoff']}")
    checks["raw36_min_monthly_share_up_to_cutoff"] = float(min_share)
    checks["raw36_pooled_share_up_to_cutoff"] = float(pooled_up)
    s60p = s60.assign(m=pd.PeriodIndex(s60["issue_month"], freq="M"))
    cut60 = snapshot - 60 - int(pop_cfg["chargeoff_lag_months"])
    checks["cutoff_month_60m_same_rule"] = str(cut60)
    log.info("60m: the same rule would end the sample at %s; resolved share 60m loans issued %s: %.4f",
             cut60, cutoff, s60p.loc[s60p["m"] == cutoff, "share_resolved"].iloc[0])

    # Raw counterpart of the population, to explain differences from the expected numbers:
    raw_pop = raw[(raw["term_months"] == 36) & (raw["issue_month"] <= cutoff) & ~raw["policy"]
                  & raw["resolved"]]
    checks["raw36_resolved_up_to_cutoff"] = len(raw_pop)
    checks["raw36_resolved_train"] = int((raw_pop["issue_month"] <= C.period(cfg["split"]["primary"]["train_end"])).sum())
    checks["raw36_resolved_test"] = len(raw_pop) - checks["raw36_resolved_train"]
    checks["raw36_resolved_not_in_population"] = int((~raw_pop["id"].isin(pop["id"])).sum())
    checks["population_not_in_raw36_resolved"] = int((~pop["id"].isin(raw_pop["id"])).sum())

    # ---- 5. Targets
    co = pd.read_csv(C.repo_path(cfg["inputs"]["chargeoff_dates_csv"]),
                     usecols=["id", "mob_at_chargeoff", "mob_at_chargeoff_min", "mob_at_chargeoff_max",
                              "flag_timing_inconsistent", "flag_capped_primary", "flag_capped_min",
                              "flag_capped_max", "flag_last_pymnt_after_maturity",
                              "flag_chargeoff_after_maturity", "flag_impossible"])
    co["id"] = co["id"].astype(np.int64)
    if co["id"].duplicated().any():
        raise SystemExit("STOP: duplicate ids in chargeoff_dates.csv")
    pop = pop.merge(co, on="id", how="left", validate="one_to_one")
    pop["y_default"] = pop[C.TARGET_COL].astype(int)
    d = pop["y_default"] == 1
    for col in ("mob_at_chargeoff", "mob_at_chargeoff_min", "mob_at_chargeoff_max"):
        n_missing = int(pop.loc[d, col].isna().sum())
        n_extra = int(pop.loc[~d, col].notna().sum())
        if n_missing or n_extra:
            raise SystemExit(f"STOP: {col}: {n_missing} charged-off loans without a value, "
                             f"{n_extra} non-defaulted loans with a value")
    H = int(pop_cfg["early_default_months"])
    pop["y_early12"] = (d & (pop["mob_at_chargeoff"] <= H)).astype(int)
    pop["y_early12_min"] = (d & (pop["mob_at_chargeoff_min"] <= H)).astype(int)   # 120-day bound
    pop["y_early12_max"] = (d & (pop["mob_at_chargeoff_max"] <= H)).astype(int)   # 150-day bound
    flag_cols = [c for c in pop.columns if c.startswith("flag_")]
    flags_in_pop = {c: int(pop[c].fillna(0).astype(int).sum()) for c in flag_cols}
    log.info("Charged-off loans: %d, each with one mob_at_chargeoff. Flags inside the population: %s",
             int(d.sum()), flags_in_pop)
    checks["flags_in_population"] = flags_in_pop
    checks["primary_equals_max_bound"] = bool((pop["mob_at_chargeoff"].fillna(-1)
                                               == pop["mob_at_chargeoff_max"].fillna(-1)).all())
    assert (pop["y_early12"] <= pop["y_default"]).all()

    # ---- 6. Non-feature columns: none of the population-table columns can become a feature
    leaked = C.feature_columns(pop.columns)
    leaked = [c for c in leaked if c not in feat_cols]
    if leaked:
        raise SystemExit(f"STOP: population-table columns would pass the feature filter: {leaked}")

    # ---- 7. Split
    bounds = C.resolve_split(cfg, cutoff, first_month, "primary")
    pop["split"] = C.assign_split(pop["issue_month"], bounds)
    if pop["split"].isna().any():
        raise SystemExit(f"STOP: {int(pop['split'].isna().sum())} loans outside both train and test")
    checks["split_check"] = C.check_split(pop)
    sens = C.resolve_split(cfg, cutoff, first_month, "sensitivity")
    checks["split_primary"] = {k: str(v) for k, v in bounds.items()}
    checks["split_sensitivity_not_run"] = {k: str(v) for k, v in sens.items()}

    # ---- 8. Report
    pop["issue_year"] = pop["issue_month"].dt.year
    pop["split_sensitivity"] = C.assign_split(pop["issue_month"], sens)

    def summarise(g):
        return pd.Series({"n_loans": len(g), "n_defaults": int(g["y_default"].sum()),
                          "default_rate": g["y_default"].mean(), "n_early12": int(g["y_early12"].sum()),
                          "early12_rate": g["y_early12"].mean(),
                          "early12_share_of_defaults": g["y_early12"].sum() / max(g["y_default"].sum(), 1),
                          "n_issue_months": g["issue_month"].nunique(),
                          "first_month": str(g["issue_month"].min()), "last_month": str(g["issue_month"].max())})

    rows = [summarise(pop).rename("all").to_frame().T.assign(level="population", group="all")]
    for s, g in pop.groupby("split"):
        rows.append(summarise(g).to_frame().T.assign(level="split_primary", group=s))
    for s, g in pop.groupby("split_sensitivity"):
        rows.append(summarise(g).to_frame().T.assign(level="split_sensitivity_not_run", group=s))
    for y, g in pop.groupby("issue_year"):
        rows.append(summarise(g).to_frame().T.assign(level="issue_year", group=str(y)))
    summary = pd.concat(rows, ignore_index=True)
    summary = summary[["level", "group"] + [c for c in summary.columns if c not in ("level", "group")]]
    summary.to_csv(out / "population_summary.csv", index=False)

    by_month = pop.groupby(["issue_month", "split"]).agg(
        n_loans=("id", "size"), n_defaults=("y_default", "sum"), default_rate=("y_default", "mean"),
        n_early12=("y_early12", "sum"), early12_rate=("y_early12", "mean")).reset_index()
    by_month["issue_month"] = by_month["issue_month"].astype(str)
    by_month["below_min_defaults"] = by_month["n_defaults"] < pop_cfg["min_defaults_per_month"]
    by_month.to_csv(out / "population_by_issue_month.csv", index=False)
    low = by_month[by_month["below_min_defaults"]]
    checks["n_test_issue_months"] = int((by_month["split"] == "test").sum())
    checks["months_below_min_defaults"] = {s: low.loc[low["split"] == s, "issue_month"].tolist()
                                           for s in ("train", "test")}

    # Population table (untracked): ids, dates, split, targets, charge-off timing, flags.
    keep = ["id", "issue_d", "term_months", "split", "split_sensitivity", "y_default", "y_early12",
            "y_early12_min", "y_early12_max", "mob_at_chargeoff", "mob_at_chargeoff_min",
            "mob_at_chargeoff_max"] + flag_cols
    pop[keep].to_csv(C.population_table_path(cfg), index=False)
    checks["population_table"] = str(C.population_table_path(cfg).relative_to(C.REPO_ROOT))
    checks["population_rows"] = len(pop)
    with open(out / "checks.json", "w", encoding="utf-8") as fh:
        json.dump(checks, fh, indent=2, default=str)

    write_markdown(out, summary, by_month, s36, s60, checks, cutoff, snapshot)
    log.info("Part 0 complete: %d loans (train %d, test %d)", len(pop),
             int((pop["split"] == "train").sum()), int((pop["split"] == "test").sum()))


def write_markdown(out, summary, by_month, s36, s60, checks, cutoff, snapshot):
    """population_summary.md: the numbers a reader needs, in British English."""
    def fmt_rows(df):
        cols = ["group", "n_loans", "n_defaults", "default_rate", "n_early12", "early12_rate",
                "n_issue_months", "first_month", "last_month"]
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in df.iterrows():
            vals = []
            for c in cols:
                v = r[c]
                vals.append(f"{v:.4f}" if c.endswith("_rate") else (f"{int(v):,}" if c.startswith("n_") else str(v)))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    def share_rows(t, months):
        t = t[t["issue_month"].isin(months)]
        lines = ["| issue month | issued | resolved | share resolved |", "|---|---|---|---|"]
        for _, r in t.iterrows():
            lines.append(f"| {r['issue_month']} | {int(r['n_issued']):,} | {int(r['n_resolved']):,} | "
                         f"{100 * r['share_resolved']:.2f}% |")
        return "\n".join(lines)

    months = [str(p) for p in pd.period_range("2013-06", "2014-08", freq="M")]
    m60 = [str(p) for p in pd.period_range("2011-06", "2012-06", freq="M")]
    tr = summary[(summary["level"] == "split_primary") & (summary["group"] == "train")].iloc[0]
    te = summary[(summary["level"] == "split_primary") & (summary["group"] == "test")].iloc[0]
    al = summary[summary["level"] == "population"].iloc[0]
    # Explanation of any difference from the raw count (written from the numbers, not assumed).
    if checks["raw36_resolved_not_in_population"] == 0 and checks["population_not_in_raw36_resolved"] == 0:
        diff_text = ("The two sets of ids are identical: no 36-month resolved loan issued up to the cutoff "
                     "was removed by Ferreira's pre-processing, so the population is exactly the raw one "
                     "(the expected numbers are matched, not approximated).")
    else:
        diff_text = ("The difference is the loans removed by Ferreira's pre-processing of the modelling "
                     "file (filters applied before the 70/30 split, CONTEXT.md 13.2b), not the cutoff.")
    text = f"""# Part 0: population, cutoff, split and targets

Generated by `experiments/resolved_holdout/part0_population.py`.

## Cutoff rule

- `SNAPSHOT_MONTH` = max `last_pymnt_d` = **{snapshot}** (derived from the data).
- `CUTOFF_MONTH` = snapshot - 36 (term) - 5 (LendingClub charges off no later than 150 days past due) = **{cutoff}**.
- Every loan issued up to the cutoff is in the 70% partition: the 70% file runs
  {checks['source_issue_min']} to {checks['source_issue_max']}, the 30% file starts {checks['partition30_issue_min']}.

## Cutoff check (raw LoanStats files, all statuses, 36-month loans)

Lowest monthly resolved share up to {cutoff}: **{100 * checks['raw36_min_monthly_share_up_to_cutoff']:.3f}%**
(pooled {100 * checks['raw36_pooled_share_up_to_cutoff']:.3f}%). Hard stop threshold: 99.9%.

{share_rows(s36, months)}

The same rule for 60-month loans would end their sample at **{checks['cutoff_month_60m_same_rule']}**,
which is why they are excluded. 60-month resolved shares around that month:

{share_rows(s60, m60)}

Full tables: `resolved_share_by_issue_month_36m.csv`, `resolved_share_by_issue_month_60m.csv`;
figure: `resolved_share_by_issue_month.png`. "Does not meet the credit policy" loans are excluded
from the share (the modelling data dropped them, CONTEXT.md 17.4); `share_resolved_incl_policy` includes them.

## Population

36-month loans issued {al['first_month']} to {al['last_month']}: **{int(al['n_loans']):,}** loans,
{int(al['n_defaults']):,} defaults ({100 * al['default_rate']:.2f}%), {int(al['n_early12']):,} early defaults
(charged off within 12 months, {100 * al['early12_rate']:.2f}%).

| split | loans | defaults | default rate | early defaults | early rate | issue months |
|---|---|---|---|---|---|---|
| train ({tr['first_month']} to {tr['last_month']}) | {int(tr['n_loans']):,} | {int(tr['n_defaults']):,} | {100 * tr['default_rate']:.2f}% | {int(tr['n_early12']):,} | {100 * tr['early12_rate']:.2f}% | {int(tr['n_issue_months'])} |
| test ({te['first_month']} to {te['last_month']}) | {int(te['n_loans']):,} | {int(te['n_defaults']):,} | {100 * te['default_rate']:.2f}% | {int(te['n_early12']):,} | {100 * te['early12_rate']:.2f}% | {int(te['n_issue_months'])} |

Split checks: max(train issue month) = {checks['split_check']['train_max']} < min(test issue month) =
{checks['split_check']['test_min']}; id overlap = 0. Sensitivity split (configured, **not run**):
train to {checks['split_sensitivity_not_run']['train_end']}, test {checks['split_sensitivity_not_run']['test_start']} to {cutoff}.

Months with fewer than 100 defaults: train {len(checks['months_below_min_defaults']['train'])}
({', '.join(checks['months_below_min_defaults']['train'][:3])} ... {', '.join(checks['months_below_min_defaults']['train'][-2:])}),
test {len(checks['months_below_min_defaults']['test'])}.

### By issue year

{fmt_rows(summary[summary['level'] == 'issue_year'])}

## Comparison with the expected numbers

Expected (raw data, research design): about 161,900 loans, 72,600 train, 89,300 test.
Raw LoanStats, 36-month, resolved, issued up to {cutoff}, excluding credit-policy loans:
**{checks['raw36_resolved_up_to_cutoff']:,}** (train {checks['raw36_resolved_train']:,}, test {checks['raw36_resolved_test']:,}).
Population here: **{checks['population_rows']:,}**. Raw resolved loans not in the population:
{checks['raw36_resolved_not_in_population']:,}; population loans not among them: {checks['population_not_in_raw36_resolved']:,}.
{diff_text}

## Targets

- `y_default` = `loan_status` (1 = Charged Off).
- `y_early12` = Charged Off and `mob_at_chargeoff` <= 12 (primary bound: last payment + 1 + 5 months).
  `y_early12_min` (120-day bound) and `y_early12_max` (150-day bound) for sensitivity. In
  `chargeoff_dates.csv` the primary estimate equals the 150-day bound (`primary_equals_max_bound` =
  {checks['primary_equals_max_bound']}), so `y_early12_max` = `y_early12`.
- Every charged-off loan has exactly one `mob_at_chargeoff`. Flags inside the population:
  {checks['flags_in_population']}.

## Features

The source file has {checks['n_source_columns']} columns: {checks['n_borrower_features']} borrower features
(including {checks['n_addr_state_dummies']} `addr_state_*` dummies, WY = reference) plus `id`, `issue_d` and
`loan_status`. `term` is not a feature (constant after the filter). `id`, `issue_d` and every `y_*`, `mob_*`,
`flag_*`, `post_*` column are excluded from `X` by `common.feature_columns`.
"""
    (out / "population_summary.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
