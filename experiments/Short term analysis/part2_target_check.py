"""
Part 2 -- default definition and target reconstruction (EDA only, no model).

Outputs: results/experiments/short_term_analysis/02_target_check/
  2b  raw_status_counts.csv           raw LoanStats loan_status counts (2007-2016 issues)
      raw_vs_ferreira_crosstab.csv    raw status x Ferreira target (0 / 1 / not in the 578,331)
      cell8_replacement_check.csv     how many raw values the cell-8 replacement strings match
  2c  target_reconstruction_confusion.csv  reconstructed vs existing loan_status, per tolerance
      target_agreement_by_issue_year.csv   agreement per issue year (primary tolerance)
      target_mismatches.csv           every disagreeing loan (primary tolerance) with amounts/dates
      mismatch_categories.csv         count + descriptive stats per mismatch category
      chargeoff_timing_check.csv      timing consistency of reconstructed charge-offs
  part2_target_check.log

The definition write-up is default_definition.md (written by hand, same folder).

Reconstruction rule (from repayment amounts, NOT last_pymnt_d alone, since Fully
Paid loans also have a last payment date):
  recon_fully_paid  = total_rec_prncp >= funded_amnt - TOL
  recon_charged_off = principal shortfall AND out_prncp == 0 (balance written off)
  otherwise          "unresolved" (shortfall with principal still outstanding)
recoveries > 0 is reported as supporting evidence only, not required.

Run (PowerShell, OneDrive stopped):
  & C:\\Users\\User\\anaconda3\\envs\\p2p-dissertation\\python.exe "experiments\\Short term analysis\\part2_target_check.py"
"""

import logging
import sys

import numpy as np
import pandas as pd

import short_term_common as stc

OUT = stc.RESULTS_DIR / "02_target_check"
log = logging.getLogger("part2")

# Principal-repaid tolerance in dollars: a loan counts as fully repaid if the
# principal received is within TOL of the funded amount (absorbs cent rounding).
TOL_PRIMARY = 1.0
TOL_SENSITIVITY = (0.5, 1.0, 5.0)

# Timing check (LendingClub policy, 10-Q Q3-2016 Note 5 [3]): charge-off happens
# after 120 days past due at the earliest, i.e. >= 4 months after the first
# missed instalment. A reconstructed charge-off is timing-consistent if
# first_missed_due_month + EARLIEST_CHARGEOFF_MONTHS <= SNAPSHOT_MONTH.
EARLIEST_CHARGEOFF_MONTHS = 4

# Ferreira's cell-8 replacement strings, copied verbatim from
# raw/ferreira_repo/dataset_aggregator.ipynb (note the embedded single quotes).
CELL8_REPLACEMENTS = {
    "'Does not meet the credit policy. Status:Charged Off' 'Current'": "Charged Off",
    "'Does not meet the credit policy. Status:Fully Paid'": "Fully Paid",
}


def setup_logging():
    """Console + file log, overwritten each run."""
    OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(OUT / "part2_target_check.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


# ==========================================================================
# 2b -- Ferreira's relabelling
# ==========================================================================
def part2b(full):
    """Raw status counts and the raw-vs-Ferreira cross-tab by id."""
    raw, _ = stc.load_raw_loanstats(usecols=["id", "issue_d", "loan_status"])
    raw["issue_year"] = stc.to_month(raw["issue_d"]).dt.year
    raw = raw[raw["issue_year"].between(2007, 2016)].copy()
    assert raw["id"].is_unique, "duplicated ids in raw LoanStats"

    counts = raw["loan_status"].value_counts(dropna=False).rename_axis("raw_loan_status").reset_index(name="n_loans")
    counts.to_csv(OUT / "raw_status_counts.csv", index=False)

    # Ferreira target by id: 0 / 1 for the 578,331, "not in dataset" otherwise.
    m = raw.merge(full[["id", "loan_status"]].rename(columns={"loan_status": "ferreira_target"}), on="id", how="left")
    m["ferreira_target"] = m["ferreira_target"].map({0: "0 (Fully Paid)", 1: "1 (Charged Off)"}).fillna("not in 578,331")
    ct = pd.crosstab(m["loan_status"].fillna("<missing>"), m["ferreira_target"], margins=True)
    ct.to_csv(OUT / "raw_vs_ferreira_crosstab.csv")

    # Do the cell-8 replacement strings match anything? (exact-match .replace semantics)
    rows = []
    for pattern, target in CELL8_REPLACEMENTS.items():
        rows.append({"replacement_string": pattern, "intended_label": target,
                     "n_raw_values_matched": int((raw["loan_status"] == pattern).sum())})
    for s in sorted(v for v in raw["loan_status"].dropna().unique() if "credit policy" in v):
        rows.append({"replacement_string": f"(raw value) {s}", "intended_label": "",
                     "n_raw_values_matched": int((raw["loan_status"] == s).sum()),
                     "n_in_578331": int(m.loc[m["loan_status"] == s, "ferreira_target"].ne("not in 578,331").sum())})
    pd.DataFrame(rows).to_csv(OUT / "cell8_replacement_check.csv", index=False)

    # Every one of the 578,331 must be raw "Charged Off"/"Fully Paid" with the matching label.
    in_ds = m[m["ferreira_target"] != "not in 578,331"]
    log.info("2b: raw loans 2007-2016 = %d; in 578,331 = %d", len(raw), len(in_ds))
    log.info("2b crosstab:\n%s", ct.to_string())
    return ct


# ==========================================================================
# 2c -- reconstruction
# ==========================================================================
def reconstruct(df, tol, snap):
    """Adds recon_label for a given tolerance. Returns a Series of labels."""
    fully_paid = df["total_rec_prncp"] >= df["funded_amnt"] - tol
    written_off = df["out_prncp"] == 0
    return pd.Series(np.select([fully_paid, ~fully_paid & written_off], ["fully_paid", "charged_off"],
                               default="unresolved"), index=df.index)


def categorise(r):
    """Mismatch category for one disagreeing loan (primary tolerance).

    Categories are descriptive, assigned in this order; see mismatch_categories.csv
    for the numbers and default_definition.md / the Part 2 report for the reading.
    """
    if r.existing == "Charged Off" and r.recon == "fully_paid":
        # Charged off although all principal was received.
        return "CO_principal_fully_received"
    if r.existing == "Fully Paid" and r.recon == "charged_off":
        short = r.funded_amnt - r.total_rec_prncp
        if short <= 5.0:
            return "FP_small_shortfall_le_5usd"
        return "FP_principal_shortfall_gt_5usd"
    if r.recon == "unresolved":
        return f"{r.existing.replace(' ', '')}_principal_still_outstanding"
    return "other"


def part2c(clean, snap):
    """Reconstructs the target from repayment amounts and compares with loan_status."""
    df = clean.copy()
    df["existing"] = df["loan_status"]                       # "Charged Off" / "Fully Paid"
    df["existing_target"] = (df["existing"] == "Charged Off").astype(int)
    df["issue_m"] = stc.to_month(df["issue_d"])
    df["last_pymnt_m"] = stc.to_month(df["last_pymnt_d"])
    df["term_months"] = stc.term_to_months(df["term"])
    df["maturity_m"] = df["issue_m"] + df["term_months"]
    df["issue_year"] = df["issue_m"].dt.year

    # Confusion per tolerance (long format).
    conf_rows = []
    for tol in TOL_SENSITIVITY:
        rec = reconstruct(df, tol, snap)
        ct = pd.crosstab(rec, df["existing"])
        recon_target = (rec == "charged_off").astype(int)
        agree = ((rec == "charged_off") & (df.existing == "Charged Off")) | ((rec == "fully_paid") & (df.existing == "Fully Paid"))
        for lab in ct.index:
            for ex in ct.columns:
                conf_rows.append({"tolerance_usd": tol, "reconstructed": lab, "existing_loan_status": ex,
                                  "n_loans": int(ct.loc[lab, ex])})
        conf_rows.append({"tolerance_usd": tol, "reconstructed": "AGREEMENT_RATE", "existing_loan_status": "",
                          "n_loans": int(agree.sum()), "rate": agree.mean()})
        log.info("tol=%.1f: agreement %.6f (%d / %d disagree)", tol, agree.mean(), (~agree).sum(), len(df))
        if tol == TOL_PRIMARY:
            df["recon"] = rec
            df["agree"] = agree
    pd.DataFrame(conf_rows).to_csv(OUT / "target_reconstruction_confusion.csv", index=False)

    # Agreement by issue year (primary tolerance).
    by_year = df.groupby("issue_year").agg(
        n_loans=("id", "size"), n_existing_defaults=("existing_target", "sum"),
        n_recon_defaults=("recon", lambda s: int((s == "charged_off").sum())),
        n_disagree=("agree", lambda s: int((~s).sum())), agreement_rate=("agree", "mean")).reset_index()
    by_year.to_csv(OUT / "target_agreement_by_issue_year.csv", index=False)

    # Timing consistency for reconstructed charge-offs.
    co = df[df.recon == "charged_off"].copy()
    co["first_missed_due_m"] = np.where(co["last_pymnt_m"].isna(), co["issue_m"] + 1, co["last_pymnt_m"] + 1)
    co["first_missed_due_m"] = co["first_missed_due_m"].astype("period[M]")
    co["timing_ok"] = (co["first_missed_due_m"] + EARLIEST_CHARGEOFF_MONTHS) <= snap
    timing = co.groupby("existing").agg(n=("id", "size"), n_timing_ok=("timing_ok", "sum"),
                                        n_no_payment=("last_pymnt_m", lambda s: int(s.isna().sum()))).reset_index()
    timing["n_timing_fail"] = timing["n"] - timing["n_timing_ok"]
    timing.to_csv(OUT / "chargeoff_timing_check.csv", index=False)

    # Timing failures: how many months before the snapshot was the last payment?
    # (A failure means the loan was charged off < 120 days after last_pymnt_d + 1 month:
    # either an early charge-off -- e.g. bankruptcy notification [3] -- or a payment
    # received while already delinquent, so last_pymnt_d + 1 is not the first missed due.)
    co["months_last_pymnt_to_snapshot"] = [
        (snap - lp).n if pd.notna(lp) else np.nan for lp in co["last_pymnt_m"]]
    co["recoveries_gt_0"] = co["recoveries"] > 0
    co["last_pymnt_amnt_lt_installment"] = co["last_pymnt_amnt"] < co["installment"] - TOL_PRIMARY
    gap = co.groupby(["timing_ok", "months_last_pymnt_to_snapshot"]).agg(
        n=("id", "size"), share_recoveries_gt_0=("recoveries_gt_0", "mean"),
        share_last_pymnt_amnt_lt_installment=("last_pymnt_amnt_lt_installment", "mean"),
        median_issue_year=("issue_year", "median")).reset_index()
    gap = gap[gap["months_last_pymnt_to_snapshot"] <= 12]  # the recent end, where failures sit
    gap.to_csv(OUT / "chargeoff_timing_gap_detail.csv", index=False)
    fails = co[~co.timing_ok]
    log.info("Timing fails: %d; by issue year %s; recoveries>0 share %.3f (all CO %.3f); "
             "last payment < instalment share %.3f (all CO %.3f)", len(fails),
             fails.issue_year.value_counts().sort_index().to_dict(), fails.recoveries_gt_0.mean(),
             co.recoveries_gt_0.mean(), fails.last_pymnt_amnt_lt_installment.mean(),
             co.last_pymnt_amnt_lt_installment.mean())
    df = df.merge(co[["id", "first_missed_due_m", "timing_ok"]], on="id", how="left")

    # Mismatches: every disagreeing loan with amounts, dates, category.
    mm = df[~df.agree].copy()
    mm["principal_shortfall"] = mm["funded_amnt"] - mm["total_rec_prncp"]
    mm["last_pymnt_after_maturity"] = mm["last_pymnt_m"].notna() & (mm["last_pymnt_m"] > mm["maturity_m"])
    mm["recoveries_gt_0"] = mm["recoveries"] > 0
    mm["category"] = [categorise(r) for r in mm.itertuples()]
    cols = ["id", "issue_d", "term_months", "existing", "recon", "category", "funded_amnt", "total_rec_prncp",
            "principal_shortfall", "out_prncp", "recoveries", "total_pymnt", "last_pymnt_amnt", "installment",
            "last_pymnt_d", "maturity_m", "last_pymnt_after_maturity", "recoveries_gt_0", "timing_ok"]
    mm[cols].to_csv(OUT / "target_mismatches.csv", index=False)

    cats = mm.groupby("category").agg(
        n=("id", "size"),
        median_shortfall=("principal_shortfall", "median"),
        max_shortfall=("principal_shortfall", "max"),
        share_recoveries_gt_0=("recoveries_gt_0", "mean"),
        share_last_pymnt_after_maturity=("last_pymnt_after_maturity", "mean"),
        median_total_pymnt_over_funded=("total_pymnt", lambda s: float((s / mm.loc[s.index, "funded_amnt"]).median())),
        n_no_payment=("last_pymnt_m", lambda s: int(s.isna().sum())),
        issue_year_min=("issue_year", "min"), issue_year_max=("issue_year", "max"),
    ).reset_index()
    cats.to_csv(OUT / "mismatch_categories.csv", index=False)
    log.info("Mismatch categories:\n%s", cats.to_string(index=False))

    # The 113 defaults with last payment after maturity: how do they reconstruct?
    late = df[(df.existing == "Charged Off") & df.last_pymnt_m.notna() & (df.last_pymnt_m > df.maturity_m)]
    log.info("Defaults with last payment after maturity: %d; recon labels: %s",
             len(late), late["recon"].value_counts().to_dict())
    return df, mm, cats


def main():
    setup_logging()
    clean = stc.load_clean_extra()
    full = stc.load_full_ids()
    assert set(full["id"]) == set(clean["id"]) and len(clean) == stc.N_FULL
    snap = stc.snapshot_month(clean["last_pymnt_d"])
    log.info("SNAPSHOT_MONTH = %s (derived)", snap)
    part2b(full)
    part2c(clean, snap)
    log.info("Part 2 done.")


if __name__ == "__main__":
    main()
