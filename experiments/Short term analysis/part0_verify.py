"""
Part 0 -- verification (hard gate) for the short-term / time-to-charge-off analysis.

Read-only: no source file is modified. Writes only to
results/experiments/short_term_analysis/00_verification/.

Items (numbering follows the brief):
  1. Inventory of every source dataset (path, rows, cols, sha256) and the
     byte-identity checks: static test_k == dynamic test_k, validation_k ==
     test_{k-1} (XGBoost/LightGBM data folder and MLP handoff folder).
     Validation files that are not byte copies of a test window are located
     by exact fingerprint match against the full 70% + 30% partitions.
  2. Column lists of p2p_lendingclub_clean.csv and the raw LoanStats files,
     and a presence matrix for the columns this analysis needs.
  3. SNAPSHOT_MONTH, derived from the data (max last_pymnt_d), with the raw
     file dates for comparison.
  4. id recovery: positional join (dynamic) and exact 134-column fingerprint
     (static train); static test_k inherits dynamic test_k's ids.
  5. Join check: every row of every file gets exactly one clean-file record.
     Any unmatched id is a HARD STOP (the script exits non-zero after writing
     its outputs).
  6. term shares per population, defaults with no payment, defaults with last
     payment after contractual maturity.

Run (PowerShell, OneDrive stopped):
  & C:\\Users\\User\\anaconda3\\envs\\p2p-dissertation\\python.exe "experiments\\Short term analysis\\part0_verify.py"
"""

import json
import logging
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import short_term_common as stc

OUT = stc.RESULTS_DIR / "00_verification"
log = logging.getLogger("part0")


def setup_logging():
    """Console + file log (overwritten each run so it reflects one clean run)."""
    OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(OUT / "part0_verify.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def rel(path):
    """Repo-relative path string for reports."""
    try:
        return str(path.relative_to(stc.REPO_ROOT))
    except ValueError:
        return str(path)


# ==========================================================================
# Item 1 -- inventory and byte-identity checks
# ==========================================================================
def build_inventory():
    """Returns a DataFrame with one row per source file: group, name, path, rows, cols, sha256."""
    entries = []
    # (group label, folder, list of file names)
    entries.append(("static_train", stc.STATIC_DATA_DIR, [stc.STATIC_TRAIN_FILENAME]))
    entries.append(("static_test", stc.STATIC_DATA_DIR, [f"test_{k}.csv" for k in range(stc.N_WINDOWS)]))
    entries.append(("dynamic_train", stc.DYNAMIC_DATA_DIR, [f"train_{k}.csv" for k in range(stc.N_WINDOWS)]))
    entries.append(("dynamic_test", stc.DYNAMIC_DATA_DIR, [f"test_{k}.csv" for k in range(stc.N_WINDOWS)]))
    entries.append(("windows_with_issue_d", stc.WINDOWS_WITH_ISSUE_D_DIR, [f"{n}.csv" for n in stc.window_file_names()]))
    entries.append(("xgb_validation", stc.XGB_DATA_DIR,
                    [f"validation_{k}.csv" for k in range(stc.N_WINDOWS)] + ["validation.csv", "ohe_validation.csv"]))
    entries.append(("mlp_validation", stc.MLP_HANDOFF_DATA_DIR,
                    [f"validation_{k}.csv" for k in range(stc.N_WINDOWS)] + ["validation.csv", "ohe_validation.csv"]))

    rows = []
    for group, folder, names in entries:
        for name in names:
            path = folder / name
            if not path.exists():
                rows.append({"group": group, "name": name, "path": rel(path), "exists": False})
                continue
            df = pd.read_csv(path, low_memory=False)
            rows.append({
                "group": group, "name": name, "path": rel(path), "exists": True,
                "rows": len(df), "cols": df.shape[1],
                "has_id": "id" in df.columns, "has_issue_d": "issue_d" in df.columns,
                "bytes": path.stat().st_size, "sha256": stc.sha256(path),
            })
        log.info("Inventory: %s done (%d files)", group, len(names))
    return pd.DataFrame(rows)


def identity_checks(inv):
    """Byte-identity checks between file groups, via sha256."""
    sha = {(r.group, r.name): r.sha256 for r in inv.itertuples() if r.exists}
    rows = []
    for k in range(stc.N_WINDOWS):
        # static test_k vs dynamic test_k (CONTEXT.md 3.3)
        rows.append({"check": "static_test_k == dynamic_test_k", "k": k,
                     "identical": sha[("static_test", f"test_{k}.csv")] == sha[("dynamic_test", f"test_{k}.csv")]})
        # validation_k vs test_{k-1} (CONTEXT.md 16.1), both validation folders
        for g in ("xgb_validation", "mlp_validation"):
            if k == 0:
                continue
            rows.append({"check": f"{g}: validation_k == dynamic_test_(k-1)", "k": k,
                         "identical": sha[(g, f"validation_{k}.csv")] == sha[("dynamic_test", f"test_{k - 1}.csv")]})
    # XGB folder vs MLP folder copies of the same validation file
    for name in [f"validation_{k}.csv" for k in range(stc.N_WINDOWS)] + ["validation.csv", "ohe_validation.csv"]:
        rows.append({"check": "xgb_validation == mlp_validation (same name)", "k": name,
                     "identical": sha.get(("xgb_validation", name)) == sha.get(("mlp_validation", name))})
    # Any byte-identical twin for each validation file in any other group
    sha_to_files = {}
    for (g, n), h in sha.items():
        sha_to_files.setdefault(h, []).append(f"{g}/{n}")
    twins = []
    for r in inv[inv.group.isin(["xgb_validation", "mlp_validation"])].itertuples():
        if r.exists:
            others = [f for f in sha_to_files[r.sha256] if not f.startswith(("xgb_validation", "mlp_validation"))]
            twins.append({"group": r.group, "name": r.name, "byte_identical_to": ";".join(others) or "(none)"})
    return pd.DataFrame(rows), pd.DataFrame(twins)


def locate_by_fingerprint(path, full_feat):
    """Locates every row of a 134-column window-style file in the full 70%+30%
    partitions by exact match on all shared feature columns.

    Returns (ids_df or None, diagnostics). ids_df keeps the file's row order.
    """
    df = pd.read_csv(path, low_memory=False)
    shared = [c for c in df.columns if c in full_feat.columns and c not in ("id", "issue_d", "partition")]
    diag = {"file": rel(path), "rows": len(df), "cols": df.shape[1], "n_shared_cols": len(shared)}
    if len(shared) < df.shape[1] - 1:
        # Schema differs from the 134-column pipeline schema (e.g. raw categorical
        # columns instead of OHE dummies). Still try to place the rows on the
        # shared columns only, but never treat the result as a valid id recovery.
        diag["note"] = ("schema differs from pipeline files (match on shared columns only, not used for ids); "
                        "non-shared columns: " + ",".join(c for c in df.columns if c not in shared))
        partial = True
    else:
        partial = False
    # Left merge keeps the file's row order; a feature vector matching >1 loan adds rows (ambiguous).
    lookup = full_feat[shared + ["id", "issue_d", "partition"]]
    merged = df[shared].merge(lookup, on=shared, how="left")
    diag.update({
        "n_matched": int(merged["id"].notna().sum()),
        "n_ambiguous_extra_rows": len(merged) - len(df),
        "partitions": ";".join(f"{p}={n}" for p, n in merged["partition"].value_counts().items()),
        "issue_d_min": str(stc.to_month(merged["issue_d"]).min()),
        "issue_d_max": str(stc.to_month(merged["issue_d"]).max()),
    })
    diag["located"] = (not partial) and diag["n_matched"] == len(df) and diag["n_ambiguous_extra_rows"] == 0
    ids = merged[["id", "issue_d"]].copy() if diag["located"] else None
    return ids, diag


# ==========================================================================
# Item 2 -- source columns
# ==========================================================================
def column_listing():
    """Long listing of all columns of the clean file and the raw LoanStats files,
    plus a presence matrix for the columns the brief asks about."""
    long_rows, presence = [], []
    files = [stc.CLEAN_FILE] + stc.RAW_LOANSTATS_FILES
    for f in files:
        skip = None if f == stc.CLEAN_FILE else [0]  # raw files: header on line 2
        cols = pd.read_csv(f, skiprows=skip, nrows=0).columns.tolist()
        long_rows += [{"file": f.name, "position": i, "column": c} for i, c in enumerate(cols)]
        presence.append({"file": f.name, "n_cols": len(cols), **{c: (c in cols) for c in ["id", "issue_d"] + stc.EXTRA_COLS}})
    return pd.DataFrame(long_rows), pd.DataFrame(presence)


# ==========================================================================
# Main
# ==========================================================================
def main():
    setup_logging()
    log.info("Part 0 verification started; outputs -> %s", rel(OUT))
    hard_stops = []
    summary = {}

    # ---- Item 1: inventory + identity --------------------------------------
    inv = build_inventory()
    inv.to_csv(OUT / "source_inventory.csv", index=False)
    missing = inv[~inv.exists]
    if len(missing):
        hard_stops.append(f"{len(missing)} expected source files missing: {missing.name.tolist()[:5]}")
    ident, twins = identity_checks(inv)
    ident.to_csv(OUT / "byte_identity_checks.csv", index=False)
    twins.to_csv(OUT / "validation_byte_twins.csv", index=False)
    summary["identity"] = ident.groupby("check")["identical"].agg(["sum", "count"]).to_dict("index")
    log.info("Identity checks: %s", summary["identity"])

    # Full 70%+30% feature table for fingerprinting files that are not byte copies.
    full_feat = pd.concat([pd.read_csv(stc.INTERMEDIATE_70, low_memory=False).assign(partition="train70"),
                           pd.read_csv(stc.INTERMEDIATE_30, low_memory=False).assign(partition="test30")],
                          ignore_index=True)
    assert len(full_feat) == stc.N_FULL

    # ---- Item 2: columns ----------------------------------------------------
    cols_long, presence = column_listing()
    cols_long.to_csv(OUT / "source_columns_all.csv", index=False)
    presence.to_csv(OUT / "source_columns_presence.csv", index=False)
    log.info("Column presence:\n%s", presence.to_string(index=False))

    # ---- Item 3: snapshot ---------------------------------------------------
    clean = stc.load_clean_extra()
    assert clean["id"].is_unique, "ids in p2p_lendingclub_clean.csv are not unique"
    clean["issue_m"] = stc.to_month(clean["issue_d"])
    clean["last_pymnt_m"] = stc.to_month(clean["last_pymnt_d"])
    clean["last_credit_pull_m"] = stc.to_month(clean["last_credit_pull_d"])
    clean["term_months"] = stc.term_to_months(clean["term"])

    raw, raw_dropped = stc.load_raw_loanstats(usecols=["id", "issue_d", "loan_status", "last_pymnt_d", "last_credit_pull_d"])
    raw = raw[stc.to_month(raw["issue_d"]).dt.year.between(2007, 2016)]
    snap_rows = [
        {"source": "p2p_lendingclub_clean.csv (578,331 terminal loans)", "max_last_pymnt_d": str(clean.last_pymnt_m.max()),
         "max_last_credit_pull_d": str(clean.last_credit_pull_m.max()), "max_issue_d": str(clean.issue_m.max())},
        {"source": "raw LoanStats 2007-2016 issues, all statuses", "max_last_pymnt_d": str(stc.to_month(raw.last_pymnt_d).max()),
         "max_last_credit_pull_d": str(stc.to_month(raw.last_credit_pull_d).max()), "max_issue_d": str(stc.to_month(raw.issue_d).max())},
    ]
    for f in stc.RAW_LOANSTATS_FILES + [stc.CLEAN_FILE]:
        snap_rows.append({"source": f"file date: {f.name}", "file_mtime": datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")})
    pd.DataFrame(snap_rows).to_csv(OUT / "snapshot.csv", index=False)
    snapshot_month = clean.last_pymnt_m.max()  # SNAPSHOT_MONTH: derived, not hard-coded
    summary["SNAPSHOT_MONTH"] = str(snapshot_month)
    summary["raw_rows_dropped_non_loan"] = {k: len(v) for k, v in raw_dropped.items()}
    log.info("SNAPSHOT_MONTH (max last_pymnt_d, clean file) = %s; raw all-status max = %s",
             snapshot_month, snap_rows[1]["max_last_pymnt_d"])

    # ---- Item 4: id recovery ------------------------------------------------
    file_ids = {}   # (group, name) -> ids DataFrame in file row order
    rec_rows = []
    for name in stc.window_file_names():
        ids, diag = stc.recover_dynamic_ids(name)
        rec_rows.append({"group": "dynamic", "method": "positional + cell-by-cell feature equality", **diag})
        file_ids[("dynamic", f"{name}.csv")] = ids
        if not diag["positional_match"]:
            hard_stops.append(f"dynamic positional join failed for {name}")
    log.info("Dynamic id recovery: %d/70 positional matches", sum(r["positional_match"] for r in rec_rows))

    st_ids, st_diag = stc.recover_static_train_ids()  # raises on failure (hard stop)
    rec_rows.append({"group": "static_train", "method": "exact fingerprint vs 70% intermediate", **st_diag})
    file_ids[("static_train", stc.STATIC_TRAIN_FILENAME)] = st_ids
    log.info("Static train fingerprint: %s", st_diag)

    for k in range(stc.N_WINDOWS):
        same = ident[(ident.check == "static_test_k == dynamic_test_k") & (ident.k == k)].identical.iloc[0]
        if not same:
            hard_stops.append(f"static test_{k} not byte-identical to dynamic test_{k}")
        file_ids[("static_test", f"test_{k}.csv")] = file_ids[("dynamic", f"test_{k}.csv")]
    rec_rows.append({"group": "static_test", "method": "byte-identical to dynamic test_k -> same ids",
                     "file": "test_0..34", "positional_match": bool(ident[ident.check == "static_test_k == dynamic_test_k"].identical.all())})

    # Validation files: ids from the byte-identical dynamic test file if any, else fingerprint.
    fp_rows = []
    for g in ("xgb_validation", "mlp_validation"):
        folder = stc.XGB_DATA_DIR if g == "xgb_validation" else stc.MLP_HANDOFF_DATA_DIR
        for r in twins[twins.group == g].itertuples():
            test_twins = [t for t in r.byte_identical_to.split(";") if t.startswith("dynamic_test/")]
            if test_twins:
                twin_name = test_twins[0].split("/")[1]
                file_ids[(g, r.name)] = file_ids[("dynamic", twin_name)]
                rec_rows.append({"group": g, "file": r.name, "method": f"byte-identical to dynamic {twin_name}", "positional_match": True})
            else:
                ids, diag = locate_by_fingerprint(folder / r.name, full_feat)
                fp_rows.append({"group": g, **diag})
                rec_rows.append({"group": g, "file": r.name, "method": "exact fingerprint vs full 70%+30%",
                                 "positional_match": bool(diag.get("located"))})
                if ids is not None:
                    file_ids[(g, r.name)] = ids
    pd.DataFrame(rec_rows).to_csv(OUT / "id_recovery_check.csv", index=False)
    pd.DataFrame(fp_rows).to_csv(OUT / "validation_fingerprint_location.csv", index=False)
    log.info("Validation fingerprint location:\n%s", pd.DataFrame(fp_rows).to_string(index=False))

    # ---- Item 5: join check --------------------------------------------------
    clean["maturity_m"] = clean["issue_m"] + clean["term_months"]  # contractual maturity month
    clean_idx = clean.set_index("id")
    join_rows = []
    for (g, name), ids in file_ids.items():
        m = ids.merge(clean[["id", "issue_d", "term_months", "last_pymnt_m"]], on="id", how="left",
                      suffixes=("", "_clean"), indicator=True)
        join_rows.append({
            "group": g, "file": name, "rows": len(ids),
            "n_duplicated_ids_in_file": int(ids["id"].duplicated().sum()),
            "n_unmatched": int((m["_merge"] != "both").sum()),
            "n_rows_after_join": len(m),  # > rows would mean an id matched >1 clean record
            "n_issue_d_disagree": int((m["issue_d"] != m["issue_d_clean"]).sum()),
            "n_missing_term": int(m["term_months"].isna().sum()),
            "n_missing_last_pymnt_d": int(m["last_pymnt_m"].isna().sum()),
        })
    # loan_status agreement for the full population (0/1 in intermediate vs string in clean)
    full = stc.load_full_ids()
    fj = full.merge(clean[["id", "loan_status", "issue_d"]], on="id", how="left", suffixes=("", "_clean"), indicator=True)
    status_map = {"Charged Off": 1, "Fully Paid": 0}
    join_rows.append({
        "group": "full", "file": "70% + 30% intermediate", "rows": len(full),
        "n_duplicated_ids_in_file": int(full["id"].duplicated().sum()),
        "n_unmatched": int((fj["_merge"] != "both").sum()), "n_rows_after_join": len(fj),
        "n_issue_d_disagree": int((fj["issue_d"] != fj["issue_d_clean"]).sum()),
        "n_loan_status_disagree": int((fj["loan_status"] != fj["loan_status_clean"].map(status_map)).sum()),
    })
    join = pd.DataFrame(join_rows)
    join.to_csv(OUT / "join_check.csv", index=False)
    if join["n_unmatched"].sum() > 0 or (join["n_rows_after_join"] != join["rows"]).any():
        hard_stops.append("join check: unmatched or duplicated ids (see join_check.csv)")
    if join["n_issue_d_disagree"].sum() > 0:
        hard_stops.append("join check: issue_d disagrees for some rows (see join_check.csv)")
    log.info("Join check totals: unmatched=%d, issue_d disagreements=%d, rows checked=%d",
             join.n_unmatched.sum(), join.n_issue_d_disagree.sum(), join.rows.sum())

    # ---- Item 6: term shares, missing payment, payment after maturity -------
    pops = {
        "full": full["id"],
        "static_train": file_ids[("static_train", stc.STATIC_TRAIN_FILENAME)]["id"],
        "static_test": pd.concat([file_ids[("static_test", f"test_{k}.csv")]["id"] for k in range(stc.N_WINDOWS)]),
        "dynamic": pd.concat([file_ids[("dynamic", f"{n}.csv")]["id"] for n in stc.window_file_names()]).drop_duplicates(),
    }
    t_rows = []
    for pop, ids in pops.items():
        sub = clean_idx.loc[ids.values]
        is_def = sub["loan_status"] == "Charged Off"
        after_mat = sub["last_pymnt_m"].notna() & (sub["last_pymnt_m"] > sub["maturity_m"])
        t_rows.append({
            "population": pop, "n_loans": len(sub), "n_defaults": int(is_def.sum()),
            "n_term_36": int((sub.term_months == 36).sum()), "n_term_60": int((sub.term_months == 60).sum()),
            "share_term_36": (sub.term_months == 36).mean(), "share_term_60": (sub.term_months == 60).mean(),
            "n_defaults_no_last_pymnt_d": int((is_def & sub.last_pymnt_m.isna()).sum()),
            "n_fully_paid_no_last_pymnt_d": int((~is_def & sub.last_pymnt_m.isna()).sum()),
            "n_defaults_last_pymnt_after_maturity": int((is_def & after_mat).sum()),
            "n_fully_paid_last_pymnt_after_maturity": int((~is_def & after_mat).sum()),
        })
    terms = pd.DataFrame(t_rows)
    terms.to_csv(OUT / "term_and_payment_checks.csv", index=False)
    log.info("Term / payment checks:\n%s", terms.to_string(index=False))

    # ---- Report --------------------------------------------------------------
    summary["hard_stops"] = hard_stops
    summary["generated"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    (OUT / "part0_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if hard_stops:
        log.error("HARD STOP(S): %s", hard_stops)
        sys.exit(1)
    log.info("Part 0 passed all hard gates.")


if __name__ == "__main__":
    main()
