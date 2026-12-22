"""
Part 1 -- copy and merge (no original file touched).

For every source modelling file:
  1. copy (never move) it into experiments/Short term analysis/data/{static,dynamic,validation}/
     under the same file name;
  2. verify the copy's sha256 equals the source's BEFORE modifying it;
  3. append, at the END of every row, the columns
        id, issue_d, term_months, purpose,
        post_last_pymnt_d, post_last_pymnt_amnt, post_funded_amnt, post_total_rec_prncp,
        post_recoveries, post_out_prncp, post_total_pymnt, post_raw_loan_status
     id/issue_d come from the Part 0 recovery; everything else is joined on id
     from p2p_lendingclub_clean.csv, except post_raw_loan_status, which is the
     raw LoanStats string (needed for Part 2b's relabelling check).
  4. verify: same row count, and every line of the copy starts with the exact
     bytes of the corresponding source line (so row order and all original
     values are unchanged), and the appended id matches the recovered id.

The columns are appended as TEXT (each source line + "," + new values), not
by re-writing the frame with pandas, so the original feature bytes are
preserved exactly (pandas would re-format floats).

`term_months` and `purpose` are known at origination and are legitimate
features for later experiments; they are NOT in non_feature_cols.py, so any
later experiment that reads these copies gets them in X unless it drops them.
`purpose` is a string column. Every `post_*` column and id/issue_d are
excluded by non_feature_cols.py (see experiments/tests/test_short_term_leakage.py).

Validation files: validation_0..34 and ohe_validation.csv from the
XGBoost/LightGBM data folder (the MLP handoff copies are byte-identical,
Part 0). validation.csv is NOT copied: its pre-OHE schema could only be
matched on 24 of its columns (Part 0), so its ids are not recovered exactly.

Run (PowerShell, OneDrive stopped):
  & C:\\Users\\User\\anaconda3\\envs\\p2p-dissertation\\python.exe "experiments\\Short term analysis\\part1_copy_merge.py"
"""

import logging
import shutil
import sys

import numpy as np
import pandas as pd

import short_term_common as stc
from part0_verify import locate_by_fingerprint

OUT = stc.RESULTS_DIR / "01_copy_merge"
log = logging.getLogger("part1")

# Appended columns, in order. Map: new column name -> column in p2p_lendingclub_clean.csv
# (None = computed / taken from elsewhere).
APPENDED = {
    "id": None,
    "issue_d": None,
    "term_months": None,                   # from clean `term` (' 36 months' -> 36)
    "purpose": "purpose",                  # origination-time, not a post_ column
    "post_last_pymnt_d": "last_pymnt_d",
    "post_last_pymnt_amnt": "last_pymnt_amnt",
    "post_funded_amnt": "funded_amnt",
    "post_total_rec_prncp": "total_rec_prncp",
    "post_recoveries": "recoveries",
    "post_out_prncp": "out_prncp",
    "post_total_pymnt": "total_pymnt",
    "post_raw_loan_status": None,          # raw LoanStats `loan_status` string
}


def setup_logging():
    """Console + file log, overwritten each run."""
    OUT.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(OUT / "part1_copy_merge.log", mode="w", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def csv_field(v):
    """Formats one value for CSV: blank for missing, quoted only if needed."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    s = str(v)
    if any(ch in s for ch in [",", '"', "\n", "\r"]):
        s = '"' + s.replace('"', '""') + '"'
    return s


def build_extra_table():
    """One row per loan id with every appended column except id/issue_d."""
    clean = stc.load_clean_extra()
    extra = pd.DataFrame({"id": clean["id"]})
    extra["term_months"] = stc.term_to_months(clean["term"]).values
    for new, src in APPENDED.items():
        if src is not None:
            extra[new] = clean[src].values
    # Raw status string from the raw LoanStats files (2007-2016 issues).
    raw, _ = stc.load_raw_loanstats(usecols=["id", "issue_d", "loan_status"])
    raw = raw[stc.to_month(raw["issue_d"]).dt.year.between(2007, 2016)]
    if not raw["id"].is_unique:
        raise RuntimeError(f"{raw['id'].duplicated().sum()} duplicated ids in raw LoanStats files")
    extra = extra.merge(raw[["id", "loan_status"]].rename(columns={"loan_status": "post_raw_loan_status"}),
                        on="id", how="left")
    n_no_raw = int(extra["post_raw_loan_status"].isna().sum())
    if n_no_raw:
        raise RuntimeError(f"{n_no_raw} clean-file ids not found in the raw LoanStats files")
    assert extra["id"].is_unique
    return extra.set_index("id")


def collect_sources():
    """List of (subfolder, source path, ids DataFrame[id, issue_d] in file row order)."""
    sources = []
    dyn_ids = {}
    for name in stc.window_file_names():
        ids, diag = stc.recover_dynamic_ids(name)
        assert diag["positional_match"], diag
        dyn_ids[name] = ids
        sources.append(("dynamic", stc.DYNAMIC_DATA_DIR / f"{name}.csv", ids))
    st_ids, _ = stc.recover_static_train_ids()
    sources.append(("static", stc.STATIC_DATA_DIR / stc.STATIC_TRAIN_FILENAME, st_ids))
    for k in range(stc.N_WINDOWS):
        src = stc.STATIC_DATA_DIR / f"test_{k}.csv"
        # Static test_k is byte-identical to dynamic test_k (re-checked here, Part 0 item 1).
        assert stc.sha256(src) == stc.sha256(stc.DYNAMIC_DATA_DIR / f"test_{k}.csv")
        sources.append(("static", src, dyn_ids[f"test_{k}"]))
    # Validation: validation_k (k>=1) is byte-identical to test_{k-1}; others by fingerprint.
    full_feat = None
    for name in [f"validation_{k}.csv" for k in range(stc.N_WINDOWS)] + ["ohe_validation.csv"]:
        src = stc.XGB_DATA_DIR / name
        k = name.removeprefix("validation_").removesuffix(".csv")
        if k.isdigit() and int(k) >= 1:
            assert stc.sha256(src) == stc.sha256(stc.DYNAMIC_DATA_DIR / f"test_{int(k) - 1}.csv")
            ids = dyn_ids[f"test_{int(k) - 1}"]
        else:
            if full_feat is None:
                full_feat = pd.concat([pd.read_csv(stc.INTERMEDIATE_70, low_memory=False).assign(partition="train70"),
                                       pd.read_csv(stc.INTERMEDIATE_30, low_memory=False).assign(partition="test30")],
                                      ignore_index=True)
            ids, diag = locate_by_fingerprint(src, full_feat)
            if ids is None:
                raise RuntimeError(f"Could not locate {name}: {diag}")
            ids["id"] = ids["id"].astype(np.int64)
        sources.append(("validation", src, ids.reset_index(drop=True)))
    return sources


def copy_and_append(sub, src, ids, extra):
    """Copies one file, checks the checksum, appends the columns, verifies. Returns a log dict."""
    dst_dir = stc.ST_DATA_DIR / sub
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    shutil.copy2(src, dst)                         # copy, never move
    sha_src = stc.sha256(src)
    sha_copy = stc.sha256(dst)
    if sha_src != sha_copy:
        raise RuntimeError(f"Checksum mismatch after copy: {dst}")

    header = pd.read_csv(src, nrows=0).columns
    preexisting = [c for c in header if c in APPENDED or c.startswith(("purpose", "term", "post_"))]
    if preexisting:
        raise RuntimeError(f"{src.name} already has columns {preexisting}; refusing to append duplicates")

    # Values to append, in the file's row order.
    vals = ids[["id", "issue_d"]].merge(extra, left_on="id", right_index=True, how="left")
    n_unmatched = int(vals["term_months"].isna().sum())
    if n_unmatched:
        raise RuntimeError(f"{n_unmatched} ids in {src.name} not found in the clean file")
    vals = vals[list(APPENDED)]
    appended_lines = [",".join(csv_field(v) for v in row) for row in vals.itertuples(index=False, name=None)]

    # Rewrite the COPY: each source line + "," + appended values (line ending preserved).
    with open(src, "r", encoding="utf-8", newline="") as fh:
        lines = fh.readlines()
    if len(lines) - 1 != len(ids):
        raise RuntimeError(f"{src.name}: {len(lines) - 1} data lines vs {len(ids)} ids")
    out = []
    for i, line in enumerate(lines):
        body = line.rstrip("\r\n")
        ending = line[len(body):]
        extra_txt = ",".join(APPENDED) if i == 0 else appended_lines[i - 1]
        out.append(body + "," + extra_txt + ending)
    with open(dst, "w", encoding="utf-8", newline="") as fh:
        fh.writelines(out)

    # ---- verification -------------------------------------------------------
    with open(dst, "r", encoding="utf-8", newline="") as fh:
        copy_lines = fh.readlines()
    prefix_ok = len(copy_lines) == len(lines) and all(
        c.startswith(s.rstrip("\r\n") + ",") for c, s in zip(copy_lines, lines))
    copy_df = pd.read_csv(dst, low_memory=False)
    src_df = pd.read_csv(src, low_memory=False)
    same_values = copy_df[list(header)].equals(src_df)
    ids_ok = (copy_df["id"].to_numpy() == ids["id"].to_numpy()).all()
    ok = prefix_ok and same_values and ids_ok and len(copy_df) == len(src_df)
    if not ok:
        raise RuntimeError(f"Verification failed for {dst}")
    return {
        "subfolder": sub, "file": src.name, "source": str(src.relative_to(stc.REPO_ROOT)),
        "rows_source": len(src_df), "rows_copy": len(copy_df),
        "cols_source": src_df.shape[1], "cols_copy": copy_df.shape[1],
        "sha256_source": sha_src, "copy_identical_before_modify": sha_src == sha_copy,
        "original_bytes_preserved_per_line": prefix_ok, "original_values_equal": same_values,
        "row_order_ids_match": bool(ids_ok), "n_unmatched_ids": n_unmatched,
        "n_missing_post_last_pymnt_d": int(copy_df["post_last_pymnt_d"].isna().sum()),
        "sha256_source_after": stc.sha256(src),  # source unchanged
    }


def main():
    setup_logging()
    log.info("Part 1: building appended-column table from p2p_lendingclub_clean.csv + raw LoanStats")
    extra = build_extra_table()
    log.info("Extra table: %d loans", len(extra))
    sources = collect_sources()
    log.info("%d source files to copy", len(sources))
    rows = []
    for sub, src, ids in sources:
        rows.append(copy_and_append(sub, src, ids, extra))
        log.info("OK %s/%s (%d rows)", sub, src.name, rows[-1]["rows_copy"])
    df = pd.DataFrame(rows)
    df["source_unchanged"] = df["sha256_source"] == df["sha256_source_after"]
    df.to_csv(OUT / "copy_merge_log.csv", index=False)
    assert df["source_unchanged"].all()
    log.info("Done: %d files; per folder: %s; all checks passed.", len(df), df.subfolder.value_counts().to_dict())


if __name__ == "__main__":
    main()
