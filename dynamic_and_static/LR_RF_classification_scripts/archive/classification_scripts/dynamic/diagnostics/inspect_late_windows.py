"""
inspect_late_windows.py

Windows 33 and 34 consistently underperform for LR+SMOTE-family techniques
(confirmed via find_bad_window.py). Window 34 is short (3500 vs 5000 rows)
which is expected/structural, but window 33 is a FULL window and still
underperforms -- ruling out "small sample = noisy AUROC" as the sole cause.

HYPOTHESIS: right-censoring. Windows 33-34 sit at the chronological tail of
the dataset (loans sorted by issue_d). Loans issued near the end of the
observation period haven't had enough time to default yet, so the recorded
"default" label in the data may under-represent the TRUE eventual default
rate for these loans -- not because the loans are better, but because not
enough time has passed to observe the outcome. This is the exact concern
Bellotti and Crook [1] raise about needing survival-analysis approaches
when time-to-event matters, rather than static classification.

If this hypothesis is right, the training data for windows 33-34 should
show a LOWER default rate than earlier windows -- not because underwriting
improved, but because outcomes are still pending. SMOTE would be starved
of genuine minority examples to interpolate from in exactly these windows,
which would explain why LR+SMOTE specifically (not baseline/RU/RO, not RF)
is the technique that visibly degrades here.

WHAT THIS SCRIPT DOES
----------------------
Loads the TRAINING data (not predictions) for windows 33, 34, and one
mid-sequence comparison window (default: window 15), and reports:
  - row count
  - class balance (% default vs % fully paid)
  - issue_d date range, if that column survived into the windowed CSV
    (it may have been dropped after windows were constructed, in which
    case this script will say so and skip that part -- not an error)

References
----------
[1] T. Bellotti and J. Crook, "Credit scoring with macroeconomic variables
    using survival analysis," J. Oper. Res. Soc., vol. 60, no. 12,
    pp. 1699-1707, 2009.
"""

import os
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG - edit to match your actual training data file naming/location.
# Per CONTEXT.md Section 5, these should live under:
#   dynamic_and_static/data/train_{n}.csv
# but confirm the exact filename pattern against what's actually there --
# I'm inferring this from the repo structure notes, not direct observation.
# ---------------------------------------------------------------------------
DATA_DIR = "../../../data"          # <-- edit: relative path from dynamic/ folder to data/
TRAIN_FILE_PATTERN = "train_{n}.csv"  # <-- edit if actual filenames differ

COMPARISON_WINDOW = 15   # a mid-sequence window as a baseline for comparison
LATE_WINDOWS = [33, 34]

TARGET_COL = "target"    # <-- VERIFY: edit to match your actual target column name
ISSUE_DATE_COL = "issue_d"  # <-- VERIFY: may not exist post-windowing/encoding


def load_window_train(window_n):
    path = os.path.join(DATA_DIR, TRAIN_FILE_PATTERN.format(n=window_n))
    if not os.path.exists(path):
        print(f"  WARNING: {path} not found. Edit DATA_DIR / TRAIN_FILE_PATTERN "
              f"at the top of this script to match your actual file layout.")
        return None
    return pd.read_csv(path)


def report_window(window_n, df):
    print(f"\n--- Window {window_n} (training set) ---")
    print(f"  Rows: {len(df)}")

    if TARGET_COL not in df.columns:
        print(f"  WARNING: target column '{TARGET_COL}' not found. "
              f"Actual columns include: {list(df.columns)[:15]}...")
        return None

    n_default = int((df[TARGET_COL] == 1).sum())
    n_paid = int((df[TARGET_COL] == 0).sum())
    pct_default = 100 * n_default / len(df)
    print(f"  Defaults:    {n_default:6d} ({pct_default:.2f}%)")
    print(f"  Fully paid:  {n_paid:6d} ({100 - pct_default:.2f}%)")

    if ISSUE_DATE_COL in df.columns:
        dates = pd.to_datetime(df[ISSUE_DATE_COL], errors="coerce")
        print(f"  issue_d range: {dates.min()} to {dates.max()}")
    else:
        print(f"  (issue_d column not present in this windowed file -- "
              f"likely dropped after window construction, not an error)")

    return pct_default


if __name__ == "__main__":
    print(f"Comparing training-set class balance: window {COMPARISON_WINDOW} "
          f"(mid-sequence) vs windows {LATE_WINDOWS} (late/tail)\n")

    baseline_df = load_window_train(COMPARISON_WINDOW)
    late_pcts = {}
    baseline_pct = None

    if baseline_df is not None:
        baseline_pct = report_window(COMPARISON_WINDOW, baseline_df)

    for w in LATE_WINDOWS:
        df = load_window_train(w)
        if df is not None:
            late_pcts[w] = report_window(w, df)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if baseline_pct is not None:
        for w, pct in late_pcts.items():
            if pct is not None:
                diff = pct - baseline_pct
                print(f"  Window {w} default rate: {pct:.2f}% "
                      f"(window {COMPARISON_WINDOW}: {baseline_pct:.2f}%, "
                      f"diff: {diff:+.2f} pp)")
                if diff < -2:
                    print(f"    -> Meaningfully LOWER default rate. Consistent "
                          f"with the right-censoring hypothesis: outcomes for "
                          f"recently-issued loans may not have had time to "
                          f"resolve to 'default' yet.")
                elif abs(diff) <= 2:
                    print(f"    -> Similar default rate to the comparison window. "
                          f"Censoring may not be the (main) explanation here -- "
                          f"consider checking feature distributions instead "
                          f"(e.g. int_rate, revol_util ranges) for window {w}.")
    else:
        print("  Could not compute (baseline window failed to load -- "
              "fix DATA_DIR/TRAIN_FILE_PATTERN above and re-run).")