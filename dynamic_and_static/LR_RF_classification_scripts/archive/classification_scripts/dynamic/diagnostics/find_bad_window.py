"""
find_bad_window.py

Static LR+SMOTE replicated Bernard cleanly (delta=0.004), but the dynamic
LR+SMOTE result was off by -0.0142 -- more than 3x the static delta, using
the exact same sampler/solver code. That rules out the sampler/solver
combination itself as the cause (see diagnose_lr_smote_drift.py and
diagnose_lr_convergence_fix_FAST.py results). The remaining candidate is
that a small number of the 35 DYNAMIC windows are behaving badly, and
dragging the concatenated AUROC down disproportionately, while most
windows are fine.

This script does NOT retrain anything. It reuses the raw per-window
prediction files that already exist on disk (confirmed: 35 files per
config, ~5000 rows each) and computes AUROC PER WINDOW instead of
concatenated. This is the fast way to find an outlier, since loading
and scoring 35 small CSVs takes seconds, not hours.

WHAT TO DO WITH THE RESULT
---------------------------
If per-window AUROC is roughly flat across all 35 windows (e.g. all in
the 0.65-0.75 range with no big outliers), the drift is a genuine
distributed effect across many windows, not a single bad window -- in
which case, next step would be checking whether train set class balance
or data quality varies system atically across the window sequence
(e.g. later windows have proportionally fewer/more defaults as Lending
Club's approval standards changed over time).

If a small number of windows have AUROC far below the rest (e.g. one or
two windows near 0.5, or with a suspiciously extreme SMOTE-selected
sampling_strategy), that's your answer -- go inspect THAT window's
training data specifically (class balance, missing values, feature
ranges) rather than treating this as a global sampler/solver problem.
"""

import os
import re
import glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
# CONFIG - matches the actual naming convention confirmed from your
# OneDrive predictions/ folder:
#   train_{n}_test_{n}_Logistic Regression_SM_BL_2_predictions.csv
#   train_{n}_test_{n}_Random Forest_RO_predictions.csv
# i.e. train_{window}_test_{window}_{Classifier Name}_{Technique}_predictions
# Note the technique suffix is OMITTED entirely for baseline (no "_NA").
# ---------------------------------------------------------------------------
PREDICTIONS_DIR = "predictions"    # <-- edit if not running from the dynamic/ folder
N_WINDOWS = 35

# label -> (classifier name as it appears in the filename, technique suffix
# as it appears in the filename, or "" for baseline with no suffix)
CONFIGS = {
    "LR_SM":       ("Logistic Regression", "SM"),
    "LR_SM_BL_1":  ("Logistic Regression", "SM_BL_1"),
    "LR_SM_BL_2":  ("Logistic Regression", "SM_BL_2"),
    "RF_SM":       ("Random Forest", "SM"),   # added for direct LR-vs-RF comparison
    # add more as needed, e.g.:
    # "LR_baseline": ("Logistic Regression", ""),
    # "RF_RO":       ("Random Forest", "RO"),
}

# Column names inside each prediction file - confirmed from actual file:
# columns are: test, pred_labels, pred_prob
# NOTE: we use pred_prob (not pred_labels) because pred_labels is the
# already-thresholded 0/1 prediction -- roc_auc_score needs the raw
# probability, not the binary decision, or the AUROC computed here would
# not match how Bernard's aggregate_auroc.py (or your own) computes it.
TRUE_LABEL_COL = "test"
PRED_PROB_COL = "pred_prob"


def find_window_files(classifier_name, technique_suffix):
    """Locate the 35 per-window prediction files for one classifier+technique
    combo, matching the confirmed naming convention:
        train_{n}_test_{n}_{classifier_name}_{technique_suffix}_predictions*

    Uses a regex (not glob) because the technique suffix is a SUBSTRING
    problem: glob '*_SM_predictions*' would still need to NOT match
    '*_SM_BL_1_predictions*' or '*_SM_BL_2_predictions*'. Matching on the
    exact expected filename structure avoids that ambiguity entirely,
    which a naive glob wildcard would not.
    """
    all_files = glob.glob(os.path.join(PREDICTIONS_DIR, "*"))

    if technique_suffix:
        # e.g. train_12_test_12_Logistic Regression_SM_predictions.csv
        expected_middle = f"_{classifier_name}_{technique_suffix}_predictions"
    else:
        # baseline: no technique suffix at all
        expected_middle = f"_{classifier_name}_predictions"

    pattern = re.compile(
        r"train_(\d+)_test_\d+" + re.escape(expected_middle),
        re.IGNORECASE,
    )

    matched = []
    for f in all_files:
        m = pattern.search(os.path.basename(f))
        if m:
            matched.append((int(m.group(1)), f))

    matched.sort(key=lambda pair: pair[0])  # sort by window number, not filename string
    return [f for _, f in matched]


def per_window_auroc(classifier_name, technique_suffix):
    files = find_window_files(classifier_name, technique_suffix)
    if not files:
        print(f"  WARNING: no files found for '{classifier_name}' / "
              f"'{technique_suffix or '(baseline, no suffix)'}' "
              f"under {PREDICTIONS_DIR}/. Check CONFIGS and PREDICTIONS_DIR.")
        return None
    if len(files) != N_WINDOWS:
        print(f"  NOTE: expected {N_WINDOWS} files, found {len(files)}. "
              f"Proceeding with what's available.")

    results = []
    for f in files:
        df = pd.read_csv(f)
        if TRUE_LABEL_COL not in df.columns or PRED_PROB_COL not in df.columns:
            print(f"  WARNING: {f} missing expected columns "
                  f"({TRUE_LABEL_COL}, {PRED_PROB_COL}). "
                  f"Actual columns found: {list(df.columns)}")
            print("  -> Fix TRUE_LABEL_COL / PRED_PROB_COL at the top of this "
                  "script to match, then re-run.")
            return None
        auroc = roc_auc_score(df[TRUE_LABEL_COL], df[PRED_PROB_COL])
        results.append({"file": os.path.basename(f), "n_rows": len(df), "auroc": auroc})

    return pd.DataFrame(results)


def concatenated_auroc(classifier_name, technique_suffix, exclude_windows=None):
    """Compute Bernard's TRUE concatenated AUROC (all raw predictions
    pooled, scored once) -- optionally excluding specific window numbers.
    This lets us compare LR vs RF on the SAME set of 'clean' windows,
    isolating any classifier-specific gap from the shared windows-33/34
    effect, which per the latest per-window results hits LR and RF
    roughly equally and therefore can't explain why only LR misses
    Bernard's tolerance."""
    exclude_windows = exclude_windows or []
    files = find_window_files(classifier_name, technique_suffix)
    if not files:
        return None

    all_true, all_prob = [], []
    for f in files:
        m = re.search(r"train_(\d+)_test_\d+", os.path.basename(f))
        window_n = int(m.group(1)) if m else None
        if window_n in exclude_windows:
            continue
        df = pd.read_csv(f)
        all_true.append(df[TRUE_LABEL_COL].values)
        all_prob.append(df[PRED_PROB_COL].values)

    if not all_true:
        return None
    y_true = np.concatenate(all_true)
    y_prob = np.concatenate(all_prob)
    return roc_auc_score(y_true, y_prob), len(y_true)


if __name__ == "__main__":
    for label, (classifier_name, technique_suffix) in CONFIGS.items():
        print("=" * 70)
        print(label)
        print("=" * 70)

        window_df = per_window_auroc(classifier_name, technique_suffix)
        if window_df is None or window_df.empty:
            continue

        print(window_df.to_string(index=False))
        print(f"\n  Mean per-window AUROC: {window_df['auroc'].mean():.4f}")
        print(f"  Std dev:               {window_df['auroc'].std():.4f}")
        print(f"  Min:                   {window_df['auroc'].min():.4f} "
              f"({window_df.loc[window_df['auroc'].idxmin(), 'file']})")
        print(f"  Max:                   {window_df['auroc'].max():.4f} "
              f"({window_df.loc[window_df['auroc'].idxmax(), 'file']})")

        # Flag windows more than 2 std devs below the mean as candidate outliers
        threshold = window_df["auroc"].mean() - 2 * window_df["auroc"].std()
        outliers = window_df[window_df["auroc"] < threshold]
        if not outliers.empty:
            print(f"\n  OUTLIER WINDOWS (AUROC < mean - 2*std = {threshold:.4f}):")
            print(outliers.to_string(index=False))
        else:
            print("\n  No windows more than 2 std devs below the mean -- "
                  "drift looks distributed across windows, not concentrated "
                  "in one bad window.")

        # ---------------------------------------------------------------
        # Concatenated (Bernard-style) AUROC: full 35 windows vs. only the
        # 'clean' windows with outliers removed. Comparing this delta
        # across LR and RF configs is what actually isolates a
        # classifier-specific effect from the shared windows-33/34 effect
        # -- per-window numbers alone can look similar between LR and RF
        # even when their AGGREGATE behavior relative to Bernard's target
        # differs, which is the whole point of checking this.
        # ---------------------------------------------------------------
        outlier_windows = []
        for fname in outliers["file"]:
            m = re.search(r"train_(\d+)_test_\d+", fname)
            if m:
                outlier_windows.append(int(m.group(1)))

        full_result = concatenated_auroc(classifier_name, technique_suffix)
        clean_result = concatenated_auroc(
            classifier_name, technique_suffix, exclude_windows=outlier_windows
        )
        if full_result and clean_result:
            full_auroc, full_n = full_result
            clean_auroc, clean_n = clean_result
            print(f"\n  Concatenated AUROC (all 35 windows, n={full_n}):        {full_auroc:.4f}")
            print(f"  Concatenated AUROC (excluding {outlier_windows}, n={clean_n}): {clean_auroc:.4f}")
            print(f"  Effect of removing outlier windows: {clean_auroc - full_auroc:+.4f}")
        print()

    print("""
COMPARING ACROSS CONFIGS
--------------------------
Look at the "Concatenated AUROC (excluding outlier windows)" line for each
config above. If LR's clean-window AUROC is still meaningfully further
from Bernard's target than RF's clean-window AUROC (relative to their
respective Table 4.11 targets), that confirms a SECOND, LR-specific
effect exists independent of the shared windows-33/34 issue -- worth
investigating separately (e.g. re-examine the LR grid search behavior
across the full set of ordinary windows, not just window 0).
""")

    print("""
NOTE: this script assumes your prediction files store raw test/pred_prob
per row (confirmed columns: test, pred_labels, pred_prob). If your actual
column names or file naming pattern differ from what's set at the top of
this script, edit TRUE_LABEL_COL, PRED_PROB_COL, PREDICTIONS_DIR, and
CONFIGS accordingly.
""")