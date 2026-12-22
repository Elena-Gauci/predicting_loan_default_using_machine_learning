"""
Recompute AUROC/accuracy/precision/recall/F1/confusion-matrix for the completed
dynamic LR/RF and MLP runs, straight from raw per-window prediction files, and
compare against Bernard Mizzi (2022) Table 4.11 (LR/RF) and Table 4.12 (MLP).

Nothing here trusts a previously-stored aggregate metric (e.g. the per-window
numbers already sitting in hyperparameters.csv or in the dynamic results/*.csv
logs) -- every AUROC/accuracy/etc. below is computed fresh from the raw
prediction files. The one exception is the drift check at the very end, which
deliberately compares against this script's *own* previous output (if any)
so you get a warning if a re-run changes the answer.

Run from anywhere -- all paths are resolved relative to this file's location
(the repo root), not the current working directory.
"""

import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# ---------------------------------------------------------------------------
# Paths (all relative to the repo root, i.e. the folder this script lives in)
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

LR_RF_PRED_DIR = os.path.join(
    REPO_ROOT,
    "dynamic_and_static", "LR_RF_classification_scripts",
    "classification_scripts", "dynamic", "predictions",
)

MLP_HYPERPARAMS_CSV = os.path.join(
    REPO_ROOT,
    "dynamic_and_static", "ANN_classification_scripts",
    "p2p-mlp-handoff", "p2p-mlp-handoff", "mlp",
    "hyperparameters_and_final_results", "hyperparameters.csv",
)

MLP_PRED_DIR = os.path.join(
    REPO_ROOT,
    "dynamic_and_static", "ANN_classification_scripts",
    "p2p-mlp-handoff", "p2p-mlp-handoff", "mlp", "final_test_predictions",
)

OUTPUT_DIR = os.path.join(REPO_ROOT, "dissertation", "results", "replication_results")
COMPARISON_CSV = os.path.join(OUTPUT_DIR, "table_4_11_4_12_comparison.csv")
INCOMPLETE_CSV = os.path.join(OUTPUT_DIR, "table_4_11_4_12_incomplete_configs.csv")

N_WINDOWS = 35
DRIFT_THRESHOLD = 0.005

# ---------------------------------------------------------------------------
# Bernard Table 4.11 targets (dynamic LR/RF).
# Keys use the short classifier code ("LR"/"RF") and the sampling suffix
# exactly as it appears in the prediction filenames ("baseline" == his "NA").
# ---------------------------------------------------------------------------
BERNARD_TABLE_4_11 = {
    ("LR", "baseline"): dict(auroc=0.73, tp=7674, fp=5965, tn=126519, fn=33342),
    ("LR", "RU"):       dict(auroc=0.72, tp=24624, fp=38083, tn=94401, fn=16392),
    ("LR", "SM"):       dict(auroc=0.72, tp=25228, fp=40319, tn=92165, fn=15788),
    ("LR", "SM_BL_1"):  dict(auroc=0.72, tp=25110, fp=39521, tn=92963, fn=15906),
    ("LR", "SM_BL_2"):  dict(auroc=0.72, tp=26164, fp=42164, tn=90320, fn=14852),
    ("LR", "RO"):       dict(auroc=0.72, tp=25589, fp=40440, tn=92044, fn=15427),
    ("RF", "baseline"): dict(auroc=0.73, tp=3005,  fp=1884,  tn=130600, fn=38011),
    ("RF", "RU"):       dict(auroc=0.72, tp=26629, fp=43308, tn=89176, fn=14387),
    ("RF", "SM"):       dict(auroc=0.72, tp=11365, fp=11197, tn=121287, fn=29651),
    ("RF", "SM_BL_1"):  dict(auroc=0.72, tp=11135, fp=10971, tn=121513, fn=29881),
    ("RF", "SM_BL_2"):  dict(auroc=0.72, tp=11050, fp=11082, tn=121402, fn=29966),
    ("RF", "RO"):       dict(auroc=0.72, tp=22788, fp=33125, tn=99359, fn=18228),
}

# Maps the classifier name as it appears in the prediction filenames to the
# short code used above and in the output "model" column.
CLASSIFIER_SHORT_NAME = {
    "Logistic Regression": "LR",
    "Random Forest": "RF",
}

SAMPLING_SUFFIXES = ["baseline", "RO", "RU", "SM", "SM_BL_1", "SM_BL_2"]

# Columns that identify one MLP hyperparameter configuration. 280 model_no
# rows collapse into 8 distinct configs when grouped on this full tuple --
# grouping on architecture (layer_1/layer_2) alone would wrongly merge
# configs that share architecture but differ in batch_size/learning_rate.
MLP_GROUP_COLS = [
    "layer_1", "layer_2", "epochs", "batch_size",
    "dropout_1", "dropout_2", "learning_rate",
]


def compute_metrics(y_true, y_prob):
    """Recompute AUROC (on probabilities) plus accuracy/precision/recall/F1/
    confusion matrix at a 0.5 threshold, all from raw concatenated arrays.

    y_prob must be predicted probabilities, never predicted class labels --
    using labels for AUROC silently degrades it to a 3-point curve, which is
    exactly Ferreira's original mistake that Bernard corrected (see CONTEXT.md).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    auroc = roc_auc_score(y_true, y_prob)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # confusion_matrix with explicit labels=[0, 1] guarantees a full 2x2
    # matrix (and a fixed TN/FP/FN/TP unpacking order) even if one class is
    # entirely absent from a window's predictions.
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return dict(
        auroc=auroc, accuracy=accuracy, precision=precision, recall=recall,
        f1=f1, tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
    )


def collect_lr_rf_configs():
    """Walk all 12 LR/RF classifier x sampling-suffix configs, concatenate
    their 35 window prediction files, and recompute metrics.

    Returns (rows, incomplete_rows) -- rows for configs with all 35 windows
    present and loadable, incomplete_rows for anything missing (never a
    partial aggregate of what happens to exist).
    """
    rows = []
    incomplete_rows = []

    for classifier_name, classifier_short in CLASSIFIER_SHORT_NAME.items():
        for suffix in SAMPLING_SUFFIXES:
            frames = []
            missing_windows = []

            for window in range(N_WINDOWS):
                filename = (
                    f"train_{window}_test_{window}_{classifier_name}_{suffix}_predictions.csv"
                )
                path = os.path.join(LR_RF_PRED_DIR, filename)
                if not os.path.exists(path):
                    missing_windows.append(window)
                    continue
                try:
                    frames.append(pd.read_csv(path))
                except Exception:
                    # File exists but failed to load (corrupt/truncated) --
                    # treat exactly like a missing window.
                    missing_windows.append(window)

            if missing_windows:
                incomplete_rows.append(dict(
                    source_table="4.11",
                    model=classifier_short,
                    sampling_or_architecture=suffix,
                    missing_windows=";".join(str(w) for w in missing_windows),
                ))
                continue

            # Concatenate raw y_true/pred_prob across all 35 windows -- this
            # is the "concatenated across all windows" AUROC standard from
            # CONTEXT.md, not a per-window average.
            combined = pd.concat(frames, ignore_index=True)
            metrics = compute_metrics(combined["test"], combined["pred_prob"])

            target = BERNARD_TABLE_4_11.get((classifier_short, suffix))
            target_auroc = target["auroc"] if target else None
            auroc_delta = (
                metrics["auroc"] - target_auroc if target_auroc is not None else None
            )

            rows.append(dict(
                source_table="4.11",
                model=classifier_short,
                sampling_or_architecture=suffix,
                hyperparameters_summary="",
                recomputed_auroc=metrics["auroc"],
                accuracy=metrics["accuracy"],
                precision=metrics["precision"],
                recall=metrics["recall"],
                f1=metrics["f1"],
                tp=metrics["tp"],
                fp=metrics["fp"],
                tn=metrics["tn"],
                fn=metrics["fn"],
                bernard_target_auroc=target_auroc,
                auroc_delta=auroc_delta,
                n_windows_used=len(frames),
                complete_flag=True,
            ))

    return rows, incomplete_rows


def collect_mlp_configs():
    """Group the 280 hyperparameters.csv rows into 8 distinct hyperparameter
    configs (35 windows each), verify completeness, then recompute metrics
    from the concatenated raw prediction files.

    Completion signal: `run` is NOT used -- per train_mlp.py it is False for
    both "never scheduled" and "completed" rows, so it can't distinguish
    them. Instead a window counts as complete only if BOTH:
      (a) best_auc_roc_prob is non-null in hyperparameters.csv, and
      (b) the matching model_{model_no}_final_predictions.csv exists and loads.
    """
    hyperparams = pd.read_csv(MLP_HYPERPARAMS_CSV)

    rows = []
    incomplete_rows = []

    for group_key, group_df in hyperparams.groupby(MLP_GROUP_COLS, dropna=False):
        layer_1, layer_2, epochs, batch_size, dropout_1, dropout_2, learning_rate = group_key

        hp_summary = (
            f"layer_1={layer_1},layer_2={layer_2},epochs={epochs},"
            f"batch_size={batch_size},dropout_1={dropout_1},"
            f"dropout_2={dropout_2},learning_rate={learning_rate}"
        )

        frames = []
        missing_windows = []

        for _, row in group_df.iterrows():
            # test_data looks like "test_7" -- pull the window number back out
            # so missing windows are reported as 0..34, not as model_no.
            window_match = re.search(r"(\d+)$", str(row["test_data"]))
            window = int(window_match.group(1))
            model_no = row["model_no"]

            if pd.isna(row["best_auc_roc_prob"]):
                missing_windows.append(window)
                continue

            pred_path = os.path.join(
                MLP_PRED_DIR, f"model_{model_no}_final_predictions.csv"
            )
            if not os.path.exists(pred_path):
                missing_windows.append(window)
                continue
            try:
                frames.append(pd.read_csv(pred_path))
            except Exception:
                missing_windows.append(window)

        # A well-formed group has exactly 35 rows in hyperparameters.csv, one
        # per window; each row is either usable (appended to frames) or
        # flagged missing above. If the group itself doesn't have 35 rows,
        # that's a data problem in hyperparameters.csv, not a window-level
        # gap -- report it plainly rather than guessing which windows.
        if len(group_df) != N_WINDOWS:
            incomplete_rows.append(dict(
                source_table="4.12",
                model="MLP",
                sampling_or_architecture=hp_summary,
                missing_windows=(
                    f"hyperparameters.csv has {len(group_df)} rows for this "
                    f"config, expected {N_WINDOWS}"
                ),
            ))
            continue

        if missing_windows:
            incomplete_rows.append(dict(
                source_table="4.12",
                model="MLP",
                sampling_or_architecture=hp_summary,
                missing_windows=";".join(str(w) for w in sorted(set(missing_windows))),
            ))
            continue

        combined = pd.concat(frames, ignore_index=True)
        metrics = compute_metrics(
            combined["y_Actual"], combined["y_Predicted_probability"]
        )

        # Bernard's Table 4.12 / Table C.1 pairing is deliberately left
        # blank here -- see the docstring at the top of this file and the
        # task instructions: matching PDF rows to these 8 configs must be
        # done by hand (or with high-confidence manual verification), not
        # guessed automatically.
        rows.append(dict(
            source_table="4.12",
            model="MLP",
            sampling_or_architecture=hp_summary,
            hyperparameters_summary=hp_summary,
            recomputed_auroc=metrics["auroc"],
            accuracy=metrics["accuracy"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            f1=metrics["f1"],
            tp=metrics["tp"],
            fp=metrics["fp"],
            tn=metrics["tn"],
            fn=metrics["fn"],
            bernard_target_auroc=None,
            auroc_delta=None,
            n_windows_used=len(frames),
            complete_flag=True,
        ))

    return rows, incomplete_rows


def load_previous_comparison():
    """Load this script's own previous output, if any, keyed by
    (source_table, model, sampling_or_architecture) -- used only for the
    re-run drift check in the console summary."""
    if not os.path.exists(COMPARISON_CSV):
        return {}
    previous = pd.read_csv(COMPARISON_CSV)
    return {
        (r["source_table"], r["model"], r["sampling_or_architecture"]): r["recomputed_auroc"]
        for _, r in previous.iterrows()
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    previous_auroc_by_key = load_previous_comparison()

    lr_rf_rows, lr_rf_incomplete = collect_lr_rf_configs()
    mlp_rows, mlp_incomplete = collect_mlp_configs()

    all_rows = lr_rf_rows + mlp_rows
    all_incomplete = lr_rf_incomplete + mlp_incomplete

    comparison_columns = [
        "source_table", "model", "sampling_or_architecture", "hyperparameters_summary",
        "recomputed_auroc", "accuracy", "precision", "recall", "f1",
        "tp", "fp", "tn", "fn",
        "bernard_target_auroc", "auroc_delta", "n_windows_used", "complete_flag",
    ]
    incomplete_columns = ["source_table", "model", "sampling_or_architecture", "missing_windows"]

    pd.DataFrame(all_rows, columns=comparison_columns).to_csv(COMPARISON_CSV, index=False)
    pd.DataFrame(all_incomplete, columns=incomplete_columns).to_csv(INCOMPLETE_CSV, index=False)

    # --- Console summary -----------------------------------------------
    print("=" * 70)
    print("Table 4.11 (LR/RF) -- complete vs incomplete configs (of 12)")
    print("=" * 70)
    print(f"Complete:   {len(lr_rf_rows)}/12")
    print(f"Incomplete: {len(lr_rf_incomplete)}/12")
    for r in lr_rf_incomplete:
        print(f"  - {r['model']} {r['sampling_or_architecture']}: missing windows {r['missing_windows']}")

    print()
    print("=" * 70)
    print("Table 4.12 (MLP) -- complete vs incomplete configs (of 8)")
    print("=" * 70)
    print(f"Complete:   {len(mlp_rows)}/8")
    print(f"Incomplete: {len(mlp_incomplete)}/8")
    for r in mlp_incomplete:
        print(f"  - {r['sampling_or_architecture']}: missing windows {r['missing_windows']}")

    print()
    print("=" * 70)
    print(f"Drift check vs this script's previous output (threshold {DRIFT_THRESHOLD})")
    print("=" * 70)
    drift_found = False
    for row in all_rows:
        key = (row["source_table"], row["model"], row["sampling_or_architecture"])
        prev_auroc = previous_auroc_by_key.get(key)
        if prev_auroc is not None and abs(row["recomputed_auroc"] - prev_auroc) > DRIFT_THRESHOLD:
            drift_found = True
            print(
                f"  - {row['model']} {row['sampling_or_architecture']}: "
                f"previous={prev_auroc:.4f} now={row['recomputed_auroc']:.4f} "
                f"(delta={row['recomputed_auroc'] - prev_auroc:+.4f})"
            )
    if not drift_found:
        print("  (none -- either no previous run to compare, or nothing moved)")

    print()
    print(f"Wrote: {COMPARISON_CSV}")
    print(f"Wrote: {INCOMPLETE_CSV}")


if __name__ == "__main__":
    main()
