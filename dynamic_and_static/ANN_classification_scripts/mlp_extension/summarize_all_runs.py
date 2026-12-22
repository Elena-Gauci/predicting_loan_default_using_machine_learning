"""
Cross-run summary: ONE row per (step, arm) -- not per window -- built from
each run's <run>_extended_metrics.csv (concatenated predictions over the
35 windows) plus, for every Optuna step, the Optuna winner.

Sorted by step, then arm in the order the experiments were run
(baseline, RU, RO, SM, SM_BL_1, SM_BL_2, class_weight) -- NOT by AUROC -- so
the table reads in the order the story is told:
    Step 1  isolates imbalance handling,
    Step 2  adds tuning,
    Step 3  adds national MEVs            (to Step 2)
    Step 4a adds state MEVs, dummies kept (to Step 2)
    Step 4b swaps the 50 state dummies for 6 continuous state covariates
            (to Step 2)
Steps are discovered from config.STEP_DIRS, so a new step only needs an
entry there.

A second table answers the state-level research question directly: per arm,
Step 2 vs 4a vs 4b side by side with the AUROC / PR-AUC deltas against
Step 2 (summary/state_features_comparison.csv).

Rows whose run covers fewer than 35 windows (unfinished, or a smoke test)
are kept but flagged complete=False, so a partial number is never mistaken
for a final one.

Outputs: <out-root>/summary/all_runs_summary.csv
         <out-root>/summary/state_features_comparison.csv

Usage:
    python summarize_all_runs.py                 # real runs
    python summarize_all_runs.py --smoke-test    # the _smoke/ tree instead
"""

import argparse
import json
import os

import pandas as pd

from mlp_pipeline.config import (ARMS, N_WINDOWS, OPTUNA_STEPS, RERUN_TAGS, STEP_ORDER,
                                 tag_out_root_name)   # RERUN_TAGS, tag_out_root_name: added 2026-12-09
from mlp_pipeline.drivers import EXT_DIR, STEP_DIRS

# Column order of the summary table. Names on the right are the
# extended-metrics columns written by mlp_pipeline/metrics.py.
COLUMNS = [
    ("step", None), ("arm", None), ("n_windows", "n_windows"), ("complete", None),
    ("auroc_prob", "auroc_prob"),
    ("pr_auc", "pr_auc_average_precision"),
    ("brier_score", "brier_score"),
    ("mcc_at_0.5", "mcc_at_0.5"),
    ("balanced_accuracy_at_0.5", "balanced_accuracy_at_0.5"),
    ("g_mean_at_0.5", "g_mean_at_0.5"),
    ("precision_at_0.5", "precision_at_0.5"),
    ("recall_at_0.5", "recall_at_0.5"),
    ("f1_at_0.5", "f1_at_0.5"),
    ("tp_at_0.5", "tp_at_0.5"), ("fn_at_0.5", "fn_at_0.5"),
    ("tuned_threshold_mean", "tuned_threshold_mean"),
    ("precision_at_tuned", "precision_at_tuned"),
    ("recall_at_tuned", "recall_at_tuned"),
    ("f1_at_tuned", "f1_at_tuned"),
    ("mcc_at_tuned", "mcc_at_tuned"),
    ("balanced_accuracy_at_tuned", "balanced_accuracy_at_tuned"),
    ("g_mean_at_tuned", "g_mean_at_tuned"),
    ("tp_at_tuned", "tp_at_tuned"), ("fn_at_tuned", "fn_at_tuned"),
    ("optuna_best_val_auroc", None), ("optuna_n_trials", None),
    ("winning_hyperparameters_json", None),
]


def collect(root):
    rows = []
    for step, step_dir in STEP_DIRS.items():
        for arm in ARMS:
            arm_dir = os.path.join(root, step_dir, arm)
            metrics_csv = os.path.join(arm_dir, f"step{step}_{arm}_extended_metrics.csv")
            if not os.path.exists(metrics_csv):
                continue
            m = pd.read_csv(metrics_csv).iloc[0].to_dict()
            row = {"step": step, "arm": arm}
            for out_col, src_col in COLUMNS:
                if src_col is not None:
                    row[out_col] = m.get(src_col)
            row["complete"] = int(row.get("n_windows") or 0) == N_WINDOWS

            best_json = os.path.join(arm_dir, f"{arm}_optuna_best_params.json")
            if step in OPTUNA_STEPS and os.path.exists(best_json):
                with open(best_json) as f:
                    best = json.load(f)
                row["optuna_best_val_auroc"] = best["best_value_val_auroc"]
                row["optuna_n_trials"] = best["n_complete_trials"]
                row["winning_hyperparameters_json"] = json.dumps(
                    {"architecture": best["architecture"],
                     "sampling_params": best["sampling_params"]}, sort_keys=True)
            rows.append(row)
    return rows


# Metrics shown in the three-way table; deltas are computed for the first two.
COMPARISON_METRICS = ["auroc_prob", "pr_auc", "brier_score", "recall_at_tuned", "f1_at_tuned"]
COMPARISON_STEPS = ["2", "4a", "4b"]


def write_state_comparison(df, out_dir):
    """
    Per arm: Step 2 (dummies only) vs 4a (dummies + 2 state MEVs) vs 4b
    (6 continuous state covariates, no dummies) -- the direct answer to the
    state-level research question. Deltas are 4a - 2 and 4b - 2 (AUROC,
    PR-AUC), plus 4b - 4a, which isolates "covariates instead of dummies"
    from "state MEVs added" (both 4a and 4b contain the same two state MEVs).

    Point estimates only: a delta of a few thousandths of AUROC on these
    ~170k test loans should be tested (e.g. DeLong on the concatenated
    predictions) before being called an improvement.

    Arms missing one of the three steps are still listed (blank cells), and
    'all_complete' is False unless all three runs cover 35 windows.
    """
    sub = df[df["step"].isin(COMPARISON_STEPS)]
    if sub.empty:
        return None
    wide = sub.pivot(index="arm", columns="step", values=COMPARISON_METRICS + ["complete"])
    out = pd.DataFrame(index=[a for a in ARMS if a in wide.index])
    out.index.name = "arm"
    for m in COMPARISON_METRICS:
        for st in COMPARISON_STEPS:
            out[f"{m}_step{st}"] = wide[(m, st)] if (m, st) in wide.columns else float("nan")
    for m in ("auroc_prob", "pr_auc"):
        out[f"{m}_delta_4a_vs_2"] = out[f"{m}_step4a"] - out[f"{m}_step2"]
        out[f"{m}_delta_4b_vs_2"] = out[f"{m}_step4b"] - out[f"{m}_step2"]
        out[f"{m}_delta_4b_vs_4a"] = out[f"{m}_step4b"] - out[f"{m}_step4a"]
    complete_cols = [("complete", st) for st in COMPARISON_STEPS if ("complete", st) in wide.columns]
    if len(complete_cols) < len(COMPARISON_STEPS):
        out["all_complete"] = False          # at least one step has no runs at all
    else:
        out["all_complete"] = wide[complete_cols].fillna(False).astype(bool).all(axis=1)
    path = os.path.join(out_dir, "state_features_comparison.csv")
    out.to_csv(path)

    show = ["auroc_prob_step2", "auroc_prob_step4a", "auroc_prob_step4b",
            "auroc_prob_delta_4a_vs_2", "auroc_prob_delta_4b_vs_2", "auroc_prob_delta_4b_vs_4a"]
    print("\nState features: Step 2 vs 4a vs 4b (AUROC, concatenated test predictions)")
    with pd.option_context("display.width", 200):
        print(out[show].to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"Written: {path}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default=None,
                    help="tree to summarise (default mlp_experiments/, or mlp_experiments_<tag>/ with --tag)")
    # ADDED 2026-12-09: --tag summarises a tagged rerun and writes its summary under the
    # tag's own out-root (mlp_experiments_<tag>/summary/), never into mlp_experiments/.
    ap.add_argument("--tag", default=None, choices=sorted(RERUN_TAGS),
                    help="summarise the rerun tree mlp_experiments_<tag>/ (config.RERUN_TAGS)")
    ap.add_argument("--smoke-test", action="store_true", help="summarise the _smoke/ tree")
    args = ap.parse_args()

    if args.tag and args.out_root:
        raise SystemExit("Give --tag or --out-root, not both.")
    if args.tag:
        root = os.path.join(EXT_DIR, tag_out_root_name(args.tag))
    else:
        root = os.path.abspath(args.out_root or os.path.join(EXT_DIR, "mlp_experiments"))
    if args.smoke_test:
        root = os.path.join(root, "_smoke")
    rows = collect(root)
    if not rows:
        raise SystemExit(f"No *_extended_metrics.csv found under {root}")

    df = pd.DataFrame(rows).reindex(columns=[c for c, _ in COLUMNS])
    # Story order: step, then the fixed arm order (not alphabetical, not by
    # AUROC). Steps are mixed int/str (3, "4a"), which cannot be sorted
    # directly, so sort by their position in config.STEP_ORDER instead. The
    # step column itself is written as text so "4a" and 3 share one dtype.
    df["_step_order"] = df["step"].map({s: i for i, s in enumerate(STEP_ORDER)})
    df["_arm_order"] = df["arm"].map({a: i for i, a in enumerate(ARMS)})
    df = df.sort_values(["_step_order", "_arm_order"]).drop(columns=["_step_order", "_arm_order"])
    df["step"] = df["step"].astype(str)

    out_dir = os.path.join(root, "summary")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "all_runs_summary.csv")
    df.to_csv(out, index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 12):
        print(df[["step", "arm", "n_windows", "auroc_prob", "pr_auc", "mcc_at_0.5",
                  "recall_at_0.5", "recall_at_tuned", "f1_at_0.5", "f1_at_tuned"]]
              .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    write_state_comparison(df, out_dir)

    incomplete = df[~df["complete"]]
    if len(incomplete):
        print(f"\nNOTE: {len(incomplete)} row(s) cover fewer than {N_WINDOWS} windows "
              "(complete=False) -- not final numbers.")
    print(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
