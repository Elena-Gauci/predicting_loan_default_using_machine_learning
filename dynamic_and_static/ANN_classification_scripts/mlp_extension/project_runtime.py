"""
Timing report and projection for the gpu2026 loop (ADDED 2026-12-09; VM_RUN_MLP.md section 4).

Reads ONE finished timing arm (default: Step 2, baseline, under mlp_experiments_gpu2026/):
  * time per Optuna trial   <arm>_optuna_trials.csv, column user_attrs_wall_time_s
  * time per window         window_<k>/final_test_results.csv, column wall_time_s
and projects the 32 runs of run_gpu2026_loop.py from it. Reads files only.

Projection model (a planning figure, not a promise):
  * time of a fit is taken as proportional to the training rows it sees;
  * rows per arm on train_0: baseline / class_weight = all rows; RU keeps the defaults
    and undersamples non-defaults to defaults / s; RO and the SMOTE family oversample
    defaults to s x non-defaults; s = 0.75 for the Optuna arms (middle of the 0.5-1.0
    search range) and 0.8 for Step 1 (its locked value);
  * an Optuna arm = 30 trials + 35 windows; a Step 1 arm = 35 windows only;
  * Step 1 uses batch size 32; its per-window time is scaled by (timing arm's winning
    batch size / 32), i.e. by the number of weight updates per epoch. That is an upper
    estimate: the per-epoch evaluate callback costs the same at any batch size.
Epochs until early stopping differ between arms and steps; that is not modelled.

    python project_runtime.py                       # Step 2 baseline
    python project_runtime.py --step 2 --arm RU
"""

import argparse
import json
import os

import pandas as pd

from mlp_pipeline.config import (ARMS, ARMS_RQ3, N_WINDOWS, STEP1_SAMPLING_PARAMS, STEP_DIRS,
                                 TARGET_COL, tag_out_root_name)
from mlp_pipeline.drivers import EXT_DIR, default_data_dir

TAG = "gpu2026"
N_TRIALS = 30
OPTUNA_MID_STRATEGY = 0.75
LOOP = [("1", ARMS), ("2", ARMS), ("3pub", ARMS_RQ3), ("4apub", ARMS_RQ3), ("4aplacebo", ARMS_RQ3)]


def train_rows(arm, n_pos, n_neg, strategy):
    if arm in ("baseline", "class_weight"):
        return n_pos + n_neg
    if arm == "RU":
        return n_pos + n_pos / strategy
    return n_neg + strategy * n_neg          # RO, SM, SM_BL_1, SM_BL_2


def describe(x):
    return (f"n={len(x)}  mean {x.mean():.0f} s  median {x.median():.0f} s  "
            f"min {x.min():.0f} s  max {x.max():.0f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", default="2")
    ap.add_argument("--arm", default="baseline")
    ap.add_argument("--out-root", default=None,
                    help="tree holding the timing arm (default mlp_experiments_gpu2026/)")
    args = ap.parse_args()
    step = int(args.step) if args.step.isdigit() else args.step

    root = args.out_root or os.path.join(EXT_DIR, tag_out_root_name(TAG))
    arm_dir = os.path.join(root, STEP_DIRS[step], args.arm)
    trials = pd.read_csv(os.path.join(arm_dir, f"{args.arm}_optuna_trials.csv"))
    trials = trials[trials["state"] == "COMPLETE"]
    t_trial = trials["user_attrs_wall_time_s"].astype(float)
    wins = [os.path.join(arm_dir, f"window_{k}", "final_test_results.csv") for k in range(N_WINDOWS)]
    missing = [w for w in wins if not os.path.exists(w)]
    wins = [w for w in wins if os.path.exists(w)]
    if not wins:
        raise SystemExit(f"No finished window under {arm_dir}")
    if missing:
        print(f"WARNING: partial arm ({len(wins)} of {N_WINDOWS} windows); projection uses those only\n")
    t_win = pd.Series([float(pd.read_csv(w)["wall_time_s"].iloc[0]) for w in wins])
    best = json.load(open(os.path.join(arm_dir, f"{args.arm}_optuna_best_params.json")))
    b_best = int(best["architecture"]["batch_size"])
    env = best.get("environment", {})

    y = pd.read_csv(os.path.join(default_data_dir(), "train_0.csv"), usecols=[TARGET_COL])[TARGET_COL]
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    rows_ref = train_rows(args.arm, n_pos, n_neg, OPTUNA_MID_STRATEGY)

    arm_h = (t_trial.sum() + t_win.sum()) / 3600
    print(f"Timing arm: step {step} {args.arm}  ({env.get('machine_type')}, {env.get('cpu_count')} CPUs, "
          f"TF {env.get('tensorflow')}, threads {env.get('thread_env')})")
    print(f"  per trial : {describe(t_trial)}")
    print(f"  per window: {describe(t_win)}   (winning batch size {b_best})")
    print(f"  arm total : {t_trial.sum() / 3600:.2f} h trials + {t_win.sum() / 3600:.2f} h windows "
          f"= {arm_h:.2f} h")
    print(f"  train_0: {n_pos:,} defaults, {n_neg:,} non-defaults\n")

    total = 0.0
    print(f"{'step':<10}{'arm':<14}{'rows':>9}{'hours':>8}")
    for st, arms in LOOP:
        for arm in arms:
            if st == "1":
                s = STEP1_SAMPLING_PARAMS[arm].get("sampling_strategy", 1.0)
                f = train_rows(arm, n_pos, n_neg, s) / rows_ref
                h = N_WINDOWS * t_win.mean() * f * (b_best / 32) / 3600
            else:
                f = train_rows(arm, n_pos, n_neg, OPTUNA_MID_STRATEGY) / rows_ref
                h = (N_TRIALS * t_trial.mean() + N_WINDOWS * t_win.mean()) * f / 3600
            total += h
            print(f"{st:<10}{arm:<14}{f * rows_ref:>9,.0f}{h:>8.1f}")
    print(f"\nProjected total for the 32 runs (sequential): {total:.0f} h = {total / 24:.1f} days")
    print("(rough: time taken as proportional to training rows; epochs to early stopping not modelled)")


if __name__ == "__main__":
    main()
