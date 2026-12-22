"""
STEP 1 -- Bernard's fixed MLP + class-imbalance handling (nothing else changed).

For each arm in [baseline, RU, RO, SM, SM_BL_1, SM_BL_2, class_weight]:
  * architecture fixed at Bernard's confirmed block-7 values
    (120/60, dropout 0.5/0.5, lr 0.001, batch 32, 300 epochs, patience 20);
  * baseline  = no imbalance handling (deliberately re-runs the known
    configuration so a clean "no sampling" row sits in the same output tree);
  * RU / RO / SM / SM_BL_1 / SM_BL_2 = sampling parameters LOCKED to the
    modal grid-search winners of Bernard's dynamic LR/RF runs
    (see STEP1_SAMPLING_PARAMS in mlp_pipeline/config.py) -- not tuned here;
  * class_weight = sklearn 'balanced' weights, recomputed per window.

Loops over all 35 windows, writing to
    mlp_experiments/step1_sampling/<arm>/window_<n>/
with one log per arm in mlp_experiments/logs/step1_<arm>.log.

Resume: a window whose final_test_results.csv exists is skipped, so after
an interruption just run the same command again.

Examples (PowerShell or bash -- same command):
    python run_step1_sampling.py --smoke-test          # windows 0-1, quick check
    python run_step1_sampling.py                       # full run, all 7 arms
    python run_step1_sampling.py --arms RU SM          # a subset of arms
    python run_step1_sampling.py --tag gpu2026         # rerun (added 2026-12-09): same fixed
                                                       # architecture (batch 32), written under
                                                       # mlp_experiments_gpu2026/; October untouched
"""

import json
import os

from mlp_pipeline.config import STEP1_SAMPLING_PARAMS, build_run_table
from mlp_pipeline.drivers import base_parser, resolve, run_arms
from mlp_pipeline.train import run_all_windows


def main():
    args = resolve(base_parser(1, __doc__).parse_args(), step=1)

    def run_one_arm(arm, arm_dir):
        os.makedirs(arm_dir, exist_ok=True)
        run_table = os.path.join(arm_dir, "run_table.csv")
        fresh = build_run_table(arm, seed=args.seed)   # Bernard's architecture + locked params
        if not os.path.exists(run_table):
            fresh.to_csv(run_table, index=False)
        else:
            # Resume safety: refuse to mix windows fitted with different
            # sampling parameters (e.g. if config.py was edited in between).
            import pandas as pd
            old = pd.read_csv(run_table)
            if json.loads(old["sampling_params"].iloc[0]) != STEP1_SAMPLING_PARAMS[arm]:
                raise RuntimeError(f"{run_table} uses different sampling_params than "
                                   "config.STEP1_SAMPLING_PARAMS -- delete the arm folder to restart.")
        run_all_windows(run_table, arm_dir, args.data_dir, run_name=f"step1_{arm}",
                        windows=args.window_list,
                        epoch_artifacts=not args.no_epoch_artifacts,
                        save_checkpoints=not args.no_checkpoints)

    run_arms(args, 1, run_one_arm)


if __name__ == "__main__":
    main()
