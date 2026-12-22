"""
STEP 2 -- imbalance handling + Optuna-tuned architecture and sampling params.

For each of the 7 arms:
  1. ONE Optuna study (default 30 trials, --n-trials to change) on window 0
     only: fit on train_0, score = validation_0 AUROC from probabilities.
     Searches layer_1 (60-160), layer_2 (30-80, <= layer_1), dropouts
     (0.2-0.6), learning rate (1e-4..3e-3, log), batch size {1,32,64,128},
     plus the arm's sampling parameters:
        RU/RO:        sampling_strategy 0.5-1.0
        SM family:    sampling_strategy 0.5-1.0, k_neighbors 3-10
        class_weight: multiplier 0.5-3.0 on the 'balanced' default-class weight
     Fixed (never tuned): 2 hidden layers, Leaky ReLU 0.1, Adam, sigmoid,
     binary cross-entropy, EarlyStopping patience 20, 300-epoch cap.
  2. The best trial's values are applied UNCHANGED to all 35 windows
     (no per-window re-tuning), using the same window loop as Step 1.

Outputs under mlp_experiments/step2_optuna/<arm>/:
    optuna_study.db                 SQLite study (resumable)
    <arm>_optuna_best_params.json   winning values + search space + versions
    <arm>_optuna_trials.csv         every trial
    run_table.csv, window_<n>/...   the 35-window retrain (as in Step 1)

Resume: re-run the same command. The study continues from its completed
trials; finished windows are skipped.

Examples:
    python run_step2_optuna.py --smoke-test                  # 2 trials, windows 0-1
    python run_step2_optuna.py                               # full: 30 trials x 7 arms
    python run_step2_optuna.py --n-trials 20 --batch-sizes 32 64 128
    python run_step2_optuna.py --tag gpu2026                 # rerun (added 2026-12-09): batch sizes
                                                             # 32 64 128, studies step2_gpu2026_<arm>,
                                                             # under mlp_experiments_gpu2026/
"""

from mlp_pipeline.drivers import run_optuna_step

if __name__ == "__main__":
    run_optuna_step(2, __doc__)
