# MLP extension — Steps 1–4b (imbalance handling, Optuna tuning, national/state MEVs, state covariates)

> **Reported results:** the dissertation uses the `gpu2026` runs. Their metrics and selected hyperparameters are in
> [`mlp_experiments_gpu2026/`](mlp_experiments_gpu2026/README.md). The files in `mlp_experiments/` come from earlier runs
> and are historical.

Extends the dynamic 2-layer Keras MLP replication of Mizzi (2022). Each step
changes exactly one thing, so any AUROC or recall change can be traced to one
cause. Steps 3, 4a and 4b all build on **Step 2**, not on each other:

| Step | Script | What changes vs. Step 2 (Step 1 vs. Bernard) | Inputs |
|---|---|---|---|
| 1 | `run_step1_sampling.py` | Bernard's fixed MLP (120/60, lr 0.001, batch 32, patience 20) **+ class-imbalance handling** | 133 |
| 2 | `run_step2_optuna.py` | **+ Optuna-tuned** architecture and sampling parameters (one study per arm on window 0, winner applied unchanged to all 35 windows) | 133 |
| 3 | `run_step3_national_mev.py` | **+ national MEVs**: `national_ur_diff_lag1` (UNRATE), `national_hpi_pct_pub` (CSUSHPISA) | 135 |
| 4a | `run_step4a_state_mev.py` | **+ state MEVs** `state_ur_diff_lag1`, `state_sthpi_pct_pub`, **50 addr_state dummies kept** | 135 |
| 4b | `run_step4b_state_covariates.py` | **50 addr_state dummies replaced** by 6 continuous state covariates: the 2 state MEVs + log population, log median household income, Republican vote share, share believing in God | 89 |

Every step from 2 on runs a fresh Optuna study per arm (same search space,
same 30 trials, same window 0), because new inputs can change which
architecture works best.

- **3 vs. 4a:** is the macro signal worth more at state level than nationally?
- **4a vs. 2:** does time-varying state economic data help *on top of* the dummies?
- **4b vs. 2 and 4b vs. 4a:** do a few continuous state descriptors (which let
  similar states share information) beat 50 sparse per-state indicators?

Arms (every step): `baseline, RU, RO, SM, SM_BL_1, SM_BL_2, class_weight`.

## RQ3 steps (2026-12-08): what the thesis reports

The thesis reports Steps 1, 2 and three new steps that use **exactly the same inputs as the
dynamic LR/RF runs** (tested in `experiments/tests/test_mlp_rq3_inputs.py`), so H3.1 and H3.2
compare LR, RF and the MLP on identical data. The older Steps 3 and 4a (two variables, older
timing) are kept for reproduction only; Step 4b is dropped (no LR/RF equivalent).

| Step | Script | Added to Step 2 | Inputs |
|---|---|---|---|
| 3pub | `run_step3_national_mev_pub.py` | the 13 national MEVs, publication timing (H3.1) | 146 |
| 4apub | `run_step4a_state_mev_pub.py` | the five state MEVs of the loan's own state, dummies kept (H3.2) | 138 |
| 4aplacebo | `run_step4a_state_mev_placebo_pub.py` | the five state MEVs permuted across the 51 areas, one permutation per issue month, seed 935 (H3.2 placebo) | 138 |

- Default arms: the six LR/RF samplers (`baseline, RU, RO, SM, SM_BL_1, SM_BL_2`).
- Inputs: `python prepare_shared_mev_inputs.py` copies the repo's shared tables into `inputs/`
  (`national_mev_pub_by_issue_month.csv`, `state_mev_pub_by_issue_month.csv`, with SHA-256 in
  `MANIFEST_shared_mev.json`). The state lookup and placebo come from
  `experiments/common/state_mev.py`, so these steps need the full repository clone.
- Missing months or states are an error (the older merges filled them with 0).
- Run on the GPU VM with `--tag gpu2026`, together with reruns of Step 1 and Step 2, into
  `mlp_experiments_gpu2026/` (`VM_RUN_MLP.md` at the repo root; despite the tag name the VM is a CPU VM, GPUs were out of stock), so the reference and the MEV
  steps share one machine. `--tag` leaves the October configuration (no tag) unchanged; see
  "Rerun tags" below and `CONTEXT.md` Section 21.

## 1. Folder contents

```
mlp_extension/
├── README.md, requirements-mlp-vm.txt
├── run_step1_sampling.py, run_step2_optuna.py, run_step3_national_mev.py,
│   run_step4a_state_mev.py, run_step4b_state_covariates.py
├── summarize_all_runs.py
├── prepare_state_mev_inputs.py        # already run -> inputs/issue_d/, state MEV table
├── prepare_national_mev_inputs.py     # already run -> national MEV table
├── prepare_state_covariate_inputs.py  # already run -> Step 4b covariate table
├── mlp_pipeline/                      # shared code (see mlp_pipeline/__init__.py)
├── inputs/                            # all precomputed inputs for Steps 3-4b
└── data/                              # the 105 window CSVs
```

The three `prepare_*` scripts need network access (FRED, Harvard Dataverse)
and have already been run. **The GPU machine only needs `inputs/`; don't
re-run them there.**

## 2. Setup

1. **Environment:** TensorFlow ≥ 2.11 has **no GPU support on native
   Windows**, so use Linux, or WSL2 on Windows. Python 3.11 is recommended:
   ```bash
   python -m venv venv && source venv/bin/activate
   pip install -r requirements-mlp-vm.txt
   python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
   ```
   Every log also records the TF version and whether a GPU was found.

## 3. Running (from inside `mlp_extension/`)

Run a smoke test first. It uses windows 0–1 only (and 2 Optuna trials for
Steps 2–4b) and writes to `mlp_experiments/_smoke/`, kept separate from the
real results:
```bash
python run_step1_sampling.py          --smoke-test
python run_step2_optuna.py            --smoke-test
python run_step3_national_mev.py      --smoke-test
python run_step4a_state_mev.py        --smoke-test
python run_step4b_state_covariates.py --smoke-test
python summarize_all_runs.py          --smoke-test
```
Then the full runs (same commands without `--smoke-test`), then
`python summarize_all_runs.py`.

- **Resume:** if a run stops, re-run the same command. Finished windows
  (those with `final_test_results.csv`) are skipped, and Optuna studies
  continue from their completed trials (SQLite).
- **Subset of arms:** `--arms RU SM`.
- **Less output:** `--no-epoch-artifacts` skips the per-epoch
  predictions, plots and confusion matrices. `--no-checkpoints` skips the
  per-epoch `.keras` model files. Final results are the same either way.
- **Optuna budget (Steps 2–4b):** `--n-trials 20` changes the trial count,
  and `--batch-sizes 32 64 128` drops batch size 1, which is ~32× slower per
  epoch than 32. With the fixed sampler seed, the **first** trial of the RU,
  RO and class_weight studies draws batch size 1.
- If one arm fails, its traceback goes to that arm's log, the remaining
  arms still run, and the script exits non-zero at the end.
- **Rerun tags (2026-12-09):** `--tag gpu2026` (Steps 1, 2, 3pub, 4apub, 4aplacebo) writes
  results, Optuna DBs, logs and the summary under `mlp_experiments_gpu2026/`, names the studies
  `step<k>_gpu2026_<arm>` and searches batch sizes 32 64 128 (Step 1 keeps its fixed 32). It
  refuses to write into `mlp_experiments/`. `run_gpu2026_loop.py` runs all 32 tagged runs;
  `time_one_fit.py` times one fit; `summarize_all_runs.py --tag gpu2026` summarises them.
- **Run record:** every arm folder gets `run_manifest.json` (host, GPU, TF, Keras, CUDA/cuDNN,
  numpy, pandas, scikit-learn, optuna; one entry per start/resume), and the Optuna JSON has the
  same record under `"environment"`.

## 4. Where the extra features come from (Steps 3–4b)

The rule for every variable: a loan issued in month *M* only sees values
that were **published** by *M*. The loans run from 2015-01 to 2016-12.

| Column | Source | When a loan in month *M* can use it |
|---|---|---|
| `national_ur_diff_lag1` | FRED `UNRATE`, month-on-month change | value for *M*−1 (released in *M*) |
| `national_hpi_pct_pub` | FRED `CSUSHPISA`, m/m % change | month *M*−2 (released in *M*; lag re-measured from ALFRED on every prep run) |
| `state_ur_diff_lag1` | FRED `{ST}UR`, change | value for *M*−1 |
| `state_sthpi_pct_pub` | FRED `{ST}STHPI`, q/q % change | latest quarter with quarter end + 2 months ≤ *M* |
| `log_state_population` | FRED `{ST}POP` (Census, 1 July estimate) | latest year whose first release (ALFRED) is **before** *M* |
| `log_state_median_hh_income` | FRED `MEHOINUS{ST}A646N` (nominal $) | latest year whose first release is before *M* (mid-Sept of Y+1) |
| `state_rep_vote_share` | MIT Election Data and Science Lab, *U.S. President 1976–2024* (doi:10.7910/DVN/42MVDX, CC0) | latest election certified before *M* (usable from the January after). Every loan in this sample uses **2012** |
| `state_believe_in_god_share` | Pew Research Center 2014 Religious Landscape Study, QG1, weighted | the same value for every month (state trait). Published Nov 2015, a documented look-ahead for Jan–Oct 2015 loans |

Values are the current (revised) FRED vintage, and only the timing uses
first-release dates. Full rationale is in `mlp_pipeline/demographic_prep.py`
and `prepare_national_mev_inputs.py`, and provenance is in
`inputs/MANIFEST_*.json`. The Pew microdata is **not** part of this folder:
only its 51-row state aggregate (`inputs/state_religiosity_pew2014.csv`) is.

## 5. Outputs (`mlp_experiments/`)

```
step1_sampling/<arm>/
    run_table.csv                      # one row per window: inputs + results
    window_<n>/                        # same artifacts as the original script:
        final_test_predictions.csv, final_val_predictions.csv,
        final_test_results.csv, history.csv,
        epoch_metric_results/, epoch_predictions/, epoch_confusion_matrices/,
        epoch_auc_roc_curve_plots/, epoch_my_auc_roc_curves/, epoch_mlp_models/,
        final_history_plots/, final_test_confusion_matrices/, ...
    step1_<arm>_extended_metrics.csv   # AUROC, PR-AUC, Brier, MCC, bal. acc., G-mean,
                                       # P/R/F1 at 0.5 AND at the tuned threshold
    step1_<arm>_pr_curve.png, step1_<arm>_calibration.png
    step1_<arm>_all_test_predictions.csv
step2_optuna/<arm>/, step3_national_mev/<arm>/,
step4a_state_mev/<arm>/, step4b_state_covariates/<arm>/   # as above, plus:
    optuna_study.db, <arm>_optuna_best_params.json, <arm>_optuna_trials.csv
logs/step<k>_<arm>.log                 # k = 1, 2, 3, 4a, 4b
summary/all_runs_summary.csv           # one row per (step, arm) -- the key table
summary/state_features_comparison.csv  # per arm: Step 2 vs 4a vs 4b + deltas
```

All headline metrics are computed on the test predictions **concatenated
across the 35 windows**, not averaged per window. That matches Bernard's
standard. The deltas in `state_features_comparison.csv` are point
estimates. Test them (e.g. DeLong on the concatenated predictions) before
calling a difference an improvement.
