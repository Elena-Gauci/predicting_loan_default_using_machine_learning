# MLP gpu2026 reruns on the Google Cloud CPU VM `mlp-cpu`

Written 2026-12-09. Decisions and the reason for every deviation: `CONTEXT.md` Section 21.
This guide replaces the GPU part of `VM_RUN_RQ3.md` (the LR/RF CPU part of that guide is unchanged).

| | |
|---|---|
| Runs | 32 = Step 1 (7 arms) + Step 2 (7 arms) + H3.1 `3pub` (6) + H3.2 `4apub` (6) + placebo `4aplacebo` (6) |
| Tag | `--tag gpu2026` on every driver: out-root `mlp_experiments_gpu2026/`, Optuna studies `step<k>_gpu2026_<arm>`, batch sizes 32 64 128. **The name is historical**: GPUs (T4, L4) were out of stock in europe-west1/4/2, so the runs are on CPU |
| Untouched | `mlp_experiments/` (October). Step 1 of the thesis stays the October replication of Mizzi; the rerun Step 1 is used only for the Step 1 vs Step 2 comparison |
| Machine | `mlp-cpu`: c2d-standard-16 (16 vCPUs), europe-west1-b, Ubuntu 22.04, Miniconda env `p2p-mlp` (Python 3.11.7) |
| Software | CPU TensorFlow 2.21.0 (as October), optuna 2.10.1: `requirements-mlp-vm.txt` |
| Loop | `run_gpu2026_loop.py`: times and failures to `~/mlp_gpu_times.log`, model output to `~/mlp_gpu_runs.log` |

PowerShell blocks run on the laptop (repo root, OneDrive stopped); bash blocks run on `mlp-cpu`.

---

## 0. Laptop: tests, push, pack the inputs git does not carry

```powershell
Stop-Process -Name "OneDrive" -Force -ErrorAction SilentlyContinue
cd "C:\Users\User\OneDrive\Lending Club Thesis\p2p-loan-dissertation"
$py = "C:\Users\User\anaconda3\envs\p2p-dissertation\python.exe"

& $py experiments\tests\test_mlp_rerun_config.py     # no batch size 1 in the reruns; October unchanged
& $py experiments\tests\test_mlp_rq3_inputs.py       # MLP RQ3 inputs == LR/RF inputs

# Commit and push the code (git add list from Claude), then:
git push origin mlp-extension

$M = "dynamic_and_static\ANN_classification_scripts\mlp_extension"
$D = "dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic"

# (a) MLP inputs: 105 window CSVs, 105 issue_d files, the two publication-timed MEV tables.
#     (Excludes the seven non-window files in data/, ~180 MB the runs never read.)
tar -czf "$env:TEMP\mlp_inputs.tgz" -C $M --exclude "data/ohe_*" --exclude "data/*_freq.csv" `
    --exclude "data/validation.csv" data inputs/issue_d `
    inputs/national_mev_pub_by_issue_month.csv inputs/state_mev_pub_by_issue_month.csv

# (b) The 12 LR/RF reference files test_mlp_rq3_inputs.py compares against (train/test of
#     windows 0 and 34 in the three *_pub folders). The test needs nothing else from the
#     LR/RF side: not the 116 Mizzi windows, not the 216 RQ3 files.
$ref = foreach ($f in "data_mev_per_loan_pub","data_state_mev_pub","data_state_mev_placebo_pub") {
         foreach ($w in "train_0","test_0","train_34","test_34") { "$f/$w.csv" } }
tar -czf "$env:TEMP\lrrf_ref.tgz" -C $D @ref

$VM = "mlp-cpu"; $ZONE = "europe-west1-b"
gcloud compute instances start $VM --zone=$ZONE          # if it is stopped
gcloud compute scp --zone=$ZONE "$env:TEMP\mlp_inputs.tgz" "$env:TEMP\lrrf_ref.tgz" "${VM}:~/"
gcloud compute ssh $VM --zone=$ZONE
```

(Alternative for (b): the LR/RF CPU VM holds the same files under `dynamic/data_*_pub/`; copy
those 12 from there with `gcloud compute scp`. The laptop copy is simpler.)

## 1. Code, environment, threads

```bash
# Code
[ -d ~/p2p-loan-dissertation ] || git clone https://github.com/Elena-Gauci/p2p-loan-dissertation.git   # private: GitHub token
cd ~/p2p-loan-dissertation && git fetch origin && git checkout mlp-extension && git pull
M=~/p2p-loan-dissertation/dynamic_and_static/ANN_classification_scripts/mlp_extension
D=~/p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts/dynamic

# Environment: the existing Miniconda env p2p-mlp (Python 3.11.7), CPU TensorFlow 2.21.0
source ~/miniconda3/bin/activate p2p-mlp      # or: conda activate p2p-mlp (adjust the path if Miniconda lives elsewhere)
python --version                                     # Python 3.11.7
pip install -r $M/requirements-mlp-vm.txt
PY=$(which python)

# Threads: use all 16 vCPUs. TensorFlow reads TF_NUM_*; numpy / scikit-learn / imbalanced-learn
# (SMOTE's k-NN) read the BLAS / OpenMP ones. Put them in ~/.bashrc so tmux shells get them too.
cat >> ~/.bashrc <<'EOF'
export TF_NUM_INTRAOP_THREADS=16 TF_NUM_INTEROP_THREADS=2
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export TF_CPP_MIN_LOG_LEVEL=1
EOF
source ~/.bashrc && source ~/miniconda3/bin/activate p2p-mlp      # or: conda activate p2p-mlp (adjust the path if Miniconda lives elsewhere)

$PY -c "import os, tensorflow as tf; print(tf.__version__, os.cpu_count(), tf.config.list_physical_devices('GPU'))"
#   expect: 2.21.0 16 []        (empty GPU list is correct on this VM)
```

(`run_gpu2026_loop.py` also sets these five variables to the vCPU count for its child runs if they
are unset, and writes the values used to `~/mlp_gpu_times.log` and every `run_manifest.json`.)

## 2. Inputs and tests

```bash
tar -xzf ~/mlp_inputs.tgz -C $M
mkdir -p $D && tar -xzf ~/lrrf_ref.tgz -C $D
ls $M/data | grep -cE '^(train|validation|test)_[0-9]+\.csv$'     # 105
ls $M/inputs/issue_d | grep -c csv                                # 105
ls $M/inputs/national_mev_pub_by_issue_month.csv $M/inputs/state_mev_pub_by_issue_month.csv
ls $D/data_*_pub/*.csv | wc -l                                    # 12

cd ~/p2p-loan-dissertation
$PY experiments/tests/test_mlp_rerun_config.py   # last "ok" line: TF 2.21.0, GPU none, 16 CPUs, machine c2d-standard-16
$PY experiments/tests/test_mlp_rq3_inputs.py
```

## 3. Quick fit timing (minutes)

```bash
cd $M
$PY time_one_fit.py --batch-size 64      # one window-0 fit, 20,240 x 133, Bernard's 120/60 net, 6 epochs
$PY time_one_fit.py --batch-size 32
```

Laptop reference, same script (2026-12-09, TF 2.13, 8 logical CPUs, batch 64): **0.75 s/epoch**
after a 3.3 s first epoch. (The ~3 s/epoch seen in the Step 3 smoke test includes the per-epoch
evaluate-and-save callback, which `time_one_fit.py` leaves out.)

If 16 threads are not faster than 8 for this small network, try `TF_NUM_INTRAOP_THREADS=8` once
with the same command and keep the faster setting (record it in CONTEXT.md Section 21).

## 4. Timing arm: Step 2 baseline, then PAUSE

The first real arm of the loop, run on its own. It counts as done: the full loop skips it later.

```bash
cd $M
tmux new -s mlp
$PY run_gpu2026_loop.py --steps 2 --arms baseline        # 30 trials + 35 windows
# detach: Ctrl-b d      re-attach: tmux attach -t mlp
```

When `~/mlp_gpu_times.log` shows `DONE   step 2 baseline`:

```bash
$PY project_runtime.py                 # per trial, per window, arm total, projection for all 32 runs
```

**Pause here.** Report to Claude: the `project_runtime.py` output (time per trial, per window,
projected total) and the two `time_one_fit.py` lines. Do not start section 5 until the projection is
agreed. The projection assumes time proportional to training rows and does not model epochs to
early stopping, so treat it as an estimate.

## 5. Full loop in tmux

```bash
cd $M
$PY run_gpu2026_loop.py --dry-run          # 31 "WOULD RUN" lines + 1 SKIP (the timing arm)
tmux attach -t mlp                         # or: tmux new -s mlp
$PY run_gpu2026_loop.py                    # order: Step 1, Step 2, 3pub, 4apub, 4aplacebo
```

Watch from another SSH session:

```bash
tail -f ~/mlp_gpu_times.log                # START / DONE / SKIP / FAILED per (step, arm), with hours
tail -f ~/mlp_gpu_runs.log                 # all model output
```

- Each (step, arm) runs as its own process with `--tag gpu2026 --no-checkpoints` (no `.keras`
  file per epoch; results unaffected). Everything else is the October default.
- **Resume:** run the same command again. Arms with all 35 windows done are skipped; a part-done arm
  resumes its Optuna study (`optuna_study.db`) and skips finished windows.
- **Failures:** logged as `FAILED` in `~/mlp_gpu_times.log`; the loop continues with the next arm and
  exits non-zero at the end. Traceback in `~/mlp_gpu_runs.log` and in
  `mlp_experiments_gpu2026/logs/step<k>_<arm>.log`.
- After the last arm the loop runs `summarize_all_runs.py --tag gpu2026`, which writes
  `mlp_experiments_gpu2026/summary/all_runs_summary.csv`.
- Every arm folder holds `run_manifest.json`: machine type, CPU model and count, thread settings,
  TF, Keras, numpy, pandas, scikit-learn, optuna. Every Optuna arm's `*_optuna_best_params.json`
  has the same record under `"environment"`.

## 6. Copy back, stop the VM

```powershell
Stop-Process -Name "OneDrive" -Force -ErrorAction SilentlyContinue
$M = "dynamic_and_static\ANN_classification_scripts\mlp_extension"
gcloud compute ssh $VM --zone=$ZONE --command "cd ~/p2p-loan-dissertation/dynamic_and_static/ANN_classification_scripts/mlp_extension && tar -czf ~/mlp_gpu2026.tgz --exclude='*.keras' --exclude='_smoke' mlp_experiments_gpu2026"
gcloud compute scp --zone=$ZONE "${VM}:~/mlp_gpu2026.tgz" "${VM}:~/mlp_gpu_times.log" "${VM}:~/mlp_gpu_runs.log" "$env:TEMP\"
tar -xzf "$env:TEMP\mlp_gpu2026.tgz" -C $M      # -> mlp_extension\mlp_experiments_gpu2026\ (mlp_experiments\ untouched)
Copy-Item "$env:TEMP\mlp_gpu_times.log","$env:TEMP\mlp_gpu_runs.log" "$M\mlp_experiments_gpu2026\"   # keep the loop logs with the results
gcloud compute instances stop $VM --zone=$ZONE
```

`export_results_to_thesis.py`, `experiments/Calibration/calibration_metrics.py` and
`experiments/state_calibration/h3_3_calibration_by_state_group.py` read Step 2 and the RQ3 steps from
`mlp_experiments_gpu2026/` as soon as it exists. Step 1 in the thesis tables stays the October run from
`mlp_experiments/`. The rerun Step 1 (in `mlp_experiments_gpu2026/summary/`) is for the Step 1 vs
Step 2 comparison only. Step 2 `class_weight` is reported separately; the RQ3 comparisons use the
six shared arms.

## 7. End of project

```powershell
gcloud compute instances delete $VM --zone=$ZONE
```
