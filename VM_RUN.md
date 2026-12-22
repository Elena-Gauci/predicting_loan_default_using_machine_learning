# Full grid of the resolved temporal holdout on a Google Cloud VM

RQ4 and RQ5 (CONTEXT.md Section 18): 5 models x 6 samplers x arms A-C x 2 targets = **180 fits**, then
finalize (evaluation + MANIFEST.json). H4.3 (state MEVs) stays disabled. The fits and finalize run on the
VM; **prep** (needs the 315 MB source CSV) and the **thesis export** (needs the thesis repo) run on the laptop.

Placeholders: `<RUN_ID>` = run folder made by prep (printed as `run_id=...`), `<ZONE>` (e.g. `europe-west1-b`),
`<VM>` (e.g. `p2p-grid`).

## 0. Before you start (laptop, once)

1. **Commit and push the code.** The VM gets the code with `git clone` / `git pull`, so everything the run
   imports must be committed and the branch pushed (the `mlp-extension` branch is not on GitHub yet):
   - `experiments/Calibration/calibration_metrics.py` is **untracked** but imported by `evaluate.py`: commit it.
   - `git push -u origin mlp-extension`
2. **Note two git-ignored inputs** that are copied to the VM by hand in step 3 (they are `*.csv` in Bernard's
   folders, so they are not in git and are not changed):
   `dynamic_and_static/XGBoost_LGBM_classification_scripts/xgboost_hyperparameters/hyperparameters.csv` and
   `.../lgbm_hyperparameters/hyperparameters.csv`.

## 1. Prep (laptop, PowerShell, repo root, OneDrive stopped)

```powershell
Stop-Process -Name "OneDrive" -Force -ErrorAction SilentlyContinue
git status --short experiments/resolved_holdout     # should be empty: prep records the commit
$py = "C:\Users\User\anaconda3\envs\p2p-dissertation\python.exe"
& $py experiments\resolved_holdout\run.py --stage prep        # prints run_id=<RUN_ID>
```

This makes `results/experiments/resolved_holdout/<RUN_ID>/` with the cached feature arrays
(`predictions/_cache/`, ~100 MB), `config.yaml` and `run_info.json` (git commit, package versions, seeds,
SHA-256 of the inputs).

## 2. Create the VM and the environment

```powershell
gcloud compute instances create <VM> --zone=<ZONE> --machine-type=c2d-standard-16 `
  --image-family=debian-12 --image-project=debian-cloud --boot-disk-size=50GB --boot-disk-type=pd-balanced
gcloud compute ssh <VM> --zone=<ZONE>
```

On the VM (Debian 12 has Python 3.11, as the local env):

```bash
sudo apt-get update && sudo apt-get install -y git tmux python3-venv
git clone https://github.com/Elena-Gauci/p2p-loan-dissertation.git   # private repo: use a GitHub token
cd p2p-loan-dissertation
git checkout mlp-extension && git pull
git rev-parse HEAD            # must equal the commit in <RUN_ID>/run_info.json (prep record)
python3 -m venv ~/venv
~/venv/bin/pip install --upgrade pip
~/venv/bin/pip install -r experiments/resolved_holdout/requirements_vm.txt
mkdir -p results/experiments/resolved_holdout experiments/resolved_holdout/data \
  dynamic_and_static/XGBoost_LGBM_classification_scripts/xgboost_hyperparameters \
  dynamic_and_static/XGBoost_LGBM_classification_scripts/lgbm_hyperparameters
```

## 3. Copy the run folder and the untracked inputs up (laptop, PowerShell, repo root)

```powershell
$R = "~/p2p-loan-dissertation"
gcloud compute scp --zone=<ZONE> --recurse "results/experiments/resolved_holdout/<RUN_ID>" "<VM>:$R/results/experiments/resolved_holdout/"
gcloud compute scp --zone=<ZONE> "experiments/resolved_holdout/data/population_targets.csv" "<VM>:$R/experiments/resolved_holdout/data/"
gcloud compute scp --zone=<ZONE> "dynamic_and_static/XGBoost_LGBM_classification_scripts/xgboost_hyperparameters/hyperparameters.csv" "<VM>:$R/dynamic_and_static/XGBoost_LGBM_classification_scripts/xgboost_hyperparameters/"
gcloud compute scp --zone=<ZONE> "dynamic_and_static/XGBoost_LGBM_classification_scripts/lgbm_hyperparameters/hyperparameters.csv" "<VM>:$R/dynamic_and_static/XGBoost_LGBM_classification_scripts/lgbm_hyperparameters/"
```

`population_targets.csv` is read by finalize (RQ5 flags). The source CSV and the MEV table are **not**
needed on the VM: their content is in the cached arrays and their hashes are in `run_info.json`.

## 4. Start the full grid (VM), surviving the end of the SSH session

```bash
tmux new -s grid
cd ~/p2p-loan-dissertation && source ~/venv/bin/activate
set -o pipefail            # so "&&" sees the grid's exit code, not tee's
export MPLBACKEND=Agg RUN=<RUN_ID>
LOG=results/experiments/resolved_holdout/$RUN/logs/vm_console.log; mkdir -p "$(dirname $LOG)"
python experiments/resolved_holdout/run.py --stage fit --grid full --confirm-full --keep-going \
       --n-jobs 16 --run-id $RUN 2>&1 | tee -a $LOG \
  && python experiments/resolved_holdout/run.py --stage finalize --run-id $RUN 2>&1 | tee -a $LOG
```

Detach with `Ctrl-b d` (the run continues); re-attach with `tmux attach -t grid`.
Without tmux: `nohup bash -c '<the two commands above>' > $LOG 2>&1 &`.

- `--n-jobs 16` parallelises the LR/RF grid search (one job per vCPU); results do not depend on it (it is
  recorded in every `best_params` JSON). XGBoost/LightGBM use all cores anyway.
- `--keep-going`: a failed fit is written to `logs/grid_failures.log` and the grid continues; finalize then
  does not start (the `&&`), so re-run the same command to retry the failed fits.
- **Resumable**: every fit writes its predictions, model and finally its `best_params` JSON (atomically);
  a fit with a `best_params` JSON is complete and is skipped on restart. After an interruption (VM restart,
  preemption) re-run the same command: at most the fit in progress is lost.

### 4a. Refit only the MLP fits (after the early-stopping fix, CONTEXT.md Section 18.6)

`--model` restricts the grid to one model; `--force` on a grid is accepted only together with `--model`.
The 144 LR/RF/XGBoost/LightGBM fits are not touched; the 36 MLP predictions, models and best_params are
overwritten. If this is interrupted, re-run the same command (it refits all 36 again; with `--force` there
is no resume).

```bash
tmux new -s mlp
cd ~/p2p-loan-dissertation && git pull && source ~/venv/bin/activate
set -o pipefail
export MPLBACKEND=Agg RUN=20261115T173020Z_ab2d070
LOG=results/experiments/resolved_holdout/$RUN/logs/vm_console_mlp_rerun.log
python experiments/resolved_holdout/run.py --stage fit --grid full --confirm-full --model MLP --force \
       --keep-going --run-id $RUN 2>&1 | tee -a $LOG \
  && python experiments/resolved_holdout/run.py --stage finalize --run-id $RUN 2>&1 | tee -a $LOG
grep -h "constant in the tuning block\|early stopping chose" results/experiments/resolved_holdout/$RUN/logs/*MLP*.log
```

## 5. Check progress (VM, any SSH session)

```bash
cd ~/p2p-loan-dissertation && source ~/venv/bin/activate
python experiments/resolved_holdout/run.py --stage status --grid full --run-id <RUN_ID>   # n/180 complete, missing fits
tail -f results/experiments/resolved_holdout/<RUN_ID>/logs/vm_console.log                 # Ctrl-c to stop tailing
ls results/experiments/resolved_holdout/<RUN_ID>/logs/                                     # one log per fit
cat results/experiments/resolved_holdout/<RUN_ID>/logs/grid_failures.log 2>/dev/null
free -g; uptime                                                                             # memory, load
```

The run is finished when `status` shows 180/180 and `MANIFEST.json present`.

## 6. Copy the run folder back (VM, then laptop)

On the VM, pack it (predictions and models included, a few GB):

```bash
cd ~/p2p-loan-dissertation/results/experiments/resolved_holdout && tar czf ~/<RUN_ID>.tgz <RUN_ID>
```

On the laptop (PowerShell, repo root, **OneDrive stopped**), to the same relative path (this replaces the
prep-only copy of the same run folder):

```powershell
Stop-Process -Name "OneDrive" -Force -ErrorAction SilentlyContinue
gcloud compute scp --zone=<ZONE> "<VM>:~/<RUN_ID>.tgz" "$env:TEMP\<RUN_ID>.tgz"
tar -xzf "$env:TEMP\<RUN_ID>.tgz" -C "results/experiments/resolved_holdout"
```

(Alternative with Cloud Storage: `gsutil cp ~/<RUN_ID>.tgz gs://<BUCKET>/` on the VM, `gsutil cp
gs://<BUCKET>/<RUN_ID>.tgz $env:TEMP\` on the laptop.) Then stop or delete the VM to stop paying for it:
`gcloud compute instances delete <VM> --zone=<ZONE>`.

## 7. Check the inputs, then export (laptop)

```powershell
$py = "C:\Users\User\anaconda3\envs\p2p-dissertation\python.exe"
& $py export_results_to_thesis.py --check-inputs results\experiments\resolved_holdout\<RUN_ID>   # must report 0 problems
& $py export_results_to_thesis.py --dry-run
& $py export_results_to_thesis.py --only resolved_rq4_summary resolved_rq4_hyperparams resolved_rq4_comparisons `
    resolved_rq5_early_late resolved_rq5_early_model resolved_rq5_early_vs_general resolved_rq4_figures resolved_rq5_figures `
    resolved_rq4_summary_main resolved_rq4_comparisons_main resolved_rq5_early_late_main resolved_rq5_early_model_main `
    resolved_rq5_early_vs_general_main
```

`--check-inputs` reads only and writes nothing; it lists every missing or empty file (best_params per fit,
the RQ4/RQ5 CSVs and figures, Part 0/1 and calibration inputs) and every model/sampler/arm missing from the
result CSVs, and exits with code 1 if anything is missing. The export uses the latest run folder with a
`MANIFEST.json`, i.e. this one. The table notes then list the model/sampler combinations instead of
"Pilot: LR, no resampling". Commit the run folder's tracked files (`best_params/`, `logs/`, `rq4/`, `rq5/`,
`config.yaml`, `run_info.json`, `MANIFEST.json`); `predictions/` and `models/` stay untracked.

## Run time and machine (estimate)

Measured locally (8 cores, `n_jobs` 1, target default, arm C, no resampling): **LR 8-9.5 min** (early12:
11-13 min), **RF 16.6 min** (27 candidates x 3 folds, peak 0.4 GB), **LightGBM 0.7 min** (100 Optuna trials,
83 pruned, peak 0.5 GB). XGBoost and the MLP were not timed (rough: XGBoost ~5 min, MLP ~15 min per fit).

Scaling assumptions: the samplers tune 3 sampling ratios for LR/RF (x3 candidates) and the over-samplers
roughly double the training rows, so per model the six samplers together cost ~27x the no-resampling fit
for LR/RF and ~10x for the boosting models and the MLP; x 3 arms x 2 targets.

| model | serial CPU time (all 36 fits) | on c2d-standard-16, `--n-jobs 16` | peak RAM |
|---|---|---|---|
| LR | ~28 h | ~3 h | < 4 GB |
| RF | ~51 h | ~5 h | < 6 GB (16 workers) |
| XGBoost | ~5-6 h (est.) | ~4 h | < 2 GB |
| LightGBM | ~0.7 h | ~0.5 h | < 1 GB |
| MLP | ~15-20 h (est.) | ~12-16 h (small batches scale poorly) | ~2-3 GB |
| finalize (bootstraps, single process) | ~8-10 h | ~8-10 h | ~2-4 GB |

**Total ~1.5-2 days wall clock** on a **c2d-standard-16** (16 vCPU, 64 GB; 16-32 GB would suffice, the margin
is for the parallel grid search), 50 GB disk; roughly USD 25-40 at on-demand prices (check the current
price for your region). A spot VM is cheaper and the run is resumable, but a preemption needs a manual
restart of step 4.
