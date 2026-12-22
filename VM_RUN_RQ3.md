# RQ3 runs on Google Cloud: dynamic LR/RF (CPU VM) and MLP (GPU VM)

Written 2026-12-08. Design: `dissertation/design/research_design.tex` (RQ3) and
`dissertation/design/session_summary_2026-12-08.tex`. Per-loan merge, publication timing,
the six samplers, 35 windows.

| Batch | Machine | Runs | Script |
|---|---|---|---|
| H3.1 national MEVs, LR/RF | existing CPU VM (c2d-standard-16) | 12 | `run_experiment.py ... data_mev_per_loan_pub` |
| H3.2 state MEVs + placebo, LR/RF | existing CPU VM | 24 | `run_experiment.py ... data_state_mev_pub / data_state_mev_placebo_pub` |
| MLP Step 1 + Step 2 (rerun, 7 arms each) | CPU VM `mlp-cpu` (no GPU available) | 14 | `run_step1_sampling.py`, `run_step2_optuna.py` with `--tag gpu2026` (VM_RUN_MLP.md) |
| MLP H3.1, H3.2, placebo | CPU VM `mlp-cpu` (no GPU available) | 18 | `run_step3_national_mev_pub.py`, `run_step4a_state_mev_pub.py`, `run_step4a_state_mev_placebo_pub.py` with `--tag gpu2026` (VM_RUN_MLP.md) |

Why Step 2 is rerun: the existing Step 2 results ran on Windows, CPU, TensorFlow 2.21. Steps
3pub/4apub/4aplacebo run on one Linux VM (the CPU VM `mlp-cpu`, as no GPU was available), so the
reference is rerun on the same machine and software; otherwise a platform difference would be read as an MEV effect.

PowerShell blocks run on the laptop (repo root, OneDrive stopped); bash blocks on a VM.

---

## 0. Laptop: commit, push, pack the files git does not carry

```powershell
Stop-Process -Name "OneDrive" -Force -ErrorAction SilentlyContinue
cd "C:\Users\User\OneDrive\Lending Club Thesis\p2p-loan-dissertation"
$py = "C:\Users\User\anaconda3\envs\p2p-dissertation\python.exe"

# Tests (all must pass)
& $py experiments\tests\test_resolved_leakage.py
& $py experiments\tests\test_mlp_rq3_inputs.py

# Commit and push (Claude gives the exact git add list)
git push origin mlp-extension

# Per-loan national windows (CSV, not in git) -> one archive for the CPU VM
tar -czf "$env:TEMP\mev_per_loan_pub.tgz" -C dissertation\data\mev_issue_d_recovery data_mev_per_loan_pub

# MLP inputs for the MLP VM: the two archives of VM_RUN_MLP.md section 0 (2026-12-09)
```

---

## 1. CPU VM: 36 dynamic LR/RF runs

> 2026-12-09: the loop below crashed (disk full) after 3 finished runs. The 33 others follow
> **section 1b**. The setup steps and the "After all 36" steps below still apply.

The existing CPU VM (`instance-20261003-193543`) was set up in October with a separate upload, not
only the git clone. Facts checked on 2026-12-09:
- Python: **`~/p2p/venv/bin/python`** (Python 3.11.7, scikit-learn 1.3.0, imbalanced-learn 0.11.0,
  pandas 2.0.3, numpy 1.24.3, the versions of the October runs). There is no `~/venv`; the system
  Python and `~/p2p-loan-dissertation/venv` lack scikit-learn / imblearn.
- Mizzi's windows are in `~/p2p/classification_scripts/dynamic/data/` (116 CSV), linked into the clone.
- The clone `~/p2p-loan-dissertation` was on `main` (Phase 1); `mlp-extension` must be fetched.
- PuTTY paste: type `bind 'set enable-bracketed-paste off'` once per login (or add
  `set enable-bracketed-paste off` to `~/.inputrc`); paste with right-click.
- `pscp` (gcloud scp on Windows) does not accept `~/`: give a bare file name as the target.

```powershell
gcloud compute instances list          # NAME and ZONE of the existing VM
$VM = "<NAME>"; $ZONE = "<ZONE>"
gcloud compute instances start $VM --zone=$ZONE        # wait ~1 min before scp/ssh
gcloud compute scp --zone=$ZONE "$env:TEMP\mev_per_loan_pub.tgz" "${VM}:mev_per_loan_pub.tgz"
gcloud compute ssh $VM --zone=$ZONE
```

```bash
echo "set enable-bracketed-paste off" >> ~/.inputrc      # once; then log in again
tmux new -s rq3
cd ~/p2p-loan-dissertation && git fetch origin && git checkout mlp-extension && git pull
PY=~/p2p/venv/bin/python
D=dynamic_and_static/LR_RF_classification_scripts/classification_scripts/dynamic
[ -e $D/data ] || ln -s ~/p2p/classification_scripts/dynamic/data $D/data   # October windows
ls $D/data/ | grep -c csv                                    # 116
tar -tzf ~/mev_per_loan_pub.tgz | grep -c csv                # 72
mkdir -p dissertation/data/mev_issue_d_recovery
tar -xzf ~/mev_per_loan_pub.tgz -C dissertation/data/mev_issue_d_recovery
cp -r dissertation/data/mev_issue_d_recovery/data_mev_per_loan_pub $D/
$PY dissertation/scripts/state_mev/build_state_mev_windows.py --copy
ls $D/data_mev_per_loan_pub $D/data_state_mev_pub $D/data_state_mev_placebo_pub | grep -c csv   # 216
```

```bash
# 36 runs. Model output goes to ~/rq3_lrrf.log only, so no AUROC is seen before the H3.3
# design is fixed; ~/rq3_times.log holds start/end times and failures only.
cd ~/p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts
PY=~/p2p/venv/bin/python
for v in data_state_mev_pub data_state_mev_placebo_pub data_mev_per_loan_pub; do
  for clf in "Logistic Regression" "Random Forest"; do
    for s in baseline RU RO SM SM_BL_1 SM_BL_2; do
      echo "$(date '+%F %T') start $clf $s $v" | tee -a ~/rq3_times.log
      $PY run_experiment.py "$clf" $s --mode dynamic --use-mev \
        --mev-variant $v --n-jobs $(nproc) >> ~/rq3_lrrf.log 2>&1 \
        || echo "FAILED $clf $s $v" | tee -a ~/rq3_times.log
      echo "$(date '+%F %T') end   $clf $s $v" | tee -a ~/rq3_times.log
    done
  done
done
```

Detach: `Ctrl+B`, then `D`. Progress: `cat ~/rq3_times.log`. A configuration that stops part-way
can be resumed with `--start-window <k>`. After all 36 (and only once the H3.3 design is fixed):

```bash
$PY aggregate_results.py dynamic --out-dir results_mev_pub
```

Back on the laptop:

```powershell
$R = "~/p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts/dynamic"
$L = "dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic"
gcloud compute scp --zone=$ZONE --recurse "${VM}:$R/predictions_refactar" "$L\"
gcloud compute scp --zone=$ZONE --recurse "${VM}:$R/results_mev_pub" "$L\"
gcloud compute instances stop $VM --zone=$ZONE
cd dynamic_and_static\LR_RF_classification_scripts\classification_scripts
& $py per_window_auroc.py
cd "C:\Users\User\OneDrive\Lending Club Thesis\p2p-loan-dissertation"
& $py experiments\Calibration\calibration_metrics.py --sources dynamic_lrrf
```

The resolved holdout (arms A, B, C, D, D_placebo) runs on the same CPU VM afterwards, following
`VM_RUN.md` (new prep on the laptop first: `run.py --stage prep`). `VM_RUN.md` also assumes `~/venv`:
use `~/p2p/venv/bin/python` on this VM, or install `requirements_vm.txt` into a new venv.

---

## 1b. Resume and fan-out of the 33 unfinished LR/RF runs (2026-12-09)

> **2026-12-12: the split and steps 2-4 below are replaced by `VM_RUN_FANOUT.md`** (VM1 runs 24-28, VM2 =
> `mlp-cpu` runs 29-33). Do not use the stop command of step 2.

The 36-run loop above crashed on 2026-12-09 at 15:06 (disk full). Finished: H3.2 LR baseline, RU,
RO. The other 33 configurations run from window 0 as follows (CONTEXT.md Section 22):

| Who | What | Script |
|---|---|---|
| VM1 `instance-20261003-193543` (n2d-standard-16, europe-west1-c) | runs 1-21: all baseline/RU/RO/SM, H3.1 -> H3.2 -> placebo; started 2026-12-09 20:45 UTC in tmux `rq3` | `~/run_rq3_resume.sh` |
| VM1, after its loop is stopped during run 21 | 6 SM_BL: H3.1 LR x2, H3.2 LR x2, placebo RF x2 | `~/run_rq3_lane.sh run vm1 a` |
| VM2 (c2d-standard-16 from a snapshot of VM1) | 6 SM_BL: H3.1 RF x2, H3.2 RF x2, placebo LR x2 | `~/run_rq3_lane.sh run vm2 a` |

- **Quota:** 32 vCPUs in all regions; N2D in europe-west1 is 16/16 (VM1), C2D is 16/100 (mlp-cpu).
  VM2 therefore is a c2d-standard-16, and exists only once mlp-cpu is stopped.
- **The laptop runs nothing.**
- **Ledger:** `rq3_assignment.tsv` (33 lines, one per configuration). The lane script runs only its own
  lines, checks the 33 are exactly the unfinished set, refuses a configuration whose result CSV exists
  or which is already running, and keeps the disk guard (10 GB) and the 2-failure stop.
- **Thread layout, never changed:** `n_jobs` = nproc = 16, no `OMP/MKL/OPENBLAS_NUM_THREADS`. The final
  refit then uses OpenBLAS at 16 threads and each grid worker 1, as in every run so far. LR results
  depend on this (CONTEXT.md 22): with 1 refit thread the window-0 refit differed from the stored model
  by max |dp| = 0.027; with the run layout it is byte-identical. So one lane per VM, not 2 x 8 (joblib
  would give each worker 2 threads). Both scripts refuse a different layout.
- **No metrics:** never open `~/rq3_lrrf*.log` or the result CSVs. Progress: `bash ~/run_rq3_lane.sh status`
  (files counted, never read) and the times logs `~/rq3_times.log`, `~/rq3_times_vm1.log`, `~/rq3_times_vm2.log`.
- Files on VM1 in `~` (copied from the repo, not run from the clone): `run_rq3_resume.sh`,
  `run_rq3_lane.sh`, `rq3_assignment.tsv`, `repro_window0.py`.

### Step 1 (done 2026-12-09, 21:25 UTC): VM1 reference for the window-0 check

`repro_window0.py` refits window 0 of a finished configuration as `run_experiment.py` does and compares
it with the stored model: input sha256, best params, pickle sha256, coefficients, predicted
probabilities against each other (no labels, no AUROC). H3.1 LR baseline on VM1:
`~/rq3_repro/vm1_reference_Logistic_Regression_baseline_mev_per_loan_pub_w0.json`, **BYTE_IDENTICAL**,
max |dp| = 0. (A first attempt with `OMP_NUM_THREADS=1` gave max |dp| = 0.027, kept as
`vm1_control_*`.)

Add the RF reference on VM1 once `START [6/33]` is in `~/rq3_times.log` (H3.1 RF baseline written):

```bash
~/p2p/venv/bin/python ~/repro_window0.py "Random Forest" baseline data_mev_per_loan_pub --label vm1_reference > ~/rq3_repro/vm1_reference_rf.out 2>&1; tail -1 ~/rq3_repro/vm1_reference_rf.out
```

### Step 2: stop VM1's loop during run 21, start the VM1 lane

Run 21 is placebo RF SM. Expected `START [21/33]` **around 2026-12-12 01:00 UTC** (estimate from the
9 Dec and October run times; plausible range 11 Dec 18:00 to 12 Dec 08:00), lasting about 5-6 h. Check:

```bash
grep -E "START \[(19|20|21|22)/33\]" ~/rq3_times.log
```

Any time after `START [21/33]` and before `START [22/33]`, in an SSH session on VM1:

```bash
grep -q 'START \[21/33\]' ~/rq3_times.log && ! grep -q 'START \[22/33\]' ~/rq3_times.log \
  && kill -TERM $(pgrep -f '^bash /home/User/run_rq3_resume.sh$') \
  && echo "$(date '+%F %T') STOP loop stopped by hand during run 21; runs 22-33 -> run_rq3_lane.sh" >> ~/rq3_times.log
pgrep -f '^bash /home/User/run_rq3_resume.sh$' || echo "loop gone"
R21=$(pgrep -f '^/home/User/p2p/venv/bin/python run_experiment.py Random Forest SM --mode dynamic --use-mev --mev-variant data_state_mev_placebo_pub'); echo "run 21 pid: $R21"
```

Killing the loop's bash leaves run 21 running to the end (tested on VM1: the child survives, the loop
starts nothing more). The loop no longer writes END for run 21; the lane script's `status` checks it.
Then (`$R21` must be a number):

```bash
bash ~/run_rq3_lane.sh run vm1 a --dry-run --wait-pid $R21      # 6 runs, preflight passed
tmux new -d -s rq3lane "bash ~/run_rq3_lane.sh run vm1 a --wait-pid $R21; exec bash"
cat ~/rq3_times_vm1.log                                          # WAIT for pid ...
```

The lane waits for run 21 to exit, then starts. Afterwards `bash ~/run_rq3_lane.sh status` must show
runs 1-21 DONE.

If run 22 has already started (`START [22/33]`): kill the loop (command above without the grep
guard), then run 22 (`pkill -f '^/home/User/p2p/venv/bin/python run_experiment.py Logistic Regression SM_BL_1 --mode dynamic --use-mev --mev-variant data_mev_per_loan_pub'`),
then start the lane without `--wait-pid`. The lane reruns that configuration from window 0.

### Step 3: VM2, only after all of these, in this order

1. **The MLP loop has ended** on mlp-cpu: `pgrep -f run_gpu2026_loop` prints nothing and
   `~/mlp_gpu_times.log` has START/DONE (or a reviewed FAILED) for every arm (VM_RUN_MLP.md section 5).
2. **The MLP predictions are copied to the laptop:** VM_RUN_MLP.md section 6 (tar, scp, extract). Check
   that the file count matches before going on:
   ```powershell
   gcloud compute ssh mlp-cpu --zone=europe-west1-b --command "tar -tzf ~/mlp_gpu2026.tgz | wc -l"
   tar -tzf "$env:TEMP\mlp_gpu2026.tgz" | Measure-Object -Line
   ```
3. **mlp-cpu is stopped** (stopped VMs do not count against the CPU quota):
   ```powershell
   gcloud compute instances stop mlp-cpu --zone=europe-west1-b
   gcloud compute instances list          # mlp-cpu TERMINATED
   ```
4. **Snapshot VM1's disk and create VM2** (laptop, PowerShell). The snapshot is taken from the running
   disk; VM2 uses it only for code, venv and windows; the half-written files of VM1's run in progress
   are never run or copied back from VM2 (the ledger assigns them to VM1).
   ```powershell
   $SNAP = "rq3-vm1-" + (Get-Date -Format "yyyyMMdd-HHmm")
   gcloud compute snapshots create $SNAP --source-disk=instance-20261003-193543 --source-disk-zone=europe-west1-c
   gcloud compute instances create rq3-vm2 --zone=europe-west1-c --machine-type=c2d-standard-16 `
     --create-disk="boot=yes,name=rq3-vm2,source-snapshot=$SNAP,size=150,type=pd-balanced,auto-delete=yes"
   # if c2d is unavailable in europe-west1-c: --zone=europe-west1-b
   gcloud compute ssh rq3-vm2 --zone=europe-west1-c
   ```
5. **On VM2: environment and window-0 check** (bash). The check must give BYTE_IDENTICAL for LR, and
   for RF if the VM1 RF reference exists; the input sha256 must equal VM1's reference JSON.
   ```bash
   nproc; lscpu | grep "Model name"; env | grep -E "THREADS" || echo "no thread vars"    # 16, AMD EPYC
   tmux ls 2>/dev/null; pgrep -af run_experiment || echo "nothing running"              # nothing from the snapshot runs
   ~/p2p/venv/bin/python ~/repro_window0.py "Logistic Regression" baseline data_mev_per_loan_pub --label vm2 > ~/rq3_repro/vm2_lr.out 2>&1; tail -1 ~/rq3_repro/vm2_lr.out
   ~/p2p/venv/bin/python ~/repro_window0.py "Random Forest" baseline data_mev_per_loan_pub --label vm2 > ~/rq3_repro/vm2_rf.out 2>&1; tail -1 ~/rq3_repro/vm2_rf.out
   grep -h -A3 inputs_sha256 ~/rq3_repro/vm1_reference_Logistic*.json ~/rq3_repro/vm2_Logistic*.json
   ```
   VM1 reproduces itself byte for byte, so the bar is **BYTE_IDENTICAL**; report max |dp| either way. The
   1e-6 tolerance (same best params, max |dp| < 1e-6) applies only if VM1's own control had failed.
   On anything else: do not continue; decide first. If accepted:
   ```bash
   echo "accepted $(date '+%F %T'): $(grep -h '"verdict"' ~/rq3_repro/vm2_*.json | tr -d ' \n')" > ~/rq3_repro/ACCEPTED
   bash ~/run_rq3_lane.sh run vm2 a --dry-run                     # 6 runs, preflight passed
   tmux new -d -s rq3lane "bash ~/run_rq3_lane.sh run vm2 a; exec bash"
   ```

### Step 4: merge VM2 into VM1, then the section 1 steps

When `status` shows VM2's six DONE (on VM2) and all 33 DONE except those six (on VM1):

```bash
bash ~/run_rq3_lane.sh pack vm2            # on VM2: ~/rq3_out_vm2.tgz + SHA256SUMS; refuses if any is incomplete
```
```powershell
gcloud compute scp --zone=europe-west1-c rq3-vm2:rq3_out_vm2.tgz rq3-vm2:rq3_times_vm2.log "$env:TEMP\"
gcloud compute scp --zone=europe-west1-c "$env:TEMP\rq3_out_vm2.tgz" "$env:TEMP\rq3_times_vm2.log" instance-20261003-193543:.
```
```bash
bash ~/run_rq3_lane.sh unpack ~/rq3_out_vm2.tgz     # on VM1: checks sha256, refuses to overwrite, moves, rechecks
bash ~/run_rq3_lane.sh status                       # all 33 DONE
```

Then `gcloud compute instances delete rq3-vm2 --zone=europe-west1-c` (the snapshot can go once the
thesis is submitted) and continue with section 1 ("After all 36 ...": aggregate only once the H3.3
design is fixed, copy back, stop VM1).

---

## 2. MLP: 32 runs on the CPU VM mlp-cpu -> see VM_RUN_MLP.md

Superseded 2026-12-09 (CONTEXT.md Section 21). The MLP runs now follow `VM_RUN_MLP.md` (CPU VM `mlp-cpu`, c2d-standard-16; GPUs were out of stock):
`--tag gpu2026` on every driver (out-root `mlp_experiments_gpu2026/`, studies
`step<k>_gpu2026_<arm>`, batch sizes 32 64 128), Step 1 and Step 2 with 7 arms, the three RQ3
steps with 6, TensorFlow 2.21.0 (as October), one loop script (`run_gpu2026_loop.py`). The
earlier `--out-root mlp_experiments_gpu --batch-sizes 32 64 128` commands are no longer used,
and the readers now look for `mlp_experiments_gpu2026/`.
