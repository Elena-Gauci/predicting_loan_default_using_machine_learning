# RQ3 LR/RF fan-out: runs 29-33 on VM2 (`mlp-cpu`)

Written 2026-12-12. Replaces `VM_RUN_RQ3.md` section 1b, steps 2-4 (no new VM, no snapshot).

| | VM1 | VM2 |
|---|---|---|
| Name | `instance-20261003-193543` (n2d-standard-16, europe-west1-c) | `mlp-cpu` (c2d-standard-16, europe-west1-b) |
| Runs | 24-28 (its loop goes on, untouched) | 29-33 |
| 24-25 | H3.1 RF SM_BL_1, SM_BL_2 | |
| 26-28 | H3.2 LR SM_BL_1, LR SM_BL_2, RF SM_BL_1 | |
| 29 | | H3.2 RF SM_BL_2 |
| 30-33 | | placebo LR SM_BL_1, LR SM_BL_2, RF SM_BL_1, RF SM_BL_2 |

- **No metrics:** never open `~/rq3_lrrf*.log`, `dynamic/results/*.log`, `results_refactar/` or
  `confusion_matrix_refactar/`.
- **If LR is not identical on VM2:** first repeat the check in an Ubuntu 24.04 container (Part 2b). Only if
  that fails too, swap: VM1 takes all LR (26, 27, 30, 31), VM2 all RF (25, 28, 29, 32, 33).
  If RF is not identical: stop.
- **Timing** (12 Dec, 9 windows of run 24): run 24 about 11h07m, ends 12 Dec 22:52 UTC; VM1 ends run 28 about
  14 Dec 21:56 UTC; runs 29-33 need about 58 h, so VM2 must start by about 13 Dec 10:00 UTC.

| | VM1 | VM2 |
|---|---|---|
| CPU | AMD EPYC 7B13, 16 vCPUs | AMD EPYC 7B13, 16 vCPUs |
| System | Ubuntu 24.04.5, **glibc 2.39** | Ubuntu 22.04.5, **glibc 2.35** (main risk for the LR check) |
| Python | 3.11.7, installed by uv 0.12.23 | the same, installed in 1.4 |
| Commit | `5b50f98` | was `51f30c6`; set to `5b50f98` in 1.4 |
- Bash blocks run on the VM named in the heading, PowerShell blocks on the laptop.

## Part 1. Set up VM2

### 1.1 VM1: pack inputs, references and version lists
Reads VM1's files and writes only to `~/rq3_fanout*`. The loop is not touched.

```bash
# VM1
CS=~/p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts
F=~/rq3_fanout; mkdir -p $F
# commit, Python, libraries
git -C ~/p2p-loan-dissertation rev-parse HEAD > $F/vm1_commit.txt
~/p2p/venv/bin/python --version > $F/vm1_python.txt
~/p2p/venv/bin/python -m pip freeze > $F/vm1_freeze.txt
# checksums of the Python program, every compiled library in the venv, and the system maths library
sha256sum < "$(readlink -f ~/p2p/venv/bin/python)" > $F/vm1_python_sha256.txt
( cd ~/p2p/venv/lib/python3.11/site-packages && find . -type f -name '*.so*' | sort | tr '\n' '\0' | xargs -0 sha256sum ) > $F/native_sha256.txt
sha256sum < /lib/x86_64-linux-gnu/libm.so.6 > $F/vm1_libm_sha256.txt
# window-0 models and predictions of the two finished H3.1 runs
cd $CS/dynamic
REF=("models_refactar/best_train_0_Random Forest_SM_mev_per_loan_pub_trained.pkl" "models_refactar/best_train_0_Logistic Regression_baseline_mev_per_loan_pub_trained.pkl" "predictions_refactar/train_0_test_0_Random Forest_SM_mev_per_loan_pub_predictions.csv" "predictions_refactar/train_0_test_0_Logistic Regression_baseline_mev_per_loan_pub_predictions.csv")
ls -l "${REF[@]}"
# time VM1 needed for those windows: START line to model file
mins() { s=$(grep "START \[$1/33\]" ~/rq3_times.log | tail -1 | cut -c1-19); echo "$2: $(( ($(stat -c %Y "$3") - $(date -d "$s" +%s)) / 60 )) min"; }
{ mins 1 "LR baseline" "${REF[1]}"; mins 8 "RF SM" "${REF[0]}"; } > $F/vm1_window0_minutes.txt
# checksums of code, inputs and references
DATA="data_mev_per_loan_pub data_state_mev_pub data_state_mev_placebo_pub"
( cd $CS && sha256sum run_experiment.py config.py non_feature_cols.py dynamic/imbalance/CsvUtils.py dynamic/imbalance/classifyCrossValidation.py ) > $F/code_sha256.txt
{ find -L $DATA -type f | sort | tr '\n' '\0' | xargs -0 sha256sum; sha256sum "${REF[@]}"; } > $F/data_sha256.txt
# one archive, about 250 MB
nice -n 19 tar -czhf ~/rq3_fanout.tgz -C ~ rq3_fanout -C $CS/dynamic $DATA "${REF[@]}"
cat $F/vm1_*.txt; wc -l $F/*_sha256.txt; ls -lh ~/rq3_fanout.tgz; sha256sum ~/rq3_fanout.tgz
```

Expected: 5 code lines and 222 data lines (72 + 73 + 73 files, plus 4 references). The 72 is correct: each
folder has 70 window files, `info.csv` and `sampling_info.csv`; the two state folders also have a
`MANIFEST.json`, written by their build script.

### 1.2 Copy the archive to VM2
Through the bucket:

```bash
# VM1
gcloud storage cp ~/rq3_fanout.tgz gs://elena-mlp-gpu2026/rq3_fanout/
# VM2
gcloud storage cp gs://elena-mlp-gpu2026/rq3_fanout/rq3_fanout.tgz ~/
```

If VM1 gets a 403 (its service account may be read-only), go through the laptop instead:

```powershell
gcloud compute scp --zone=europe-west1-c "instance-20261003-193543:rq3_fanout.tgz" "$env:TEMP\rq3_fanout.tgz"
gcloud compute scp --zone=europe-west1-b "$env:TEMP\rq3_fanout.tgz" "mlp-cpu:rq3_fanout.tgz"
```

### 1.3 Laptop: send the two scripts to VM2

```powershell
cd "C:\Users\User\OneDrive\Lending Club Thesis\p2p-loan-dissertation\dynamic_and_static\LR_RF_classification_scripts\classification_scripts"
gcloud compute scp --zone=europe-west1-b repro_window0.py run_rq3_vm2_check.sh "mlp-cpu:."
```

### 1.4 VM2: code, inputs, environment

```bash
# VM2
sha256sum ~/rq3_fanout.tgz; df -h ~                  # same checksum as on VM1
tar -xzf ~/rq3_fanout.tgz -C ~ rq3_fanout
# same commit as VM1 (mlp_experiments_gpu2026/ is ignored by git and stays)
cd ~/p2p-loan-dissertation && git status --short | grep -v '^??'     # expect nothing
git checkout --detach $(cat ~/rq3_fanout/vm1_commit.txt)
# inputs and references; replaces the 12 test copies from the MLP setup with VM1's files
CS=~/p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts
tar -xzf ~/rq3_fanout.tgz -C $CS/dynamic --exclude='rq3_fanout*'
# environment: same uv, same Python, same versions as VM1; the conda env p2p-mlp is not used or changed
curl -LsSf https://astral.sh/uv/0.12.23/install.sh | env UV_NO_MODIFY_PATH=1 sh
UV=~/.local/bin/uv; $UV --version                    # uv 0.12.23
$UV python install 3.11.7
$UV venv --seed --managed-python --python 3.11.7 ~/p2p/venv
$UV pip install --python ~/p2p/venv/bin/python --no-deps -r ~/rq3_fanout/vm1_freeze.txt
~/p2p/venv/bin/python --version                      # Python 3.11.7
tr -d '\r' < ~/run_rq3_vm2_check.sh > ~/c.tmp && mv ~/c.tmp ~/run_rq3_vm2_check.sh     # Windows line endings
```

The commit is already in VM2's history, so no download from GitHub is needed. Going back to `5b50f98` removes
a few MLP scripts added later; `git checkout mlp-extension` brings them back after the runs.

`n_jobs` is 16 on both VMs (`nproc`). `~/.bashrc` on `mlp-cpu` sets OMP/OPENBLAS/MKL thread variables for
the MLP; VM1's LR/RF runs have none, so the VM2 scripts unset them for themselves only.

## Part 2. Machine check, then PAUSE

```bash
# VM2
tmux new -s rq3vm2
bash ~/run_rq3_vm2_check.sh 2>&1 | tee ~/rq3_vm2_check.out
```

It takes about 7 minutes of fitting (VM1: about 1 min for LR baseline, 5 min for RF SM). It first confirms
that commit, code, inputs, Python and compiled libraries equal VM1's, and says whether `libm` does (it will
not natively). Then it refits window 0 of two
finished H3.1 runs and compares them with what VM1 stored: rows, row order, largest difference in
predicted probability, share of identical values. No metric is computed or printed.

| Model | Pass means |
|---|---|
| LR baseline | `BYTE_IDENTICAL`: the model file is the same byte for byte, and every probability is equal |
| RF SM | `MODEL_IDENTICAL`: same parameters, every tree and every probability equal |

**Why RF is not compared as a file:** scikit-learn 1.3.0 writes uninitialised memory into RF model files,
so two identical fits on the *same* machine give different bytes (tested 2026-12-12). The unused bytes are
struct padding and one flag in leaf nodes that is never read. Everything else is compared.

| Last line | Next step |
|---|---|
| both identical | VM2 takes runs 29-33 |
| RF identical, LR not | Part 2b (container); start nothing |
| RF not identical | stop |

### 2b. Only if LR is not identical: Ubuntu 24.04 container
Same VM, same files and same venv (the home folder is shared), but with VM1's system libraries.

```bash
# VM2
sudo apt-get update && sudo apt-get install -y docker.io
mkdir -p ~/rq3_docker && printf 'FROM ubuntu:24.04\nRUN apt-get update && apt-get -y upgrade && apt-get -y install git procps\n' > ~/rq3_docker/Dockerfile
sudo docker build -t rq3-u2404 ~/rq3_docker
sudo docker run --rm rq3-u2404 ldd --version | head -1          # VM1: GLIBC 2.39-0ubuntu8.12
sudo docker run --rm --ipc=host -u $(id -u):$(id -g) -e HOME=$HOME -v $HOME:$HOME -w $HOME rq3-u2404 bash $HOME/run_rq3_vm2_check.sh vm2docker 2>&1 | tee ~/rq3_vm2docker_check.out
```

The container result is kept separately (`vm2docker_*`). If it passes, runs 29-33 use the same container.

**PAUSE:** send `~/rq3_vm2_check.out`. No run starts before it is reviewed.

## Restarts on VM2
A restart skips completed runs and repeats an interrupted run from window 0. `--start-window` is **not** used:
- it writes a partial summary (`..._dynamic_from_window<k>.csv`, remaining windows only) instead of the full
  `..._dynamic.csv`, which is also the file that marks a run as complete;
- for LR, windows fitted after a restart are not guaranteed to match, because `sag` and `liblinear` are
  unseeded (CONTEXT.md 22.2).

In a test on made-up data the predictions of the remaining windows were identical for both models, so
`--start-window` is an emergency option for RF, not the default.


**Result (2026-12-12): both identical** (LR `BYTE_IDENTICAL`, RF `MODEL_IDENTICAL`; `libm` differs, without
effect). No container, no swap.

## Part 3. VM2 loop: runs 29-33
Start by 13 Dec 10:00 UTC.

`run_rq3_lane.sh` runs the `vm2` lines of `rq3_assignment.tsv`, with VM1's run numbers and log format. It
clears the thread variables for itself, and starts only if the machine check was accepted and code and inputs
still equal VM1's. As on VM1: stop below 10 GB free disk, and after 2 failed runs in a row.

Laptop: send the scripts (the lane script to both VMs, the watcher to VM1).

```powershell
cd "C:\Users\User\OneDrive\Lending Club Thesis\p2p-loan-dissertation\dynamic_and_static\LR_RF_classification_scripts\classification_scripts"
gcloud compute scp --zone=europe-west1-b run_rq3_lane.sh rq3_assignment.tsv rq3_vm1_watcher.sh test_rq3_vm1_watcher.sh "mlp-cpu:."
gcloud compute scp --zone=europe-west1-c run_rq3_lane.sh rq3_assignment.tsv rq3_vm1_watcher.sh test_rq3_vm1_watcher.sh "instance-20261003-193543:."
```

```bash
# VM2
sed -i 's/\r$//' ~/run_rq3_lane.sh ~/rq3_assignment.tsv ~/rq3_vm1_watcher.sh ~/test_rq3_vm1_watcher.sh
bash ~/test_rq3_vm1_watcher.sh                       # fake loop, about 1 min: ALL WATCHER TESTS PASSED
bash ~/run_rq3_lane.sh run vm2 a --dry-run           # runs 29-33 "will run", all checks passed
tmux attach -t rq3vm2 || tmux new -s rq3vm2
# inside tmux:
bash ~/run_rq3_lane.sh run vm2 a
# detach: Ctrl-b d
```

Progress: `cat ~/rq3_times_vm2.log` and `bash ~/run_rq3_lane.sh status` (counts files, opens none). Model output
goes to `~/rq3_lrrf_vm2_a.log`, which contains metrics: do not open it.

**Restart** after a crash: first `pgrep -af '[r]un_experiment.py'` must print nothing, then the same command
again. Completed runs are skipped; the interrupted run starts again at window 0.

## Part 4. VM1 watcher
Start it before run 29 is due (about 14 Dec 21:56 UTC). Dry run first; it changes nothing:

```bash
# VM1
sed -i 's/\r$//' ~/run_rq3_lane.sh ~/rq3_assignment.tsv ~/rq3_vm1_watcher.sh ~/test_rq3_vm1_watcher.sh
bash ~/rq3_vm1_watcher.sh --dry-run
```

**PAUSE:** send the dry-run output. Check: exactly 1 loop process (`bash /home/User/run_rq3_resume.sh`), one
`run_experiment.py` process below it, 0 run-29 files present. After the go-ahead:

```bash
# VM1
tmux new-window -d -t rq3 -n watch "bash ~/rq3_vm1_watcher.sh; exec bash"
sleep 2; cat ~/rq3_watcher.log                       # WATCHING ...
```

When `START [29/33]` appears (checked every 60 s), the watcher stops the loop, then run 29 and its worker
processes, adds the `STOPPED` line to `~/rq3_times.log`, and deletes run 29's partial files. It finds
processes by parent: only what that loop started. If anything is unexpected (loop not found exactly once, loop
already past run 29, run 29 already complete) it changes nothing and says so in `~/rq3_watcher.log`.

Deleted, under `dynamic/`, only if written after run 29 started:

- `models_refactar/best_train_<k>_Random Forest_SM_BL_2_state_mev_pub_trained.pkl`
- `predictions_refactar/train_<k>_test_<k>_Random Forest_SM_BL_2_state_mev_pub_predictions.csv`
- `confusion_matrix_refactar/train_<k>_test_<k>_Random Forest_SM_BL_2_state_mev_pub_confusion_matrix.csv`
- `results_refactar/Random Forest_SM_BL_2_state_mev_pub_train_<k>_test_<k>_{binary,prob,my_auc_roc_prob}.png`

One window takes about 19 minutes, so normally there is nothing to delete.

**If run 28 (or another VM1 run) ended FAILED:** in VM1's `~/rq3_assignment.tsv` change that line's
`vm1-loop` and `-` to `vm1` and `a` (tab-separated), then `bash ~/run_rq3_lane.sh run vm1 a` in tmux.

## Part 5. Merge (only when both VMs have finished)

```bash
# VM2: all five DONE, then pack (refuses if any run is incomplete)
bash ~/run_rq3_lane.sh status | grep -E '^host|^vm2'
bash ~/run_rq3_lane.sh pack vm2
gcloud storage cp ~/rq3_out_vm2.tgz ~/rq3_times_vm2.log gs://elena-mlp-gpu2026/rq3_fanout/
```
```bash
# VM1: runs 1-28 DONE and nothing running, then unpack
bash ~/run_rq3_lane.sh status; pgrep -af '[r]un_experiment.py' || echo "nothing running"
gcloud storage cp gs://elena-mlp-gpu2026/rq3_fanout/rq3_out_vm2.tgz gs://elena-mlp-gpu2026/rq3_fanout/rq3_times_vm2.log ~/
bash ~/run_rq3_lane.sh unpack ~/rq3_out_vm2.tgz
bash ~/run_rq3_lane.sh status                        # 33 DONE
sort -s -k1,2 ~/rq3_times.log ~/rq3_times_vm2.log > ~/rq3_times_all.log
```

If the bucket refuses a VM, copy the two files through the laptop as in 1.2.

`unpack` checks every checksum, refuses the whole archive if **any** file already exists on VM1, moves the files
and checks again. Expected: 1,055 files (5 runs x 211: 35 models, 35 predictions, 35 confusion matrices, 105
plots, 1 summary). The `dynamic/results/*.log` files are not merged: their names do not identify a run.

Then copy `predictions_refactar` to the laptop (VM_RUN_RQ3.md, section 1) and check the row alignment, which
uses true labels only:

```powershell
cd "C:\Users\User\OneDrive\Lending Club Thesis\p2p-loan-dissertation"
python experiments\state_calibration\check_prediction_alignment.py dynamic_and_static\LR_RF_classification_scripts\classification_scripts\dynamic\predictions_refactar
```

Keep both VMs' files until this passes. **Only after Elena lifts the no-look rule** (decision 6):

```bash
# VM1: this computes metrics
cd ~/p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts
~/p2p/venv/bin/python aggregate_results.py dynamic --out-dir results_mev_pub
```

## Part 6. Records
Decisions, environment and check result: `CONTEXT.md` Section 24.
