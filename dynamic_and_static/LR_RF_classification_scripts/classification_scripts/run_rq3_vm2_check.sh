#!/usr/bin/env bash
# RQ3 fan-out, VM2 (mlp-cpu): machine check before any run. Guide: VM_RUN_FANOUT.md, Part 2.
#   bash ~/run_rq3_vm2_check.sh [label]     (label: vm2 = native, vm2docker = Ubuntu 24.04 container)
# 1. code, inputs and library versions equal VM1's (files written by the VM1 step of the guide);
# 2. refits window 0 of two finished H3.1 runs (RF SM, LR baseline) and compares with VM1's stored model
#    and predictions. No labels against predictions, no metric.
# Writes only to ~/rq3_repro. Creates ~/rq3_repro/ACCEPTED only if both runs are identical.
set -u
# mlp-cpu's ~/.bashrc sets these for the MLP runs; VM1's LR/RF runs had none. Cleared in this script only.
unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS BLIS_NUM_THREADS VECLIB_MAXIMUM_THREADS NUMEXPR_NUM_THREADS

PY=~/p2p/venv/bin/python
CS=~/p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts
IN=~/rq3_fanout
OUT=~/rq3_repro
LABEL="${1:-vm2}"
SITE=~/p2p/venv/lib/python3.11/site-packages
mkdir -p "$OUT"; rm -f "$OUT/ACCEPTED"

ok=1
check() { if [ "$2" -eq 0 ]; then echo "PASS  $1"; else echo "FAIL  $1"; ok=0; fi; }
[ "$(nproc)" -eq 16 ]; check "16 CPUs" $?
[ "$(git -C ~/p2p-loan-dissertation rev-parse HEAD)" = "$(cat "$IN/vm1_commit.txt")" ]; check "same commit as VM1" $?
( cd "$CS" && sha256sum --quiet -c "$IN/code_sha256.txt" ); check "code files equal VM1's" $?
( cd "$CS/dynamic" && sha256sum --quiet -c "$IN/data_sha256.txt" ); r=$?; check "$(wc -l < "$IN/data_sha256.txt") input and reference files equal VM1's" $r
diff <(sort "$IN/vm1_freeze.txt") <("$PY" -m pip freeze | sort); check "library versions equal VM1's" $?
[ "$("$PY" --version)" = "$(cat "$IN/vm1_python.txt")" ]; check "Python version equals VM1's" $?
[ "$(sha256sum < "$(readlink -f "$PY")")" = "$(cat "$IN/vm1_python_sha256.txt")" ]; check "Python program file equals VM1's" $?
( cd "$SITE" && sha256sum --quiet -c "$IN/native_sha256.txt" ); r=$?; check "$(wc -l < "$IN/native_sha256.txt") compiled library files equal VM1's" $r
if pgrep -f '[r]un_gpu2026_loop|[r]un_experiment.py' > /dev/null; then false; else true; fi; check "no other model run on this VM" $?
# Known difference on native mlp-cpu (glibc 2.35 vs 2.39): reported, not a reason to stop.
if [ "$(sha256sum < /lib/x86_64-linux-gnu/libm.so.6)" = "$(cat "$IN/vm1_libm_sha256.txt")" ]; then echo "INFO  system maths library (libm) equals VM1's"
else echo "INFO  system maths library (libm) differs from VM1's"; fi
[ "$ok" -eq 1 ] || { echo "Stopped: nothing was fitted."; exit 1; }

verdict() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["verdict"])' "$1" 2>/dev/null || echo "NO RESULT"; }
rf_json="$OUT/${LABEL}_Random_Forest_SM_mev_per_loan_pub_w0.json"
lr_json="$OUT/${LABEL}_Logistic_Regression_baseline_mev_per_loan_pub_w0.json"
rm -f "$rf_json" "$lr_json"
echo "refitting H3.1 LR baseline, window 0"
"$PY" ~/repro_window0.py "Logistic Regression" baseline data_mev_per_loan_pub --label "$LABEL" > "$OUT/${LABEL}_lr.out" 2>&1
echo "refitting H3.1 RF SM, window 0"
"$PY" ~/repro_window0.py "Random Forest" SM data_mev_per_loan_pub --label "$LABEL" > "$OUT/${LABEL}_rf.out" 2>&1
LR=$(verdict "$lr_json"); RF=$(verdict "$rf_json")

"$PY" - "$lr_json" "$rf_json" <<'PY'
import json, os, sys
for f in sys.argv[1:]:
    if not os.path.exists(f):
        print("missing:", f); continue
    d = json.load(open(f)); c = d["config"]
    print(f"\n{c['classifier']} {c['sampler']}: {d['verdict']}")
    for k in ("cpu", "refit_seconds", "best_params_identical", "trees_identical", "max_abs_delta_coef",
              "max_abs_delta_p", "stored_predictions", "blas_main_process"):
        if k in d:
            print(f"  {k}: {d[k]}")
PY
echo; echo "VM1 time for the same windows (fit plus loading):"; cat "$IN/vm1_window0_minutes.txt"; echo

case "$LR" in BYTE_IDENTICAL) lr_ok=1 ;; *) lr_ok=0 ;; esac
case "$RF" in BYTE_IDENTICAL|MODEL_IDENTICAL) rf_ok=1 ;; *) rf_ok=0 ;; esac
if [ $lr_ok -eq 1 ] && [ $rf_ok -eq 1 ]; then
  echo "accepted $(date '+%F %T') $LABEL LR=$LR RF=$RF" > "$OUT/ACCEPTED"; echo "RESULT: both identical. VM2 can take runs 29-33."
elif [ $rf_ok -eq 1 ]; then echo "RESULT: RF identical, LR not ($LR). Next: the container check (guide, 2b), or the swap if this was the container."; exit 3
else echo "RESULT: RF not identical ($RF), LR $LR. Stop."; exit 4; fi
