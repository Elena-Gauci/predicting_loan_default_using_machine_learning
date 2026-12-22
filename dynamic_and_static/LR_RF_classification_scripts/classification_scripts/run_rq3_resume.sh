#!/usr/bin/env bash
# RQ3 dynamic LR/RF: resume after the 2026-12-09 disk-full crash (OSError Errno 28).
# Runs the 33 unfinished configurations, each from window 0:
#   H3.1 national  (data_mev_per_loan_pub)      12 runs
#   H3.2 state     (data_state_mev_pub)          9 runs  (LR baseline/RU/RO finished on 2026-12-09: excluded)
#   placebo        (data_state_mev_placebo_pub) 12 runs
# Order: first baseline/RU/RO/SM (21 runs, H3.1 -> H3.2 -> placebo), then SM_BL_1/SM_BL_2
# (12 runs, H3.1 -> H3.2 -> placebo).
#
# Usage (on the CPU VM, inside tmux):
#   bash ~/run_rq3_resume.sh --dry-run    # list the 33 runs and the preflight checks; runs nothing
#   bash ~/run_rq3_resume.sh              # launch
#
# Safety rules:
#   - before each run: stop if free disk < 10 GB (logged);
#   - stop after 2 consecutive failed runs;
#   - a run counts as done only if python exits 0 AND it wrote 35 model .pkl, 35 predictions files
#     and the _dynamic.csv during this run (files are counted, never read);
#   - refuses to start if any target _dynamic.csv already exists, or if run_experiment.py is running;
#   - START/END/FAILED/STOP lines go to the terminal and to ~/rq3_times.log; model output goes only
#     to ~/rq3_lrrf.log (no-look rule: no metrics on screen).

set -u

DRY=0
case "${1:-}" in
  "") ;;
  --dry-run) DRY=1 ;;
  *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac

PY=~/p2p/venv/bin/python
CS=~/p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts
DYN=$CS/dynamic
TIMES=~/rq3_times.log
OUT=~/rq3_lrrf.log
MIN_FREE_GB=10
MAX_CONSEC_FAIL=2
N_WINDOWS=35
NJOBS=$(nproc)

say() {
  local line
  line="$(date '+%F %T') $*"
  echo "$line"
  if [ "$DRY" -eq 0 ]; then
    echo "$line" >> "$TIMES" 2>/dev/null || echo "!!! LOG WRITE FAILED ($TIMES): $line" >&2
  fi
}

suffix_of() {
  case "$1" in
    data_mev_per_loan_pub)      echo "_mev_per_loan_pub" ;;
    data_state_mev_pub)         echo "_state_mev_pub" ;;
    data_state_mev_placebo_pub) echo "_state_mev_placebo_pub" ;;
    *) echo "unknown variant $1" >&2; exit 2 ;;
  esac
}

group_of() {
  case "$1" in
    data_mev_per_loan_pub)      echo "H3.1" ;;
    data_state_mev_pub)         echo "H3.2" ;;
    data_state_mev_placebo_pub) echo "placebo" ;;
  esac
}

free_gb() { df -BG --output=avail "$DYN" | tail -1 | tr -dc '0-9'; }

# ---- the 33 runs, in order ----------------------------------------------------------------
# Phase 1: baseline/RU/RO/SM (21 runs), H3.1 -> H3.2 -> placebo.
# Phase 2: SM_BL_1/SM_BL_2 (12 runs, the slowest), H3.1 -> H3.2 -> placebo.
RUNS=()
for phase in 1 2; do
  if [ "$phase" -eq 1 ]; then SAMPLERS="baseline RU RO SM"; else SAMPLERS="SM_BL_1 SM_BL_2"; fi
  for v in data_mev_per_loan_pub data_state_mev_pub data_state_mev_placebo_pub; do
    for clf in "Logistic Regression" "Random Forest"; do
      for s in $SAMPLERS; do
        if [ "$v" = data_state_mev_pub ] && [ "$clf" = "Logistic Regression" ]; then
          case "$s" in baseline|RU|RO) continue ;; esac   # finished 2026-12-09
        fi
        RUNS+=("$v|$clf|$s")
      done
    done
  done
done
if [ "${#RUNS[@]}" -ne 33 ]; then echo "internal error: ${#RUNS[@]} runs, expected 33" >&2; exit 2; fi

# ---- preflight -------------------------------------------------------------------------------
ok=1
[ -x "$PY" ] || { echo "PREFLIGHT: python not found at $PY" >&2; ok=0; }
[ -f "$CS/run_experiment.py" ] || { echo "PREFLIGHT: $CS/run_experiment.py missing" >&2; ok=0; }
for v in data_mev_per_loan_pub data_state_mev_pub data_state_mev_placebo_pub; do
  for idx in info.csv sampling_info.csv; do
    f="$DYN/$v/$idx"
    if [ ! -f "$f" ]; then echo "PREFLIGHT: missing $f" >&2; ok=0; continue; fi
    n=$(( $(wc -l < "$f") - 1 ))
    [ "$n" -eq "$N_WINDOWS" ] || { echo "PREFLIGHT: $f has $n windows, expected $N_WINDOWS" >&2; ok=0; }
  done
done
for s in baseline RU RO; do
  f="$DYN/results_refactar/Logistic Regression_${s}_state_mev_pub_dynamic.csv"
  [ -f "$f" ] || { echo "PREFLIGHT: excluded run has no result file: $f" >&2; ok=0; }
done
for r in "${RUNS[@]}"; do
  IFS='|' read -r v clf s <<< "$r"
  f="$DYN/results_refactar/${clf}_${s}$(suffix_of "$v")_dynamic.csv"
  [ -e "$f" ] && { echo "PREFLIGHT: result already exists, refusing to overwrite: $f" >&2; ok=0; }
done
if pgrep -f run_experiment.py > /dev/null; then echo "PREFLIGHT: run_experiment.py is already running" >&2; ok=0; fi
FREE=$(free_gb)

if [ "$DRY" -eq 1 ]; then
  echo "DRY RUN: nothing is executed. Free disk now: ${FREE} GB (stop threshold ${MIN_FREE_GB} GB)."
  echo "python=$PY  n_jobs=$NJOBS  times log=$TIMES  model output=$OUT"
  echo "cd \"$CS\" then, for each run:"
  echo "  $PY run_experiment.py \"<clf>\" <sampler> --mode dynamic --use-mev --mev-variant <variant> --n-jobs $NJOBS >> $OUT 2>&1"
  echo
  i=0
  for r in "${RUNS[@]}"; do
    i=$((i+1)); IFS='|' read -r v clf s <<< "$r"
    printf '%2d/33  %-8s %-20s %-8s %s\n' "$i" "$(group_of "$v")" "$clf" "$s" "$v"
  done
  echo
  if [ "$ok" -eq 1 ]; then echo "Preflight: all checks passed."; else echo "Preflight: FAILED (see messages above)."; exit 1; fi
  exit 0
fi

[ "$ok" -eq 1 ] || { echo "Preflight failed; nothing launched." >&2; exit 1; }

# ---- run ---------------------------------------------------------------------------------------
# The crashed log ends mid-line ("... end   R", no newline): close that line first.
if [ -s "$TIMES" ] && [ -n "$(tail -c1 "$TIMES")" ]; then echo >> "$TIMES"; fi
say "LOOP START resume 33 runs (non-SM_BL then SM_BL; each H3.1 -> H3.2 -> placebo), n_jobs=$NJOBS, free ${FREE} GB"
consec=0
i=0
for r in "${RUNS[@]}"; do
  i=$((i+1)); IFS='|' read -r v clf s <<< "$r"
  tag="${clf}_${s}$(suffix_of "$v")"

  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then
    say "STOP free disk ${free} GB < ${MIN_FREE_GB} GB before run $i/33 ($clf $s $v); runs $i-33 not started"
    exit 3
  fi

  marker="$HOME/.rq3_run_marker"
  touch "$marker"
  t0=$(date +%s)
  say "START [$i/33] $(group_of "$v") $clf $s $v (free ${free} GB)"

  ( cd "$CS" && "$PY" run_experiment.py "$clf" "$s" --mode dynamic --use-mev \
      --mev-variant "$v" --n-jobs "$NJOBS" ) >> "$OUT" 2>&1
  rc=$?

  npk=$(find "$DYN/models_refactar" -maxdepth 1 -name "best_train_*_${tag}_trained.pkl" -newer "$marker" | wc -l)
  npr=$(find "$DYN/predictions_refactar" -maxdepth 1 -name "*_${tag}_predictions.csv" -newer "$marker" | wc -l)
  res="$DYN/results_refactar/${tag}_dynamic.csv"
  if [ -f "$res" ] && [ "$res" -nt "$marker" ]; then hasres=yes; else hasres=no; fi
  dur=$(( $(date +%s) - t0 )); hm="$((dur/3600))h$(( (dur%3600)/60 ))m"

  if [ "$rc" -eq 0 ] && [ "$npk" -eq "$N_WINDOWS" ] && [ "$npr" -eq "$N_WINDOWS" ] && [ "$hasres" = yes ]; then
    consec=0
    say "END   [$i/33] $clf $s $v ok ($N_WINDOWS windows, $hm)"
  else
    consec=$((consec+1))
    say "FAILED [$i/33] $clf $s $v rc=$rc pkl=$npk preds=$npr results_csv=$hasres ($hm)"
    say "END   [$i/33] $clf $s $v"
    if [ "$consec" -ge "$MAX_CONSEC_FAIL" ]; then
      say "STOP $consec consecutive failed runs; runs $((i+1))-33 not started"
      exit 4
    fi
  fi
done
say "LOOP END all 33 runs attempted"
