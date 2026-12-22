#!/usr/bin/env bash
# RQ3 fan-out, VM1: stop the running loop when it reaches run 29 (runs 29-33 are done on VM2).
# Guide: VM_RUN_FANOUT.md, Part 4.
#   bash ~/rq3_vm1_watcher.sh --dry-run    print processes and paths; change nothing
#   bash ~/rq3_vm1_watcher.sh              check the times log every 60 s and act once
#
# Nothing is touched until "START [29/33]" is the last START line of ~/rq3_times.log. Then:
#   1. stop the loop (only the process "bash <home>/run_rq3_resume.sh"), so nothing new starts;
#   2. stop run 29 and its worker processes (only processes started by that loop);
#   3. append a STOPPED line to ~/rq3_times.log;
#   4. delete run 29's partial outputs, only files written after run 29 started.
# If anything is not as expected it changes nothing and says so.
set -u

DRY=0
case "${1:-}" in "") ;; --dry-run) DRY=1 ;; *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;; esac

STOP_RUN=29
LOOP_CMD="bash $HOME/run_rq3_resume.sh"
RUN_PATTERN='run_experiment\.py Random Forest SM_BL_2 --mode dynamic --use-mev --mev-variant data_state_mev_pub( |$)'
TAG="Random Forest_SM_BL_2_state_mev_pub"
DYN=$HOME/p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts/dynamic
TIMES=$HOME/rq3_times.log
MARKER=$HOME/.rq3_run_marker          # touched by the loop just before each START line
WLOG=$HOME/rq3_watcher.log
INTERVAL=${RQ3_WATCH_INTERVAL:-60}

say() { local l; l="$(date '+%F %T') $*"; echo "$l"; [ "$DRY" -eq 1 ] || echo "$l" >> "$WLOG"; }
cmd_of()  { { tr '\0\n' '  ' < "/proc/$1/cmdline"; } 2>/dev/null | sed 's/ *$//'; }
ppid_of() { awk '/^PPid:/{print $2}' "/proc/$1/status" 2>/dev/null; }
all_pids() { local d; for d in /proc/[0-9]*; do echo "${d#/proc/}"; done; }

loop_pid() {      # the loop's main process (a forked child has the same command line: skip it)
  local p
  for p in $(all_pids); do
    [ "$(cmd_of "$p")" = "$LOOP_CMD" ] || continue
    [ "$(cmd_of "$(ppid_of "$p")")" = "$LOOP_CMD" ] && continue
    echo "$p"
  done
}

descendants() {   # every process below pid $1
  local map todo="$1" p kids
  map=$(for p in $(all_pids); do echo "$p $(ppid_of "$p")"; done)
  while [ -n "$todo" ]; do
    set -- $todo; p=$1; shift; todo="$*"
    kids=$(echo "$map" | awk -v P="$p" '$2==P{print $1}')
    [ -n "$kids" ] && { echo "$kids"; todo="$todo $(echo $kids)"; }
  done
}

show() { local p; for p in "$@"; do echo "    $p  $(cmd_of "$p" | cut -c1-150)"; done; }
alive() { local p; for p in "$@"; do [ -d "/proc/$p" ] && echo "$p"; done; }
last_start() { grep -E 'START \[[0-9]+/33\]' "$TIMES" 2>/dev/null | tail -1; }
run_no() { echo "$1" | sed -E 's/.*START \[([0-9]+)\/33\].*/\1/'; }

outputs() {       # run 29's output files; extra find arguments in $@
  ( cd "$DYN" 2>/dev/null || exit 0
    find models_refactar           -maxdepth 1 -type f -name "best_train_*_${TAG}_trained.pkl" "$@"
    find predictions_refactar      -maxdepth 1 -type f -name "train_*_test_*_${TAG}_predictions.csv" "$@"
    find confusion_matrix_refactar -maxdepth 1 -type f -name "train_*_test_*_${TAG}_confusion_matrix.csv" "$@"
    find results_refactar          -maxdepth 1 -type f -name "${TAG}_train_*_test_*.png" "$@" ) 2>/dev/null
}

# ---- dry run --------------------------------------------------------------------------------------
if [ "$DRY" -eq 1 ]; then
  echo "DRY RUN: nothing is stopped, written or deleted."
  echo "Last START line: $(last_start)"
  L=$(loop_pid); n=$(echo "$L" | grep -c .)
  echo "Loop process that would be stopped (exactly 1 expected, found $n):"; show $L
  if [ "$n" -eq 1 ]; then
    D=$(descendants "$L")
    echo "Processes of the current run ($(echo "$D" | grep -c .)). They are left alone now; at run $STOP_RUN the same list for run $STOP_RUN is stopped:"
    show $D
  fi
  echo "At run $STOP_RUN one of them must match: $RUN_PATTERN"
  echo "Line appended to $TIMES:"
  echo "    <timestamp> STOPPED by fan-out watcher before run 29 (runs 29-33 on VM2)"
  echo "Files deleted, under $DYN, only if written after run $STOP_RUN started:"
  echo "    models_refactar/best_train_<k>_${TAG}_trained.pkl"
  echo "    predictions_refactar/train_<k>_test_<k>_${TAG}_predictions.csv"
  echo "    confusion_matrix_refactar/train_<k>_test_<k>_${TAG}_confusion_matrix.csv"
  echo "    results_refactar/${TAG}_train_<k>_test_<k>_{binary,prob,my_auc_roc_prob}.png"
  echo "Such files present now (0 expected): $(outputs | grep -c .)"; outputs | sed 's/^/    /'
  [ "$n" -eq 1 ] || { echo "PROBLEM: the loop was not found exactly once."; exit 5; }
  exit 0
fi

# ---- wait for run 29 --------------------------------------------------------------------------------
say "WATCHING $TIMES every ${INTERVAL}s for START [$STOP_RUN/33]"
while :; do
  S=$(last_start); N=$(run_no "$S")
  [ -n "$N" ] && [ "$N" -ge "$STOP_RUN" ] && break
  if [ -z "$(loop_pid)" ]; then
    say "EXIT the loop is not running (last: ${S:-none}); nothing done"; exit 5
  fi
  sleep "$INTERVAL"
done
refuse() { say "REFUSED $*. Nothing was stopped or deleted: check by hand."; exit 6; }

L=""; RUNPID=""
for _ in $(seq 1 30); do      # the loop writes START just before it launches python
  [ "$(run_no "$(last_start)")" = "$STOP_RUN" ] || refuse "the loop is past run $STOP_RUN"
  L=$(loop_pid)
  [ "$(echo "$L" | grep -c .)" -eq 1 ] || refuse "loop process not found exactly once (${L:-none})"
  for p in $(descendants "$L"); do
    if cmd_of "$p" | grep -qE "$RUN_PATTERN"; then RUNPID=$p; break; fi
  done
  [ -n "$RUNPID" ] && break
  sleep 1
done
[ -n "$RUNPID" ] || refuse "no process of run $STOP_RUN under loop $L"
[ -e "$DYN/results_refactar/${TAG}_dynamic.csv" ] && refuse "run $STOP_RUN already has a result file"

# ---- act ----------------------------------------------------------------------------------------------
say "FOUND $(last_start)"
PIDS=$(descendants "$L")
say "stopping loop $L"
kill -TERM "$L"
for _ in $(seq 1 10); do [ -d "/proc/$L" ] || break; sleep 1; done
[ -d "/proc/$L" ] && { kill -KILL "$L"; sleep 1; }
PIDS=$(printf '%s\n' $PIDS $RUNPID $(descendants "$RUNPID") | sort -un)
say "stopping run $STOP_RUN: $(echo $PIDS)"
kill -TERM $PIDS 2>/dev/null
for _ in $(seq 1 30); do [ -z "$(alive $PIDS)" ] && break; sleep 1; done
LEFT=$(alive $PIDS)
[ -n "$LEFT" ] && { say "still running after 30 s, killing: $(echo $LEFT)"; kill -KILL $LEFT 2>/dev/null; sleep 2; }
LEFT=$(alive $PIDS $L)
[ -z "$LEFT" ] || { say "PROBLEM still running: $(echo $LEFT). No file deleted."; exit 7; }

echo "$(date '+%F %T') STOPPED by fan-out watcher before run 29 (runs 29-33 on VM2)" >> "$TIMES"

START_S=$(date -d "$(last_start | cut -c1-19)" +%s); MARK_S=$(stat -c %Y "$MARKER" 2>/dev/null || echo 0)
DIFF=$((START_S - MARK_S))
if [ "$DIFF" -lt -5 ] || [ "$DIFF" -gt 60 ]; then
  say "PROBLEM the run marker does not match the START line (${DIFF}s). No file deleted; run-29 files: $(outputs | grep -c .)"; exit 8
fi
n=0
while IFS= read -r f; do [ -n "$f" ] || continue; rm -f -- "$DYN/$f" && { n=$((n+1)); say "deleted $f"; }; done <<< "$(outputs -newer "$MARKER")"
say "deleted $n partial files of run $STOP_RUN; left: $(outputs | grep -c .)"
grep -qE 'END +\[28/33\].* ok ' "$TIMES" || say "NOTE run 28 has no 'ok' END line: it must be repeated on VM1 (guide, Part 4)"
say "DONE VM1 is finished with its runs"
