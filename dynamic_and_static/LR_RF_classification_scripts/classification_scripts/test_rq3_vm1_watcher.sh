#!/usr/bin/env bash
# Test of rq3_vm1_watcher.sh with a fake loop in a temporary home folder. Safe on any VM: the watcher only
# accepts a loop started as "bash <home>/run_rq3_resume.sh", and <home> is the temporary folder here.
#   bash test_rq3_vm1_watcher.sh
set -u
W="$(cd "$(dirname "$0")" && pwd)/rq3_vm1_watcher.sh"
T=$(mktemp -d); export HOME="$T" RQ3_WATCH_INTERVAL=1
DYN=$T/p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts/dynamic
bad=0; t() { if [ "$2" = "$3" ]; then echo "ok    $1"; else echo "WRONG $1: got '$2', expected '$3'"; bad=1; fi; }
setup() {   # $1 = how long run 28 lasts
  rm -rf "${T:?}"/*; mkdir -p "$DYN"/{models,predictions,confusion_matrix,results}_refactar
  cat > "$T/run_experiment.py" <<'X'
sleep 1001 & sleep 1002 &
G="Random Forest_SM_BL_2_state_mev_pub"
if [ "$2" = SM_BL_2 ]; then
  touch "$D/models_refactar/best_train_0_${G}_trained.pkl" "$D/predictions_refactar/train_0_test_0_${G}_predictions.csv" \
        "$D/confusion_matrix_refactar/train_0_test_0_${G}_confusion_matrix.csv" "$D/results_refactar/${G}_train_0_test_0_prob.png"
  wait
else sleep "$SECS"; kill %1 %2; fi
X
  cat > "$T/run_rq3_resume.sh" <<'X'
i=28
for s in SM_BL_1 SM_BL_2 NEXT; do
  touch ~/.rq3_run_marker
  echo "$(date '+%F %T') START [$i/33] H3.2 Random Forest $s data_state_mev_pub (free 90 GB)" >> ~/rq3_times.log
  ( cd ~ && bash run_experiment.py "Random Forest" $s --mode dynamic --use-mev --mev-variant data_state_mev_pub --n-jobs 16 ) >> ~/out.log 2>&1
  echo "$(date '+%F %T') END   [$i/33] Random Forest $s data_state_mev_pub ok (35 windows, 0h0m)" >> ~/rq3_times.log
  i=$((i+1))
done
X
  # outputs of other runs, and an old file with run 29's name: none may be deleted
  touch "$DYN/models_refactar/best_train_0_Random Forest_SM_BL_2_state_mev_placebo_pub_trained.pkl" \
        "$DYN/models_refactar/best_train_0_Random Forest_SM_BL_1_state_mev_pub_trained.pkl" \
        "$DYN/models_refactar/best_train_0_Random Forest_SM_BL_2_mev_per_loan_pub_trained.pkl"
  touch -d '2026-10-01' "$DYN/predictions_refactar/train_9_test_9_Random Forest_SM_BL_2_state_mev_pub_predictions.csv"
  export D="$DYN" SECS="$1"
  bash "$T/run_rq3_resume.sh" & LOOP=$!
  sleep 1
}
# Only processes started with this test's temporary HOME: a real run on the same VM is never counted or killed.
mine() {
  local d
  for d in /proc/[0-9]*; do
    { tr '\0' '\n' < "$d/environ"; } 2>/dev/null | grep -qxF "HOME=$T" || continue
    { tr '\0\n' '  ' < "$d/cmdline"; } 2>/dev/null | grep -qE "$1" && echo "${d#/proc/}"
  done
}
fakes() { mine '^sleep 100[12] |run_experiment\.py Random Forest SM_BL_2 ' | grep -c .; }

echo "1. dry run during run 28"; setup 12
bash "$W" --dry-run | tee "$T/dry.txt" | sed 's/^/      /'
# (on Linux the loop's forked child has the same command line and is listed under the current run)
t "dry run finds the loop once" "$(grep -c 'exactly 1 expected, found 1)' "$T/dry.txt")" 1
t "dry run shows the loop's pid" "$(grep -A1 'exactly 1 expected' "$T/dry.txt" | tail -1 | awk '{print $1}')" "$LOOP"
t "loop still alive" "$([ -d /proc/$LOOP ] && echo yes)" yes
t "no watcher log written" "$([ -e "$T/rq3_watcher.log" ] && echo yes || echo no)" no

echo "2. real run: waits through run 28, stops at run 29"
bash "$W" > "$T/w.txt" 2>&1; t "exit code" $? 0
wait 2>/dev/null
t "run 28 finished" "$(grep -c 'END   \[28/33\].* ok ' "$T/rq3_times.log")" 1
t "run 29 never ended" "$(grep -c 'END   \[29/33\]' "$T/rq3_times.log")" 0
t "run 30 never started" "$(grep -c 'START \[30/33\]' "$T/rq3_times.log")" 0
t "STOPPED line is last" "$(tail -1 "$T/rq3_times.log" | cut -c21-)" "STOPPED by fan-out watcher before run 29 (runs 29-33 on VM2)"
t "loop gone" "$([ -d /proc/$LOOP ] && echo yes || echo no)" no
t "run 29 and its workers gone" "$(fakes)" 0
t "4 partial files deleted" "$(grep -c ' deleted [a-z_]*refactar/' "$T/w.txt")" 4
t "4 other files kept" "$(find "$DYN" -type f | wc -l | tr -d ' ')" 4

echo "3. refusals change nothing"; setup 60
echo "$(date '+%F %T') START [30/33] x" >> "$T/rq3_times.log"
bash "$W" > "$T/w.txt" 2>&1; t "loop past run 29: refuses" $? 6
t "loop still alive" "$([ -d /proc/$LOOP ] && echo yes)" yes
t "no STOPPED line" "$(grep -c STOPPED "$T/rq3_times.log")" 0
K=$(mine '^sleep (100[12]|60) |run_experiment\.py Random Forest SM_BL_1 ')
kill $LOOP; kill $K 2>/dev/null; wait 2>/dev/null
sed -i '/30\/33/d' "$T/rq3_times.log"
bash "$W" > "$T/w.txt" 2>&1; t "loop not running: exits" $? 5
rm -rf "$T"; [ $bad -eq 0 ] && echo "ALL WATCHER TESTS PASSED" || { echo "SOME TESTS FAILED"; exit 1; }
