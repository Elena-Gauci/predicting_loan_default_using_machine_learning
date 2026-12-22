#!/usr/bin/env bash
# RQ3 dynamic LR/RF fan-out: run one lane of rq3_assignment.tsv, report status, pack and merge.
# Guide: VM_RUN_FANOUT.md (2026-12-12; first version 2026-12-09).
#
#   bash run_rq3_lane.sh run <host> <lane> [--dry-run]      (n_jobs is always nproc = 16)
#        runs the lines of rq3_assignment.tsv with this host and lane, in 'order' (= the run number 1-33,
#        used in the log lines, so ~/rq3_times_vm2.log has the same format as VM1's ~/rq3_times.log).
#        Started again, it skips completed runs and repeats an interrupted one from window 0.
#        host vm2 refuses to start unless ~/rq3_repro/ACCEPTED exists (window-0 check) and the code and
#        inputs still equal VM1's (~/rq3_fanout).
#   bash run_rq3_lane.sh status
#        for all 33 configurations: assigned host/lane and the files present (counted, never read).
#   bash run_rq3_lane.sh pack <host>
#        ~/rq3_out_<host>.tgz: models, predictions, confusion matrices, plots and result CSV of every
#        configuration assigned to <host> (vm1 includes vm1-loop), plus SHA256SUMS. Refuses if any of
#        them is incomplete. Files are copied, never read.
#   bash run_rq3_lane.sh unpack <tgz>
#        verifies SHA256SUMS, refuses if any file already exists here, then moves the files in.
#
# Same rules as run_rq3_resume.sh: free disk >= 10 GB before each run; stop after 2 consecutive failures;
# a run is done only if python exits 0 and it wrote 35 .pkl, 35 predictions and the _dynamic.csv during
# the run; model output goes only to the lane log (no metrics on screen).

set -u
# mlp-cpu's ~/.bashrc sets thread variables for the MLP; VM1's LR/RF runs have none. Cleared here only.
unset OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS BLIS_NUM_THREADS VECLIB_MAXIMUM_THREADS NUMEXPR_NUM_THREADS

PY=~/p2p/venv/bin/python
CS=~/p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts
DYN=$CS/dynamic
HERE="$(cd "$(dirname "$0")" && pwd)"
ASSIGN="$HERE/rq3_assignment.tsv"
MIN_FREE_GB=10
MAX_CONSEC_FAIL=2
N_WINDOWS=35
RESUME_START="2026-12-09 20:45"     # LOOP START of run_rq3_resume.sh: files older than this are pre-crash

die() { echo "$*" >&2; exit 2; }

suffix_of() {
  case "$1" in
    data_mev_per_loan_pub)      echo "_mev_per_loan_pub" ;;
    data_state_mev_pub)         echo "_state_mev_pub" ;;
    data_state_mev_placebo_pub) echo "_state_mev_placebo_pub" ;;
    *) die "unknown variant $1" ;;
  esac
}

free_gb() { df -BG --output=avail "$DYN" | tail -1 | tr -dc '0-9'; }

# ---- assignment: read and validate ---------------------------------------------------------------
[ -f "$ASSIGN" ] || die "missing $ASSIGN"
# data lines: host lane order group variant classifier sampler (tab-separated)
ALL="$(grep -v '^#' "$ASSIGN" | tail -n +2)"

expected_keys() {
  for v in data_mev_per_loan_pub data_state_mev_pub data_state_mev_placebo_pub; do
    for clf in "Logistic Regression" "Random Forest"; do
      for s in baseline RU RO SM SM_BL_1 SM_BL_2; do
        if [ "$v" = data_state_mev_pub ] && [ "$clf" = "Logistic Regression" ]; then
          case "$s" in baseline|RU|RO) continue ;; esac
        fi
        printf '%s|%s|%s\n' "$v" "$clf" "$s"
      done
    done
  done | sort
}
got="$(printf '%s\n' "$ALL" | awk -F'\t' '{print $5"|"$6"|"$7}' | sort)"
[ "$(printf '%s\n' "$ALL" | wc -l)" -eq 33 ] || die "assignment: expected 33 lines"
[ "$got" = "$(expected_keys)" ] || die "assignment: configurations differ from the 33 expected (duplicate or missing line)"
bad="$(printf '%s\n' "$ALL" | awk -F'\t' '$1!="vm1-loop" && $1!="vm1" && $1!="vm2"')"
[ -z "$bad" ] || die "assignment: unknown host in: $bad"

tag_of() { echo "${2}_${3}$(suffix_of "$1")"; }     # variant clf sampler -> file tag

count_files() {   # tag -> "npkl npred csv(yes/no)", only files written since the resume start
  local tag="$1" npk npr res
  npk=$(find "$DYN/models_refactar" -maxdepth 1 -name "best_*_${tag}_trained.pkl" -newermt "$RESUME_START" | wc -l)
  npr=$(find "$DYN/predictions_refactar" -maxdepth 1 -name "*_${tag}_predictions.csv" -newermt "$RESUME_START" | wc -l)
  if [ -n "$(find "$DYN/results_refactar" -maxdepth 1 -name "${tag}_dynamic.csv" -newermt "$RESUME_START")" ]; then res=yes; else res=no; fi
  echo "$npk $npr $res"
}

running_same() {  # variant clf sampler -> 0 if a run_experiment.py process with these arguments is running
  pgrep -f "[r]un_experiment.py $2 $3 --mode dynamic --use-mev --mev-variant $1( |\$)" > /dev/null
}

CMD="${1:-}"; shift || true

# ---- status --------------------------------------------------------------------------------------------
if [ "$CMD" = status ]; then
  printf '%-9s %-4s %-8s %-27s %-20s %-8s %4s %5s %4s %s\n' host lane group variant classifier sampler pkl preds csv state
  while IFS=$'\t' read -r h l o g v clf s; do
    read -r npk npr res <<< "$(count_files "$(tag_of "$v" "$clf" "$s")")"
    if running_same "$v" "$clf" "$s"; then st=RUNNING
    elif [ "$npk" -eq $N_WINDOWS ] && [ "$npr" -eq $N_WINDOWS ] && [ "$res" = yes ]; then st=DONE
    elif [ "$npk" -eq 0 ] && [ "$npr" -eq 0 ] && [ "$res" = no ]; then st=-
    else st=INCOMPLETE; fi
    printf '%-9s %-4s %-8s %-27s %-20s %-8s %4s %5s %4s %s\n' "$h" "$l" "$g" "$v" "$clf" "$s" "$npk" "$npr" "$res" "$st"
  done <<< "$ALL"
  exit 0
fi

# ---- pack ------------------------------------------------------------------------------------------------
if [ "$CMD" = pack ]; then
  H="${1:-}"; case "$H" in vm1|vm2) ;; *) die "usage: $0 pack vm1|vm2" ;; esac
  LIST=$(mktemp)
  ok=1
  while IFS=$'\t' read -r h l o g v clf s; do
    [ "$h" = "$H" ] || { [ "$H" = vm1 ] && [ "$h" = vm1-loop ]; } || continue
    tag=$(tag_of "$v" "$clf" "$s")
    if running_same "$v" "$clf" "$s"; then echo "PACK: still running: $tag" >&2; ok=0; continue; fi
    read -r npk npr res <<< "$(count_files "$tag")"
    if [ "$npk" -ne $N_WINDOWS ] || [ "$npr" -ne $N_WINDOWS ] || [ "$res" != yes ]; then
      echo "PACK: incomplete: $tag (pkl=$npk preds=$npr csv=$res)" >&2; ok=0; continue
    fi
    ( cd "$DYN" && find models_refactar -maxdepth 1 -name "best_*_${tag}_trained.pkl" -newermt "$RESUME_START"
      find predictions_refactar -maxdepth 1 -name "*_${tag}_predictions.csv" -newermt "$RESUME_START"
      find confusion_matrix_refactar -maxdepth 1 -name "*_${tag}_confusion_matrix.csv" -newermt "$RESUME_START"
      find results_refactar -maxdepth 1 -name "${tag}_train_*.png" -newermt "$RESUME_START"
      echo "results_refactar/${tag}_dynamic.csv" ) >> "$LIST"
  done <<< "$ALL"
  [ "$ok" -eq 1 ] || { rm -f "$LIST"; die "nothing packed"; }
  ( cd "$DYN" && tr '\n' '\0' < "$LIST" | xargs -0 sha256sum > "$HOME/rq3_SHA256SUMS_$H" )
  tar -czf "$HOME/rq3_out_$H.tgz" -C "$DYN" -T "$LIST" -C "$HOME" "rq3_SHA256SUMS_$H"
  echo "packed $(wc -l < "$LIST") files -> ~/rq3_out_$H.tgz ($(du -h "$HOME/rq3_out_$H.tgz" | cut -f1))"
  rm -f "$LIST"; exit 0
fi

# ---- unpack ----------------------------------------------------------------------------------------------
if [ "$CMD" = unpack ]; then
  TGZ="${1:-}"; [ -f "$TGZ" ] || die "usage: $0 unpack <tgz>"
  T=$(mktemp -d "$HOME/rq3_unpack.XXXX")
  tar -xzf "$TGZ" -C "$T"
  SUMS=$(ls "$T"/rq3_SHA256SUMS_* 2>/dev/null | head -1); [ -n "$SUMS" ] || die "no SHA256SUMS in $TGZ ($T kept)"
  ( cd "$T" && sha256sum --quiet -c "$SUMS" ) || die "checksum mismatch ($T kept)"
  clash=0
  while read -r _ f; do
    f="${f#\*}"
    case "$f" in models_refactar/*|predictions_refactar/*|confusion_matrix_refactar/*|results_refactar/*) ;; *) echo "unexpected path $f" >&2; clash=1 ;; esac
    [ -e "$DYN/$f" ] && { echo "exists here, refusing to overwrite: $f" >&2; clash=1; }
  done < "$SUMS"
  [ "$clash" -eq 0 ] || die "nothing moved ($T kept)"
  while read -r _ f; do f="${f#\*}"; mv "$T/$f" "$DYN/$f"; done < "$SUMS"
  ( cd "$DYN" && sha256sum --quiet -c "$SUMS" ) || die "checksum mismatch after move"
  echo "moved and verified $(wc -l < "$SUMS") files"; cp "$SUMS" "$HOME/"; rm -rf "$T"; exit 0
fi

# ---- run -------------------------------------------------------------------------------------------------
[ "$CMD" = run ] || die "usage: $0 run <host> <lane> [--dry-run] | status | pack <host> | unpack <tgz>"
HOST="${1:-}"; LANE="${2:-}"; shift 2 || die "usage: $0 run <host> <lane> ..."
case "$HOST" in vm1|vm2) ;; vm1-loop) die "vm1-loop lines are run by run_rq3_resume.sh, not here" ;; *) die "host must be vm1 or vm2" ;; esac
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    *) die "unknown option $1" ;;
  esac
  shift
done
# Thread layout must equal every run so far (run_rq3_resume.sh, October): n_jobs = nproc = 16, no thread
# variables, so the main process refits with OpenBLAS at 16 threads and each grid worker gets 1
# (joblib: cpu_count // n_jobs). Any other layout changes LR results (window-0 check, 2026-12-09).
NJOBS=$(nproc)

if [ "$HOST" = vm1 ]; then TIMES=~/rq3_times.log; else TIMES=~/rq3_times_${HOST}.log; fi
OUT=~/rq3_lrrf_${HOST}_${LANE}.log
MARK=~/.rq3_marker_${HOST}_${LANE}
say() {
  local line; line="$(date '+%F %T') $*"; echo "$line"
  [ "$DRY" -eq 1 ] || echo "$line" >> "$TIMES" 2>/dev/null || echo "!!! LOG WRITE FAILED ($TIMES): $line" >&2
}

MINE="$(printf '%s\n' "$ALL" | awk -F'\t' -v h="$HOST" -v l="$LANE" '$1==h && $2==l' | sort -t$'\t' -k3,3n)"
[ -n "$MINE" ] || die "no lines for host $HOST lane $LANE"
N=$(printf '%s\n' "$MINE" | wc -l)

ok=1
[ -x "$PY" ] || { echo "PREFLIGHT: python not found at $PY" >&2; ok=0; }
[ -f "$CS/run_experiment.py" ] || { echo "PREFLIGHT: $CS/run_experiment.py missing" >&2; ok=0; }
[ "$NJOBS" -eq 16 ] || { echo "PREFLIGHT: nproc is $NJOBS, expected 16 (same thread layout as VM1)" >&2; ok=0; }
if [ "$HOST" = vm2 ] && [ ! -f ~/rq3_repro/ACCEPTED ]; then
  echo "PREFLIGHT: ~/rq3_repro/ACCEPTED missing: run the window-0 check first (VM_RUN_FANOUT.md, Part 2)" >&2; ok=0
fi
if [ "$HOST" = vm2 ]; then
  ( cd "$CS" && sha256sum --quiet -c ~/rq3_fanout/code_sha256.txt ) >&2 || { echo "PREFLIGHT: code differs from VM1's" >&2; ok=0; }
  ( cd "$DYN" && sha256sum --quiet -c ~/rq3_fanout/data_sha256.txt ) >&2 || { echo "PREFLIGHT: inputs differ from VM1's" >&2; ok=0; }
fi
if pgrep -f '[r]un_experiment.py' > /dev/null; then echo "PREFLIGHT: a run_experiment.py process is already running" >&2; ok=0; fi
is_done() {       # variant clf sampler -> 0 if complete: 35 models, 35 predictions and the result CSV
  [ "$(count_files "$(tag_of "$1" "$2" "$3")")" = "$N_WINDOWS $N_WINDOWS yes" ]
}
while IFS=$'\t' read -r h l o g v clf s; do
  for idx in info.csv sampling_info.csv; do
    f="$DYN/$v/$idx"; [ -f "$f" ] || { echo "PREFLIGHT: missing $f" >&2; ok=0; continue; }
    n=$(( $(wc -l < "$f") - 1 )); [ "$n" -eq $N_WINDOWS ] || { echo "PREFLIGHT: $f has $n windows" >&2; ok=0; }
  done
  f="$DYN/results_refactar/$(tag_of "$v" "$clf" "$s")_dynamic.csv"
  if [ -e "$f" ] && ! is_done "$v" "$clf" "$s"; then
    echo "PREFLIGHT: result file exists but the run is not complete, refusing: $f" >&2; ok=0
  fi
done <<< "$MINE"
FREE=$(free_gb)

if [ "$DRY" -eq 1 ]; then
  echo "DRY RUN $HOST/$LANE: $N runs, n_jobs=$NJOBS, free ${FREE} GB, times=$TIMES, output=$OUT"
  while IFS=$'\t' read -r h l o g v clf s; do
    if is_done "$v" "$clf" "$s"; then st="complete: will be skipped"; else st="will run"; fi
    printf '[%d/33]  %-8s %-20s %-8s %-27s %s\n' "$o" "$g" "$clf" "$s" "$v" "$st"
  done <<< "$MINE"
  if [ "$ok" -eq 1 ]; then echo "Preflight: all checks passed."; exit 0; else echo "Preflight: FAILED."; exit 1; fi
fi
[ "$ok" -eq 1 ] || die "Preflight failed; nothing launched."

say "LANE START $N runs, n_jobs=$NJOBS, free $(free_gb) GB"
consec=0
while IFS=$'\t' read -r h l o g v clf s; do
  tag=$(tag_of "$v" "$clf" "$s")
  if is_done "$v" "$clf" "$s"; then say "SKIP  [$o/33] $clf $s $v (already complete)"; continue; fi
  free=$(free_gb)
  if [ "$free" -lt $MIN_FREE_GB ]; then say "STOP free disk ${free} GB < ${MIN_FREE_GB} GB before run $o/33 ($tag)"; exit 3; fi
  touch "$MARK"; t0=$(date +%s)
  say "START [$o/33] $g $clf $s $v (free ${free} GB)"
  ( cd "$CS" && "$PY" run_experiment.py "$clf" "$s" --mode dynamic --use-mev \
      --mev-variant "$v" --n-jobs "$NJOBS" ) < /dev/null >> "$OUT" 2>&1
  rc=$?
  npk=$(find "$DYN/models_refactar" -maxdepth 1 -name "best_*_${tag}_trained.pkl" -newer "$MARK" | wc -l)
  npr=$(find "$DYN/predictions_refactar" -maxdepth 1 -name "*_${tag}_predictions.csv" -newer "$MARK" | wc -l)
  res="$DYN/results_refactar/${tag}_dynamic.csv"
  if [ -f "$res" ] && [ "$res" -nt "$MARK" ]; then hasres=yes; else hasres=no; fi
  dur=$(( $(date +%s) - t0 )); hm="$((dur/3600))h$(( (dur%3600)/60 ))m"
  if [ "$rc" -eq 0 ] && [ "$npk" -eq $N_WINDOWS ] && [ "$npr" -eq $N_WINDOWS ] && [ "$hasres" = yes ]; then
    consec=0; say "END   [$o/33] $clf $s $v ok ($N_WINDOWS windows, $hm)"
  else
    consec=$((consec+1))
    say "FAILED [$o/33] $clf $s $v rc=$rc pkl=$npk preds=$npr results_csv=$hasres ($hm)"
    if [ "$consec" -ge $MAX_CONSEC_FAIL ]; then say "STOP $consec consecutive failed runs"; exit 4; fi
  fi
done <<< "$MINE"
say "LANE END all $N runs attempted"
