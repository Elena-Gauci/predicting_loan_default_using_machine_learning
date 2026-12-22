#!/usr/bin/env bash
# =====================================================================
# Resolved temporal holdout (RQ4, RQ5): rerun with publication-timed
# national MEVs (arm C) and state MEVs (arms D, D_placebo), without the
# three SMOTE samplers. Runs on mlp-cpu inside tmux.
#   a) 50 fits, sampler "none"      b) finalize, copy results to bucket
#   c) 100 fits, samplers RU, RO    d) finalize, copy whole run folder
# Safe to start again after an interruption: complete fits are skipped.
# Progress: tail -n 5 ~/resolved_times.log
# =====================================================================
set -uo pipefail

REPO="${REPO:-$HOME/p2p-loan-dissertation}"
PY="${PY:-$HOME/resolved-venv/bin/python}"
RUN="20261209T094002Z_5b50f98"
BUCKET="${BUCKET:-gs://elena-mlp-gpu2026/resolved_holdout}"
TIMES="$HOME/resolved_times.log"     # start/end/failed lines only
OUT="$HOME/resolved_console.log"     # model output (contains metrics)
RUNPY="experiments/resolved_holdout/run.py"
ROOT="results/experiments/resolved_holdout"

# mlp-cpu sets thread variables for the MLP reruns; LR/RF use 16 parallel jobs instead
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS TF_NUM_INTRAOP_THREADS TF_NUM_INTEROP_THREADS
export MPLBACKEND=Agg                # figures without a display

log() { echo "$(date -u '+%F %T') UTC  $*" | tee -a "$TIMES"; }
cd "$REPO" || { log "STOP: $REPO not found"; exit 1; }
[ -d "$ROOT/$RUN/predictions/_cache" ] || { log "STOP: run folder $RUN has no cache"; exit 1; }

# Fit every model x arm x target for the given samplers; prints the number of failures
fit_samplers() {
  local failed=0 s m a t
  for s in "$@"; do for m in LR RF XGBoost LightGBM MLP; do
    for a in A B C D D_placebo; do for t in default early12; do
      if [ -f "$ROOT/$RUN/best_params/$t/${m}_${s}_${a}.json" ]; then continue; fi
      log "START $m $s $a $t"
      if "$PY" "$RUNPY" --stage fit --model "$m" --sampler "$s" --arm "$a" --target "$t" \
              --run-id "$RUN" --n-jobs 16 >> "$OUT" 2>&1
      then log "END   $m $s $a $t"; else log "FAILED $m $s $a $t"; failed=$((failed+1)); fi
    done; done
  done; done
  return "$failed"
}

# Run the fits, retry the failed ones once, and stop if any is still missing
fit_or_stop() {
  fit_samplers "$@" && return 0
  log "Retrying the failed fits once"
  fit_samplers "$@" || { log "STOP: fits still failing, see $OUT"; exit 1; }
}

finalize() {
  log "START finalize ($1)"
  "$PY" "$RUNPY" --stage finalize --run-id "$RUN" >> "$OUT" 2>&1 || { log "STOP: finalize failed, see $OUT"; exit 1; }
  log "END   finalize ($1)"
}

# Copy an archive to the bucket; a failed copy does not stop the run
to_bucket() {
  if gcloud storage cp "$1" "$BUCKET/" >> "$OUT" 2>&1
  then log "COPIED $(basename "$1")"; else log "COPY FAILED $(basename "$1") (file is still on the VM)"; return 1; fi
}

log "RUN STARTED (commit $(git rev-parse --short HEAD))"
fit_or_stop none
finalize "no resampling"
tar -czf "$HOME/resolved_none.tgz" --exclude="$RUN/predictions" --exclude="$RUN/models" -C "$ROOT" "$RUN"
to_bucket "$HOME/resolved_none.tgz"
log "MAIN-TEXT RESULTS READY"

fit_or_stop RU RO
finalize "none, RU, RO"
tar -czf "$HOME/resolved_all.tgz" -C "$ROOT" "$RUN"
to_bucket "$HOME/resolved_all.tgz"
log "ALL DONE: 150 fits"
