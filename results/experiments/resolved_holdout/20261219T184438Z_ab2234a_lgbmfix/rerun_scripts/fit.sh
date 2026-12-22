. $HOME/t/env.sh; cd $REPO; S=$(date +%s)
for s in none RU RO; do for t in default early12; do for a in A B C D D_placebo; do
 [ -f results/experiments/resolved_holdout/$RID/best_params/$t/LightGBM_${s}_$a.json ] && continue
 [ $(( $(date +%s)-S )) -gt ${LIM:-100} ] && { echo PAUSED; exit; }
 $PY experiments/resolved_holdout/run.py --stage fit --model LightGBM --sampler $s --arm $a --target $t --run-id $RID 2>&1 | grep -E "done|Error|rror:" | sed -E "s/best params.*'n_estimators': ([0-9]+).*; test/trees \1 test/;s/^/$s $t $a /"
done; done; done; echo ALL_FITS_DONE
