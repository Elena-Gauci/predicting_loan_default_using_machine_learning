# Refit selected LightGBM models with whatever models.py is in the repo; writes nothing to the repo.
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
R=Path.home()/"mnt/p2p-loan-dissertation"; sys.path.insert(0,str(R/"experiments/resolved_holdout"))
sys.dont_write_bytecode=True
import common as C, arms as A, models as M, run
from sklearn.metrics import roc_auc_score
cfg=C.load_config(); rd=R/"results/experiments/resolved_holdout/20261209T094002Z_5b50f98"
arr,meta=run.load_cache(rd)
tm=C.to_month(pd.Series(arr["issue_d_train"]))
for s,a,t in [x.split(":") for x in sys.argv[1:]]:
    Xtr,_=A.build_arm_matrix(arr,meta,"train",a,cfg); Xte,_=A.build_arm_matrix(arr,meta,"test",a,cfg)
    y=C.TARGETS[t]
    r=M.fit_model("LightGBM",s,Xtr,arr[y+"_train"].astype(np.int64),tm,cfg,log=lambda m:None)
    auc=roc_auc_score(arr[y+"_test"],r.predictor.predict_proba(Xte))
    old=json.loads((rd/f"best_params/{t}/LightGBM_{s}_{a}.json").read_text())
    print(s,a,t,"trees",r.best_params["n_estimators"],"auc %.6f"%auc,"| stored",old["best_params"]["n_estimators"],"%.6f"%old["test_auroc"],"| %.0fs"%r.info["fit_seconds"],flush=True)
