import sys, json, shutil, os
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
H=Path.home()/"t"; R=Path.home()/"mnt/p2p-loan-dissertation"; T=Path.home()/"mnt/p2p-loan-thesis"
RR=R/"results/experiments/resolved_holdout"; old=RR/"20261209T094002Z_5b50f98"; new=RR/(H/"rid").read_text(); out=RR/(new.name+"_combined")
KEY={"model":["LR","RF","XGBoost","LightGBM","MLP"]}
out.mkdir(); src={}
for part in ("rq4","rq5"):
    (out/part).mkdir()
    for f in sorted((old/part).glob("*.csv")):
        o,n=pd.read_csv(f),pd.read_csv(new/part/f.name)
        if "model" in o:
            assert list(o.columns)==list(n.columns),f.name
            order=list(dict.fromkeys(zip(o.model,o.sampler)))
            assert len(o[o.model=="LightGBM"])==len(n),(f.name,len(o[o.model=="LightGBM"]),len(n))
            m=pd.concat([o[o.model!="LightGBM"],n])
            m["_k"]=[order.index(k) for k in zip(m.model,m.sampler)]
            m=m.sort_values("_k",kind="stable").drop(columns="_k")
            # every other model must be untouched
            a=m[m.model!="LightGBM"].reset_index(drop=True); b=o[o.model!="LightGBM"].reset_index(drop=True)
            pd.testing.assert_frame_equal(a,b); src[f"{part}/{f.name}"]="LightGBM rows: new run; other rows: old run"
        else:
            num=o.select_dtypes("number").columns; assert (o[num]-n[num]).abs().max().max()<1e-9,f.name
            m=o; src[f"{part}/{f.name}"]="old run (identical in the new run)"
        m.to_csv(out/part/f.name,index=False)
    for d,keep in ((old,lambda n:"LightGBM" not in n),(new,lambda n:"LightGBM" in n)):
        for p in (d/part).glob("*.png"):
            if keep(p.name): 
                if d is new or True: shutil.copyfile(p,out/part/p.name)
# unsuffixed figures = LR versions of the old run (copied above)
shutil.copyfile(old/"config.yaml",out/"config.yaml")
for t in ("default","early12"):
    (out/"best_params"/t).mkdir(parents=True)
    for p in (old/"best_params"/t).glob("*.json"): shutil.copyfile((new if "LightGBM" in p.name else old)/"best_params"/t/p.name,out/"best_params"/t/p.name)
# redrawn thesis figures: keep the ones already in the thesis for the other models, redraw LightGBM
sys.path.insert(0,str(R/"experiments/resolved_holdout")); import replot_thesis_figures as RP
tf=out/"thesis_figures"; tf.mkdir()
for s in ("per_month_auroc_citl","reliability_by_arm"):
    for m in ("","__LR_none","__RF_none","__XGBoost_none","__MLP_none"): shutil.copyfile(T/f"figures/resolved_holdout/{s}{m}.png",tf/f"{s}{m}.png")
pm,rel=pd.read_csv(out/"rq4/per_month.csv"),pd.read_csv(out/"rq4/reliability_bins.csv")
q=lambda d:d[(d.model=="LightGBM")&(d.sampler=="none")]
RP.plot_per_month(q(pm),tf/"per_month_auroc_citl__LightGBM_none.png"); RP.plot_reliability(q(rel),tf/"reliability_by_arm__LightGBM_none.png")
shutil.copytree(new/"h4_3",out/"h4_3")
(out/"MANIFEST.json").write_text(json.dumps({"run_id":out.name,"type":"combined tables, no fits of its own","created_utc":datetime.now(timezone.utc).isoformat(),
 "LightGBM_from":new.name,"other_models_from":old.name,"files":src,"why":"LightGBM refitted with early stopping on AUROC only (CONTEXT.md Section 30)"},indent=2),encoding="utf-8")
print(out.name,len(list((out/"best_params").rglob("*.json"))),len(src))
