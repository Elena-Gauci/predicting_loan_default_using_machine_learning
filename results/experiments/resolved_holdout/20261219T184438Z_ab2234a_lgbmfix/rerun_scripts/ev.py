# Runs the repo's evaluation functions unchanged; each finished piece is cached on disk (only speed/resume).
import sys, os, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import pandas as pd, joblib
R=Path.home()/"mnt/p2p-loan-dissertation"; sys.path.insert(0,str(R/"experiments/resolved_holdout")); os.chdir(R)
import common as C, run, evaluate as E
sys.path.insert(0,str(Path.home()/"t")); import fast, numpy as np
import experiments.common.bootstrap as BS
SLOW=joblib.Memory(str(Path.home()/"t/cache"),verbose=0).cache(E.cluster_bootstrap_ci)
BS.roc_auc_score=fast.auc; E.roc_auc_score=fast.auc; E.average_precision_score=fast.ap
_cb,_sa,_o51,_o52=E.cluster_bootstrap_ci,E.single_arm_ci,E.h51,E.h52_dedicated_vs_general
def cbc(y,a,b,cl,**k): return _cb(y,fast.codes(a),fast.codes(b),cl,**k)
def sac(y,p,cl,**k): return _sa(y,fast.codes(p),cl,**k)
def coded(d): return {k:v.assign(y_proba=fast.codes(v["y_proba"])) for k,v in d.items()}
def f51(rd,cfg,preds,horizon,flags): return _o51(rd,cfg,coded(preds),horizon,flags)
def f52(cfg,gen,ded): return _o52(cfg,coded(gen),coded(ded))
E.cluster_bootstrap_ci,E.single_arm_ci,E.h51,E.h52_dedicated_vs_general=cbc,sac,f51,f52
mem=joblib.Memory(str(Path.home()/"t/cache2"),verbose=0)
E.cluster_bootstrap_ci=mem.cache(E.cluster_bootstrap_ci); E.single_arm_ci=mem.cache(E.single_arm_ci)
E.CAL.paired_bootstrap=mem.cache(E.CAL.paired_bootstrap)
_h51=mem.cache(E.h51,ignore=["rd"]); _h52=mem.cache(E.h52_dedicated_vs_general)
def h51(rd,cfg,preds,horizon,flags):
    ks=sorted({k[:2] for k in preds}); parts=[_h51(rd,cfg,{k:v for k,v in preds.items() if k[:2]==g},horizon,flags) for g in ks]
    return (pd.concat([p[0] for p in parts],ignore_index=True),pd.concat([p[1] for p in parts],ignore_index=True),parts[0][2])
def h52(cfg,gen,ded):
    return pd.concat([_h52(cfg,{k:gen[k]},{k:ded[k]}) for k in sorted(set(gen)&set(ded))],ignore_index=True)
E.h51,E.h52_dedicated_vs_general=h51,h52
cfg=C.load_config(); rd=C.output_root(cfg)/(Path.home()/"t/rid").read_text()
def load():
    fits=[json.loads(p.read_text()) for p in sorted((rd/"best_params").rglob("*.json"))]
    return fits,E.load_predictions(rd,fits,"default"),E.load_predictions(rd,fits,"early12")
def flags(): return pd.read_csv(C.population_table_path(cfg),usecols=["id","flag_capped_primary","flag_timing_inconsistent"]).set_index("id")
def one(kind,key):
    t=time.time(); fits,gen,ded=load(); bk={(f["model"],f["sampler"],f["arm"],f["target"]):f for f in fits}
    P=gen if key[-1]=="default" else ded; y="y_default" if key[-1]=="default" else "y_early12"
    if kind=="sum": E.summary_table({key[:3]:P[key[:3]]},y,cfg,bk,key[-1])
    if kind=="cmp": E.comparison_table({k:P[k] for k in P if k[1]==key[0] and k[2] in key[1]},y,cfg,key[-1])
    if kind=="h52": _h52(cfg,{key:gen[key]},{key:ded[key]})
    if kind=="h51": _h51(rd,cfg,{k:v for k,v in gen.items() if k[1]==key},int(cfg["population"]["early_default_months"]),flags())
    (Path.home()/"t/done").mkdir(exist_ok=True); (Path.home()/"t/done"/f"{kind}_{key}".replace("/","")).write_text(str(time.time()-t)); return kind,key,round(time.time()-t)
if __name__=="__main__":
    S=["none","RU","RO"]; AR=["A","B","C","D","D_placebo"]
    T=[("h51",s) for s in S]+[("cmp",(s,(h,l),t)) for s in S for t in ("default","early12") for h,l,_ in E.ARM_PAIRS]+[("sum",("LightGBM",s,a,t)) for s in S for a in AR for t in ("default","early12")]+[("h52",("LightGBM",s,a)) for s in S for a in AR]
    todo=[x for x in T if not (Path.home()/"t/done"/f"{x[0]}_{x[1]}".replace("/","")).exists()]
    if sys.argv[1]=="status": print(len(T),len(todo)); sys.exit()
    from multiprocessing import Pool
    t0=time.time(); B=float(sys.argv[2])
    pool=Pool(4,maxtasksperchild=8); it=pool.starmap_async
    rs=[pool.apply_async(one,x) for x in todo]
    while time.time()-t0<B and not all(r.ready() for r in rs): time.sleep(1)
    d=[r.get() for r in rs if r.ready()]; print(d[:6]); print("finished",len(d),"of",len(todo),"left",len(todo)-len(d)); pool.terminate()
