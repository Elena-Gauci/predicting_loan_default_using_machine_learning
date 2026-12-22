import sys,shutil; sys.argv=["x","status"]
from ev import *
sys.path.insert(0,str(R/"experiments/auroc_tests")); import h4_3_tests as H4
H=Path.home()/"t"; RR=R/"results/experiments/resolved_holdout"; new=RR/(H/"rid").read_text(); S=new/"sensitivity_avx512_on"; S.mkdir(exist_ok=True)
mix=H/"res/mixs"; (mix/"predictions/default").mkdir(parents=True,exist_ok=True); (mix/"rq4").mkdir(exist_ok=True)
for p in (H/"pn").glob("*.csv"):
    if "LightGBM" not in p.name: shutil.copyfile(p,mix/"predictions/default"/p.name)
for p in (H/"sens/predictions/default").glob("*.csv"): shutil.copyfile(p,mix/"predictions/default"/p.name)
P={("LightGBM","none",a):pd.read_csv(mix/f"predictions/default/LightGBM_none_{a}.csv") for a in ("A","B","C","D","D_placebo")}
c=E.comparison_table(P,"y_default",cfg,"default"); c.to_csv(S/"comparisons_lightgbm_none.csv",index=False)
o=pd.read_csv(RR/"20261209T094002Z_5b50f98/rq4/comparisons.csv"); pd.concat([o[o.model!="LightGBM"],c]).to_csv(mix/"rq4/comparisons.csv",index=False)
for d in ("best_params","logs"): shutil.copytree(H/"sens"/d,S/d,dirs_exist_ok=True)
for t in ("default","early12"):
    (S/"predictions"/t).mkdir(parents=True,exist_ok=True)
    for p in (H/"sens/predictions"/t).glob("*.csv"): shutil.copyfile(p,S/"predictions"/t/p.name)
H4.RESOLVED=H/"res"; H4.OUT=S; sys.argv=["h","--run","mixs"]; H4.main()
print(c[["comparison","d_auroc","d_auroc_ci_low","d_auroc_ci_high","d_abs_citl","d_abs_citl_ci_low","d_abs_citl_ci_high","d_brier"]].round(5).to_string())
for t in ("default","early12"):
  for a in ("A","B","C","D","D_placebo"):
    x=pd.read_csv(S/f"predictions/{t}/LightGBM_none_{a}.csv").y_proba; y=pd.read_csv(new/f"predictions/{t}/LightGBM_none_{a}.csv").y_proba; print(t,a,"max pred diff",abs(x-y).max())
