# Independent check: every number in the compact RQ4/RQ5 tables against the unrounded CSV files.
import re,pandas as pd
from decimal import Decimal,ROUND_HALF_UP
from pathlib import Path
T=Path.home()/"mnt/p2p-loan-thesis/tables"; RR=Path.home()/"mnt/p2p-loan-dissertation/results/experiments/resolved_holdout"; c=RR/((Path.home()/"t/rid").read_text()+"_combined")
M=["LR","RF","XGBoost","LightGBM","MLP"]; r4=lambda x:f"{Decimal(repr(float(x))).quantize(Decimal('0.0001'),ROUND_HALF_UP)}"
cmp=pd.read_csv(c/"rq4/comparisons.csv"); s=pd.read_csv(c/"rq4/summary.csv"); h=pd.read_csv(c/"h4_3/h4_3_tests.csv"); dv=pd.read_csv(c/"rq5/dedicated_vs_general.csv"); ec=pd.read_csv(c/"rq5/early_model_comparisons.csv"); es=pd.read_csv(c/"rq5/early_model_summary.csv"); g=pd.read_csv(c/"rq5/early_late_gains.csv"); g=g[g.bound=="primary"]
def rows(n): return [[x.strip() for x in l.rstrip().rstrip("\\").split("&")] for l in (T/f"{n}.tex").read_text().splitlines() if "&" in l]
bad=n=0
def chk(lab,m,cell,v,lohi=None,bold=None):
    global bad,n; n+=1
    got=Decimal(re.search(r"[-+]?\d*\.\d+",cell).group()); w=Decimal(r4(v)); e=[]
    if got!=w: e.append(f"got {got} want {w} ({v:.7f})")
    if bold is not None and ("mathbf" in cell)!=bool(bold): e.append(f"bold {'mathbf' in cell} want {bool(bold)}")
    if e: bad+=1; print(lab,m,e)
def ints(lab,m,cell,lo,hi):
    global bad,n; n+=1
    a=[Decimal(x) for x in re.findall(r"-?\d*\.\d+",cell.split("[",1)[1])]; w=[Decimal(r4(lo)),Decimal(r4(hi))]
    if a!=w: bad+=1; print(lab,m,"interval",a,w,lo,hi)
def row(df,m,sm,cc): return df[(df.model==m)&(df["sampler"]==sm)&(df.comparison==cc)].iloc[0]
ex=lambda lo,hi: lo>0 or hi<0
def block(R,key,fn):
    i=next(i for i,r in enumerate(R) if key in r[0]); 
    for j,m in enumerate(M):
        x,lo,hi,b=fn(m); chk(key,m,R[i][j+1],x,bold=b); 
        if R[i+1][0]=="" : ints(key,m,R[i+1][j+1],lo,hi)
R=rows("compact_rq4")
D=lambda cc,p="d_auroc":(lambda m:(lambda q:(q[p],q[p+"_ci_low"],q[p+"_ci_high"],ex(q[p+"_ci_low"],q[p+"_ci_high"])))(row(cmp,m,"none",cc)))
block(R,"H4.1",D("B - A")); block(R,"H4.2",D("C - B")); block(R,"D $-$ placebo",D("D - D_placebo"))
for k,cc in (("H4.3: D $-$ A","D - A"),("H4.3: D $-$ C","D - C"),("H4.3: placebo","D_placebo - A")):
    block(R,k,lambda m:(lambda q:(q.estimate,q.ci_low,q.ci_high,q.q_bh<.05))(h[(h.model==m)&(h.comparison==cc)].iloc[0]))
for r in R:
    if "CITL$|" in r[0]:
        cc={"C $-$ B":"C - B","D $-$ A":"D - A","D $-$ D placebo":"D - D_placebo"}[r[0].split(": ")[1].strip()]
        for j,m in enumerate(M): v=D(cc,"d_abs_citl")(m); chk(r[0],m,r[j+1],v[0],bold=v[3])
A=lambda df,m,sm,a:df[(df.model==m)&(df["sampler"]==sm)&(df.arm==a)].iloc[0]
for k,a in (("A: borrower","A"),("B: A","B"),("C: A","C"),("D: A","D"),("D placebo","D_placebo")):
    r=next(r for r in R if r[0].startswith(k))
    for j,m in enumerate(M): chk(k,m,r[j+1],A(s,m,"none",a).auroc)
for j,m in enumerate(M): chk("CITL A",m,next(r for r in R if r[0].startswith("CITL"))[j+1],A(s,m,"none","A").citl)
S=rows("compact_rq4_sampling"); sm="RU"; seen=0
for r in S:
    if r[0].startswith("AUROC"):
        seen+=1; sm=["RU","RO"][seen-1]
        for j,m in enumerate(M): chk(sm,m,r[j+1],A(s,m,sm,"A").auroc)
    elif seen:
        k=r[0].split(": ")[-1].replace("$-$","-").strip(); k={"Placebo - A":"D_placebo - A","D - placebo":"D - D_placebo"}.get(k,k)
        for j,m in enumerate(M): q=row(cmp,m,sm,k); chk(sm+" "+k,m,r[j+1],q.d_auroc,bold=ex(q.d_auroc_ci_low,q.d_auroc_ci_high))
Q=rows("compact_rq5")
for k,p in (("Early defaults","gain_early"),("Late defaults","gain_late"),("Early $-$ late","early_minus_late")):
    block(Q,k,lambda m:(lambda q:(q[p],q[p+"_ci_low"],q[p+"_ci_high"],ex(q[p+"_ci_low"],q[p+"_ci_high"])))(row(g,m,"none","C - B")))
for k,cc in (("National: C $-$ B","C - B"),("National: C $-$ A","C - A"),("State: D $-$ A","D - A")):
    block(Q,k,lambda m:(lambda q:(q.d_auroc,q.d_auroc_ci_low,q.d_auroc_ci_high,ex(q.d_auroc_ci_low,q.d_auroc_ci_high)))(row(ec,m,"none",cc)))
for k,a in (("general, A","A"),("general, C","C")):
    block(Q,k,lambda m:(lambda q:(q.d_auroc,q.d_auroc_ci_low,q.d_auroc_ci_high,ex(q.d_auroc_ci_low,q.d_auroc_ci_high)))(A(dv,m,"none",a)))
for j,m in enumerate(M): chk("ded A",m,next(r for r in Q if r[0].startswith("AUROC"))[j+1],A(es,m,"none","A").auroc)
print("checked",n,"problems",bad)
