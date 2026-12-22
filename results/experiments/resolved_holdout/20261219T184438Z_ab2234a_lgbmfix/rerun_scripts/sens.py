# Sensitivity: the ten LightGBM fits without resampling, fixed code, AVX-512 left ON. Outputs outside the repo first.
import sys,time,os
from pathlib import Path
R=Path.home()/"mnt/p2p-loan-dissertation"; sys.path.insert(0,str(R/"experiments/resolved_holdout")); os.chdir(R)
import common as C, run
assert not os.environ.get("NPY_DISABLE_CPU_FEATURES")
cfg=C.load_config(); rd=Path.home()/"t/sens"; (rd/"predictions").mkdir(parents=True,exist_ok=True)
c=rd/run.CACHE_REL
if not c.exists(): c.symlink_to(C.output_root(cfg)/"20261209T094002Z_5b50f98"/run.CACHE_REL)
t0=time.time()
for t in ("default","early12"):
    for a in ("A","B","C","D","D_placebo"):
        if run.fit_done(rd,("LightGBM","none",a,t)): continue
        if time.time()-t0>float(sys.argv[1]): print("PAUSED"); sys.exit()
        run.stage_fit_one(cfg,rd,"LightGBM","none",a,t)
print("SENS_DONE")
