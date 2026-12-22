# New run folder: same config and same cached input arrays as the old run; LightGBM only.
import sys, json, shutil, os, yaml
from pathlib import Path
from datetime import datetime, timezone
R=Path.home()/"mnt/p2p-loan-dissertation"; sys.path.insert(0,str(R/"experiments/resolved_holdout"))
import common as C, run
from experiments.common.data_loading import sha256_of_file
cfg=C.load_config(); root=C.output_root(cfg); old=root/"20261209T094002Z_5b50f98"
head,dirty=run.git_info(); rid=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+head[:7]+"_lgbmfix"
out=root/rid; (out/run.CACHE_REL).mkdir(parents=True)
shutil.copyfile(old/run.CACHE_REL/"arrays.npz",out/run.CACHE_REL/"arrays.npz")
m=json.loads((old/run.CACHE_REL/"meta.json").read_text(encoding="utf-8")); m["run_id"]=rid; m["cache_copied_from_run"]=old.name
(out/run.CACHE_REL/"meta.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
(out/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
os.replace(root/".rtest",out/"run_info.json")   # moves my small write-test file out of the results folder
prep=[r for r in json.loads((old/"run_info.json").read_text(encoding="utf-8"))["records"] if r["stage"]=="prep"][0]
prep["copied_from_run"]=old.name
(out/"run_info.json").write_text(json.dumps({"run_id":rid,"records":[prep]},indent=2),encoding="utf-8")
a,b=(sha256_of_file(x/run.CACHE_REL/"arrays.npz") for x in (old,out)); assert a==b
run.write_run_info(out,cfg,head,dirty,stage="fit: 30 LightGBM fits, early stopping on AUROC only (CONTEXT 29.1)",n_fits=30,
  arrays_sha256=a,models_py_sha256=sha256_of_file(R/"experiments/resolved_holdout/models.py"),
  env={"NPY_DISABLE_CPU_FEATURES":os.environ["NPY_DISABLE_CPU_FEATURES"],"reason":"laptop CPU has AVX-512; off, the old tuning of run "+old.name+" is reproduced exactly"})
(Path.home()/"t/rid").write_text(rid); print(rid,dirty)
