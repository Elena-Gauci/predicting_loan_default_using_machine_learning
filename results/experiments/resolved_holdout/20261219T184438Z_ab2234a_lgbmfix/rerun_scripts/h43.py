# Repo's h4_3_tests.py, unchanged rule; outputs go into the NEW run folder, so the reported tables are not overwritten.
import sys, pandas as pd
from pathlib import Path
H=Path.home()/"t"; R=Path.home()/"mnt/p2p-loan-dissertation"; sys.path.insert(0,str(R/"experiments/auroc_tests"))
import h4_3_tests as H4
RR=R/"results/experiments/resolved_holdout"; old=RR/"20261209T094002Z_5b50f98"; new=RR/(H/"rid").read_text()
o=pd.read_csv(old/"rq4/comparisons.csv"); n=pd.read_csv(new/"rq4/comparisons.csv")
pd.concat([o[o.model!="LightGBM"],n]).to_csv(H/"res/mix/rq4/comparisons.csv",index=False)
H4.RESOLVED=H/"res"; H4.OUT=new/"h4_3"; sys.argv=["h","--run","mix"]; H4.main()
