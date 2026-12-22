"""
Copy the repo's shared publication-timed MEV tables into inputs/ for the RQ3
steps (3pub, 4apub, 4aplacebo). No network access: both tables are built and
committed in the repo (build_national_mev_by_issue_month.py, build_state_mev.py).

    inputs/national_mev_pub_by_issue_month.csv  <- dissertation/data/national_mev/derived/national_mev_by_issue_month.csv
    inputs/state_mev_pub_by_issue_month.csv     <- dissertation/data/state_mev/derived/state_mev_by_issue_month.csv
    inputs/MANIFEST_shared_mev.json             SHA-256 of both files, so a run can be traced to the exact data

The copies are checked before they are written: 13 national series with source
periods all before the issue month; the state table through
experiments/common/state_mev.load_state_mev_table (publication guard, no NaN,
one row per state and month).

Run from inside mlp_extension/ (locally or on the VM after `git pull`):
    python prepare_shared_mev_inputs.py
"""

import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone

import pandas as pd

EXT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(EXT, "..", "..", ".."))
sys.path.insert(0, REPO)
from experiments.common import state_mev as SM  # noqa: E402

SRC = {
    "national_mev_pub_by_issue_month.csv": os.path.join(
        REPO, "dissertation", "data", "national_mev", "derived", "national_mev_by_issue_month.csv"),
    "state_mev_pub_by_issue_month.csv": str(SM.STATE_MEV_CSV),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_national(path):
    t = pd.read_csv(path)
    series = [c for c in t.columns if c != "issue_month" and not c.startswith("src_")]
    assert len(series) == 13, series
    im = pd.PeriodIndex(t["issue_month"], freq="M")
    for c in series:
        src = t[f"src_{c}"].astype(str)
        end = (pd.PeriodIndex(src, freq="Q").asfreq("M", how="end") if src.str.contains("Q").all()
               else pd.PeriodIndex(src, freq="M"))
        assert (end < im).all(), f"{c}: source period not before the issue month"
    assert not t[series].isna().any().any(), "NaN in the national table"
    return f"{len(t)} months {t['issue_month'].min()}..{t['issue_month'].max()}, 13 series"


def main():
    out_dir = os.path.join(EXT, "inputs")
    os.makedirs(out_dir, exist_ok=True)
    notes = {"national_mev_pub_by_issue_month.csv": check_national(SRC["national_mev_pub_by_issue_month.csv"])}
    st = SM.load_state_mev_table(SRC["state_mev_pub_by_issue_month.csv"])
    notes["state_mev_pub_by_issue_month.csv"] = f"{len(st)} state-months, features {SM.STATE_MEV_FEATURES}"
    manifest = {"created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "script": "prepare_shared_mev_inputs.py", "files": {}}
    for name, src in SRC.items():
        dst = os.path.join(out_dir, name)
        shutil.copy2(src, dst)
        manifest["files"][name] = {"source": os.path.relpath(src, REPO).replace(os.sep, "/"),
                                   "sha256": sha256(dst), "check": notes[name]}
        print(f"{name}: {notes[name]}")
    with open(os.path.join(out_dir, "MANIFEST_shared_mev.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Written to {out_dir}")


if __name__ == "__main__":
    main()
