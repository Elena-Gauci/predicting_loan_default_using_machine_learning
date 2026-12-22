"""
Dynamic-design input windows with the five state MEVs (RQ3 H3.2 / H3.3).

For every one of Mizzi's 35 train/test windows this writes two files:

  data_state_mev_pub/          Mizzi's features (incl. the 50 addr_state dummies)
                               + the five state MEVs of the loan's own state
  data_state_mev_placebo_pub/  the same, with the five values of another state:
                               one permutation of the 51 areas per issue month,
                               all five series together (seed 935)

No national MEVs (decided 2026-12-08: the state arm is compared with the no-MEV
run, as arm D with arm A in the resolved holdout). Values come from the shared
publication-timed table via experiments/common/state_mev.py, the same code used
by the resolved holdout and the MLP extension.

Input: the per-loan publication-timed windows written by
dissertation/scripts/mev_issue_d_recovery/06_merge_mevs_per_loan.py (they carry
id and issue_d). The 13 national MEV columns are dropped; every other column,
the row order and loan_status are kept and checked against dynamic/data/.

Output: dissertation/data/state_mev/windows/<variant>/ (source of truth), copied
into the dynamic folder of run_experiment.py with --copy.

Usage (PowerShell, repo root, OneDrive stopped; resumable, skips finished files):
    python dissertation/scripts/state_mev/build_state_mev_windows.py
    python dissertation/scripts/state_mev/build_state_mev_windows.py --windows 0 9   # windows 0..9 only
    python dissertation/scripts/state_mev/build_state_mev_windows.py --copy          # also copy to dynamic/
"""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from experiments.common import state_mev as SM  # noqa: E402

SRC_DIR = REPO / "dissertation" / "data" / "mev_issue_d_recovery" / "data_mev_per_loan_pub"
OUT_ROOT = REPO / "dissertation" / "data" / "state_mev" / "windows"
DYN_DIR = REPO / "dynamic_and_static" / "LR_RF_classification_scripts" / "classification_scripts" / "dynamic"
NATIONAL_MEVS = ["UNRATE", "CPIAUCSL", "CSUSHPISA", "UMCSENT", "FEDFUNDS", "GDPC1", "INDPRO",
                 "USEPUINDXM", "TB3MS", "NFCI", "SP500", "VIX", "RUSSELL2000"]
VARIANTS = {"data_state_mev_pub": False, "data_state_mev_placebo_pub": True}   # folder -> placebo
N_WINDOWS = 35


def build_one(path_in, table):
    """Returns {variant: DataFrame} for one window file, with all checks applied."""
    df = pd.read_csv(path_in)
    missing = [c for c in NATIONAL_MEVS + ["id", "issue_d", "loan_status"] if c not in df.columns]
    if missing:
        raise KeyError(f"{path_in.name}: missing columns {missing}")
    base = df.drop(columns=NATIONAL_MEVS)

    # Same rows, order, labels and feature columns as Mizzi's window in dynamic/data/.
    ref = pd.read_csv(DYN_DIR / "data" / path_in.name)
    if len(ref) != len(base):
        raise ValueError(f"{path_in.name}: {len(base)} rows vs {len(ref)} in dynamic/data")
    if not (ref["loan_status"].to_numpy() == base["loan_status"].to_numpy()).all():
        raise ValueError(f"{path_in.name}: loan_status differs from dynamic/data (row order?)")
    feat_ref = [c for c in ref.columns if c != "loan_status"]
    feat_new = [c for c in base.columns if c not in ("id", "issue_d", "loan_status")]
    if feat_ref != feat_new:
        raise ValueError(f"{path_in.name}: feature columns differ from dynamic/data")
    if not np.allclose(ref[feat_ref].to_numpy(float), base[feat_new].to_numpy(float), equal_nan=True):
        raise ValueError(f"{path_in.name}: feature values differ from dynamic/data")

    month = pd.PeriodIndex(pd.to_datetime(base["issue_d"], format="%b-%Y"), freq="M")
    state = SM.state_from_dummies(base)
    out = {}
    for variant, placebo in VARIANTS.items():
        vals, cols = SM.state_mev_values(month, state, table, placebo=placebo)
        d = base.copy()
        for j, c in enumerate(cols):
            d[c] = vals[:, j]
        out[variant] = d
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", nargs=2, type=int, default=[0, N_WINDOWS - 1], metavar=("FIRST", "LAST"))
    ap.add_argument("--force", action="store_true", help="rebuild files that already exist")
    ap.add_argument("--copy", action="store_true", help="copy finished folders into the dynamic folder")
    args = ap.parse_args()

    if not SRC_DIR.exists():
        raise SystemExit(f"{SRC_DIR} missing: run 06_merge_mevs_per_loan.py first")
    table = SM.load_state_mev_table()
    for v in VARIANTS:
        (OUT_ROOT / v).mkdir(parents=True, exist_ok=True)

    for w in range(args.windows[0], args.windows[1] + 1):
        for split in ("train", "test"):
            name = f"{split}_{w}.csv"
            if not args.force and all((OUT_ROOT / v / name).exists() for v in VARIANTS):
                continue
            res = build_one(SRC_DIR / name, table)
            for v, d in res.items():
                tmp = OUT_ROOT / v / (name + ".tmp")
                d.to_csv(tmp, index=False)
                tmp.replace(OUT_ROOT / v / name)        # no half-written file under the final name
            print(f"[state windows] {name}: {len(res['data_state_mev_pub']):,} rows", flush=True)

    # info files and manifest once every window exists
    complete = all((OUT_ROOT / v / f"{s}_{w}.csv").exists()
                   for v in VARIANTS for s in ("train", "test") for w in range(N_WINDOWS))
    if complete:
        for v, placebo in VARIANTS.items():
            for f in ("info.csv", "sampling_info.csv"):
                if (SRC_DIR / f).exists():
                    shutil.copy2(SRC_DIR / f, OUT_ROOT / v / f)
            manifest = {
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "script": "dissertation/scripts/state_mev/build_state_mev_windows.py",
                "source_windows": str(SRC_DIR.relative_to(REPO)),
                "state_mev_table": str(SM.STATE_MEV_CSV.relative_to(REPO)),
                "features_added": [f"state_{c}" for c in SM.STATE_MEV_FEATURES],
                "national_mevs_dropped": NATIONAL_MEVS,
                "placebo": (f"one permutation of the 51 areas per issue month, all five series together, "
                            f"seed {SM.PLACEBO_SEED}") if placebo else None,
                "checks": "rows, row order (loan_status), feature columns and values identical to dynamic/data/; "
                          "publication timing re-checked by experiments/common/state_mev.py",
            }
            (OUT_ROOT / v / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print("[state windows] all 70 files present for both variants; MANIFEST.json written")
        if args.copy:
            for v in VARIANTS:
                dest = DYN_DIR / v
                dest.mkdir(exist_ok=True)
                for f in (OUT_ROOT / v).iterdir():
                    shutil.copy2(f, dest / f.name)
                print(f"[state windows] copied {v} -> {dest.relative_to(REPO)}")
    elif args.copy:
        raise SystemExit("--copy refused: not every window is built yet")


if __name__ == "__main__":
    main()
