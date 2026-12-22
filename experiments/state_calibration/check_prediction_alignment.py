"""
Row-alignment check of prediction files against the dynamic test files (H3.2 / H3.3).

Prediction files carry no loan id, so H3.3 links row i of a file to row i of test_<k>.csv. Equal row
counts do not catch reordered rows or a wrong window of the same length; comparing the true labels row
by row does. Only true labels are compared with true labels: no probability or predicted label is read.

File -> window (from the code that writes the files):
  LR / RF  classifyCrossValidation.py writes train_<k>_test_<k>_<classifier>_<technique>_predictions.csv;
           the test_<k> in the name is the test file it read, and column `test` is that file's loan_status.
  MLP      <step>/<arm>/window_<k>/final_test_predictions.csv: config.build_run_table() sets
           test_data = "test_<window>" and train.run_all_windows() writes to window_<window>;
           column `y_Actual` is that file's loan_status.
Reference: dynamic/data_state_mev_pub/test_<k>.csv, the file H3.3 takes state and issue month from.
(2026-12-12: data/, data_state_mev_placebo_pub/ and mlp_extension/data/ hold the same rows in the same
order, all 134 shared columns, 35 windows.)

Limit: two rows with the same label could be swapped without being seen; any general shuffle is caught.

Usage (repo root):
    python experiments/state_calibration/check_prediction_alignment.py <run folder> [--out FILE.csv]
    python experiments/state_calibration/check_prediction_alignment.py --write-manifest
    python experiments/state_calibration/check_prediction_alignment.py --compare-manifest <VM hash file>
<run folder>: a folder of LR/RF prediction files, or an MLP root, step or arm folder.
Output: one row per file (file, window, n_rows, n_mismatches, status, reason). Exit code 1 if any file
fails or none is found. An incomplete run (fewer than 35 windows) is reported, not failed.

Manifests (sha256sum format, paths relative to dynamic_and_static/):
    test_file_sha256.txt      hashes of the raw bytes
    test_file_sha256_lf.txt   hashes after removing CR, so Windows (CRLF) and Linux (LF) copies agree
"""

import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_3_groups as G  # noqa: E402

HERE = Path(__file__).resolve().parent
BASE = G.REPO / "dynamic_and_static"
OUT_DIR = G.REPO / "results" / "experiments" / "h3_3_state_calibration" / "alignment"
MANIFEST_RAW = HERE / "test_file_sha256.txt"
MANIFEST_LF = HERE / "test_file_sha256_lf.txt"
MANIFEST_DIRS = [G.DYN / "data", G.DYN / "data_state_mev_pub", G.DYN / "data_state_mev_placebo_pub",
                 BASE / "ANN_classification_scripts" / "mlp_extension" / "data"]
LRRF = re.compile(r"^train_(?P<train>\d+)_test_(?P<test>\d+)_(?P<run>.+)_predictions\.csv$")
MLP_NAME = "final_test_predictions.csv"
MLP_WINDOW = re.compile(r"^window_(\d+)$")
COLUMNS = ["file", "window", "n_rows", "n_mismatches", "status", "reason"]


def window_of(path):
    """Test window k of a prediction file, from its name (LR/RF) or folder (MLP); None if not clear."""
    path = Path(path)
    if path.name == MLP_NAME:
        m = MLP_WINDOW.match(path.parent.name)
        return int(m.group(1)) if m else None
    m = LRRF.match(path.name)
    return int(m.group("test")) if m and m.group("train") == m.group("test") else None


def discover(folder):
    """All prediction files of a run folder."""
    folder = Path(folder)
    files = list(folder.glob("*_predictions.csv"))
    for pat in ("window_*", "*/window_*", "*/*/window_*"):
        files += folder.glob(f"{pat}/{MLP_NAME}")
    # step<k>_<arm>_all_test_predictions.csv (all windows in one file) is not a per-window file
    files = {f for f in files if not f.name.endswith("_all_test_predictions.csv")}
    return sorted(files, key=lambda f: (str(f.parent.parent), re.sub(r"\d+", "", f.name), window_of(f) or 0))


def run_of(path):
    path = Path(path)
    if path.name == MLP_NAME:
        return "/".join(path.parts[-4:-2])
    m = LRRF.match(path.name)
    return m.group("run") if m else path.name


def check_file(path, test_dir=G.TEST_DIR, cache=None):
    """Result row of one prediction file."""
    path, k = Path(path), window_of(path)
    row = {"file": path.as_posix(), "window": k, "n_rows": None, "n_mismatches": None,
           "status": "FAIL", "reason": ""}
    if k is None:
        return {**row, "reason": "no single test window in the file name"}
    cache = {} if cache is None else cache
    try:
        if k not in cache:
            cache[k] = pd.read_csv(Path(test_dir) / f"test_{k}.csv", usecols=["loan_status"])["loan_status"] \
                .to_numpy(float)
        col = "y_Actual" if path.name == MLP_NAME else "test"
        got = pd.read_csv(path, usecols=[col])[col].to_numpy(float)
    except (OSError, ValueError) as e:
        return {**row, "reason": f"cannot read: {type(e).__name__}: {e}"}
    row["n_rows"] = len(got)
    if len(got) != len(cache[k]):
        return {**row, "reason": f"{len(got)} rows, test_{k}.csv has {len(cache[k])}"}
    row["n_mismatches"] = int((got != cache[k]).sum())           # NaN counts as a mismatch
    if len(got) == 0 or row["n_mismatches"]:
        return {**row, "reason": "labels differ" if len(got) else "empty file"}
    return {**row, "status": "PASS"}


def check_files(files, test_dir=G.TEST_DIR):
    cache = {}
    df = pd.DataFrame([check_file(f, test_dir, cache) for f in files], columns=COLUMNS)
    return df.astype({c: "Int64" for c in ("window", "n_rows", "n_mismatches")})


def require_aligned(files, out_csv, test_dir=G.TEST_DIR):
    """Guard for the analysis scripts: write the check and stop unless every file passes."""
    res = check_files(files, test_dir)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_csv, index=False)
    bad = res[res["status"] != "PASS"]
    if len(bad) or res.empty:
        raise SystemExit(f"Alignment check: {len(bad)} of {len(res)} prediction files FAIL, nothing analysed "
                         f"(see {out_csv}). First: {bad['file'].head(3).tolist()}")
    print(f"Alignment check: {len(res)} prediction files PASS")
    return res


# --------------------------------------------------------------------------
def hash_test_files():
    """{path relative to dynamic_and_static: (raw sha256, sha256 without CR)}"""
    out = {}
    for d in MANIFEST_DIRS:
        for k in range(G.N_WINDOWS):
            b = (d / f"test_{k}.csv").read_bytes()
            out[(d / f"test_{k}.csv").relative_to(BASE).as_posix()] = (
                hashlib.sha256(b).hexdigest(), hashlib.sha256(b.replace(b"\r", b"")).hexdigest())
    return out


def write_manifest():
    h = hash_test_files()
    for path, i in ((MANIFEST_RAW, 0), (MANIFEST_LF, 1)):
        path.write_text("".join(f"{v[i]}  {f}\n" for f, v in h.items()), encoding="utf-8", newline="\n")
        print(f"{len(h)} hashes -> {path.relative_to(G.REPO)}")


def read_manifest(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return {f.lstrip("*"): h for h, f in (ln.split(maxsplit=1) for ln in lines if ln.strip())}


def compare_manifest(path, local=MANIFEST_LF):
    """Compare a VM hash list (made without CR) with the local manifest. True if every listed file agrees."""
    vm, loc = read_manifest(path), read_manifest(local)
    unknown = [f for f in vm if f not in loc]
    differ = [f for f in vm if f in loc and vm[f] != loc[f]]
    folders = sorted({f.rsplit("/", 1)[0] for f in loc})
    for d in folders:
        n = sum(f.rsplit("/", 1)[0] == d for f in vm)
        bad = sum(f.rsplit("/", 1)[0] == d for f in differ)
        print(f"  {d}: {n} of {G.N_WINDOWS} listed, {bad} differ")
    for f in differ:
        print(f"  DIFFERENT {f}")
    for f in unknown:
        print(f"  NOT IN LOCAL MANIFEST {f}")
    ok = bool(vm) and not differ and not unknown
    print("PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_folder", nargs="?", type=Path)
    ap.add_argument("--out", type=Path, help="result CSV (default: one per run folder under " +
                    OUT_DIR.relative_to(G.REPO).as_posix() + "/)")
    ap.add_argument("--test-dir", type=Path, default=G.TEST_DIR)
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--compare-manifest", type=Path, metavar="FILE")
    a = ap.parse_args()
    if a.write_manifest:
        write_manifest()
        return 0
    if a.compare_manifest:
        return 0 if compare_manifest(a.compare_manifest) else 1
    if a.run_folder is None:
        ap.error("give a run folder, --write-manifest or --compare-manifest")
    files = discover(a.run_folder)
    if not files:
        print(f"FAIL: no prediction files found in {a.run_folder}")
        return 1
    res = check_files(files, a.test_dir)
    root = a.run_folder.resolve()
    res["file"] = [Path(f).resolve().relative_to(root).as_posix() for f in res["file"]]
    slug = "_".join(root.parts[-2:])
    out = a.out or OUT_DIR / f"alignment_{slug}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    runs = pd.Series([run_of(f) for f in files])
    n_win = res["window"].groupby(runs).nunique()
    n_fail = int((res["status"] != "PASS").sum())
    for _, r in res[res["status"] != "PASS"].head(20).iterrows():
        print(f"  FAIL {r['file']}: {r['reason']}")
    for run, n in n_win[n_win < G.N_WINDOWS].items():
        print(f"  INCOMPLETE {run}: {n} of {G.N_WINDOWS} windows")
    print(f"{'FAIL' if n_fail else 'PASS'}: {len(res)} files, {len(n_win)} runs, {n_fail} failed -> {out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
