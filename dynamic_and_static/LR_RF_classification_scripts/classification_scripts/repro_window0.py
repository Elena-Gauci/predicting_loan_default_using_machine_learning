"""
Window-k reproduction check for one dynamic LR/RF configuration (RQ3 fan-out, 2026-12-09).

Refits window k exactly as run_experiment._run_dynamic does (same pipeline, grid, GridSearchCV,
refit on the full training window) and compares the result with the model the original run stored
in dynamic/models_refactar/. Used to decide whether a second machine may take configurations
(VM_RUN_RQ3.md section 1b).

No metrics: labels are never compared with predictions, no AUROC or CV score is computed or printed.
The predicted probabilities of the stored model and of the refit are compared with each other only.

Reports:
  - sha256 of the index file and of the window's train/test CSV (inputs must be identical);
  - best params of the refit vs the stored model's params (the grid keys only);
  - sha256 of the pickled refit vs the stored .pkl (byte-for-byte);
  - LR: max |delta| of coef_ and intercept_;
  - RF: whether every tree is identical (see trees_identical below);
  - max |delta predicted probability| on the window's test set, and whether the arrays are identical;
  - the same against the stored predictions file, if present: rows, row order, max |delta p|, share identical.
Verdict:
  BYTE_IDENTICAL    pickled refit == stored .pkl, byte for byte
  MODEL_IDENTICAL   RF only: best params, every tree and every probability identical. scikit-learn 1.3.0
                    writes uninitialised memory into RF pickles, so two identical fits on one machine give
                    different .pkl bytes (checked 2026-12-12); the bytes cannot be the criterion for RF.
  WITHIN_TOLERANCE  neither, but best params identical and max |delta p| < 1e-6
  FAIL              otherwise
Nothing in dynamic/ is written: the refit goes to --out-dir (default ~/rq3_repro).

Usage (dynamic/ windows; run from anywhere):
  python repro_window0.py "Logistic Regression" baseline data_mev_per_loan_pub --window 0 --label vm2
(n_jobs is always the CPU count; refuses to run if a thread variable such as OMP_NUM_THREADS is set.)
"""

import argparse
import hashlib
import importlib.util
import json
import os
import pickle
import platform
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CS = HERE if (HERE / "run_experiment.py").exists() else (
    Path.home() / "p2p-loan-dissertation/dynamic_and_static/LR_RF_classification_scripts/classification_scripts")
sys.path.insert(0, str(CS))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402

from run_experiment import _MEV_VARIANTS, _MODE_DIRS, _build_pipeline_and_grid  # noqa: E402
from non_feature_cols import drop_non_feature_cols  # noqa: E402

TOL = 1e-6
CLASSE = "loan_status"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def trees_identical(rf_a, rf_b):
    """True if two fitted forests hold the same trees. Skips only what scikit-learn 1.3.0 leaves
    uninitialised: struct padding, and missing_go_to_left in leaf nodes (never read for a leaf)."""
    if len(rf_a.estimators_) != len(rf_b.estimators_):
        return False
    for a, b in zip(rf_a.estimators_, rf_b.estimators_):
        sa, sb = a.tree_.__getstate__(), b.tree_.__getstate__()
        n, m = sa["nodes"], sb["nodes"]
        if n.shape != m.shape or not np.array_equal(sa["values"], sb["values"]):
            return False
        split = n["left_child"] != -1
        for c in n.dtype.names:
            x, y = (n[c][split], m[c][split]) if c == "missing_go_to_left" else (n[c], m[c])
            if not np.array_equal(x, y):
                return False
    return True


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("classifier")
    ap.add_argument("sampler")
    ap.add_argument("variant", choices=list(_MEV_VARIANTS))
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--out-dir", default=str(Path.home() / "rq3_repro"))
    ap.add_argument("--label", default=socket.gethostname(), help="name for the output files")
    a = ap.parse_args()

    # Same thread layout as the runs: n_jobs = cpu count, no thread variables (main-process OpenBLAS at
    # cpu-count threads for the refit, 1 per grid worker). With OMP/MKL/OPENBLAS_NUM_THREADS=1 the VM1
    # control differed from its own stored model by max|dp| = 0.027 (2026-12-09); without, byte-identical.
    a.n_jobs = os.cpu_count()
    thread_vars = [v for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS") if v in os.environ]
    if thread_vars:
        sys.exit(f"unset {thread_vars}: the runs had no thread variables")

    dyn = _MODE_DIRS["dynamic"]
    os.chdir(dyn)
    suffix = _MEV_VARIANTS[a.variant]
    index_file = "info.csv" if a.sampler == "baseline" else "sampling_info.csv"
    row = pd.read_csv(f"./{a.variant}/{index_file}").iloc[a.window]
    train_set = f"./{a.variant}/{row['train_names']}.csv"
    test_set = f"./{a.variant}/{row['test_names']}.csv"
    ref_path = Path(f"./models_refactar/best_{row['train_names']}_{a.classifier}_{a.sampler}{suffix}_trained.pkl")
    if not ref_path.exists():
        sys.exit(f"stored model not found: {ref_path}")

    out = {
        "label": a.label, "host": socket.gethostname(), "cpu": cpu_model(), "os": platform.platform(),
        "python": platform.python_version(),
        "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "config": {"classifier": a.classifier, "sampler": a.sampler, "variant": a.variant, "window": a.window},
        "inputs_sha256": {index_file: sha256_file(f"./{a.variant}/{index_file}"),
                          "train": sha256_file(train_set), "test": sha256_file(test_set)},
        "stored_model": str(ref_path), "stored_model_sha256": sha256_file(ref_path),
        "stored_model_mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ref_path.stat().st_mtime)),
    }
    import sklearn, imblearn, scipy  # noqa: E401
    out["versions"] = {"sklearn": sklearn.__version__, "imblearn": imblearn.__version__, "numpy": np.__version__,
                       "scipy": scipy.__version__, "pandas": pd.__version__}
    from threadpoolctl import threadpool_info
    out["n_jobs"] = a.n_jobs
    out["blas_main_process"] = [(d.get("internal_api"), d.get("num_threads"), d.get("architecture"))
                                for d in threadpool_info()]

    # Training side exactly as _run_dynamic: LoadData(...).splitDataFromClass() then drop non-feature cols.
    spec = importlib.util.spec_from_file_location("_csvutils_repro", dyn / "imbalance" / "CsvUtils.py")
    csvutils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(csvutils)
    X_train, y_train = csvutils.LoadData(train_set, CLASSE).splitDataFromClass()
    X_train = drop_non_feature_cols(X_train)

    t0 = time.time()
    pipeline, param_grid = _build_pipeline_and_grid(a.classifier, a.sampler, "dynamic")
    gs = GridSearchCV(pipeline, param_grid=[param_grid], n_jobs=a.n_jobs, scoring="roc_auc")
    gs.fit(X_train, y_train)
    best = gs.best_params_
    clf = pipeline.set_params(**best)
    clf.fit(X_train, y_train)
    out["refit_seconds"] = round(time.time() - t0, 1)
    del gs  # holds CV scores; never printed or saved

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_bytes = pickle.dumps(clf)   # run_experiment uses pickle.dump(classifier, fid): same default protocol
    new_path = out_dir / f"{a.label}_{a.classifier}_{a.sampler}{suffix}_w{a.window}.pkl".replace(" ", "_")
    new_path.write_bytes(new_bytes)
    out["refit_model"] = str(new_path)
    out["refit_model_sha256"] = hashlib.sha256(new_bytes).hexdigest()

    with open(ref_path, "rb") as f:
        ref = pickle.load(f)
    out["stored_model_repickle_identical"] = pickle.dumps(ref) == ref_path.read_bytes()

    ref_params = ref.get_params()
    stored_best = {k: ref_params[k] for k in best}
    out["best_params_refit"] = {k: repr(v) for k, v in best.items()}
    out["best_params_stored"] = {k: repr(v) for k, v in stored_best.items()}
    out["best_params_identical"] = all(stored_best[k] == best[k] for k in best)

    est_new, est_ref = clf.named_steps["clf"], ref.named_steps["clf"]
    if hasattr(est_new, "coef_") and hasattr(est_ref, "coef_"):
        if est_new.coef_.shape == est_ref.coef_.shape:
            out["max_abs_delta_coef"] = float(np.max(np.abs(est_new.coef_ - est_ref.coef_)))
            out["max_abs_delta_intercept"] = float(np.max(np.abs(est_new.intercept_ - est_ref.intercept_)))
        else:
            out["max_abs_delta_coef"] = "shape differs"

    if hasattr(est_new, "estimators_"):
        out["trees_identical"] = trees_identical(est_new, est_ref)

    # Test side as ClassifyCV.classify: drop the class column and the non-feature columns. Labels are used
    # only to check the row order of the stored predictions file.
    test_df = pd.read_csv(test_set)
    X_test = drop_non_feature_cols(test_df.drop(CLASSE, axis=1))
    p_new = clf.predict_proba(X_test)[:, 1]
    p_ref = ref.predict_proba(X_test)[:, 1]
    out["n_test"] = int(len(p_new))
    out["max_abs_delta_p"] = float(np.max(np.abs(p_new - p_ref)))
    out["p_arrays_identical"] = bool(np.array_equal(p_new, p_ref))

    pred_path = Path(f"./predictions_refactar/{row['train_names']}_{row['test_names']}_{a.classifier}_{a.sampler}{suffix}_predictions.csv")
    preds_ok = True
    if pred_path.exists():
        sp = pd.read_csv(pred_path, float_precision="round_trip")
        same_rows = len(sp) == len(p_new)
        out["stored_predictions"] = {"file": str(pred_path), "n_rows": len(sp), "n_rows_equal": same_rows}
        preds_ok = same_rows and bool(np.array_equal(sp["test"].to_numpy(), test_df[CLASSE].to_numpy()))
        out["stored_predictions"]["row_order_equal"] = preds_ok
        if same_rows:
            dp = np.abs(sp["pred_prob"].to_numpy() - p_new)
            out["stored_predictions"]["max_abs_delta_p"] = float(dp.max())
            out["stored_predictions"]["share_identical"] = float((dp == 0).mean())
            preds_ok = preds_ok and bool((dp == 0).all())
    else:
        out["stored_predictions"] = None

    if out["refit_model_sha256"] == out["stored_model_sha256"] and preds_ok:
        verdict = "BYTE_IDENTICAL"
    elif out.get("trees_identical") and out["best_params_identical"] and out["p_arrays_identical"] and preds_ok:
        verdict = "MODEL_IDENTICAL"
    elif out["best_params_identical"] and out["max_abs_delta_p"] < TOL:
        verdict = "WITHIN_TOLERANCE"
    else:
        verdict = "FAIL"
    out["verdict"] = verdict
    out["tolerance"] = TOL

    js = out_dir / f"{a.label}_{a.classifier}_{a.sampler}{suffix}_w{a.window}.json".replace(" ", "_")
    js.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nVERDICT {verdict}   max|dp|={out['max_abs_delta_p']:.3e}   written {js}")
    sys.exit(0 if verdict != "FAIL" else 3)


if __name__ == "__main__":
    main()
