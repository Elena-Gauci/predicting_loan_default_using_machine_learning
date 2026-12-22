"""
One-window fit/evaluate, plus the 35-window loop shared by Steps 1, 2 and 3.

This is the refactor of train_mlp.py's main loop body. The computational
behaviour is preserved:
  * same data loading / scaling (data.py);
  * same network (model.py) and the same EarlyStopping
    (monitor='val_loss', min_delta=0, patience=20, mode='min',
    restore_best_weights=True);
  * same evaluate-after-epoch callback: after EVERY epoch it evaluates and
    predicts on train, validation and test, and saves per-epoch
    predictions, confusion matrices, ROC plots, the hand-rolled "my AUC"
    curve and a per-epoch metrics CSV;
  * same final artifacts: history plots, final test predictions, confusion
    matrices, ROC plots (label and prob), results CSV, validation metrics,
    and the "best epoch" record chosen by the same tie-break rules.

What is NEW (the extension):
  * optional feature-set merge before scaling (Steps 3, 4a, 4b);
  * imbalance handling after scaling, on the training fold only (Step 1+);
  * validation predictions are saved and used to tune a per-window
    threshold (metrics.py);
  * resume: a window whose final results CSV exists is skipped.

Deviations from train_mlp.py -- each is behaviour-neutral for the model,
or fixes a bookkeeping bug. All are marked "DEVIATION" in the code:
  1. Output paths are <arm_dir>/window_<n>/... instead of mlp/..._<model_no>.
  2. Seeding (keras.utils.set_random_seed) per window -- original unseeded.
  3. The original created a ModelCheckpoint callback but never passed it to
     fit(), so no per-epoch model files were written. Here it IS passed, so
     a .keras model is saved after every epoch (same settings and file-name
     pattern). Saving has no effect on training.
  4. NOT a deviation, kept on purpose: like the original, val_tp/fp/tn/fn
     are filled from the TEST confusion matrix (the original's conf_mat
     reuse), so run tables match the original hyperparameters.csv.
  5. compute_my_auc_roc is vectorised with numpy (same 21 thresholds, same
     trapezoid rule -> same value) instead of a pure-Python double loop.
  6. Per-epoch printing of x.head() dropped (log noise only).
  7. keras.backend.clear_session() after each window to stop memory growth
     across 35 sequential fits; it does not affect any single fit.
  8. The per-epoch "train" metrics are computed on the data the model was
     actually fit on, i.e. the RESAMPLED training set for RU/RO/SMOTE arms.
"""

import gc
import json
import logging
import os
import time

import numpy as np
import pandas as pd

from .config import (EARLY_STOPPING_MONITOR, EARLY_STOPPING_PATIENCE,
                     PRED_THRESHOLD, load_run_table)
from .data import apply_feature_set, load_window_data, scale_window_data
from .imbalance import apply_imbalance_handling
from .metrics import compute_extended_metrics, tune_threshold_on_validation
from .model import build_model

log = logging.getLogger(__name__)

FINAL_RESULTS_FILE = "final_test_results.csv"   # written LAST -> resume marker


# ---------------------------------------------------------------------------
# Logging / environment
# ---------------------------------------------------------------------------

def setup_logging(log_file):
    """
    Same format as train_mlp.py's logging.basicConfig. force=True lets one
    process switch log files between arms (basicConfig otherwise only
    works the first time it is called).
    """
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    logging.basicConfig(filename=log_file, filemode="a+",
                        format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S", level=logging.INFO, force=True)
    # Also echo INFO to the console so a long run is visibly alive.
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    logging.getLogger().addHandler(console)


def _package_version(module_name):
    """__version__ of an importable package, or None if it is not installed."""
    import importlib
    try:
        return getattr(importlib.import_module(module_name), "__version__", None)
    except Exception:
        return None


# Thread-count variables the VM runbook sets (VM_RUN_MLP.md); recorded so a run
# shows how many threads TensorFlow and the BLAS / OpenMP libraries were given.
THREAD_ENV_VARS = ["TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OMP_NUM_THREADS",
                   "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]


def _gcp_machine_type(timeout=1.0):
    """
    ADDED 2026-12-09: the GCE machine type (e.g. 'c2d-standard-16') from the metadata
    server, or None off Google Cloud. Uses the link-local IP, not the hostname, so
    there is no DNS lookup and it fails fast on a laptop. MLP_MACHINE_TYPE overrides.
    """
    override = os.environ.get("MLP_MACHINE_TYPE")
    if override:
        return override
    import urllib.request
    try:
        req = urllib.request.Request(
            "http://169.254.169.254/computeMetadata/v1/instance/machine-type",
            headers={"Metadata-Flavor": "Google"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode().rsplit("/", 1)[-1]      # projects/<n>/machineTypes/<type>
    except Exception:
        return None


def _cpu_model():
    """CPU model name (Linux /proc/cpuinfo; platform.processor() elsewhere)."""
    import platform
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def collect_environment():
    """
    ADDED 2026-12-09 (CONTEXT.md Section 21): everything needed to say which
    machine and which library versions produced a run. The October runs only
    logged tf.__version__ and the GPU list, which is why their full
    environment could not be recovered afterwards.

    Returns a JSON-serialisable dict: hostname, OS, Python, GPU names,
    TensorFlow, Keras, TF build info (CUDA / cuDNN the wheel was built
    against), numpy, pandas, scikit-learn, imbalanced-learn, optuna,
    SQLAlchemy. Never raises: a field it cannot read is recorded as None.
    EXTENDED 2026-12-09 (runs moved to a CPU VM): GCE machine type, CPU
    model, logical CPU count, CPUs usable by this process, the thread-count
    environment variables and TensorFlow's own intra/inter-op thread settings
    (0 = TensorFlow's default, i.e. all cores). On the CPU VM the GPU list is empty.
    """
    import platform
    import socket
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    gpu_names = []
    for g in gpus:
        try:
            gpu_names.append(tf.config.experimental.get_device_details(g).get("device_name", g.name))
        except Exception:
            gpu_names.append(g.name)
    try:
        # Keras 3 is a separate package; with Keras 2 (TF <= 2.15) fall back to tf.keras.
        import keras
        keras_version = keras.__version__
    except Exception:
        keras_version = getattr(tf.keras, "__version__", None)
    try:
        build = dict(tf.sysconfig.get_build_info())
    except Exception:
        build = {}
    try:
        usable_cpus = len(os.sched_getaffinity(0))           # Linux: CPUs this process may use
    except AttributeError:
        usable_cpus = os.cpu_count()
    return {
        "hostname": socket.gethostname(),
        "machine_type": _gcp_machine_type(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "cpu_count_usable": usable_cpus,
        "thread_env": {k: os.environ.get(k) for k in THREAD_ENV_VARS},
        "tf_intra_op_threads": tf.config.threading.get_intra_op_parallelism_threads(),
        "tf_inter_op_threads": tf.config.threading.get_inter_op_parallelism_threads(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "gpu_available": bool(gpus),
        "gpu_names": gpu_names,
        "tensorflow": tf.__version__,
        "keras": keras_version,
        # A CPU-only build has no cuda/cudnn keys; .get keeps them as None.
        "tf_is_cuda_build": build.get("is_cuda_build"),
        "tf_cuda_version": build.get("cuda_version"),
        "tf_cudnn_version": build.get("cudnn_version"),
        "tf_build_info": {k: str(v) for k, v in build.items()},
        "numpy": _package_version("numpy"),
        "pandas": _package_version("pandas"),
        "scikit-learn": _package_version("sklearn"),
        "imbalanced-learn": _package_version("imblearn"),
        "optuna": _package_version("optuna"),
        "sqlalchemy": _package_version("sqlalchemy"),
    }


def log_environment():
    """
    The GPU-detection block from train_mlp.py, unchanged in spirit.
    EXTENDED 2026-12-09: also logs the full collect_environment() record and
    returns it (it used to return only the GPU list; the only caller,
    drivers.run_arms, ignored the return value).
    """
    env = collect_environment()
    log.info("TensorFlow version: %s", env["tensorflow"])
    if env["gpu_available"]:
        log.info("GPU available: %s", env["gpu_names"])
    else:
        log.info("No GPU found by TensorFlow -- training will run on CPU and will be slow.")
    log.info("Host %s | %s | Python %s", env["hostname"], env["os"], env["python"])
    log.info("Machine type %s | CPU %s | %s logical CPUs (%s usable) | threads %s | TF intra/inter %s/%s",
             env["machine_type"], env["cpu_model"], env["cpu_count"], env["cpu_count_usable"],
             env["thread_env"], env["tf_intra_op_threads"], env["tf_inter_op_threads"])
    log.info("Keras %s | TF CUDA build %s (CUDA %s, cuDNN %s)", env["keras"],
             env["tf_is_cuda_build"], env["tf_cuda_version"], env["tf_cudnn_version"])
    log.info("numpy %s | pandas %s | scikit-learn %s | imbalanced-learn %s | optuna %s | SQLAlchemy %s",
             env["numpy"], env["pandas"], env["scikit-learn"], env["imbalanced-learn"],
             env["optuna"], env["sqlalchemy"])
    return env


# ---------------------------------------------------------------------------
# Helpers reproduced from train_mlp.py
# ---------------------------------------------------------------------------

def _ensure(path):
    os.makedirs(path, exist_ok=True)
    return path


def compute_my_auc_roc(orig_labels, predict_probs, png_path):
    """
    train_mlp.py's hand-rolled AUC: 21 thresholds 0.00..1.00 step 0.05,
    trapezoid over (FPR, TPR). DEVIATION 5: vectorised, same result.
    Kept only as a legacy diagnostic ("my_auc_roc" column); the headline
    metric is sklearn's AUROC from probabilities.
    """
    import matplotlib.pyplot as plt

    y = np.asarray(orig_labels).astype(int)
    score = np.asarray(predict_probs, dtype=np.float64)
    P = y.sum()
    N = len(y) - P
    fpr, tpr = [], []
    for thresh in np.arange(0.0, 1.01, 0.05):
        t = round(float(thresh), 2)   # same rounding fix as the original
        pos = score >= t
        tpr.append(np.sum(pos & (y == 1)) / P)
        fpr.append(np.sum(pos & (y == 0)) / N)
    trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 renamed trapz
    auc_val = -1 * trapz(tpr, fpr)    # integrating right-to-left flips sign

    if png_path:
        with plt.style.context("ggplot"):
            plt.figure(figsize=(16, 9))
            plt.plot(fpr, tpr, linestyle="--", marker="o", color="darkorange", lw=2,
                     label="ROC curve", clip_on=False)
            plt.plot([0, 1], [0, 1], color="navy", linestyle="--")
            plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.0])
            plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
            plt.title("ROC curve, AUC = %.2f" % auc_val)
            plt.legend(loc="lower right")
            plt.savefig(png_path)
            plt.close()
    return auc_val


def _roc_plot(fpr, tpr, auc_val, title, png_path):
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot([0, 1], [0, 1], "k--")
    plt.plot(fpr, tpr, label="area = {:.3f}".format(auc_val))
    plt.title(title)
    plt.xlabel("false positive rate"); plt.ylabel("true positive rate")
    plt.savefig(png_path)
    plt.close()


def _label_scores(y_true, y_prob, threshold=PRED_THRESHOLD):
    """Everything train_mlp.py derives from one set of predictions."""
    from sklearn.metrics import (accuracy_score, auc, confusion_matrix,
                                 f1_score, precision_score, recall_score,
                                 roc_curve)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr_p, tpr_p, _ = roc_curve(y_true, y_prob)
    fpr_l, tpr_l, _ = roc_curve(y_true, y_pred)
    return {
        "y_pred": y_pred, "cm": cm,
        "tn": int(cm[0][0]), "fp": int(cm[0][1]), "fn": int(cm[1][0]), "tp": int(cm[1][1]),
        "roc_prob": (fpr_p, tpr_p), "roc_label": (fpr_l, tpr_l),
        "auc_roc_prob": auc(fpr_p, tpr_p), "auc_roc_label": auc(fpr_l, tpr_l),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }


def _write_confusion_txt(path, y_true, y_pred, cm):
    """Both confusion-matrix text files the original wrote."""
    with open(path + "_sklearn_confusion_matrix.txt", "w") as f:
        f.write("\n\nConfusion Matrix\n\n{}\n".format(cm))
    ct = pd.crosstab(pd.Series(y_true, name="Actual"), pd.Series(y_pred, name="Predicted"))
    with open(path + "_pandas_confusion_matrix.txt", "w") as f:
        f.write("\n\nConfusion Matrix\n\n{}\n".format(ct))


# ---------------------------------------------------------------------------
# The per-epoch callback (train_mlp.py's evaluate_after_epoch +
# save_model_results), writing under one window's folder.
# ---------------------------------------------------------------------------

def make_epoch_callback(window_dir, tag, splits):
    """
    splits: dict name -> (X ndarray, y ndarray) for 'train', 'validation',
    'test', in that order (the original's order).
    """
    from tensorflow import keras

    metrics_csv = os.path.join(_ensure(os.path.join(window_dir, "epoch_metric_results")),
                               f"{tag}_metrics.csv")
    pred_dir = _ensure(os.path.join(window_dir, "epoch_predictions"))
    cm_dir = _ensure(os.path.join(window_dir, "epoch_confusion_matrices"))
    roc_dir = _ensure(os.path.join(window_dir, "epoch_auc_roc_curve_plots"))
    myauc_dir = _ensure(os.path.join(window_dir, "epoch_my_auc_roc_curves"))

    class EvaluateAfterEpoch(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.rows = []

        def on_epoch_end(self, epoch, logs=None):
            for iteration, (X, y) in splits.items():
                # evaluate -> loss and keras AUC; predict -> probabilities.
                # Neither changes the weights, so this callback has no effect
                # on training (which is why Optuna trials can skip it).
                ev = self.model.evaluate(X, y, verbose=0)
                prob = self.model.predict(X, verbose=0).ravel()
                s = _label_scores(y, prob)
                stem = f"{tag}_epoch_{epoch}_{iteration}"
                pd.DataFrame({"y_Actual": y, "y_Predicted_probabilities": prob,
                              "y_Predicted_labels": s["y_pred"]}).to_csv(
                    os.path.join(pred_dir, stem + "_predictions.csv"), index=False)
                _write_confusion_txt(os.path.join(cm_dir, stem), y, s["y_pred"], s["cm"])
                _roc_plot(*s["roc_label"], s["auc_roc_label"], "ROC curve",
                          os.path.join(roc_dir, stem + "_labels_AUC_ROC.png"))
                _roc_plot(*s["roc_prob"], s["auc_roc_prob"], "ROC curve",
                          os.path.join(roc_dir, stem + "_prob_AUC_ROC.png"))
                my_auc = compute_my_auc_roc(y, prob, os.path.join(myauc_dir, stem + ".png"))
                self.rows.append({
                    "model_no": tag, "epoch": epoch, "iteration": iteration,
                    "loss": ev[0], "eval_auc_roc": ev[1],
                    "auc_roc_label": s["auc_roc_label"], "auc_roc_prob": s["auc_roc_prob"],
                    "my_auc_roc": my_auc, "accuracy": s["accuracy"],
                    "precision": s["precision"], "recall": s["recall"],
                    "f1_score": s["f1_score"],
                    "tp": s["tp"], "fp": s["fp"], "tn": s["tn"], "fn": s["fn"]})
                log.info("epoch %d %s: loss %.4f auc_prob %.4f recall %.4f",
                         epoch + 1, iteration, ev[0], s["auc_roc_prob"], s["recall"])
            # Rewritten every epoch so an interrupted run keeps its history.
            pd.DataFrame(self.rows).to_csv(metrics_csv, index=False)

    return EvaluateAfterEpoch(), metrics_csv


def _select_best_epoch(metrics_csv):
    """
    train_mlp.py's best-epoch record (epoch_metric='loss'): lowest
    validation loss; ties -> highest auc_roc_label -> highest accuracy ->
    smallest epoch -> random (random_state=1679). Recorded only; the model
    used for prediction is the EarlyStopping-restored one, as in the original.
    """
    df = pd.read_csv(metrics_csv)
    df = df[df["iteration"] == "validation"]
    best = df[df["loss"] == df["loss"].min()]
    if len(best) > 1:
        best = best[best["auc_roc_label"] == best["auc_roc_label"].max()]
    if len(best) > 1:
        best = best[best["accuracy"] == best["accuracy"].max()]
    if len(best) > 1:
        best = best[best["epoch"] == best["epoch"].min()]
    if len(best) > 1:
        best = best.sample(random_state=1679)
    b = best.iloc[0]
    return {"best_epoch": b["epoch"], "best_accuracy": b["accuracy"], "best_loss": b["loss"],
            "best_auc_roc_label": b["auc_roc_label"], "best_auc_roc_prob": b["auc_roc_prob"],
            "best_eval_auc_roc": b["eval_auc_roc"], "best_my_auc_roc": b["my_auc_roc"]}


def _epoch_metric_plots(metrics_csv, out_dir, tag):
    import matplotlib.pyplot as plt
    df = pd.read_csv(metrics_csv)
    for metric in ["loss", "eval_auc_roc", "auc_roc_label", "auc_roc_prob", "my_auc_roc", "accuracy"]:
        plt.figure(figsize=(14, 6), dpi=80)
        for iteration in ["train", "validation", "test"]:
            plt.plot(df.loc[df["iteration"] == iteration, metric].tolist(), label=iteration)
        plt.xlabel("epochs"); plt.ylabel(metric); plt.legend()
        plt.savefig(os.path.join(out_dir, f"{tag}_epoch_{metric}.png"))
        plt.close()


def _history_plots(history, model_metric, out_dir, tag):
    """Same branches as the original's final_history_plots section."""
    import matplotlib.pyplot as plt
    h = history.history

    def _plot(key, ylabel, fname):
        plt.figure(figsize=(14, 6), dpi=80)
        plt.plot(h[key], label="train")
        plt.plot(h["val_" + key], label="validation")
        plt.xlabel("epochs"); plt.ylabel(ylabel); plt.legend()
        plt.savefig(os.path.join(out_dir, f"{tag}_{fname}.png"))
        plt.close()

    if model_metric == "accuracy":
        _plot("accuracy", "accuracy", "history_accuracy")
    elif model_metric == "AUC":
        _plot("auc_roc", "auc roc", "history_auc")
    else:
        _plot("accuracy", "accuracy", "history_accuracy")
        _plot("auc_roc", "auc roc", "history_auc")
    _plot("loss", "loss", "history_loss")


# ---------------------------------------------------------------------------
# Data preparation shared by the full fit and Optuna trials
# ---------------------------------------------------------------------------

def _fingerprint(X, y):
    """Cheap identity check used to prove val/test were not touched."""
    return (X.shape, int(np.asarray(y).sum()), float(np.asarray(X, dtype=float).sum()))


def prepare_window(cfg, data_dir, mev_inputs_dir=None):
    """
    load -> (Steps 3-4b: feature-set merge) -> scale -> imbalance handling.

    Returns (arrays, class_weight, sampling_info) where arrays holds numpy
    float32 matrices for train/validation/test ready for Keras.
    """
    data, scaler = load_and_scale(cfg, data_dir, mev_inputs_dir)
    return resample_to_arrays(data, scaler, cfg)


def load_and_scale(cfg, data_dir, mev_inputs_dir=None):
    """
    The deterministic part of window preparation (no sampling). Split out so
    an Optuna study can do it ONCE and then only re-run the resampling,
    whose parameters change from trial to trial.
    """
    data = load_window_data(cfg, data_dir)

    # Steps 3/4a/4b: add (and for 4b, swap out) features per the run's
    # feature_set -- BEFORE scaling, so the new numeric columns are
    # standardised by the same train-only scaler as the other 23 numeric
    # features. A no-op for the base feature set (Steps 1 and 2).
    data = apply_feature_set(data, cfg, mev_inputs_dir)

    data, scaler = scale_window_data(data, scaled=cfg.scaled)
    return data, scaler


def resample_to_arrays(data, scaler, cfg):
    """Imbalance handling on the training fold + conversion to numpy."""
    # Snapshot validation/test BEFORE imbalance handling ...
    fp_val = _fingerprint(data["X_val"], data["y_val"])
    fp_test = _fingerprint(data["X_test"], data["y_test"])

    X_tr, y_tr, class_weight, info = apply_imbalance_handling(
        data["X_train"], data["y_train"], cfg, scaler=scaler, fold="train")

    # ... and prove they are unchanged afterwards (true class distribution kept).
    assert _fingerprint(data["X_val"], data["y_val"]) == fp_val, "validation data was modified"
    assert _fingerprint(data["X_test"], data["y_test"]) == fp_test, "test data was modified"

    arrays = {
        "feature_names": list(data["X_train"].columns),
        "train": (X_tr.to_numpy(np.float32), np.asarray(y_tr, dtype=np.int32)),
        "validation": (data["X_val"].to_numpy(np.float32), data["y_val"].to_numpy(np.int32)),
        "test": (data["X_test"].to_numpy(np.float32), data["y_test"].to_numpy(np.int32)),
    }
    return arrays, class_weight, info


# ---------------------------------------------------------------------------
# One window
# ---------------------------------------------------------------------------

def train_one_window(cfg, data_dir, window_dir, mev_inputs_dir=None, epoch_artifacts=True,
                     save_checkpoints=True):
    """
    Full fit + evaluation of one window, writing every artifact under
    window_dir. Returns a dict of result columns for the run table.
    save_checkpoints: write a .keras model file after every epoch
    (window_dir/epoch_mlp_models/). Optuna trials never save checkpoints.
    """
    from tensorflow import keras

    t0 = time.time()
    tag = f"window_{cfg.window}"
    _ensure(window_dir)
    log.info("=== %s | arm %s | window %d ===", cfg.optuna_study_name or "step1", cfg.arm, cfg.window)

    # DEVIATION 2: seed everything for this window (original was unseeded).
    if cfg.seed is not None:
        keras.utils.set_random_seed(int(cfg.seed))

    arrays, class_weight, samp_info = prepare_window(cfg, data_dir, mev_inputs_dir)
    X_train, y_train = arrays["train"]
    X_val, y_val = arrays["validation"]
    X_test, y_test = arrays["test"]
    log.info("Train %s (after %s), validation %s, test %s",
             X_train.shape, cfg.sampling_method, X_val.shape, X_test.shape)

    # input_dim always read from the data -> 133 (Steps 1/2), 135 (Steps 3/4a)
    # or 89 (Step 4b: 133 - 50 addr_state dummies + 6 state covariates).
    model, hp = build_model(cfg.architecture(), input_dim=X_train.shape[1])

    callbacks = []
    metrics_csv = None
    if epoch_artifacts:
        cb, metrics_csv = make_epoch_callback(
            window_dir, tag, {"train": (X_train, y_train),
                              "validation": (X_val, y_val),
                              "test": (X_test, y_test)})
        callbacks.append(cb)
    if save_checkpoints:
        # Per-epoch model files, same settings and file-name pattern as the
        # ModelCheckpoint train_mlp.py defined. NOTE: the original created
        # this callback but never passed it to fit(), so it never saved
        # anything; here it is actually used. Saving does not affect training.
        ckpt_dir = _ensure(os.path.join(window_dir, "epoch_mlp_models"))
        callbacks.append(keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(ckpt_dir, "model.epoch_{epoch:02d}_val_loss_{val_loss:.2f}.keras"),
            save_weights_only=False, monitor="val_loss", mode="min", save_best_only=False))
    # Exactly the original EarlyStopping configuration.
    callbacks.append(keras.callbacks.EarlyStopping(
        monitor=EARLY_STOPPING_MONITOR, min_delta=0, patience=EARLY_STOPPING_PATIENCE,
        verbose=1, mode="min", restore_best_weights=True))

    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=int(cfg.epochs), batch_size=int(cfg.batch_size),
                        class_weight=class_weight, callbacks=callbacks, verbose=2)
    n_epochs_run = len(history.history["loss"])
    log.info("MLP trained! (%d epochs)", n_epochs_run)

    _history_plots(history, cfg.model_metric,
                   _ensure(os.path.join(window_dir, "final_history_plots")), tag)
    pd.DataFrame(history.history).to_csv(os.path.join(window_dir, "history.csv"), index_label="epoch")

    # --- final evaluation (weights = EarlyStopping-restored best) ----------
    val_eval = model.evaluate(X_val, y_val, verbose=0)
    test_eval = model.evaluate(X_test, y_test, verbose=0)

    test_prob = model.predict(X_test, verbose=0).ravel()
    val_prob = model.predict(X_val, verbose=0).ravel()
    ts = _label_scores(y_test, test_prob)
    vs = _label_scores(y_val, val_prob)

    pd.DataFrame({"y_Actual": y_test, "y_Predicted_probability": test_prob,
                  "y_Predicted_label": ts["y_pred"]}).to_csv(
        os.path.join(window_dir, "final_test_predictions.csv"), index=False)
    # NEW: validation predictions, needed for threshold tuning / auditing.
    pd.DataFrame({"y_Actual": y_val, "y_Predicted_probability": val_prob,
                  "y_Predicted_label": vs["y_pred"]}).to_csv(
        os.path.join(window_dir, "final_val_predictions.csv"), index=False)

    cm_dir = _ensure(os.path.join(window_dir, "final_test_confusion_matrices"))
    _write_confusion_txt(os.path.join(cm_dir, f"{tag}_final"), y_test, ts["y_pred"], ts["cm"])
    roc_dir = _ensure(os.path.join(window_dir, "final_test_auc_roc_curve_plots"))
    _roc_plot(*ts["roc_label"], ts["auc_roc_label"], "AUC curve",
              os.path.join(roc_dir, f"{tag}_final_AUC_ROC_label.png"))
    _roc_plot(*ts["roc_prob"], ts["auc_roc_prob"], "ROC curve",
              os.path.join(roc_dir, f"{tag}_final_AUC_ROC_prob.png"))
    myauc_dir = _ensure(os.path.join(window_dir, "final_model_my_auc_roc_curves"))
    my_auc = compute_my_auc_roc(y_test, test_prob, os.path.join(myauc_dir, f"{tag}_my_auc_roc_plot_test.png"))
    val_my_auc = compute_my_auc_roc(y_val, val_prob, os.path.join(myauc_dir, f"{tag}_my_auc_roc_plot_validation.png"))

    # NEW: per-window F1-maximising threshold, chosen on VALIDATION only.
    tuned_thr = tune_threshold_on_validation(y_val, val_prob)

    result = {
        # test-set columns, same names as the original hyperparameters.csv
        "eval_auc_roc": test_eval[1], "auc_roc_label": ts["auc_roc_label"],
        "auc_roc_prob": ts["auc_roc_prob"], "my_auc_roc": my_auc,
        "accuracy": ts["accuracy"], "precision": ts["precision"],
        "recall": ts["recall"], "f1_score": ts["f1_score"],
        "tp": ts["tp"], "fp": ts["fp"], "tn": ts["tn"], "fn": ts["fn"],
        # validation columns
        "val_eval_auc_roc": val_eval[1], "val_auc_roc_label": vs["auc_roc_label"],
        "val_auc_roc_prob": vs["auc_roc_prob"], "val_my_auc_roc": val_my_auc,
        "val_accuracy": vs["accuracy"], "val_precision": vs["precision"],
        "val_recall": vs["recall"], "val_f1_score": vs["f1_score"],
        # KEPT AS IN THE ORIGINAL (deliberately not fixed): train_mlp.py fills
        # val_tp/fp/tn/fn from the TEST confusion matrix (it reuses conf_mat),
        # so these four columns repeat tp/fp/tn/fn above. Preserved so the
        # run tables match the original hyperparameters.csv exactly. The true
        # validation counts can be recomputed from final_val_predictions.csv.
        "val_tp": ts["tp"], "val_fp": ts["fp"], "val_tn": ts["tn"], "val_fn": ts["fn"],
        # NEW columns
        "tuned_threshold": tuned_thr,
        "n_epochs_run": n_epochs_run,
        "input_dim": int(X_train.shape[1]),
        "train_n0_after_sampling": samp_info["after_n0"],
        "train_n1_after_sampling": samp_info["after_n1"],
        "class_weight": json.dumps(samp_info.get("class_weight")) if samp_info.get("class_weight") else "",
        "wall_time_s": round(time.time() - t0, 1),
    }

    if metrics_csv:
        result.update(_select_best_epoch(metrics_csv))
        _epoch_metric_plots(metrics_csv, _ensure(os.path.join(window_dir, "epoch_metric_plots")), tag)

    # Written LAST: its existence means "this window is complete" (resume).
    pd.DataFrame([result]).to_csv(os.path.join(window_dir, FINAL_RESULTS_FILE), index=False)
    log.info("Window %d done in %.0fs: AUROC(prob) %.4f, recall@0.5 %.4f, tuned thr %.2f",
             cfg.window, result["wall_time_s"], ts["auc_roc_prob"], ts["recall"], tuned_thr)

    # DEVIATION 7: free graph/memory before the next window.
    del model
    keras.backend.clear_session()
    gc.collect()
    return result


# ---------------------------------------------------------------------------
# All windows for one (step, arm)
# ---------------------------------------------------------------------------

def run_all_windows(run_table_path, arm_dir, data_dir, run_name,
                    mev_inputs_dir=None, windows=None, epoch_artifacts=True,
                    save_checkpoints=True):
    """
    Loop over the run table's windows with resume logic, then compute the
    extended metrics on the concatenated test predictions.

    run_table_path -- CSV built by config.build_run_table(); updated in place
                      with each window's results (like the original script
                      updated hyperparameters.csv), so it is also the
                      per-window results table.
    windows        -- optional subset (e.g. [0, 1] for --smoke-test).
    """
    table, configs = load_run_table(run_table_path)
    if windows is not None:
        wanted = set(windows)
        configs = [c for c in configs if c.window in wanted]

    t_start = time.time()
    for cfg in configs:
        window_dir = os.path.join(arm_dir, f"window_{cfg.window}")
        done_file = os.path.join(window_dir, FINAL_RESULTS_FILE)
        if os.path.exists(done_file):
            log.info("Window %d already complete (%s exists) -- skipped.", cfg.window, done_file)
            result = pd.read_csv(done_file).iloc[0].to_dict()
        else:
            result = train_one_window(cfg, data_dir, window_dir, mev_inputs_dir, epoch_artifacts,
                                      save_checkpoints)
        # Record results in the run table (re-read the file each time so a
        # concurrent manual edit is not clobbered -- only this row changes).
        table = pd.read_csv(run_table_path)
        idx = table.index[table["window"] == cfg.window][0]
        for k, v in result.items():
            if k not in table.columns:
                table[k] = pd.Series([np.nan] * len(table), dtype=object)
            table.at[idx, k] = v
        table.at[idx, "run"] = False
        table.to_csv(run_table_path, index=False)
        log.info("--- total time so far: %.1f min ---", (time.time() - t_start) / 60)

    return finalize_run(run_table_path, arm_dir, run_name)


def finalize_run(run_table_path, arm_dir, run_name):
    """
    Concatenate the completed windows' test predictions (in window order)
    and compute the extended metrics. Safe to call on a partial run (e.g.
    smoke test); the number of windows included is recorded, and the
    summary script flags anything short of 35.
    """
    table = pd.read_csv(run_table_path)
    ys, ps, thr, done = [], [], [], []
    for w in sorted(table["window"]):
        wd = os.path.join(arm_dir, f"window_{w}")
        if not os.path.exists(os.path.join(wd, FINAL_RESULTS_FILE)):
            continue
        pred = pd.read_csv(os.path.join(wd, "final_test_predictions.csv"))
        res = pd.read_csv(os.path.join(wd, FINAL_RESULTS_FILE)).iloc[0]
        ys.append(pred["y_Actual"].to_numpy())
        ps.append(pred["y_Predicted_probability"].to_numpy())
        thr.append(np.full(len(pred), float(res["tuned_threshold"])))
        done.append(int(w))
    if not done:
        log.warning("No completed windows under %s -- nothing to summarise.", arm_dir)
        return None

    y = np.concatenate(ys); p = np.concatenate(ps); t = np.concatenate(thr)
    pd.DataFrame({"window": np.repeat(done, [len(a) for a in ys]),
                  "y_Actual": y, "y_Predicted_probability": p, "tuned_threshold": t}).to_csv(
        os.path.join(arm_dir, f"{run_name}_all_test_predictions.csv"), index=False)
    return compute_extended_metrics(
        y, p, arm_dir, run_name, tuned_threshold=t,
        extra={"n_windows": len(done), "windows": json.dumps(done)})
