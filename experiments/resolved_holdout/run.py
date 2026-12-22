"""
Runner for RQ4 / RQ5 on the fully resolved temporal holdout.

Stages (each a separate, short-lived process to limit RAM, as Exp01):

  prep      build and cache the feature blocks (arm A, issue_month_ordinal,
            national MEVs) for train and test, float32, plus ids, dates,
            targets and charge-off timing. Creates the run folder
            results/experiments/resolved_holdout/<run_id>/.
  fit       one (model, sampler, arm, target) per process; or a whole grid
            (--grid pilot|full), which prints the exact list first and then
            starts one process per fit. Fits whose outputs exist are skipped
            (resume), unless --force. --model restricts a grid to one model;
            --force on a grid requires --model (e.g. refit only the MLP fits:
            --grid full --confirm-full --model MLP --force).
  finalize  RQ4 / RQ5 evaluation of whatever fits exist (evaluate.py) and
            MANIFEST.json (written last: a run folder with MANIFEST.json is
            complete).
  status    progress of a grid (complete / missing fits); reads files only.

Portability (VM runs, see VM_RUN.md): every path is relative to the repo root;
run_info.json records git commit, Python/OS, package versions, seeds and input
hashes at prep, at every grid start and at finalize. Resume: a fit is complete
when its best_params JSON exists (written last, atomically). --keep-going logs a
failed fit and continues; --n-jobs overrides lr_rf.n_jobs (results unchanged).

Examples (PowerShell, from the repo root, OneDrive stopped):
  $py = "C:\\Users\\User\\anaconda3\\envs\\p2p-dissertation\\python.exe"
  & $py experiments\\resolved_holdout\\run.py --stage prep
  & $py experiments\\resolved_holdout\\run.py --stage fit --grid pilot --target default
  & $py experiments\\resolved_holdout\\run.py --stage fit --model LR --sampler none --arm C --target early12
  & $py experiments\\resolved_holdout\\run.py --stage finalize
  # full grid (only when approved):
  & $py experiments\\resolved_holdout\\run.py --stage fit --grid full --confirm-full

Outputs per fit (fixed names; the run id is only the folder name):
  predictions/<target>/<model>_<sampler>_<arm>.csv   (untracked) id, issue_d, y_true, y_proba,
                                                     y_default, y_early12(_min/_max), mob_at_chargeoff(_min/_max)
  models/<target>/<model>_<sampler>_<arm>.joblib     (untracked; MLP: .keras + scaler)
  best_params/<target>/<model>_<sampler>_<arm>.json  (tracked) best hyperparameters, CV/validation score, timing
  logs/<target>_<model>_<sampler>_<arm>.log          (tracked)
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C          # noqa: E402
import arms as A            # noqa: E402
import models as M          # noqa: E402

TARGETS = list(C.TARGETS)    # ["default", "early12"]
CACHE_REL = Path("predictions") / "_cache"   # inside predictions/ -> git-ignored
EXTRA_PRED_COLS = ["y_default", "y_early12", "y_early12_min", "y_early12_max",
                   "mob_at_chargeoff", "mob_at_chargeoff_min", "mob_at_chargeoff_max"]


# --------------------------------------------------------------------------
# Run folder
# --------------------------------------------------------------------------
def marker_path(cfg):
    """File holding the id of the run in progress (git-ignored)."""
    return C.output_root(cfg) / ".current_run_id"


def run_dir(cfg, run_id=None):
    """Run folder of `run_id`, or of the run in progress."""
    if run_id is None:
        if not marker_path(cfg).exists():
            raise SystemExit("No run in progress: run --stage prep first (or pass --run-id).")
        run_id = marker_path(cfg).read_text().strip()
    d = C.output_root(cfg) / run_id
    if not d.exists():
        raise SystemExit(f"Run folder not found: {d}")
    return d


PACKAGES = ("scikit-learn", "imbalanced-learn", "xgboost", "lightgbm", "optuna", "tensorflow",
            "statsmodels", "scipy", "pandas", "numpy", "matplotlib", "pyyaml", "joblib")


def package_versions():
    """Installed versions of the packages the pipeline uses (None if missing)."""
    from importlib import metadata
    out = {}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def repo_rel(path):
    """Path relative to the repo root with forward slashes (portable between Windows and the VM)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(C.REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def atomic_write_text(path, text):
    """Write via a temporary file and rename, so an interrupted run never leaves a half-written file
    that the resume check would take for a finished fit."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def seeds_of(cfg):
    return {"seed": cfg["seed"], "sampler_seed": cfg["sampler_seed"], "bootstrap_seed": cfg["bootstrap"]["seed"],
            "state_placebo_seed": cfg["state_mev"]["placebo_seed"]}


def write_run_info(rd, cfg, head, dirty, stage, **extra):
    """Append one record to <run>/run_info.json: stage, time, git commit, Python, OS, package versions,
    seeds. Prep, every grid start and finalize add a record, so a run split across machines (prep on
    the laptop, fits on the VM) shows what ran where. No host names or user paths are stored."""
    import platform
    path = rd / "run_info.json"
    info = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"run_id": rd.name, "records": []}
    info["records"].append({"stage": stage, "utc": datetime.now(timezone.utc).isoformat(),
                            "git_head": head, "uncommitted": dirty,
                            "python": platform.python_version(), "os": f"{platform.system()} {platform.release()}",
                            "cpu_count": os.cpu_count(), "packages": package_versions(), "seeds": seeds_of(cfg),
                            **extra})
    atomic_write_text(path, json.dumps(info, indent=2, default=str))
    return info


def git_info():
    """HEAD hash and whether experiments/resolved_holdout has uncommitted changes."""
    def _git(*a):
        try:
            return subprocess.run(["git", *a], cwd=C.REPO_ROOT, capture_output=True, text=True, check=True).stdout
        except Exception as exc:  # noqa: BLE001
            return f"UNKNOWN ({exc})"
    head = _git("rev-parse", "HEAD").strip()
    dirty = _git("status", "--porcelain", "--", "experiments/resolved_holdout").strip()
    return head, dirty.splitlines()


# --------------------------------------------------------------------------
# prep
# --------------------------------------------------------------------------
def stage_prep(cfg):
    """Builds the cached blocks for the run; returns the run folder."""
    head, dirty = git_info()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{head[:7]}"
    out = C.output_root(cfg) / run_id
    cache = out / CACHE_REL
    cache.mkdir(parents=True, exist_ok=False)
    t0 = time.time()

    # Population table from Part 0 (ids, split, targets, timing, flags).
    pop_path = C.population_table_path(cfg)
    if not pop_path.exists():
        raise SystemExit(f"Population table missing ({pop_path}); run part0_population.py first.")
    pop = pd.read_csv(pop_path)
    split_col = "split" if cfg["split"]["active"] == "primary" else "split_sensitivity"
    pop = pop[pop[split_col].isin(["train", "test"])]
    ids = set(pop["id"].astype(np.int64))

    # Source rows of the population, in source order (issue_d, then id), read in chunks.
    src = C.repo_path(cfg["inputs"]["source_csv"])
    parts = []
    for ch in pd.read_csv(src, chunksize=50_000):
        ch = ch[ch[C.ID_COL].astype(np.int64).isin(ids)]
        if len(ch):
            parts.append(ch)
    df = pd.concat(parts, ignore_index=True)
    df[C.ID_COL] = df[C.ID_COL].astype(np.int64)
    df = df.merge(pop.drop(columns=["issue_d"]), on=C.ID_COL, how="left", validate="one_to_one")
    if len(df) != len(pop):
        raise SystemExit(f"Source rows ({len(df)}) != population rows ({len(pop)})")
    if not (df["y_default"].values == df[C.TARGET_COL].values).all():
        raise SystemExit("y_default does not match loan_status in the source file")

    base_cols = C.feature_columns(df.columns)
    C.assert_no_leak(base_cols)
    month = C.to_month(df[C.ISSUE_D_COL])
    ordinal = (month.apply(lambda p: p.ordinal) - C.period(cfg["issue_month_ordinal"]["origin"]).ordinal)
    mev, mev_cols = A.national_mev_block(month, cfg)

    arrays = {}
    for s in ("train", "test"):
        m = (df[split_col] == s).values
        arrays[f"X_{s}_A"] = df.loc[m, base_cols].to_numpy(np.float32)
        arrays[f"ordinal_{s}"] = ordinal[m].to_numpy(np.float32)
        arrays[f"mev_{s}"] = mev[m]
        arrays[f"id_{s}"] = df.loc[m, C.ID_COL].to_numpy(np.int64)
        arrays[f"issue_d_{s}"] = df.loc[m, C.ISSUE_D_COL].astype(str).to_numpy()
        for c in EXTRA_PRED_COLS:
            arrays[f"{c}_{s}"] = df.loc[m, c].to_numpy(np.float64)
        if s == "train":   # rows must be in time order for TimeSeriesSplit and the validation block
            assert month[m].is_monotonic_increasing, "training rows are not in issue-month order"
    # State MEVs (arms D, D_placebo): state of each loan from the addr_state_* dummies (WY = all zero).
    state_cols, state_info = [], "disabled (state_mev.enabled = false)"
    if cfg["state_mev"]["enabled"]:
        from experiments.common import state_mev as SM
        st_table = SM.load_state_mev_table(C.repo_path(cfg["inputs"]["state_mev_csv"]))
        addr = SM.state_from_dummies(df)
        if "addr_state" in df.columns and not (df["addr_state"].astype(str).to_numpy() == addr).all():
            raise SystemExit("addr_state from the dummies does not match the addr_state column")
        st_real, state_cols = A.state_mev_block(month, addr, cfg, table=st_table, placebo=False)
        st_plac, _ = A.state_mev_block(month, addr, cfg, table=st_table, placebo=True)
        for s in ("train", "test"):
            m = (df[split_col] == s).values
            arrays[f"state_mev_{s}"] = st_real[m]
            arrays[f"state_mev_placebo_{s}"] = st_plac[m]
            arrays[f"addr_state_{s}"] = addr[m]
        state_info = ("enabled: five state MEVs, publication-timed table, source periods re-checked; placebo = "
                      f"one permutation of the 51 areas per issue month (seed {cfg['state_mev']['placebo_seed']})")
    np.savez(cache / "arrays.npz", **arrays)

    tr_m = C.to_month(pd.Series(arrays["issue_d_train"]))
    te_m = C.to_month(pd.Series(arrays["issue_d_test"]))
    meta = {
        "run_id": run_id, "split": cfg["split"]["active"], "split_column": split_col,
        "base_feature_cols": base_cols, "n_base_features": len(base_cols),
        "mev_cols": mev_cols, "mev_source": cfg["mev"]["source"],
        "state_mev_cols": state_cols, "state_mev": state_info,
        "mev_timing": cfg["mev"].get("timing", "lag"),
        "mev_table": A.national_mev_table_path(cfg),
        "mev_leakage_guard": ("passed (every source period published by, and ending strictly before, the "
                              "issue month; checked per series)" if cfg["mev"].get("timing", "lag") == "publication"
                              else "passed (MEV month = issue month - lag, strictly earlier, checked per row)"),
        "row_counts": {"train": int(len(arrays["id_train"])), "test": int(len(arrays["id_test"]))},
        "train_months": [str(tr_m.min()), str(tr_m.max())], "test_months": [str(te_m.min()), str(te_m.max())],
        # Repo-relative paths, so the run folder can move between machines (laptop <-> VM).
        "inputs": {"source_csv": repo_rel(src), "population_table": repo_rel(pop_path),
                   "mev_table": repo_rel(C.repo_path(cfg["inputs"]["mev_issue_month_csv"]
                                                     if cfg["mev"].get("timing", "lag") == "publication"
                                                     else cfg["inputs"]["mev_transformed_csv"])),
                   **({"state_mev_table": repo_rel(C.repo_path(cfg["inputs"]["state_mev_csv"]))}
                      if cfg["state_mev"]["enabled"] else {})},
        "git_head_at_prep": head, "uncommitted_at_prep": dirty, "prep_seconds": time.time() - t0,
    }
    (cache / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    # run_info.json (tracked): git commit, package versions, seeds and input hashes, recorded at the
    # start so they exist even if a long (VM) run never reaches finalize. The input hashes are reused
    # by finalize, so the large source CSV need not be present where finalize runs.
    from experiments.common.data_loading import sha256_of_file
    write_run_info(out, cfg, head, dirty, stage="prep",
                   input_sha256={k: sha256_of_file(C.repo_path(v)) for k, v in meta["inputs"].items()},
                   inputs=meta["inputs"])
    marker_path(cfg).write_text(run_id)
    print(f"[prep] run_id={run_id}  train={meta['row_counts']['train']:,}  test={meta['row_counts']['test']:,}  "
          f"features A={len(base_cols)}  MEVs={len(mev_cols)} ({meta['mev_source']})  state MEVs={len(state_cols)}  "
          f"{meta['prep_seconds']:.0f}s")
    return out


def load_cache(rd):
    """Cached arrays and metadata of a run folder."""
    arrays = dict(np.load(rd / CACHE_REL / "arrays.npz", allow_pickle=True))
    meta = json.loads((rd / CACHE_REL / "meta.json").read_text(encoding="utf-8"))
    return arrays, meta


# --------------------------------------------------------------------------
# fit
# --------------------------------------------------------------------------
def fit_paths(rd, model, sampler, arm, target):
    """Fixed output paths of one fit."""
    stem = f"{model}_{sampler}_{arm}"
    return {"pred": rd / "predictions" / target / f"{stem}.csv",
            "model": rd / "models" / target / stem,
            "params": rd / "best_params" / target / f"{stem}.json",
            "log": rd / "logs" / f"{target}_{stem}.log"}


def stage_fit_one(cfg, rd, model, sampler, arm, target, force=False):
    """One fit in this process. Skips if outputs already exist (resume)."""
    A.check_arm_allowed(arm, cfg)
    if target not in TARGETS:
        raise SystemExit(f"Unknown target {target!r}; expected {TARGETS}")
    p = fit_paths(rd, model, sampler, arm, target)
    if fit_done(rd, (model, sampler, arm, target)) and not force:
        print(f"[fit] skip (outputs exist): {target} {model} {sampler} {arm}")
        return
    p["log"].parent.mkdir(parents=True, exist_ok=True)
    logf = open(p["log"], "w", encoding="utf-8")

    def log(msg):
        line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    arrays, meta = load_cache(rd)
    X_tr, cols = A.build_arm_matrix(arrays, meta, "train", arm, cfg)
    X_te, cols_te = A.build_arm_matrix(arrays, meta, "test", arm, cfg)
    assert cols == cols_te
    ycol = C.TARGETS[target]
    y_tr = arrays[f"{ycol}_train"].astype(np.int64)
    y_te = arrays[f"{ycol}_test"].astype(np.int64)
    train_month = C.to_month(pd.Series(arrays["issue_d_train"]))
    log(f"fit {target} {model} {sampler} arm {arm}: train {X_tr.shape}, test {X_te.shape}, "
        f"positives train {int(y_tr.sum()):,} ({y_tr.mean():.4f}), test {int(y_te.sum()):,} ({y_te.mean():.4f})")

    res = M.fit_model(model, sampler, X_tr, y_tr, train_month, cfg, log=log)
    proba = np.asarray(res.predictor.predict_proba(X_te), dtype=np.float64)
    if np.isnan(proba).any():
        raise SystemExit("NaN predictions")
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y_te, proba)
    log(f"done in {res.info['fit_seconds']:.0f}s; best params {res.best_params}; test AUROC {auc:.4f}")

    pred = pd.DataFrame({"id": arrays["id_test"], "issue_d": arrays["issue_d_test"], "y_true": y_te,
                         "y_proba": proba})
    for c in EXTRA_PRED_COLS:
        pred[c] = arrays[f"{c}_test"]
    # Write order = completion protocol: predictions, then the model, then best_params LAST. Each file is
    # written to a .tmp and renamed, so a fit is "complete" (and skipped on resume) only when its
    # best_params JSON exists in full. An interruption loses at most the fit in progress.
    p["pred"].parent.mkdir(parents=True, exist_ok=True)
    tmp_pred = p["pred"].with_name(p["pred"].name + ".tmp")
    pred.to_csv(tmp_pred, index=False)
    tmp_pred.replace(p["pred"])
    model_files = M.save_model(res, model, p["model"])
    p["params"].parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(p["params"], json.dumps({
        "model": model, "sampler": sampler, "arm": arm, "target": target,
        "best_params": res.best_params, "info": res.info, "n_features": len(cols),
        "added_features": cols[meta["n_base_features"]:], "test_auroc": auc,
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "model_files": [str(f.relative_to(rd)) for f in model_files],
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "n_jobs": cfg["lr_rf"]["n_jobs"],
    }, indent=2, default=str))
    logf.close()


def expand_grid(cfg, grid, target_filter=None, model_filter=None):
    """(model, sampler, arm, target) tuples of a configured grid, optionally one target and/or one model."""
    g = cfg["run_grid"][grid]
    targets = [t for t in g["targets"] if target_filter in (None, t)]
    models = [m for m in g["models"] if model_filter in (None, m)]
    if not models:
        raise SystemExit(f"Model {model_filter!r} is not in the {grid} grid ({g['models']})")
    combos = list(itertools.product(models, g["samplers"], g["arms"], targets))
    for _, _, arm, _ in combos:
        A.check_arm_allowed(arm, cfg)
    return [(m, s, a, t) for (m, s, a, t) in combos]


def fit_done(rd, combo):
    """A fit is complete when its best_params JSON exists (written last, atomically) and so do its predictions."""
    p = fit_paths(rd, *combo)
    return p["params"].exists() and p["pred"].exists()


def stage_fit_grid(cfg, rd, grid, target_filter, force, confirm_full, keep_going=False, n_jobs=None,
                   model_filter=None):
    """Prints the exact list, then one subprocess per fit (resume: complete fits are skipped).
    keep_going: a failed fit is logged (logs/grid_failures.log) and the grid continues; the exit code
    is non-zero at the end if anything failed. model_filter: only that model's fits (with force: refit
    them, overwriting their predictions, model and best_params; the other models are untouched)."""
    if grid == "full" and not confirm_full:
        raise SystemExit("The full grid is not approved yet: pass --confirm-full only when it is.")
    if force and not model_filter:
        raise SystemExit("--force on a grid needs --model, so that it cannot refit every model by mistake.")
    combos = expand_grid(cfg, grid, target_filter, model_filter)
    head, dirty = git_info()
    stage = f"fit --grid {grid}" + (f" --model {model_filter}" if model_filter else "") + (" --force" if force else "")
    write_run_info(rd, cfg, head, dirty, stage=stage, n_fits=len(combos),
                   n_jobs_lr_rf=n_jobs or cfg["lr_rf"]["n_jobs"])
    print(f"[grid {grid}] {len(combos)} fit(s) to run (model, sampler, arm, target):")
    for c in combos:
        done = fit_done(rd, c)
        print(f"   {c[0]:9s} {c[1]:8s} {c[2]:10s} {c[3]:8s}{'  (complete, will skip)' if done and not force else ''}")
    sys.stdout.flush()   # the list must appear before the child processes' output, also when redirected
    failed = []
    for (m, s, a, t) in combos:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--stage", "fit", "--model", m, "--sampler", s,
               "--arm", a, "--target", t, "--run-id", rd.name] + (["--force"] if force else []) \
              + (["--n-jobs", str(n_jobs)] if n_jobs else [])
        r = subprocess.run(cmd)
        if r.returncode != 0:
            msg = f"{datetime.now(timezone.utc).isoformat()} FAILED {m} {s} {a} {t} (exit {r.returncode})"
            if not keep_going:
                raise SystemExit(f"Fit failed: {m} {s} {a} {t} (exit {r.returncode})")
            failed.append(msg)
            (rd / "logs").mkdir(exist_ok=True)
            with open(rd / "logs" / "grid_failures.log", "a", encoding="utf-8") as fh:
                fh.write(msg + "\n")
            print(msg, flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} fit(s) failed; see logs/grid_failures.log. Re-run the same command "
                         "to retry them (complete fits are skipped).")
    print(f"[grid {grid}] all {len(combos)} fit(s) complete.", flush=True)


def stage_status(cfg, rd, grid):
    """Progress of a grid: complete / missing fits and total fit time so far (reads files only)."""
    combos = expand_grid(cfg, grid)
    done = [c for c in combos if fit_done(rd, c)]
    secs = 0.0
    for c in done:
        try:
            secs += json.loads(fit_paths(rd, *c)["params"].read_text(encoding="utf-8"))["info"].get("fit_seconds", 0)
        except Exception:  # noqa: BLE001
            pass
    print(f"[status] run {rd.name}, grid {grid}: {len(done)}/{len(combos)} fits complete; "
          f"fit time so far {secs / 3600:.1f} h; MANIFEST.json {'present' if (rd / 'MANIFEST.json').exists() else 'absent'}")
    for c in combos:
        if c not in done:
            print(f"   missing: {c[0]:9s} {c[1]:8s} {c[2]:10s} {c[3]}")
    fl = rd / "logs" / "grid_failures.log"
    if fl.exists():
        print(f"[status] failures logged:\n{fl.read_text(encoding='utf-8')}")


# --------------------------------------------------------------------------
# finalize
# --------------------------------------------------------------------------
def stage_finalize(cfg, rd, parts=("rq4", "rq5")):
    """Evaluation of the fits present (RQ4 and/or RQ5), then MANIFEST.json."""
    import evaluate as E
    from experiments.common.manifest import build_manifest, write_manifest
    from importlib import metadata
    arrays, meta = load_cache(rd)
    done = sorted(p for p in (rd / "best_params").rglob("*.json"))
    fits = [json.loads(p.read_text(encoding="utf-8")) for p in done]
    if not fits:
        raise SystemExit("No fits to evaluate.")
    outputs = E.evaluate_run(rd, cfg, arrays, meta, fits, parts=parts)
    versions = package_versions()
    head, dirty = git_info()
    write_run_info(rd, cfg, head, dirty, stage="finalize", n_fits=len(fits))
    # Inputs: hash only those present here (on the VM the 315 MB source CSV is not needed, the cached
    # arrays are); the hashes recorded at prep (run_info.json) are carried into the manifest.
    present = [C.repo_path(v) for v in meta["inputs"].values() if C.repo_path(v).exists()]
    info_path = rd / "run_info.json"
    prep_hashes = {}
    if info_path.exists():
        for rec in json.loads(info_path.read_text(encoding="utf-8"))["records"]:
            if rec.get("stage") == "prep":
                prep_hashes = rec.get("input_sha256", {})
    tracked = [p for p in rd.rglob("*") if p.is_file() and "predictions" not in p.parts
               and "models" not in p.parts and p.name != "MANIFEST.json"]
    manifest = build_manifest(
        run_id=rd.name, config=cfg,
        seeds=seeds_of(cfg),
        input_files=present,
        row_counts=meta["row_counts"], output_files=tracked,
        wall_clock_seconds=sum(f["info"].get("fit_seconds", 0) for f in fits),
        deviations=M.deviations(cfg),
        extra={"git_head_at_finalize": head, "uncommitted_at_finalize": dirty,
               "git_head_at_prep": meta["git_head_at_prep"], "package_versions_full": versions,
               "input_sha256_at_prep": prep_hashes,
               "inputs_not_present_at_finalize": [v for v in meta["inputs"].values() if not C.repo_path(v).exists()],
               "fits": [{k: f[k] for k in ("model", "sampler", "arm", "target", "test_auroc")} |
                        {"fit_seconds": f["info"].get("fit_seconds")} for f in fits],
               "mev_source": meta["mev_source"], "mev_table": meta["mev_table"],
               "state_mev": "H4.3 on hold (state_mev.enabled = false)" if not cfg["state_mev"]["enabled"] else "enabled",
               "evaluation_outputs": [str(Path(o).relative_to(rd)) for o in outputs]})
    write_manifest(manifest, rd / "MANIFEST.json")
    print(f"[finalize] {len(fits)} fit(s) evaluated; MANIFEST.json written in {rd}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["prep", "fit", "finalize", "status"], required=True)
    ap.add_argument("--model", choices=M.MODELS)
    ap.add_argument("--sampler", choices=M.SAMPLERS)
    ap.add_argument("--arm", choices=A.ALL_ARMS)
    ap.add_argument("--target", choices=TARGETS)
    ap.add_argument("--grid", choices=["pilot", "full"])
    ap.add_argument("--run-id")
    ap.add_argument("--force", action="store_true",
                    help="refit even if outputs exist (with --grid: only together with --model)")
    ap.add_argument("--confirm-full", action="store_true", help="required to run the full grid")
    ap.add_argument("--parts", nargs="+", choices=["rq4", "rq5"], default=["rq4", "rq5"],
                    help="finalize: which evaluations to run")
    ap.add_argument("--keep-going", action="store_true",
                    help="grid: log a failed fit and continue (unattended VM runs); non-zero exit at the end")
    ap.add_argument("--n-jobs", type=int,
                    help="override lr_rf.n_jobs (GridSearchCV parallelism; results do not depend on it)")
    a = ap.parse_args()
    cfg = C.load_config()
    if a.n_jobs:
        cfg["lr_rf"]["n_jobs"] = int(a.n_jobs)   # recorded in each best_params JSON and in run_info.json
    if a.stage == "prep":
        stage_prep(cfg)
    elif a.stage == "fit":
        rd = run_dir(cfg, a.run_id)
        if a.grid:
            if a.sampler or a.arm:
                ap.error("--grid can be restricted with --model and --target only")
            stage_fit_grid(cfg, rd, a.grid, a.target, a.force, a.confirm_full, a.keep_going, a.n_jobs,
                           model_filter=a.model)
        else:
            if not all([a.model, a.sampler, a.arm, a.target]):
                ap.error("--stage fit needs --grid, or all of --model --sampler --arm --target")
            stage_fit_one(cfg, rd, a.model, a.sampler, a.arm, a.target, a.force)
    elif a.stage == "status":
        stage_status(cfg, run_dir(cfg, a.run_id), a.grid or "full")
    else:
        stage_finalize(cfg, run_dir(cfg, a.run_id), parts=tuple(a.parts))


if __name__ == "__main__":
    main()
