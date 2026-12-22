"""
Shared plumbing for the five step drivers (run_step1_sampling.py,
run_step2_optuna.py, run_step3_national_mev.py, run_step4a_state_mev.py,
run_step4b_state_covariates.py): command-line options, folder layout,
per-arm log files, the OneDrive warning, and the arm loop.

Kept out of the driver scripts so they stay short and cannot drift apart in
how they handle paths, resume, or --smoke-test.

Folder layout (relative to --out-root, default mlp_experiments/):
    step1_sampling/<arm>/            Step 1 outputs for one arm
    step2_optuna/<arm>/              Step 2 (study DB, best params, windows)
    step3_national_mev/<arm>/        Step 3  (Step 2 + national MEVs)
    step4a_state_mev/<arm>/          Step 4a (Step 2 + state MEVs, dummies kept)
    step4b_state_covariates/<arm>/   Step 4b (dummies -> 6 state covariates)
    logs/step<k>_<arm>.log           one log file per (step, arm), k in 1,2,3,4a,4b
    summary/all_runs_summary.csv     written by summarize_all_runs.py
--smoke-test writes everything under <out-root>/_smoke/ instead, so a
2-window sanity check can never be mistaken for (or resumed into) a real run.

Rerun tags (ADDED 2026-12-09, CONTEXT.md Section 21): --tag <name> (steps 1,
2, 3pub, 4apub, 4aplacebo only) switches the out-root to
mlp_experiments_<name>/, the Optuna study names to step<k>_<name>_<arm> and
the batch-size list to config.RERUN_TAGS[<name>]["batch_sizes"]. Logs,
SQLite studies and the summary therefore all land under the tag's out-root;
a tagged run that would write into mlp_experiments/ is refused. Every arm
also gets <arm_dir>/run_manifest.json (one entry per start/resume) with the
machine and library versions of train.collect_environment().
"""

import argparse
import datetime
import json
import logging
import os
import platform
import subprocess
import sys
import time
import traceback

from .config import (ARMS, ARMS_RQ3, DEFAULT_SEED, FEATURE_SET_INPUT_FILES, N_WINDOWS,
                     OCTOBER_BATCH_SIZES, OCTOBER_OUT_ROOT_NAME, OPTUNA_STEPS, RERUN_TAGS,
                     RQ3_STEPS, STEP_DIRS, STEP_FEATURE_SET, TAG_STEPS, study_name_for,
                     tag_out_root_name)

log = logging.getLogger(__name__)

# mlp_extension/ -- the folder holding the driver scripts.
EXT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# STEP_DIRS now lives in config.py (the single step registry); it is
# re-exported here because summarize_all_runs.py imports it from drivers.
SMOKE_WINDOWS = [0, 1]
SMOKE_N_TRIALS = 2


def default_data_dir():
    """
    Where the 105 window CSVs live. Prefer mlp_extension/data/ (the copy
    shipped to the GPU machine); fall back to the repo's
    dynamic_and_static/data/ when running inside the repo.
    """
    local = os.path.join(EXT_DIR, "data")
    repo = os.path.abspath(os.path.join(EXT_DIR, "..", "..", "data"))
    return local if os.path.isdir(local) else repo


def base_parser(step, description):
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=None,
                   help="folder with train_N/validation_N/test_N.csv (default: ./data, "
                        "else the repo's dynamic_and_static/data)")
    # CHANGED 2026-12-09: default None (was mlp_experiments/) so resolve_layout()
    # can choose mlp_experiments/ (no tag, as before) or mlp_experiments_<tag>/.
    p.add_argument("--out-root", default=None,
                   help="root output folder (default: mlp_experiments/, or "
                        "mlp_experiments_<tag>/ with --tag)")
    if step in TAG_STEPS:
        # ADDED 2026-12-09: named rerun that leaves the October configuration untouched.
        p.add_argument("--tag", default=None, choices=sorted(RERUN_TAGS),
                       help="named rerun (config.RERUN_TAGS): own out-root "
                            "mlp_experiments_<tag>/, Optuna studies step<k>_<tag>_<arm>, and the "
                            "tag's batch-size list (gpu2026: 32 64 128). Default: the October setup.")
    default_arms = ARMS_RQ3 if step in RQ3_STEPS else ARMS
    p.add_argument("--arms", nargs="+", default=default_arms, choices=ARMS,
                   help="subset of arms to run (default: all 7 in order; the six LR/RF "
                        "samplers for the RQ3 steps 3pub, 4apub, 4aplacebo)")
    p.add_argument("--smoke-test", action="store_true",
                   help=f"windows {SMOKE_WINDOWS} only, written under <out-root>/_smoke/"
                        + ("" if step == 1 else f"; Optuna trials default to {SMOKE_N_TRIALS}"))
    p.add_argument("--windows", nargs="+", type=int, default=None,
                   help="explicit window subset (advanced; default all 35)")
    p.add_argument("--no-epoch-artifacts", action="store_true",
                   help="skip the per-epoch predictions/plots/confusion matrices "
                        "(the original script's heavy callback). Final results unaffected.")
    p.add_argument("--no-checkpoints", action="store_true",
                   help="do not save a .keras model after every epoch")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help=f"base seed; window n uses seed+n (default {DEFAULT_SEED})")
    if step in OPTUNA_STEPS:
        p.add_argument("--n-trials", type=int, default=None,
                       help=f"Optuna trials per arm (default 30; {SMOKE_N_TRIALS} with --smoke-test)")
        p.add_argument("--search-window", type=int, default=0,
                       help="window used for the Optuna search (default 0 -- the only window "
                            "whose validation set is never scored as test data)")
        p.add_argument("--batch-sizes", nargs="+", type=int, default=None,
                       help="batch-size choices for Optuna (default 1 32 64 128, the October "
                            "list; with --tag the tag's list; e.g. --batch-sizes 32 64 128 "
                            "drops the very slow 1)")
    if STEP_FEATURE_SET[step] != "base":
        p.add_argument("--mev-inputs-dir", default=os.path.join(EXT_DIR, "inputs"),
                       help="folder written by the prepare_*_inputs.py scripts (default ./inputs)")
    return p


def resolve_layout(args, step):
    """
    ADDED 2026-12-09 (split out of resolve() so tests can check it without
    data files or TensorFlow): out-root, step/log folders, window list,
    trial count, rerun tag and the EFFECTIVE Optuna batch-size list.
    Pure apart from reading args; creates nothing on disk.

    Untagged (args.tag None): exactly the October behaviour -- out-root
    mlp_experiments/, batch sizes = --batch-sizes or None (None means
    model.SEARCH_SPACE, i.e. [1, 32, 64, 128]).
    Tagged: out-root mlp_experiments_<tag>/ unless --out-root is given (it
    may not be the October root), batch sizes = the tag's list, and a
    --batch-sizes containing 1 is refused.
    """
    args.tag = getattr(args, "tag", None)          # steps outside TAG_STEPS have no --tag
    args.data_dir = os.path.abspath(args.data_dir or default_data_dir())
    october_root = os.path.abspath(os.path.join(EXT_DIR, OCTOBER_OUT_ROOT_NAME))
    if args.tag is None:
        root = os.path.abspath(args.out_root or october_root)
    else:
        root = os.path.abspath(args.out_root or os.path.join(EXT_DIR, tag_out_root_name(args.tag)))
        # A tagged rerun must never write into the October tree (or below it).
        if os.path.normcase(root) == os.path.normcase(october_root) or \
                os.path.normcase(root).startswith(os.path.normcase(october_root) + os.sep):
            sys.exit(f"--tag {args.tag}: refusing out-root {root} (the October results). "
                     f"Leave --out-root out to use {tag_out_root_name(args.tag)}/.")
    args.out_root = root
    if args.smoke_test:
        root = os.path.join(root, "_smoke")
    args.root = root
    args.step_dir = os.path.join(root, STEP_DIRS[step])
    args.log_dir = os.path.join(root, "logs")
    if args.smoke_test:
        args.windows = SMOKE_WINDOWS
    args.window_list = args.windows if args.windows is not None else list(range(N_WINDOWS))
    if step in OPTUNA_STEPS:
        if args.n_trials is None:
            args.n_trials = SMOKE_N_TRIALS if args.smoke_test else 30
        if args.tag is not None:
            if args.batch_sizes is None:
                args.batch_sizes = list(RERUN_TAGS[args.tag]["batch_sizes"])
            elif 1 in args.batch_sizes:
                sys.exit(f"--tag {args.tag} excludes batch size 1; got --batch-sizes {args.batch_sizes}")
        # What Optuna will actually search (None -> model.SEARCH_SPACE = October list).
        args.effective_batch_sizes = list(args.batch_sizes or OCTOBER_BATCH_SIZES)
    return args


def resolve(args, step):
    """Turn parsed args into concrete paths/window lists; validate inputs."""
    resolve_layout(args, step)       # CHANGED 2026-12-09: layout logic moved there, unchanged untagged

    # Fail fast (before any training) if input files are missing.
    needed = [f"{k}_{w}.csv" for w in args.window_list for k in ("train", "validation", "test")]
    if step in OPTUNA_STEPS:
        needed += [f"{k}_{args.search_window}.csv" for k in ("train", "validation")]
    missing = [f for f in needed if not os.path.exists(os.path.join(args.data_dir, f))]
    if missing:
        sys.exit(f"Missing {len(missing)} data files in {args.data_dir}, e.g. {missing[:3]}")
    feature_set = STEP_FEATURE_SET[step]
    args.feature_set = feature_set
    if feature_set == "base":
        args.mev_inputs_dir = None
    else:
        # Every table this feature set needs, plus the per-window issue_d
        # files all month-keyed merges use -- checked BEFORE any training so
        # a missing input cannot kill an overnight run hours in.
        args.mev_inputs_dir = os.path.abspath(args.mev_inputs_dir)
        needed_inputs = ["issue_d"] + FEATURE_SET_INPUT_FILES[feature_set]
        missing_inputs = [f for f in needed_inputs
                          if not os.path.exists(os.path.join(args.mev_inputs_dir, f))]
        if missing_inputs:
            sys.exit(f"Missing in {args.mev_inputs_dir}: {missing_inputs} -- run the matching "
                     "prepare_*_inputs.py script first (or copy its inputs/ folder here).")
    os.makedirs(args.step_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    return args


def warn_if_onedrive_running():
    """
    Repo convention: stop OneDrive before long runs (file locks cause
    PermissionError mid-run). We only WARN -- killing a sync client is the
    user's call. On Linux/WSL2 (the GPU setup) this is a no-op.
    """
    if platform.system() != "Windows":
        return
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq OneDrive.exe"],
                             capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return
    if "OneDrive.exe" in out:
        print("\n*** WARNING: OneDrive is running. Stop it before a long run:\n"
              '***   Stop-Process -Name "OneDrive" -Force\n'
              "*** (file locks can crash the run part-way; resume will pick up from\n"
              "***  the last finished window, but it is better to avoid it)\n")


def write_run_manifest(args, step, arm, env):
    """
    ADDED 2026-12-09 (CONTEXT.md Section 21): append one entry per start or
    resume to <step_dir>/<arm>/run_manifest.json -- the run's settings (tag,
    out-root, study name, batch sizes, windows, seed, trials) and the machine
    / library record of train.collect_environment(). A list, not a single
    record, so a run resumed on another machine shows both.
    """
    arm_dir = os.path.join(args.step_dir, arm)
    os.makedirs(arm_dir, exist_ok=True)
    path = os.path.join(arm_dir, "run_manifest.json")
    tag = getattr(args, "tag", None)
    entry = {
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv,
        "step": str(step),
        "arm": arm,
        "rerun_tag": tag,
        "out_root": args.out_root,
        "step_dir": args.step_dir,
        "smoke_test": bool(args.smoke_test),
        "windows": args.window_list,
        "seed": args.seed,
        "optuna_study_name": (study_name_for(step, arm, tag, args.smoke_test)
                              if step in OPTUNA_STEPS else None),
        "n_trials": getattr(args, "n_trials", None),
        "search_window": getattr(args, "search_window", None),
        # Step 1 has no search: Bernard's fixed batch size 32 (config.BERNARD_BASELINE).
        "batch_size_choices": getattr(args, "effective_batch_sizes", None),
        "environment": env,
    }
    entries = []
    if os.path.exists(path):
        with open(path) as f:
            entries = json.load(f)
    entries.append(entry)
    with open(path, "w") as f:
        json.dump(entries, f, indent=2)


def run_arms(args, step, run_one_arm):
    """
    Loop over arms, one log file each. A failure in one arm is logged with
    its traceback and the loop moves on, so an unattended overnight run is
    not lost to one bad arm; the process exits non-zero at the end if any
    arm failed. Re-running the same command resumes where it stopped.
    """
    from .train import setup_logging, log_environment

    warn_if_onedrive_running()
    failed = []
    t0 = time.time()
    for arm in args.arms:
        log_file = os.path.join(args.log_dir, f"step{step}_{arm}.log")   # step may be "4a"
        setup_logging(log_file)
        env = log_environment()      # CHANGED 2026-12-09: now returns the full environment record
        log.info("Step %s | arm %s | windows %s | data %s | out %s%s%s", step, arm,
                 args.window_list if len(args.window_list) < N_WINDOWS else "0..34",
                 args.data_dir, args.step_dir, " | SMOKE TEST" if args.smoke_test else "",
                 f" | TAG {args.tag}" if getattr(args, "tag", None) else "")
        write_run_manifest(args, step, arm, env)   # ADDED 2026-12-09
        try:
            run_one_arm(arm, os.path.join(args.step_dir, arm))
            log.info("Arm %s finished. Elapsed so far: %.1f h", arm, (time.time() - t0) / 3600)
        except Exception:
            log.error("Arm %s FAILED:\n%s", arm, traceback.format_exc())
            failed.append(arm)
    if failed:
        print(f"\nFailed arms: {failed} -- see {args.log_dir}")
        sys.exit(1)
    print(f"\nAll arms done in {(time.time() - t0) / 3600:.2f} h. Outputs: {args.step_dir}")


def run_optuna_step(step, description):
    """
    Complete main() for every Optuna step: 2, 3, "4a", "4b". The only thing
    that differs between them is the feature set (config.STEP_FEATURE_SET);
    search space, trial count, search window and retrain loop are identical,
    so each step's AUROC delta against Step 2 comes from its features alone.
    """
    from .optuna_search import run_optuna_then_retrain

    args = resolve(base_parser(step, description).parse_args(), step)

    def run_one_arm(arm, arm_dir):
        # CHANGED 2026-12-09: name built by config.study_name_for -- identical to
        # the October f"step{step}[_smoke]_{arm}" without a tag, step<k>_<tag>_<arm> with one.
        run_optuna_then_retrain(
            arm, arm_dir, args.data_dir,
            study_name=study_name_for(step, arm, args.tag, args.smoke_test),
            run_name=f"step{step}_{arm}", rerun_tag=args.tag,
            n_trials=args.n_trials, search_window=args.search_window,
            feature_set=args.feature_set,
            mev_inputs_dir=args.mev_inputs_dir,
            batch_sizes=args.batch_sizes, windows=args.window_list,
            epoch_artifacts=not args.no_epoch_artifacts,
            save_checkpoints=not args.no_checkpoints, seed=args.seed)

    run_arms(args, step, run_one_arm)
