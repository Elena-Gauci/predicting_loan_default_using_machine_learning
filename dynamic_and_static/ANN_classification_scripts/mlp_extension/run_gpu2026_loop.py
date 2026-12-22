"""
The full gpu2026 loop (ADDED 2026-12-09; VM_RUN_MLP.md section 5, CONTEXT.md Section 21).

The tag name is historical: no GPU was available (T4/L4 stockout), so the loop runs on
the CPU VM mlp-cpu (c2d-standard-16). Nothing in it depends on a GPU.

32 runs, one (step, arm) at a time, in this order:
    Step 1     run_step1_sampling.py                 7 arms (ARMS, like for like with October)
    Step 2     run_step2_optuna.py                   7 arms (ARMS)
    H3.1       run_step3_national_mev_pub.py         6 arms (ARMS_RQ3)
    H3.2       run_step4a_state_mev_pub.py           6 arms (ARMS_RQ3)
    placebo    run_step4a_state_mev_placebo_pub.py   6 arms (ARMS_RQ3)
every one with --tag gpu2026 (out-root mlp_experiments_gpu2026/, studies
step<k>_gpu2026_<arm>, batch sizes 32 64 128) and --no-checkpoints (no .keras file
per epoch; final results unaffected). Nothing else is changed from the drivers'
defaults, so windows, seeds, trials, ranges and early stopping are October's.

Logs:
    ~/mlp_gpu_times.log   one line per start / finish / skip / failure, with durations
    ~/mlp_gpu_runs.log    all model output (stdout + stderr of every driver call)
(The drivers also keep their own per-arm logs in mlp_experiments_gpu2026/logs/.)

Resume: an arm whose 35 windows all have final_test_results.csv (and, for the Optuna
steps, a best-params JSON) is skipped without starting Python/TensorFlow. An arm
that stopped part-way is re-run; the driver then resumes its Optuna study from the
SQLite DB and skips finished windows. A failed arm is logged and the loop moves on;
the exit code is non-zero if any arm failed.

    python run_gpu2026_loop.py --dry-run          # show what would run / be skipped
    python run_gpu2026_loop.py                    # the full loop (run inside tmux)
    python run_gpu2026_loop.py --steps 2 3pub     # a subset of steps
    python run_gpu2026_loop.py --steps 2 --arms baseline   # the timing arm (VM_RUN_MLP.md section 4)

Threads: unless already set, the child runs get TF_NUM_INTRAOP_THREADS, OMP_NUM_THREADS,
OPENBLAS_NUM_THREADS and MKL_NUM_THREADS = all logical CPUs (16 on c2d-standard-16) and
TF_NUM_INTEROP_THREADS = 2. The values used are written to the times log and to every
run_manifest.json ("environment" -> "thread_env").
"""

import argparse
import datetime
import os
import subprocess
import sys
import time

from mlp_pipeline.config import (ARMS, ARMS_RQ3, N_WINDOWS, OPTUNA_STEPS, STEP_DIRS,
                                 tag_out_root_name)
from mlp_pipeline.drivers import EXT_DIR

TAG = "gpu2026"
FINAL_RESULTS_FILE = "final_test_results.csv"   # = train.FINAL_RESULTS_FILE (the per-window resume marker)

# (step, driver script, arms) in run order.
PLAN = [
    (1, "run_step1_sampling.py", ARMS),
    (2, "run_step2_optuna.py", ARMS),
    ("3pub", "run_step3_national_mev_pub.py", ARMS_RQ3),
    ("4apub", "run_step4a_state_mev_pub.py", ARMS_RQ3),
    ("4aplacebo", "run_step4a_state_mev_placebo_pub.py", ARMS_RQ3),
]


def arm_complete(step, arm):
    arm_dir = os.path.join(EXT_DIR, tag_out_root_name(TAG), STEP_DIRS[step], arm)
    windows_done = all(os.path.exists(os.path.join(arm_dir, f"window_{w}", FINAL_RESULTS_FILE))
                       for w in range(N_WINDOWS))
    if step in OPTUNA_STEPS:
        return windows_done and os.path.exists(os.path.join(arm_dir, f"{arm}_optuna_best_params.json"))
    return windows_done


def stamp():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=None,
                    help="subset of steps, e.g. 1 2 3pub (default: all five, in order)")
    ap.add_argument("--arms", nargs="+", default=None,
                    help="subset of arms within the chosen steps (default: each step's own list)")
    ap.add_argument("--times-log", default=os.path.expanduser("~/mlp_gpu_times.log"))
    ap.add_argument("--runs-log", default=os.path.expanduser("~/mlp_gpu_runs.log"))
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    args = ap.parse_args()

    plan = [p for p in PLAN if args.steps is None or str(p[0]) in args.steps]
    if args.arms:
        plan = [(st, sc, [a for a in arms if a in args.arms]) for st, sc, arms in plan]

    # Thread counts for the child runs (ADDED 2026-12-09, CPU VM): use every vCPU unless
    # the caller already set a value.
    n_cpu = os.cpu_count() or 1
    child_env = dict(os.environ)
    for var, val in (("TF_NUM_INTRAOP_THREADS", n_cpu), ("TF_NUM_INTEROP_THREADS", 2),
                     ("OMP_NUM_THREADS", n_cpu), ("OPENBLAS_NUM_THREADS", n_cpu),
                     ("MKL_NUM_THREADS", n_cpu)):
        child_env.setdefault(var, str(val))
    threads = {k: child_env[k] for k in ("TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS",
                                          "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    n_runs = sum(len(arms) for _, _, arms in plan)
    failed = []
    t_loop = time.time()

    # A dry run writes nothing, not even an empty log file.
    times_path, runs_path = ((os.devnull, os.devnull) if args.dry_run
                             else (args.times_log, args.runs_log))
    with open(times_path, "a") as times, open(runs_path, "a") as runs:
        def note(msg):
            line = f"{stamp()}  {msg}"
            print(line, flush=True)
            if not args.dry_run:
                times.write(line + "\n")
                times.flush()

        note(f"LOOP START tag={TAG} runs={n_runs} python={sys.executable} cpus={n_cpu} threads={threads}")
        for step, script, arms in plan:
            for arm in arms:
                if arm_complete(step, arm):
                    note(f"SKIP   step {step} {arm} (all {N_WINDOWS} windows complete)")
                    continue
                cmd = [sys.executable, script, "--tag", TAG, "--arms", arm, "--no-checkpoints"]
                if args.dry_run:
                    note(f"WOULD RUN  {' '.join(cmd[1:])}")
                    continue
                note(f"START  step {step} {arm}")
                runs.write(f"\n===== {stamp()} step {step} {arm}: {' '.join(cmd)}\n")
                runs.flush()
                t0 = time.time()
                rc = subprocess.call(cmd, cwd=EXT_DIR, stdout=runs, stderr=subprocess.STDOUT,
                                     env=child_env)
                hours = (time.time() - t0) / 3600
                if rc == 0 and arm_complete(step, arm):
                    note(f"DONE   step {step} {arm} in {hours:.2f} h")
                else:
                    note(f"FAILED step {step} {arm} after {hours:.2f} h (exit {rc}) -- see {args.runs_log}")
                    failed.append(f"{step}/{arm}")

        # Summarise only after a full loop (a --steps/--arms subset is a partial run).
        if not args.dry_run and not failed and args.steps is None and args.arms is None:
            rc = subprocess.call([sys.executable, "summarize_all_runs.py", "--tag", TAG],
                                 cwd=EXT_DIR, stdout=runs, stderr=subprocess.STDOUT, env=child_env)
            note(f"SUMMARY summarize_all_runs.py --tag {TAG}: exit {rc}")
        note(f"LOOP END in {(time.time() - t_loop) / 3600:.2f} h; failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
