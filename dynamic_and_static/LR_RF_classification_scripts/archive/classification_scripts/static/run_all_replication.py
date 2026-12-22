# run_all_replication.py
# Master runner for Bernard's static LR/RF classification scripts.
# Runs each script in sequence, ensures output folders exist first,
# logs progress/errors so it can run unattended, then runs the
# generalized aggregator at the end to summarize all AUROC results.
#
# Run from inside: dynamic_and_static/LR_RF_classification_scripts/classification_scripts/static/

import subprocess
import sys
from pathlib import Path
from datetime import datetime

SCRIPTS = [
    "lr_baseline.py",
    "lr_ru.py",
    "lr_sm.py",
    "lr_sm_bl_1.py",
    "lr_sm_bl_2.py",
    "lr_ro.py",
    "rf_baseline.py",
    "rf_ru.py",
    "rf_sm.py",
    "rf_sm_bl_1.py",
    "rf_sm_bl_2.py",
    "rf_ro.py",
]

REQUIRED_FOLDERS = ["predictions", "confusion_matrix", "models", "results"]
LOG_FILE = f"run_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

def log(message):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{timestamp}] {message}"
    print(line)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

def ensure_folders():
    for folder in REQUIRED_FOLDERS:
        Path(folder).mkdir(exist_ok=True)
    log(f"Confirmed output folders exist: {REQUIRED_FOLDERS}")

def run_script(script_name, timeout_seconds=14400):
    if not Path(script_name).exists():
        log(f"SKIPPED — {script_name} not found in this folder")
        return False

    log(f"STARTING — {script_name}")
    start_time = datetime.now()

    try:
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=True,
            text=True,
            timeout=timeout_seconds
        )
        elapsed = datetime.now() - start_time

        if result.returncode == 0:
            log(f"COMPLETED — {script_name} (took {elapsed})")
            return True
        else:
            log(f"FAILED — {script_name} (took {elapsed})")
            log(f"  stderr tail: {result.stderr[-500:]}")
            return False

    except subprocess.TimeoutExpired:
        log(f"TIMEOUT — {script_name} exceeded {timeout_seconds}s, skipped")
        return False
    except Exception as e:
        log(f"ERROR — {script_name} raised unexpected exception: {e}")
        return False

def run_aggregation():
    """Run the generalized AUROC aggregator after all scripts complete."""
    log("STARTING — aggregate_auroc.py")
    try:
        result = subprocess.run(
            [sys.executable, "aggregate_auroc.py"],
            capture_output=True,
            text=True,
            timeout=600
        )
        if result.returncode == 0:
            log("COMPLETED — aggregate_auroc.py")
            log(result.stdout)
        else:
            log("FAILED — aggregate_auroc.py")
            log(f"  stderr tail: {result.stderr[-500:]}")
    except Exception as e:
        log(f"ERROR — aggregation raised unexpected exception: {e}")

if __name__ == '__main__':
    log("=== Starting batch run of static LR/RF replication scripts ===")
    ensure_folders()

    results_summary = {}
    for script in SCRIPTS:
        success = run_script(script)
        results_summary[script] = "OK" if success else "FAILED"

    log("=== Individual script runs complete ===")
    log("Summary:")
    for script, status in results_summary.items():
        log(f"  {script}: {status}")

    # Only run aggregation if at least one script succeeded
    if any(status == "OK" for status in results_summary.values()):
        run_aggregation()
    else:
        log("Skipping aggregation — no scripts completed successfully")

    log("=== Batch run fully complete ===")