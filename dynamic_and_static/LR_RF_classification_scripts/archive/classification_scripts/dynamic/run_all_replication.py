# run_all_replication.py
# Updated 2026-07-05: running only LR SMOTE and LR SMOTE BL1 on laptop.
# LR SMOTE BL2 and all RF ensemble SMOTE variants handed to university compute
# due to estimated runtime of >100hrs per script on laptop hardware [2].
# Resume logic confirmed in place for SMOTE (window 28) and BL1 (window 25)
# via check_resume_point.py before this run.

import subprocess
import sys
from pathlib import Path
from datetime import datetime

SCRIPTS = [
    # ── COMPLETED ───────────────────────────────────────────────────────────
    # "baseline_p2p_all_way_forward.py",                         # ✅ LR NA
    # "ensemble_p2p_all_way_forward.py",                         # ✅ RF NA
    # "sampling_p2p_random_undersampling_way_forward.py",        # ✅ LR RU
    # "sampling_p2p_random_oversampling_way_forward.py",         # ✅ LR RO
    # "sampling_p2p_regular_smote_way_forward.py",       # ✅
    # "sampling_p2p_smote_borderline_1_way_forward.py",  # ✅

    # ── UNIVERSITY COMPUTE: moved due to >100hr estimated runtime ────────────
    # "sampling_p2p_smote_borderline_2_way_forward.py",          # ✅
    # "sampling_p2p_ensemble_random_undersampling_way_forward.py",# ✅
    # "sampling_p2p_ensemble_random_oversampling_way_forward.py",  # ✅
    #"sampling_p2p_ensemble_regular_smote_way_forward.py",        # ✅
    # "sampling_p2p_ensemble_smote_borderline_1_way_forward.py",   # → University
    # "sampling_p2p_ensemble_smote_borderline_2_way_forward.py",   # → University
]

REQUIRED_FOLDERS = ["predictions", "confusion_matrix", "models", "results"]
LOG_FILE = f"run_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"


def log(message: str) -> None:
    """Write a timestamped message to both console and the run log file."""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f"[{timestamp}] {message}"
    print(line)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def ensure_folders() -> None:
    """Create required output folders if they do not already exist."""
    for folder in REQUIRED_FOLDERS:
        Path(folder).mkdir(exist_ok=True)
    log(f"Confirmed output folders: {REQUIRED_FOLDERS}")


def run_script(script_name: str, timeout_seconds: int = 172800) -> bool:
    """
    Run a single classification script as a subprocess with timeout handling.

    The 24-hour timeout (86400s) accommodates LR SMOTE-variant scripts which
    require up to ~5 hours per window × remaining windows to complete [1].
    RF ensemble scripts have been removed from this runner due to their
    infeasible runtime on laptop hardware (>100hrs estimated) [2].

    Parameters
    ----------
    script_name : str
        Filename of the script to run (must be in the current directory).
    timeout_seconds : int
        Maximum wall-clock time allowed before the subprocess is killed.
        Default is 86400 (24 hours). A single definition — no duplicates [3].

    Returns
    -------
    bool
        True if the script completed with return code 0, False otherwise.
    """
    if not Path(script_name).exists():
        log(f"SKIPPED — {script_name} not found in current directory")
        return False

    log(f"STARTING — {script_name}")
    start_time = datetime.now()

    try:
        result = subprocess.run(
            [sys.executable, script_name],  # Uses active conda env interpreter
            capture_output=True,            # Buffers stdout/stderr until complete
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
        log(f"TIMEOUT — {script_name} exceeded {timeout_seconds}s")
        return False
    except Exception as e:
        log(f"ERROR — {script_name}: {e}")
        return False


if __name__ == '__main__':
    log("=== Starting laptop batch ===")
    log(f"Scripts to run: {len(SCRIPTS)}")
    ensure_folders()

    summary = {}
    for script in SCRIPTS:
        summary[script] = "OK" if run_script(script) else "FAILED/TIMEOUT"

    log("=== Batch complete ===")
    for script, status in summary.items():
        log(f"  {script}: {status}")