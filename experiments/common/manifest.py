"""
MANIFEST.json writer -- git commit, config snapshot, package versions,
seeds, input/output file hashes, row counts, wall-clock runtime.
"""

import json
import subprocess
import sys
from pathlib import Path

from experiments.common.data_loading import sha256_of_file, REPO_ROOT


def get_git_commit_hash():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception as exc:
        return f"UNKNOWN ({exc})"


def get_package_versions():
    versions = {}
    for pkg in ["sklearn", "pandas", "numpy", "fredapi", "yfinance", "yaml"]:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = None
    versions["python"] = sys.version
    return versions


def build_manifest(
    run_id,
    config,
    seeds,
    input_files,
    row_counts,
    output_files,
    wall_clock_seconds,
    deviations=None,
    extra=None,
):
    """
    input_files: list of Path (or str) -- hashed with sha256.
    output_files: list of Path (or str) -- hashed with sha256 (must already
        exist on disk when this is called, i.e. call after writing outputs).
    """
    manifest = {
        "run_id": run_id,
        "git_commit": get_git_commit_hash(),
        "config": config,
        "seeds": seeds,
        "package_versions": get_package_versions(),
        "row_counts": row_counts,
        "input_files": {str(Path(p)): sha256_of_file(p) for p in input_files},
        "output_files": {str(Path(p)): sha256_of_file(p) for p in output_files},
        "wall_clock_seconds": wall_clock_seconds,
        "deviations": deviations or [],
    }
    if extra:
        manifest["extra"] = extra
    return manifest


def write_manifest(manifest, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return out_path
