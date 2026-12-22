"""
MLP extension: the gpu2026 rerun configuration (CONTEXT.md Section 21, added 2026-12-09).

  * no rerun search space contains batch size 1 -- checked on the parsed driver
    arguments AND on the batch-size choices Optuna actually draws from;
  * the October configuration is unchanged: batch-size list [1, 32, 64, 128], out-root
    mlp_experiments/, step folders, study names step<k>_<arm>, default arms; and the
    October *_optuna_best_params.json files in git still match what an untagged run
    would produce (study name, batch-size choices, storage path);
  * a tagged run writes only under mlp_experiments_<tag>/ and refuses the October root;
  * Step 1 keeps Bernard's batch size 32 with or without the tag;
  * the architecture / sampling ranges, early stopping and seed are unchanged;
  * the run manifest is written, and the environment record has every field asked for.

No data files needed. TensorFlow only for the last test (skipped if missing).

Run:
    python experiments/tests/test_mlp_rerun_config.py
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXT = REPO / "dynamic_and_static" / "ANN_classification_scripts" / "mlp_extension"
sys.path.insert(0, str(EXT))
from mlp_pipeline import config as MC            # noqa: E402
from mlp_pipeline import drivers as MD           # noqa: E402
from mlp_pipeline import model as MM             # noqa: E402
from mlp_pipeline import optuna_search as MO     # noqa: E402

TAG = "gpu2026"
OCTOBER_ROOT = EXT / "mlp_experiments"
TAG_ROOT = EXT / "mlp_experiments_gpu2026"

# Frozen copies of the October configuration. Change them only if the October
# runs themselves are redone.
OCTOBER_BATCH_SIZES = [1, 32, 64, 128]
OCTOBER_STEP_DIRS = {1: "step1_sampling", 2: "step2_optuna", 3: "step3_national_mev",
                     "4a": "step4a_state_mev", "4b": "step4b_state_covariates",
                     "3pub": "step3_national_mev_pub", "4apub": "step4a_state_mev_pub",
                     "4aplacebo": "step4a_state_mev_placebo_pub"}
OCTOBER_SEARCH_SPACE = {"layer_1": (60, 160), "layer_2": (30, 80), "dropout_1": (0.2, 0.6),
                        "dropout_2": (0.2, 0.6), "learning_rate": (1e-4, 3e-3),
                        "batch_size": [1, 32, 64, 128]}
OCTOBER_SAMPLING_SPACE = {"sampling_strategy": (0.5, 1.0), "k_neighbors": (3, 10),
                          "positive_class_multiplier": (0.5, 3.0)}
ARMS7 = ["baseline", "RU", "RO", "SM", "SM_BL_1", "SM_BL_2", "class_weight"]
ARMS6 = ARMS7[:6]


def _layout(step, argv):
    args = MD.base_parser(step, "").parse_args(argv)
    return MD.resolve_layout(args, step)


def _exits(fn):
    """True if fn() exits (argparse error or sys.exit refusal); its usage message is silenced."""
    import contextlib
    import io
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            fn()
    except SystemExit:
        return True
    return False


def _optuna_batch_choices(batch_sizes, n=40):
    """Batch sizes Optuna can draw with model.suggest_architecture (the real search code)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    seen, declared = set(), None
    for _ in range(n):
        trial = study.ask() if hasattr(study, "ask") else None
        if trial is None:          # optuna < 2.9 has no ask(); 2.10.1 has it
            raise RuntimeError("optuna too old for this test")
        hp = MM.suggest_architecture(trial, batch_sizes=batch_sizes)
        seen.add(hp["batch_size"])
        declared = list(trial.distributions["batch_size"].choices)
        study.tell(trial, 0.5)
    return declared, seen


# ---------------------------------------------------------------------------
# 1. No batch size 1 in any rerun search space
# ---------------------------------------------------------------------------

def test_no_batch_size_1_in_reruns():
    for tag, spec in MC.RERUN_TAGS.items():
        assert 1 not in spec["batch_sizes"], f"tag {tag}: batch size 1 in RERUN_TAGS"
        for step in MC.TAG_STEPS:
            if step not in MC.OPTUNA_STEPS:
                continue
            for extra in ([], ["--smoke-test"], ["--n-trials", "5"]):
                a = _layout(step, ["--tag", tag] + extra)
                assert 1 not in a.effective_batch_sizes, (tag, step, extra, a.effective_batch_sizes)
                assert a.batch_sizes == spec["batch_sizes"], (tag, step, a.batch_sizes)
                declared, seen = _optuna_batch_choices(a.batch_sizes)
                assert 1 not in declared and 1 not in seen, (tag, step, declared, seen)
            # Asking for batch size 1 under a tag is refused.
            assert _exits(lambda: _layout(step, ["--tag", tag, "--batch-sizes", "1", "32"])), step
    assert MC.RERUN_TAGS[TAG]["batch_sizes"] == [32, 64, 128]
    print("ok  no batch size 1 in any rerun search space (parsed args and Optuna choices)")


def test_step1_batch_size_32():
    for argv in ([], ["--tag", TAG]):
        a = _layout(1, argv)
        assert getattr(a, "effective_batch_sizes", None) is None     # Step 1 has no search
        table = MC.build_run_table("baseline", seed=a.seed)
        assert set(table["batch_size"]) == {32}, set(table["batch_size"])
    assert MC.BERNARD_BASELINE["batch_size"] == 32
    # Step 1 never had --batch-sizes; it must not have gained it.
    assert _exits(lambda: MD.base_parser(1, "").parse_args(["--batch-sizes", "32"]))
    print("ok  Step 1 keeps batch size 32 with and without --tag")


# ---------------------------------------------------------------------------
# 2. October configuration unchanged
# ---------------------------------------------------------------------------

def test_october_configuration_unchanged():
    assert MC.OCTOBER_BATCH_SIZES == OCTOBER_BATCH_SIZES
    assert MM.SEARCH_SPACE == OCTOBER_SEARCH_SPACE, MM.SEARCH_SPACE
    assert MO.SAMPLING_SEARCH_SPACE == OCTOBER_SAMPLING_SPACE
    assert MC.STEP_DIRS == OCTOBER_STEP_DIRS
    assert (MC.EARLY_STOPPING_PATIENCE, MC.EARLY_STOPPING_MONITOR, MC.DEFAULT_SEED) == (20, "val_loss", 935)
    assert MC.ARMS == ARMS7 and MC.ARMS_RQ3 == ARMS6

    for step, folder in OCTOBER_STEP_DIRS.items():
        a = _layout(step, [])
        assert a.tag is None
        assert Path(a.out_root) == OCTOBER_ROOT, a.out_root
        assert Path(a.step_dir) == OCTOBER_ROOT / folder, a.step_dir
        assert Path(a.log_dir) == OCTOBER_ROOT / "logs"
        assert a.arms == (ARMS6 if step in MC.RQ3_STEPS else ARMS7), (step, a.arms)
        if step in MC.OPTUNA_STEPS:
            assert a.batch_sizes is None          # passed on as None, as in October
            assert a.effective_batch_sizes == OCTOBER_BATCH_SIZES
            assert a.n_trials == 30 and a.search_window == 0
            for arm in ARMS7:
                assert MC.study_name_for(step, arm) == f"step{step}_{arm}"
                assert MC.study_name_for(step, arm, smoke=True) == f"step{step}_smoke_{arm}"
        sm = _layout(step, ["--smoke-test"])
        assert Path(sm.step_dir) == OCTOBER_ROOT / "_smoke" / folder

    # The October best-params files (tracked in git) agree with an untagged run.
    n = 0
    for step in (2, 3, "4a", "4b"):
        for f in sorted((OCTOBER_ROOT / OCTOBER_STEP_DIRS[step]).glob("*/*_optuna_best_params.json")):
            d = json.loads(f.read_text())
            arm = d["arm"]
            assert d["study_name"] == MC.study_name_for(step, arm), (f, d["study_name"])
            assert d["search_space"]["batch_size_choices"] == OCTOBER_BATCH_SIZES, f
            assert d["storage"].replace("\\", "/").endswith(
                f"mlp_experiments/{OCTOBER_STEP_DIRS[step]}/{arm}/optuna_study.db"), d["storage"]
            n += 1
    print(f"ok  October configuration unchanged ({n} October best-params files checked)")


# ---------------------------------------------------------------------------
# 3. Tagged runs: own folders and study names, never the October tree
# ---------------------------------------------------------------------------

def test_tagged_layout():
    for step in MC.TAG_STEPS:
        a = _layout(step, ["--tag", TAG])
        folder = OCTOBER_STEP_DIRS[step]
        assert Path(a.out_root) == TAG_ROOT, a.out_root
        assert Path(a.step_dir) == TAG_ROOT / folder
        assert Path(a.log_dir) == TAG_ROOT / "logs"
        assert Path(_layout(step, ["--tag", TAG, "--smoke-test"]).step_dir) == TAG_ROOT / "_smoke" / folder
        assert a.arms == (ARMS6 if step in MC.RQ3_STEPS else ARMS7), (step, a.arms)
        for arm in ARMS7:
            assert MC.study_name_for(step, arm, TAG) == f"step{step}_{TAG}_{arm}"
        # Refuse the October root and anything inside it.
        for bad in (OCTOBER_ROOT, OCTOBER_ROOT / "sub"):
            assert _exits(lambda: _layout(step, ["--tag", TAG, "--out-root", str(bad)])), (step, bad)
    for step in (3, "4a", "4b"):                     # kept for reproduction only: no --tag
        assert _exits(lambda: MD.base_parser(step, "").parse_args(["--tag", TAG])), step
    assert MC.tag_out_root_name(TAG) == "mlp_experiments_gpu2026"
    print("ok  tagged runs use mlp_experiments_gpu2026/ and step<k>_gpu2026_<arm>")


def test_manifest_written():
    tmp = Path(tempfile.mkdtemp())
    try:
        a = _layout("4apub", ["--tag", TAG, "--out-root", str(tmp)])
        env = {"hostname": "test", "tensorflow": "x"}
        MD.write_run_manifest(a, "4apub", "RU", env)
        MD.write_run_manifest(a, "4apub", "RU", env)          # a resume appends
        assert Path(a.step_dir) == tmp / "step4a_state_mev_pub"
        m = json.loads((tmp / "step4a_state_mev_pub" / "RU" / "run_manifest.json").read_text())
        assert len(m) == 2
        assert m[0]["rerun_tag"] == TAG and m[0]["optuna_study_name"] == "step4apub_gpu2026_RU"
        assert m[0]["batch_size_choices"] == [32, 64, 128] and m[0]["environment"] == env
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ok  run_manifest.json written and appended on resume")


def test_environment_record():
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        print("SKIP environment record (TensorFlow not installed)")
        return
    from mlp_pipeline.train import collect_environment
    env = collect_environment()
    for k in ("hostname", "machine_type", "cpu_model", "cpu_count", "cpu_count_usable", "thread_env",
              "tf_intra_op_threads", "tf_inter_op_threads", "gpu_names", "tensorflow", "keras",
              "tf_cuda_version", "tf_cudnn_version", "tf_build_info", "numpy", "pandas",
              "scikit-learn", "optuna"):
        assert k in env, k
    for k in ("hostname", "cpu_count", "tensorflow", "keras", "numpy", "pandas", "scikit-learn"):
        assert env[k], (k, env[k])
    json.dumps(env)                                         # must be serialisable
    print(f"ok  environment record (TF {env['tensorflow']}, Keras {env['keras']}, "
          f"GPU {env['gpu_names'] or 'none'}, {env['cpu_count']} CPUs, machine {env['machine_type']})")


if __name__ == "__main__":
    test_no_batch_size_1_in_reruns()
    test_step1_batch_size_32()
    test_october_configuration_unchanged()
    test_tagged_layout()
    test_manifest_written()
    test_environment_record()
    print("\nAll MLP rerun-configuration tests passed.")
