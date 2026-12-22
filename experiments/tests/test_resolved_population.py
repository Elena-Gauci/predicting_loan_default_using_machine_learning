"""
Resolved holdout, Part 0 checks (experiments/resolved_holdout/):
  * the cutoff rule gives 2013-11 for the 2017-04 snapshot, and the snapshot
    derived from the data is 2017-04;
  * the population table holds 36-month loans only, issued up to the cutoff;
  * the primary split is strictly ordered in time with no id overlap;
  * y_early12 <= y_default (and its _min/_max variants);
  * every charged-off loan has a mob_at_chargeoff, no repaid loan has one.

Needs part0_population.py to have been run (population_targets.csv).
Run: python experiments/tests/test_resolved_population.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resolved_holdout"))
import common as C  # noqa: E402


def test_cutoff_rule():
    """CUTOFF = SNAPSHOT - 36 - 5, from config values."""
    cfg = C.load_config()
    assert str(C.derive_cutoff(pd.Period("2017-04", "M"), cfg)) == "2013-11"


def test_snapshot_from_data():
    """Snapshot derived from max last_pymnt_d of the clean file."""
    clean = C.stc.load_clean_extra(extra_cols=["last_pymnt_d"])
    snap = C.stc.snapshot_month(clean["last_pymnt_d"])
    cfg = C.load_config()
    assert str(snap) == "2017-04", snap
    assert str(C.derive_cutoff(snap, cfg)) == "2013-11"


def test_population_table():
    """36-month only, up to the cutoff, ordered split, no overlap, target nesting."""
    cfg = C.load_config()
    pop = pd.read_csv(C.population_table_path(cfg))
    assert (pop["term_months"] == 36).all(), "non-36-month loans in the population"
    m = C.to_month(pop["issue_d"])
    assert m.max() <= pd.Period(cfg["population"]["expected_cutoff_month"], "M")
    assert set(pop["split"]) == {"train", "test"}
    info = C.check_split(pop)          # raises if not ordered or ids overlap
    assert info["train_max"] < info["test_min"]
    assert pop["id"].is_unique
    for c in ("y_early12", "y_early12_min", "y_early12_max"):
        assert (pop[c] <= pop["y_default"]).all(), c
    d = pop["y_default"] == 1
    assert pop.loc[d, "mob_at_chargeoff"].notna().all()
    assert pop.loc[~d, "mob_at_chargeoff"].isna().all()
    assert len(pop) == 161_897, len(pop)


def test_split_rejects_overlap():
    """check_split must fail on an unordered or overlapping split (synthetic)."""
    bad = pd.DataFrame({"id": [1, 2, 3], "issue_d": ["Jan-2013", "Dec-2012", "Jan-2013"],
                        "split": ["train", "test", "test"]})
    try:
        C.check_split(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("unordered split not caught")
    bad2 = pd.DataFrame({"id": [1, 1], "issue_d": ["Dec-2012", "Jan-2013"], "split": ["train", "test"]})
    try:
        C.check_split(bad2)
    except AssertionError:
        pass
    else:
        raise AssertionError("id overlap not caught")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("test_resolved_population.py: ALL PASSED")
