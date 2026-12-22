"""
Centralised classifier / sampler configuration for the LR/RF replication
pipeline (Bernard Mizzi Tables 3.7 and 4.9/4.10).

This module only centralises grids that already existed, scattered across
lr_*.py / rf_*.py (static) and sampling_p2p_*_way_forward.py / *_all_*.py
(dynamic). It does not change any hyperparameter value except one: the
static Random Forest grid's max_features=["auto", ...] has been changed to
max_features=["sqrt", "log2", None] to match what was already fixed for the
dynamic scripts (see CONTEXT.md Section 7, Fix 2 area) and because "auto"
was removed from scikit-learn and would raise at fit time. This is a
one-line, explicitly-flagged deviation -- everything else is copied
verbatim from the original scripts.
"""

from sklearn import linear_model
from sklearn.ensemble import RandomForestClassifier
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler, SMOTE, BorderlineSMOTE


CLASSIFIERS = {
    "Logistic Regression": {
        "estimator": lambda: linear_model.LogisticRegression(),
        # Identical in every original script (static and dynamic) -- never seeded.
        "param_grid": {
            "static": dict(
                clf__C=[0.001, 0.01, 0.1, 1, 10, 100, 1000],
                clf__solver=["newton-cg", "lbfgs", "liblinear", "sag"],
            ),
            "dynamic": dict(
                clf__C=[0.001, 0.01, 0.1, 1, 10, 100, 1000],
                clf__solver=["newton-cg", "lbfgs", "liblinear", "sag"],
            ),
        },
    },
    "Random Forest": {
        "estimator": lambda: RandomForestClassifier(),
        "param_grid": {
            # FIXED (not faithful): original static scripts had
            # clf__max_features=["auto", "sqrt", "log2", None] -- "auto" was
            # removed from sklearn's RandomForestClassifier and errors at fit
            # time. Dropped here, matching the dynamic scripts' grid.
            "static": dict(
                clf__n_estimators=[10, 50, 100],
                clf__max_features=["sqrt", "log2", None],
                clf__max_depth=[5, 10, 15],
            ),
            # Original dynamic scripts seed RF with clf__random_state=[935];
            # static scripts never seeded RF at all. Preserved as-is.
            "dynamic": dict(
                clf__random_state=[935],
                clf__n_estimators=[10, 50, 100],
                clf__max_features=["sqrt", "log2", None],
                clf__max_depth=[5, 10, 15],
            ),
        },
    },
}

# Sampler param grids are identical between static and dynamic in every
# original script, so unlike CLASSIFIERS they are not mode-keyed.
SAMPLERS = {
    "baseline": {
        "technique": None,
        "param_grid": {},
    },
    "RU": {
        "technique": lambda: RandomUnderSampler(random_state=1),
        "param_grid": dict(smt__sampling_strategy=[0.8, 0.9, 1.0]),
    },
    "RO": {
        "technique": lambda: RandomOverSampler(random_state=1),
        "param_grid": dict(smt__sampling_strategy=[0.8, 0.9, 1.0]),
    },
    "SM": {
        "technique": lambda: SMOTE(random_state=1),
        "param_grid": dict(smt__sampling_strategy=[0.8, 0.9, 1.0]),
    },
    "SM_BL_1": {
        "technique": lambda: BorderlineSMOTE(random_state=1, kind="borderline-1"),
        "param_grid": dict(
            smt__sampling_strategy=[0.8, 0.9, 1.0], smt__k_neighbors=[1, 3, 5, 7]
        ),
    },
    "SM_BL_2": {
        "technique": lambda: BorderlineSMOTE(random_state=1, kind="borderline-2"),
        "param_grid": dict(
            smt__sampling_strategy=[0.8, 0.9, 1.0], smt__k_neighbors=[1, 3, 5, 7]
        ),
    },
}

# Bernard's Table 3.7 (static) / Table 4.11 (dynamic) targets, for reference
# by verification tooling. None = not published by Bernard for that config.
BERNARD_TARGETS = {
    "static": {
        ("Logistic Regression", "baseline"): 0.71,
        ("Logistic Regression", "RU"): 0.71,
        ("Logistic Regression", "SM"): 0.71,
        ("Logistic Regression", "SM_BL_1"): None,
        ("Logistic Regression", "SM_BL_2"): 0.71,
        ("Logistic Regression", "RO"): None,
        ("Random Forest", "baseline"): 0.71,
        ("Random Forest", "RU"): 0.71,
        ("Random Forest", "SM"): 0.70,
        ("Random Forest", "SM_BL_1"): None,
        ("Random Forest", "SM_BL_2"): 0.70,
        ("Random Forest", "RO"): None,
    },
    "dynamic": {
        ("Logistic Regression", "baseline"): 0.73,
        ("Logistic Regression", "RU"): 0.72,
        ("Logistic Regression", "RO"): 0.72,
        ("Logistic Regression", "SM"): 0.72,
        ("Logistic Regression", "SM_BL_1"): 0.72,
        ("Logistic Regression", "SM_BL_2"): 0.72,
        ("Random Forest", "baseline"): 0.73,
        ("Random Forest", "RU"): 0.72,
        ("Random Forest", "RO"): 0.72,
        ("Random Forest", "SM"): 0.72,
        ("Random Forest", "SM_BL_1"): 0.72,  # Table 4.11; added 2026-12-18 (was missing)
        ("Random Forest", "SM_BL_2"): 0.72,  # Table 4.11; added 2026-12-18 (was missing)
    },
}
