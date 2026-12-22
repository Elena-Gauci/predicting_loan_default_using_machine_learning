"""
build_model(hp, input_dim): the 2-hidden-layer MLP, generalised from
train_mlp.py's create_model().

`hp` is either:
  * a plain dict (Step 1 -- Bernard's fixed 120/60 architecture, or Steps 2-4b's
    final retrain with Optuna's winning values), or
  * an optuna.trial.Trial (Steps 2-4b search), in which case the tunable
    values are SUGGESTED from the search space below.

What Optuna may change: layer_1, layer_2, dropout_1, dropout_2, learning
rate, batch size. What it may NOT change (fixed to keep the comparison with
Bernard's design meaningful): 2 hidden layers, Leaky ReLU(0.1) activations,
Adam, sigmoid output, binary cross-entropy.

Deviations from create_model():
  * input_dim is a parameter instead of hard-coded 133 (or 23 with
    remove_features). Steps 3/4a add 2 MEV columns -> 135; Step 4b drops the
    50 state dummies and adds 6 state covariates -> 89. It is always taken
    from X_train.shape[1] by the caller, so it cannot drift from the data.
  * keras.Input(shape=...) instead of Dense(..., input_dim=...). Keras 3
    (bundled with current TensorFlow) deprecates input_dim; the resulting
    network is identical.
  * LeakyReLU(negative_slope=...) with a fallback to alpha= for older
    Keras 2 -- same activation, just the renamed Keras 3 argument.
  * model.summary() is logged rather than only printed.
"""

import logging

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optuna search space (Steps 2, 3, 4a, 4b -- identical for all). Ranges are from the spec.
#
# Batch sizes (comment corrected 2026-12-09): the list [1, 32, 64, 128] has NO
# source in Mizzi's work. His run file (ANN_classification_scripts/
# hyperparameters_and_final_results/hyperparameters.csv) uses only 32 and 64,
# and his thesis Table C.1 shows 128 and 64. The list is kept unchanged
# because it is what the October studies searched (OCTOBER_BATCH_SIZES in
# config.py; the October steps must still reproduce). batch_size=1 is VERY
# slow (32x more weight updates per epoch than 32): the gpu2026 reruns drop
# it through --tag gpu2026 (config.RERUN_TAGS), and --batch-sizes can still
# override the list by hand.
# ---------------------------------------------------------------------------
SEARCH_SPACE = {
    "layer_1": (60, 160),            # int
    "layer_2": (30, 80),             # int, additionally capped at layer_1
    "dropout_1": (0.2, 0.6),         # float
    "dropout_2": (0.2, 0.6),         # float
    "learning_rate": (1e-4, 3e-3),   # float, log-uniform
    "batch_size": [1, 32, 64, 128],  # categorical
}

# Fixed (never tuned) parts of the design -- Bernard's choices.
FIXED_DESIGN = {
    "activation_function_1": "leaky relu 0.1",
    "activation_function_2": "leaky relu 0.1",
    "output_activation_function": "sigmoid",
    "optimizer": "Adam",
    "loss": "binary_crossentropy",
    "model_metric": "AUC accuracy",
}


def suggest_architecture(trial, batch_sizes=None):
    """
    Draw the tunable architecture hyperparameters from an Optuna trial.
    Returns a dict with the same keys BERNARD_BASELINE uses.
    """
    s = SEARCH_SPACE
    layer_1 = trial.suggest_int("layer_1", *s["layer_1"])
    # Enforce layer_2 <= layer_1 (Bernard's "narrowing" pattern, Table C.1)
    # by capping the upper bound. layer_1 >= 60 > 30, so the range is never
    # empty. (Optuna's TPE handles this dynamic upper bound fine.)
    layer_2 = trial.suggest_int("layer_2", s["layer_2"][0], min(s["layer_2"][1], layer_1))
    hp = {
        "layer_1": layer_1,
        "layer_2": layer_2,
        "dropout_1": trial.suggest_float("dropout_1", *s["dropout_1"]),
        "dropout_2": trial.suggest_float("dropout_2", *s["dropout_2"]),
        "learning_rate": trial.suggest_float("learning_rate", *s["learning_rate"], log=True),
        "batch_size": trial.suggest_categorical(
            "batch_size", list(batch_sizes or s["batch_size"])),
    }
    hp.update(FIXED_DESIGN)
    return hp


def _is_optuna_trial(hp):
    # Duck-typing avoids importing optuna in Step 1 runs.
    return hasattr(hp, "suggest_int") and hasattr(hp, "suggest_float")


def _add_activation(model, activation, layers_mod):
    """Replicates create_model()'s three activation branches."""
    if activation == "linear":
        return
    if "leaky relu" in activation:
        slope = float(activation.replace("leaky relu ", ""))
        try:
            model.add(layers_mod.LeakyReLU(negative_slope=slope))   # Keras 3
        except TypeError:
            model.add(layers_mod.LeakyReLU(alpha=slope))            # Keras 2
        return
    model.add(layers_mod.Activation(activation))


def build_model(hp, input_dim, batch_sizes=None):
    """
    Build and compile the MLP.

    Returns (model, resolved_hp): resolved_hp is the concrete dict of values
    used -- for a trial, what Optuna suggested -- so the caller knows e.g.
    the batch size to pass to fit().
    """
    from tensorflow import keras
    from tensorflow.keras import layers as L
    import tensorflow.keras.metrics as metrics_k

    if _is_optuna_trial(hp):
        hp = suggest_architecture(hp, batch_sizes=batch_sizes)
    else:
        hp = dict(hp)

    model = keras.Sequential()
    model.add(keras.Input(shape=(int(input_dim),)))

    # Hidden layer 1. For non-leaky, non-linear activations the original put
    # the activation inside Dense(...); Dense + separate Activation layer is
    # mathematically identical.
    model.add(L.Dense(int(hp["layer_1"])))
    _add_activation(model, hp["activation_function_1"], L)
    if hp["dropout_1"] != 0:
        model.add(L.Dropout(float(hp["dropout_1"])))

    # Hidden layer 2
    model.add(L.Dense(int(hp["layer_2"])))
    _add_activation(model, hp["activation_function_2"], L)
    if hp["dropout_2"] != 0:
        model.add(L.Dropout(float(hp["dropout_2"])))

    # Output layer
    model.add(L.Dense(1, activation=hp["output_activation_function"]))

    if hp["optimizer"] != "Adam":
        raise ValueError(f"Only Adam is supported (got {hp['optimizer']!r})")
    optim = keras.optimizers.Adam(learning_rate=float(hp["learning_rate"]))

    # Same three compile branches as create_model(). NOTE: keras' Accuracy
    # metric (capital A) checks exact equality between the label and the
    # raw probability, so it reports ~0 for a sigmoid output -- visible in
    # the original training log. It is kept only so the per-epoch
    # evaluate() results have the same shape; the sklearn accuracy computed
    # from thresholded predictions is the real accuracy.
    metric = hp["model_metric"]
    if metric == "AUC":
        metrics = [metrics_k.AUC(name="auc_roc")]
    elif metric == "accuracy":
        metrics = ["accuracy"]
    else:
        metrics = [metrics_k.AUC(name="auc_roc"), metrics_k.Accuracy(name="accuracy")]
    model.compile(loss=hp["loss"], optimizer=optim, metrics=metrics)

    model.summary(print_fn=lambda line, *a, **k: log.info(line))
    return model, hp
