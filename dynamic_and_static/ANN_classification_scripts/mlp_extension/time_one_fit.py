"""
Timing check (ADDED 2026-12-09, VM_RUN_MLP.md section 3): seconds per epoch of ONE
Step 2-style fit on window 0, so the MLP VM and the laptop can be compared on the
same work (and thread settings tried) before the full gpu2026 loop is started.

What it fits: Bernard's block-7 architecture (120/60, dropout 0.5/0.5, Adam 1e-3),
baseline arm (no resampling, ~20k training rows), on train_0 with validation_0 --
the same data loading and scaling as every step -- for a fixed number of epochs,
no early stopping, at the batch size given (default 64, as in the step 3 smoke
test). The first epoch is reported separately (graph tracing / warm-up).
Nothing is written to disk; results are printed only.

    python time_one_fit.py                    # batch 64, 6 epochs
    python time_one_fit.py --batch-size 32 --epochs 6
"""

import argparse
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    from tensorflow import keras
    from mlp_pipeline.config import BERNARD_BASELINE, DEFAULT_SEED, RunConfig, build_run_table
    from mlp_pipeline.drivers import default_data_dir
    from mlp_pipeline.model import build_model
    from mlp_pipeline.train import collect_environment, load_and_scale, resample_to_arrays

    env = collect_environment()
    print(f"host {env['hostname']} | machine {env['machine_type']} | {env['cpu_count']} CPUs | "
          f"threads {env['thread_env']} | TF {env['tensorflow']} | Keras {env['keras']} | "
          f"GPU {env['gpu_names'] or 'none (CPU)'}")

    cfg = RunConfig.from_row(build_run_table("baseline", windows=[0], seed=DEFAULT_SEED).iloc[0])
    data, scaler = load_and_scale(cfg, args.data_dir or default_data_dir())
    arrays, class_weight, _ = resample_to_arrays(data, scaler, cfg)
    X_tr, y_tr = arrays["train"]
    X_val, y_val = arrays["validation"]
    keras.utils.set_random_seed(int(cfg.seed))
    model, _ = build_model({**BERNARD_BASELINE, "batch_size": args.batch_size}, input_dim=X_tr.shape[1])

    times = []

    class Timer(keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.t = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            times.append(time.perf_counter() - self.t)

    model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=args.epochs,
              batch_size=args.batch_size, class_weight=class_weight, callbacks=[Timer()], verbose=0)
    steady = times[1:] or times
    print(f"rows {len(y_tr):,} x {X_tr.shape[1]} | batch {args.batch_size} | epochs {len(times)}")
    print(f"first epoch {times[0]:.2f} s | later epochs mean {sum(steady) / len(steady):.2f} s/epoch "
          f"(min {min(steady):.2f}, max {max(steady):.2f})")


if __name__ == "__main__":
    main()
