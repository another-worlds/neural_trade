"""NT-103 criterion 6 (D-018): what ProperScores adds to one training or validation step. CPU only, no training.

Keras 2.10's CallbackList dispatches the per-batch hooks only when some callback overrides one
(``_should_call_*_batch_hooks``), and syncs the batch logs to numpy for the callbacks that override one
(``_batch_hooks_support_tf_logs``). ProperScores overrides none, so it switches neither on. In the trainer the train
batch hooks are on anyway (custom_model._EpochTrainLogs, the epoch logger and the monitor override
``on_train_batch_end``); then the CallbackList also calls ProperScores' two inherited no-op methods per training step,
which is all the step pays. No trainer callback overrides a test batch hook, so validation steps dispatch nothing.

The script prints the flags and times those two inherited calls directly. (A first version timed a whole CallbackList
call per step with and without ProperScores. On this loaded machine the arm with ProperScores read 21.7 us faster per
training step than the arm without it: the noise was tens of microseconds, far above the effect; step_cost.txt.)
"""
import os
import platform
import sys
import timeit

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import neural_trade  # noqa: F401,E402  (puts the CUDA DLLs on PATH; before tensorflow)
import tensorflow as tf  # noqa: E402

from neural_trade.training.callbacks import ProperScores  # noqa: E402


class _TrainBatchHook(tf.keras.callbacks.Callback):
    """Stands for the trainer's callbacks that override ``on_train_batch_end``."""

    def on_train_batch_end(self, batch, logs=None):
        pass


def _flags(cbs):
    cl = tf.keras.callbacks.CallbackList(cbs, add_history=False, add_progbar=False)
    return (cl._should_call_train_batch_hooks, cl._should_call_test_batch_hooks,
            cl._should_call_predict_batch_hooks, cl._batch_hooks_support_tf_logs)


def _per_step_us(cb, number=1_000_000, repeat=9):
    logs = {"loss": 1.0}
    begin, end = cb.on_train_batch_begin, cb.on_train_batch_end

    def step():
        begin(0, logs)
        end(0, logs)

    return min(timeit.repeat(step, number=number, repeat=repeat)) / number * 1e6


def main():
    print(f"python {sys.version.split()[0]}, tensorflow {tf.__version__}, {platform.processor() or platform.machine()}")
    print("(should_call_train_batch_hooks, should_call_test_batch_hooks, should_call_predict_batch_hooks, "
          "batch_hooks_support_tf_logs)")
    print("  ProperScores alone:                  ", _flags([ProperScores()]))
    print("  a train batch hook alone:            ", _flags([_TrainBatchHook()]))
    print("  a train batch hook and ProperScores: ", _flags([_TrainBatchHook(), ProperScores()]))
    us = _per_step_us(ProperScores())
    base = _per_step_us(tf.keras.callbacks.Callback())
    print(f"ProperScores' two inherited batch calls per training step: {us:.3f} us "
          f"(the same two calls on a bare keras Callback: {base:.3f} us)")
    for name, step_s in (("0.1066 s step (D-047, close-only)", 0.1066), ("0.1735 s step (D-047, OHLCV default)", 0.1735),
                         ("0.428 s step (D-073, Binance timed)", 0.428)):
        print(f"  share of a {name}: {us * 1e-6 / step_s:.1e}")


if __name__ == "__main__":
    main()
