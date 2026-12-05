"""NT-415: run `neural_trade.cli` with a light timing callback added to every Keras fit (same in every arm).

Usage: python timed_cli.py <timing_json> <cli args...>

The callback (appended last, `_supports_tf_logs = True`, so it forces no numpy conversion) records per epoch:
  t_begin    on_epoch_begin
  t_b1       end of the first training batch (includes the per-epoch iterator start)
  t_blast    end of the last training batch
  t_test0    on_test_begin (the validation pass starts; Keras syncs the train logs before it)
  t_test1    on_test_end
  t_end      on_epoch_end of this callback (after every earlier callback's on_epoch_end has run)
and the gap to the next epoch's begin. Batch times are host times: a per-batch sync exists only if some callback
reads the logs as numbers (JsonlEpochLogger does not declare `_supports_tf_logs`).
If the run has a TrainingMonitor (today's code, MONITOR_MODE on), its own `epoch_costs` are dumped too.
Nothing in src/ is edited; the patch lives only in this process.
"""
import json
import sys
import time

import neural_trade  # noqa: F401  (CUDA DLLs on PATH before tensorflow)
import tensorflow as tf

OUT = sys.argv[1]
ARGS = sys.argv[2:]
REC = {"epochs": [], "monitor_epoch_costs": None, "fit_calls": 0}


class _Timer(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self._supports_tf_logs = True
        self.cur = None

    def on_epoch_begin(self, epoch, logs=None):
        self.cur = {"epoch": int(epoch), "t_begin": time.perf_counter(), "n_batches": 0}

    def on_train_batch_end(self, batch, logs=None):
        t = time.perf_counter()
        c = self.cur
        if c is None:
            return
        if c["n_batches"] == 0:
            c["t_b1"] = t
        c["n_batches"] += 1
        c["t_blast"] = t

    def on_test_begin(self, logs=None):
        if self.cur is not None and "t_test0" not in self.cur:
            self.cur["t_test0"] = time.perf_counter()

    def on_test_end(self, logs=None):
        if self.cur is not None:
            self.cur["t_test1"] = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        if self.cur is not None:
            self.cur["t_end"] = time.perf_counter()
            REC["epochs"].append(self.cur)
            _dump()
        self.cur = None


def _dump():
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(REC, fh, indent=1)


_orig_fit = tf.keras.Model.fit


def _fit(self, *args, callbacks=None, **kwargs):
    REC["fit_calls"] += 1
    cbs = list(callbacks or []) + [_Timer()]
    try:
        return _orig_fit(self, *args, callbacks=cbs, **kwargs)
    finally:
        for c in cbs:
            if type(c).__name__ == "TrainingMonitor":
                REC["monitor_epoch_costs"] = getattr(c, "epoch_costs", None)
                try:
                    REC["monitor_cost"] = c.cost()
                except Exception:   # noqa: BLE001
                    pass
        _dump()


tf.keras.Model.fit = _fit

from neural_trade.cli import main  # noqa: E402

rc = main(ARGS)
_dump()
sys.exit(rc)
