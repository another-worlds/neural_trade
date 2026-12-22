"""NT-429: the output probe of the epoch where EarlyStopping stops the run reads that epoch's trained weights.

EarlyStopping (``restore_best_weights``) puts the best epoch's weights back inside its own ``on_epoch_end`` at the
epoch it stops, and the training monitor, the last callback, used to run its output probe in its ``on_epoch_end``: the
stopping epoch's ``probe.jsonl`` row held the best epoch's statistics under the last epoch's number (monitor_v5's
cell ``cal_b`` B:-10 logged epoch 1's probe again under epoch 7). The probe now runs when the epoch's validation pass
ends (``on_test_end``), before any callback's ``on_epoch_end``. Pinned on a tiny Keras model that EarlyStopping stops
at its second epoch: every epoch's probe row equals the statistics of the weights that epoch trained (read by a
recorder placed before EarlyStopping), the stopping epoch's row differs from the restored weights' statistics, an epoch
without a validation pass is still probed (at its end), and an ``evaluate`` after ``fit`` adds no row.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

import neural_trade  # noqa: F401  (the CUDA DLL path before TensorFlow)
import tensorflow as tf  # noqa: E402

from neural_trade.training.monitor import (  # noqa: E402
    PROBE_FILE, TrainingMonitor, build_output_probe, load_thresholds, output_probe_stats,
)

N_PROBE = 32


def _model(seed: int = 7):
    tf.keras.utils.set_random_seed(seed)
    x = tf.keras.Input(shape=(6,))
    h = tf.keras.layers.Dense(8, activation="tanh")(x)
    outs = [tf.keras.layers.Dense(1, name="delta")(h), tf.keras.layers.Dense(1, activation="sigmoid", name="p_up")(h),
            tf.keras.layers.Dense(1, activation="softplus", name="var")(h), tf.keras.layers.Dense(1, name="extra")(h)]
    m = tf.keras.Model(x, outs)
    m.compile(optimizer=tf.keras.optimizers.SGD(0.05), loss={"delta": "mse"})     # small steps: no overshoot
    return m


def _data(seed: int = 3):
    rng = np.random.default_rng(seed)
    x_tr = rng.normal(size=(64, 6)).astype("float32")
    x_va = rng.normal(size=(48, 6)).astype("float32")
    # training pulls delta up, validation wants it down: val_loss rises after the first epoch
    return x_tr, np.full((64, 1), 3.0, "float32"), x_va, np.full((48, 1), -3.0, "float32")


class _Recorder(tf.keras.callbacks.Callback):
    """The probe statistics of the weights each epoch trained, read before EarlyStopping can restore others."""

    def __init__(self, probe_x, thresholds):
        super().__init__()
        self.probe_x, self.th, self.stats = probe_x, thresholds, {}

    def on_train_begin(self, logs=None):
        self._probe, self._gru = build_output_probe(self.model)

    def stats_now(self):
        res = self._probe(tf.constant(self.probe_x))
        return output_probe_stats([np.asarray(r) for r in res], self._gru, None, self.th)

    def on_epoch_end(self, epoch, logs=None):
        self.stats[int(epoch)] = self.stats_now()


def _probe_rows(run_dir: Path):
    path = run_dir / PROBE_FILE
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _fit(tmp_path, *, validation=True, patience=1, epochs=5):
    th = load_thresholds("v2")
    m = _model()
    x_tr, y_tr, x_va, y_va = _data()
    probe_x = x_va[:N_PROBE]
    rec = _Recorder(probe_x, th)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss" if validation else "loss", patience=patience,
                                          restore_best_weights=True, mode="min")
    mon = TrainingMonitor(tmp_path / "run", thresholds=th, probe_x=probe_x, probe_y=None, mode="soft")
    kw = dict(validation_data=(x_va, {"delta": y_va})) if validation else {}
    hist = m.fit(x_tr, {"delta": y_tr}, epochs=epochs, batch_size=16, shuffle=False, verbose=0,
                 callbacks=[rec, es, mon], **kw)
    return m, rec, es, mon, hist


def _close(a, b, rel=1e-6):
    return set(a) == set(b) and all(abs(a[k] - b[k]) <= rel * max(1.0, abs(b[k])) for k in a)


def test_the_stopping_epochs_probe_reads_the_weights_it_trained(tmp_path):
    m, rec, es, mon, hist = _fit(tmp_path)
    val = hist.history["val_loss"]
    assert es.stopped_epoch == 1 and len(val) == 2 and val[1] > val[0], "the run must stop at its second epoch"
    rows = _probe_rows(tmp_path / "run")
    assert [r["epoch"] for r in rows] == [0, 1]
    restored = rec.stats_now()                      # after fit: EarlyStopping put epoch 0's weights back
    assert _close(restored, rec.stats[0])
    key = "probe/p_up_std_h0"
    assert abs(rec.stats[1][key] - rec.stats[0][key]) > 1e-4, "the two epochs' weights must differ for this test"
    for r in rows:
        assert _close(r["stats"], rec.stats[r["epoch"]]), r["epoch"]
    assert not _close(rows[1]["stats"], restored)   # not the restored weights under the last epoch's number


def test_an_epoch_without_a_validation_pass_is_probed_at_its_end(tmp_path):
    m, rec, es, mon, hist = _fit(tmp_path, validation=False, patience=10, epochs=3)
    rows = _probe_rows(tmp_path / "run")
    assert [r["epoch"] for r in rows] == [0, 1, 2]
    for r in rows:
        assert _close(r["stats"], rec.stats[r["epoch"]]), r["epoch"]


def test_an_evaluate_after_fit_adds_no_probe_row(tmp_path):
    m, rec, es, mon, hist = _fit(tmp_path)
    before = len(_probe_rows(tmp_path / "run"))
    _, _, x_va, y_va = _data()
    m.evaluate(x_va, {"delta": y_va}, verbose=0, callbacks=[mon])
    assert len(_probe_rows(tmp_path / "run")) == before
    assert mon._epoch_probe is None and not mon._in_epoch


def test_the_epoch_costs_count_the_probe(tmp_path, monkeypatch):
    """The probe read at ``on_test_end`` is the monitor's epoch-end work: its seconds are counted there, as when it ran
    in ``on_epoch_end`` (a probe slowed by 0.1 s shows in every epoch's ``monitor_epoch_end_s``; 0.08 s leaves room for
    the coarse timer of ``time.sleep`` on Windows)."""
    slow = 0.1
    orig = TrainingMonitor._probe_stats

    def _slow_probe(self):
        time.sleep(slow)
        return orig(self)

    monkeypatch.setattr(TrainingMonitor, "_probe_stats", _slow_probe)
    m, rec, es, mon, hist = _fit(tmp_path)
    assert len(mon.epoch_costs) == 2
    assert all(c["monitor_epoch_end_s"] >= 0.8 * slow for c in mon.epoch_costs), mon.epoch_costs
    assert mon.cost()["seconds_epoch_total"] == pytest.approx(sum(c["monitor_epoch_end_s"] for c in mon.epoch_costs))
