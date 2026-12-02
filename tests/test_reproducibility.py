"""Reproducibility (plan C6): same seed -> identical run; SEED given as an override takes effect."""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.slow


def _run(tmp_path, synthetic_bars, seed, tag, **overrides):
    import tensorflow as tf

    from neural_trade.core.config import Config
    from neural_trade.training.trainer import train_and_evaluate

    d = tmp_path / tag
    d.mkdir()
    synthetic_bars.to_csv(d / "bars.csv", index=False)
    cfg = Config().override(EPOCHS=1, BATCH_SIZE=32, MAX_SEQUENCE_COUNT=600, CSV_PATH=str(d / "bars.csv"),
                            SCALER_PATH=str(d / "scaler.joblib"), MODEL_PATH=str(d / "weights.h5"),
                            CALLBACKS=["early_stopping"], **overrides)
    # Unseeded Keras/TF ops take their op seed from per-process counters: repeating a run in the
    # same process needs a cleared session (the ablation runner uses one process per run).
    tf.keras.backend.clear_session()
    res = train_and_evaluate(config=cfg, config_overrides={"SEED": seed}, epochs=1, force=True, calibrate=False,
                             fit_calibration=False, save_artifacts=False)
    return np.concatenate([res.predictions[k][h] for k in ("delta", "direction_prob", "variance")
                           for h in ("h0", "h1", "h2")])


def test_same_seed_identical_and_seed_override_is_honoured(tf, tmp_path, synthetic_bars, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = _run(tmp_path, synthetic_bars, 11, "a")
    b = _run(tmp_path, synthetic_bars, 11, "b")
    c = _run(tmp_path, synthetic_bars, 12, "c")
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c), "SEED override had no effect (seeded before overrides were applied)"


def test_deterministic_mode_same_seed_gives_identical_val_loss_per_epoch(tf, tmp_path, synthetic_bars,
                                                                         monkeypatch):
    """NT-074 acceptance 2: with ``seed_everything(seed, deterministic=True)``, two same-seed CPU runs
    of the default (OHLCV) config give identical ``val_loss`` for every epoch, not only the same final
    predictions. The normal training path (``trainer.train_and_evaluate``) was already bit-for-bit
    reproducible in-process for the main model (see
    ``test_same_seed_identical_and_seed_override_is_honoured``, pre-existing): NT-074's actual bug was
    confined to screen mode's reused-graph path (``tests/test_screen.py``,
    ``tests/test_reset.py``). This test pins the acceptance criterion directly for the path NT-035
    originally measured (a full ``train_and_evaluate`` run), over several epochs."""
    from neural_trade.core.config import Config
    from neural_trade.training.trainer import train_and_evaluate
    from neural_trade.utils.seeding import seed_everything

    def run(tag):
        d = tmp_path / tag
        d.mkdir()
        synthetic_bars.to_csv(d / "bars.csv", index=False)
        cfg = Config().override(EPOCHS=3, BATCH_SIZE=32, MAX_SEQUENCE_COUNT=600, CSV_PATH=str(d / "bars.csv"),
                                SCALER_PATH=str(d / "scaler.joblib"), MODEL_PATH=str(d / "weights.h5"),
                                CALLBACKS=[])
        tf.keras.backend.clear_session()
        seed_everything(11, deterministic=True)
        res = train_and_evaluate(config=cfg, config_overrides={"SEED": 11}, epochs=3, force=True,
                                 calibrate=False, fit_calibration=False, save_artifacts=False)
        return list(res.history.history["val_loss"])

    monkeypatch.chdir(tmp_path)
    val_loss_a = run("det_a")
    val_loss_b = run("det_b")
    assert len(val_loss_a) == 3
    assert val_loss_a == val_loss_b, (val_loss_a, val_loss_b)


def test_seed_everything_seeds_python_numpy_and_tf(tf):
    import random

    from neural_trade.utils.seeding import seed_everything

    seed_everything(5)
    r1, n1, t1 = random.random(), np.random.rand(), float(tf.random.uniform(()))
    seed_everything(5)
    assert (r1, n1, t1) == (random.random(), np.random.rand(), float(tf.random.uniform(())))


CLOSE_ONLY = {"INPUT_SERIES": ["close"], "INDICATOR_FAMILIES": {}, "VARIANCE_CONTEXT": False}  # NT-323: the context needs a multi-series input


def test_a_close_only_run_after_an_ohlcv_run_in_one_process_is_unchanged(tf, tmp_path, synthetic_bars, monkeypatch):
    """NT-047: the OHLCV run turns Grappler's arithmetic rewrite off (process-wide); the next
    close-only run must set it back, or it trains a different graph (QA c7_grappler: 226 of
    273 golden arrays changed). Close-only, then OHLCV, then close-only again: bit-for-bit."""
    monkeypatch.chdir(tmp_path)
    before = _run(tmp_path, synthetic_bars, 11, "close_a", **CLOSE_ONLY)
    assert tf.config.optimizer.get_experimental_options().get("arithmetic_optimization", True) is True
    _run(tmp_path, synthetic_bars, 11, "ohlcv")
    assert tf.config.optimizer.get_experimental_options()["arithmetic_optimization"] is False
    after = _run(tmp_path, synthetic_bars, 11, "close_b", **CLOSE_ONLY)
    assert tf.config.optimizer.get_experimental_options()["arithmetic_optimization"] is True
    np.testing.assert_array_equal(before, after)
