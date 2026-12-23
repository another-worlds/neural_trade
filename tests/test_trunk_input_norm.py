"""NT-305: ``TRUNK_INPUT_NORM`` - frozen per-channel standardisation of the recurrent trunk's input.

Acceptance (BACKLOG NT-305, acc_recheck_v1 SPEC_binance.md H1):
(1) ``'none'`` (default) adds no layer: the graph is today's (bit-identity is pinned by
    ``scripts/golden_run.py verify tests/fixtures/golden_nt117.npz``, not re-run here);
(2) ``'standardize'``: (x - mean_c) / std_c in front of the first recurrent layer, the statistics
    measured on training-block windows only (at most 8,192) before the first step, non-trainable,
    saved and loaded with the weights, no batch statistics; planted values in the validation,
    calibration and out-of-sample bars do not move them;
(3) on the training sample every standardised channel has mean ~0 and std ~1, and std_c has a floor.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("tf")

# Tolerances for (3): the statistics are computed in float64 and applied in float32, on inputs of
# order 1e3 at most, so the standardised mean and std are exact to about 1e-5; 1e-3 leaves margin.
MEAN_ATOL = 1e-3
STD_RTOL = 1e-3


def _small_cfg(tiny_close_only_config, **overrides):
    cfg = tiny_close_only_config
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.validate()
    return cfg


def _windows(n, lookback=60, seed=0):
    """Window-relative close windows of a random walk, the scale the model sees (about +-10)."""
    rng = np.random.default_rng(seed)
    walks = np.cumsum(rng.normal(0.0, 1.0, size=(n, lookback)), axis=1)
    return (walks - walks[:, -1:]).astype(np.float32)


def _probe_out(model, norm, X):
    import tensorflow as tf

    return np.asarray(tf.keras.Model(model.inputs, norm.output)(X, training=False), dtype=np.float64)


# ----------------------------------------------------------------------------- (1) default off
def test_none_builds_no_layer_and_standardize_is_the_default_since_d073(tiny_close_only_config):
    from neural_trade.core.config import Config
    from neural_trade.models.layers.trunk_input_norm import TrunkInputNorm, find_trunk_input_norm
    from neural_trade.registries.models import Models

    assert Config().TRUNK_INPUT_NORM == "standardize"  # NT-323 (D-073); 'none' is the pre-D-073 graph
    for name in ("gru_attention", "gru_small"):
        cfg = _small_cfg(tiny_close_only_config, MODEL_NAME=name, TRUNK_INPUT_NORM="none")
        model = Models.build(name, cfg)
        assert find_trunk_input_norm(model) is None
        assert not any(isinstance(layer, TrunkInputNorm) for layer in model.layers)


def test_validate_refuses_a_model_without_a_recurrent_trunk(tiny_close_only_config):
    from neural_trade.core.exceptions import InvalidConfigurationError

    cfg = tiny_close_only_config
    cfg.MODEL_NAME = "linear_indicators"
    cfg.TRUNK_INPUT_NORM = "standardize"
    with pytest.raises(InvalidConfigurationError, match="TRUNK_INPUT_NORM"):
        cfg.validate()
    cfg.TRUNK_INPUT_NORM = "bogus"
    cfg.MODEL_NAME = "gru_attention"
    with pytest.raises(ValueError):
        cfg.validate()


# ----------------------------------------------------------------------------- (2) placement, frozen
@pytest.mark.parametrize("name, rnn_attr", [("gru_attention", "Bidirectional"), ("gru_small", "GRU")])
def test_standardize_sits_directly_in_front_of_the_first_recurrent_layer(tiny_close_only_config, name, rnn_attr):
    from neural_trade.models.layers.trunk_input_norm import find_trunk_input_norm
    from neural_trade.registries.models import Models

    cfg = _small_cfg(tiny_close_only_config, MODEL_NAME=name, TRUNK_INPUT_NORM="standardize")
    model = Models.build(name, cfg)
    norm = find_trunk_input_norm(model)
    assert norm is not None
    first_rnn = next(layer for layer in model.layers if type(layer).__name__ == rnn_attr)
    assert first_rnn.input is norm.output, "the norm's output must be the first recurrent layer's input"
    # non-trainable, and nothing else changes trainability
    assert norm.trainable_weights == []
    assert {w.name.split("/")[-1].split(":")[0] for w in norm.non_trainable_weights} == {"mean", "std"}
    # identity until measured
    np.testing.assert_array_equal(norm.mean.numpy(), 0.0)
    np.testing.assert_array_equal(norm.std.numpy(), 1.0)


def test_statistics_are_frozen_and_identical_at_train_and_inference(tiny_close_only_config):
    import tensorflow as tf

    from neural_trade.models.layers.trunk_input_norm import find_trunk_input_norm, fit_trunk_input_norm
    from neural_trade.registries.models import Models

    cfg = _small_cfg(tiny_close_only_config, TRUNK_INPUT_NORM="standardize")
    model = Models.build("gru_attention", cfg)
    fit_trunk_input_norm(model, _windows(256))
    norm = find_trunk_input_norm(model)
    probe = tf.keras.Model(model.inputs, norm.output)
    tf.random.set_seed(0)   # determinism is on in tests: the dropout of the full model below needs a seed
    X = _windows(32, seed=5)
    a = probe(X, training=True).numpy()
    b = probe(X, training=False).numpy()
    np.testing.assert_array_equal(a, b)          # no batch statistics, no dropout before it
    # no gradient reaches the statistics
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(model(X, training=True)[0])
    grads = tape.gradient(loss, [norm.mean, norm.std])
    assert grads == [None, None]
    assert all(norm.mean is not v and norm.std is not v for v in model.trainable_variables)


# ----------------------------------------------------------------------------- (3) mean 0, std 1, floor
def test_standardised_training_sample_has_mean_zero_and_std_one(tiny_close_only_config):
    from neural_trade.models.layers.trunk_input_norm import STD_FLOOR, find_trunk_input_norm, fit_trunk_input_norm
    from neural_trade.registries.models import Models

    cfg = _small_cfg(tiny_close_only_config, TRUNK_INPUT_NORM="standardize")
    model = Models.build("gru_attention", cfg)
    X = _windows(700)
    summary = fit_trunk_input_norm(model, X, batch_size=128)   # several batches: the merge is exercised
    assert summary["n_windows"] == 700
    norm = find_trunk_input_norm(model)
    out = _probe_out(model, norm, X).reshape(-1, norm.num_channels)
    raw_std = norm.std.numpy()
    live = raw_std > STD_FLOOR
    assert live.sum() >= 3, "the tiny model must have several non-constant channels"
    np.testing.assert_allclose(out.mean(axis=0), 0.0, atol=MEAN_ATOL)
    np.testing.assert_allclose(out.std(axis=0)[live], 1.0, rtol=STD_RTOL)
    # the raw channels are far from standard (otherwise the test proves nothing)
    raw = _probe_out(model, norm, X)  # same probe; undo the map to get the raw input back
    raw = raw.reshape(-1, norm.num_channels) * raw_std + norm.mean.numpy()
    assert np.max(np.abs(raw.std(axis=0) - 1.0)) > 0.1


def test_std_floor_for_a_constant_channel():
    import tensorflow as tf

    from neural_trade.models.layers.trunk_input_norm import STD_FLOOR, TrunkInputNorm, fit_trunk_input_norm

    inp = tf.keras.Input(shape=(10, 3))
    out = TrunkInputNorm(name="trunk_input_norm")(inp)
    model = tf.keras.Model(inp, out)
    rng = np.random.default_rng(0)
    X = rng.normal(5.0, 3.0, size=(64, 10, 3)).astype(np.float32)
    X[..., 1] = 7.25                          # a constant channel
    fit_trunk_input_norm(model, X)
    norm = model.layers[-1]
    assert norm.std.numpy()[1] == pytest.approx(STD_FLOOR)
    y = model(X).numpy()
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y[..., 1], 0.0, atol=1e-6)
    np.testing.assert_allclose(y[..., [0, 2]].reshape(-1, 2).mean(axis=0), 0.0, atol=MEAN_ATOL)
    np.testing.assert_allclose(y[..., [0, 2]].reshape(-1, 2).std(axis=0), 1.0, rtol=STD_RTOL)


def test_window_cap_is_evenly_spaced_and_deterministic():
    import tensorflow as tf

    from neural_trade.models.layers.trunk_input_norm import MAX_WINDOWS, TrunkInputNorm, fit_trunk_input_norm

    assert MAX_WINDOWS == 8192
    inp = tf.keras.Input(shape=(4, 2))
    model = tf.keras.Model(inp, TrunkInputNorm()(inp))
    X = np.arange(1000 * 4 * 2, dtype=np.float32).reshape(1000, 4, 2)
    s1 = fit_trunk_input_norm(model, X, max_windows=100)
    m1 = model.layers[-1].mean.numpy().copy()
    s2 = fit_trunk_input_norm(model, X, max_windows=100)
    assert s1["n_windows"] == s2["n_windows"] == 100
    np.testing.assert_array_equal(m1, model.layers[-1].mean.numpy())
    # evenly spaced over the block: the mean is that of the whole block (a linear ramp)
    np.testing.assert_allclose(m1, X.reshape(-1, 2).mean(axis=0), rtol=1e-3)


def test_statistics_round_trip_through_weights_h5(tiny_close_only_config, tmp_path):
    from neural_trade.models.layers.trunk_input_norm import find_trunk_input_norm, fit_trunk_input_norm
    from neural_trade.registries.models import Models

    cfg = _small_cfg(tiny_close_only_config, TRUNK_INPUT_NORM="standardize")
    model = Models.build("gru_attention", cfg)
    fit_trunk_input_norm(model, _windows(300))
    path = str(tmp_path / "weights.h5")
    model.save_weights(path)
    fresh = Models.build("gru_attention", cfg)
    fresh_norm = find_trunk_input_norm(fresh)
    np.testing.assert_array_equal(fresh_norm.std.numpy(), 1.0)   # not measured yet
    fresh.load_weights(path)
    norm = find_trunk_input_norm(model)
    np.testing.assert_array_equal(fresh_norm.mean.numpy(), norm.mean.numpy())
    np.testing.assert_array_equal(fresh_norm.std.numpy(), norm.std.numpy())
    X = _windows(16, seed=3)
    np.testing.assert_array_equal(_probe_out(fresh, fresh_norm, X), _probe_out(model, norm, X))


# ----------------------------------------------------------------------------- (2) no leak, via the trainer
class _Stop(Exception):
    pass


def _trainer_statistics(cfg, df, tmp_path, monkeypatch, tag):
    """Run train_and_evaluate up to the statistics step and return (X it measured on, mean, std,
    the validation windows of the same data)."""
    import neural_trade.training.trainer as trainer
    from neural_trade.data.processor import DataProcessor
    from neural_trade.models.layers.trunk_input_norm import find_trunk_input_norm, fit_trunk_input_norm

    csv = tmp_path / f"bars_{tag}.csv"
    df.to_csv(csv, index=False)
    cfg = cfg.copy(CSV_PATH=str(csv), MODEL_PATH=str(tmp_path / f"w_{tag}.h5"),
                   SCALER_PATH=str(tmp_path / f"s_{tag}.joblib"))
    seen = {}
    real = fit_trunk_input_norm   # the module's function (trainer's name may already be patched)

    def _capture(model, X, **kw):
        real(model, X, **kw)
        norm = find_trunk_input_norm(model)
        seen.update(X=np.asarray(X).copy(), mean=norm.mean.numpy().copy(), std=norm.std.numpy().copy())
        raise _Stop

    monkeypatch.setattr(trainer, "fit_trunk_input_norm", _capture)
    with pytest.raises(_Stop):
        trainer.train_and_evaluate(config=cfg, epochs=1, force=True, calibrate=False, fit_calibration=False)
    dp = DataProcessor(cfg)
    d, c = dp.load_and_prepare_data()
    X_train = dp.prepare_datasets(d, c)[0]
    np.testing.assert_array_equal(seen["X"], X_train)   # the trainer measures on the training windows
    return seen, np.asarray(dp.val_block["X"]), np.asarray(dp.cal_block["X"])


def test_statistics_never_read_validation_calibration_or_test_bars(
        tiny_close_only_config, synthetic_bars, tmp_path, monkeypatch):
    cfg = _small_cfg(tiny_close_only_config, TRUNK_INPUT_NORM="standardize")
    clean = synthetic_bars.copy()
    base, val_clean, cal_clean = _trainer_statistics(cfg, clean, tmp_path, monkeypatch, "clean")

    # 3,000 bars, the last 600 windows (60 bars + 20 label bars): the training windows end at bar
    # 2,559 (labels to 2,579); everything from bar 2,600 on feeds only validation, calibration and
    # out-of-sample windows. Plant absurd values there.
    planted = clean.copy()
    cols = ["open", "high", "low", "close"]
    planted.loc[2600:, cols] = planted.loc[2600:, cols].to_numpy() * 3.0 + 1e5
    planted.loc[2600:, "volume"] = 1e9
    leak, val_planted, cal_planted = _trainer_statistics(cfg, planted, tmp_path, monkeypatch, "planted")
    assert not np.allclose(val_clean, val_planted) and not np.allclose(cal_clean, cal_planted), \
        "the plant must reach the validation and calibration windows, or the test proves nothing"
    np.testing.assert_array_equal(leak["X"], base["X"])
    np.testing.assert_array_equal(leak["mean"], base["mean"])
    np.testing.assert_array_equal(leak["std"], base["std"])

    # positive control: a plant inside the training windows does move them
    inside = clean.copy()
    inside.loc[2400:2500, "close"] = inside.loc[2400:2500, "close"].to_numpy() * 1.05
    moved, _, _ = _trainer_statistics(cfg, inside, tmp_path, monkeypatch, "inside")
    assert not np.array_equal(moved["mean"], base["mean"]) or not np.array_equal(moved["std"], base["std"])


# ----------------------------------------------------------------------------- (2) no leak, via the screen (NT-317)
def _screen_statistics(cfg, df, tmp_path, monkeypatch, tag):
    """Run a screen trial (``experiments.screen._run_trial_light``) up to the statistics step and return (X it
    measured on, mean, std), the screen's own training and validation windows of the same data."""
    import neural_trade.models.layers.trunk_input_norm as tin
    from neural_trade.experiments.screen import _prepare_trial_data, _run_trial_light

    csv = tmp_path / f"screen_bars_{tag}.csv"
    df.to_csv(csv, index=False)
    cfg = cfg.copy(CSV_PATH=str(csv))
    seen = {}
    real = tin.fit_trunk_input_norm

    def _capture(model, X, **kw):
        real(model, X, **kw)
        norm = tin.find_trunk_input_norm(model)
        seen.update(X=np.asarray(X).copy(), mean=norm.mean.numpy().copy(), std=norm.std.numpy().copy())
        raise _Stop

    # screen._fit_trunk_norm imports it at call time; patched for this call only, so the next call's ``real`` is real
    with monkeypatch.context() as mp:
        mp.setattr(tin, "fit_trunk_input_norm", _capture)
        with pytest.raises(_Stop):
            _run_trial_light(cfg, {}, calibrate=False)
    prepared = _prepare_trial_data(cfg.copy(SEEDED_STOCHASTIC_LAYERS=True), {})
    return seen, np.asarray(prepared.X_train), np.asarray(prepared.val_block["X"])


def test_screen_statistics_never_read_validation_calibration_or_test_bars(
        tiny_close_only_config, synthetic_bars, tmp_path, monkeypatch):
    """NT-317: the screen path (``_fit_trunk_norm``) measures on the trial's training windows only. NT-305's QA mutant,
    which measured on the trial's validation windows, survived every other test."""
    cfg = _small_cfg(tiny_close_only_config, TRUNK_INPUT_NORM="standardize")
    clean = synthetic_bars.copy()
    base, train_clean, val_clean = _screen_statistics(cfg, clean, tmp_path, monkeypatch, "clean")
    np.testing.assert_array_equal(base["X"], train_clean)   # the screen measures on its training windows

    # the same plant as the trainer's test: from bar 2,600 on only validation, calibration and out-of-sample windows
    planted = clean.copy()
    cols = ["open", "high", "low", "close"]
    planted.loc[2600:, cols] = planted.loc[2600:, cols].to_numpy() * 3.0 + 1e5
    planted.loc[2600:, "volume"] = 1e9
    leak, train_planted, val_planted = _screen_statistics(cfg, planted, tmp_path, monkeypatch, "planted")
    assert not np.allclose(val_clean, val_planted), \
        "the plant must reach the screen's validation windows, or the test proves nothing"
    np.testing.assert_array_equal(train_planted, train_clean)
    np.testing.assert_array_equal(leak["X"], base["X"])
    np.testing.assert_array_equal(leak["mean"], base["mean"])
    np.testing.assert_array_equal(leak["std"], base["std"])

    # positive control: a plant inside the training windows does move them
    inside = clean.copy()
    inside.loc[2400:2500, "close"] = inside.loc[2400:2500, "close"].to_numpy() * 1.05
    moved, _, _ = _screen_statistics(cfg, inside, tmp_path, monkeypatch, "inside")
    assert not np.array_equal(moved["mean"], base["mean"]) or not np.array_equal(moved["std"], base["std"])
