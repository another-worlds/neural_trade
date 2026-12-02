"""NT-306: ``Config.VARIANCE_CONTEXT``, HAR information for the variance heads (acc_recheck_v1 H2).

The binding definition is runs/experiments/acc_recheck_v1/SPEC_binance.md "The two new switches". Pinned here: the
feature values against a plain-loop numpy reference, causality (bars after t never move the features at t), no
leak (planted values outside the training block never move the standardisation), the missing-history fill and
its count, the zero-initialised context term (at initialisation the switch-on model's outputs equal the
switch-off model's with the same seed), the switch-off graph (no new layer, today's input shape; numbers: the
golden record, scripts/golden_run.py verify), and the inference path (the Predictor reads the same features).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from neural_trade.core.config import VARIANCE_CONTEXT_FEATURES, Config
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.data.variance_context import RV_WINDOWS, append_context, bar_context, context_at


def _bars(n=3000, seed=0, tz="UTC", start="2025-10-10 21:07:00"):
    rng = np.random.default_rng(seed)
    close = 50_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=n)))
    close[min(700, n - 1):min(720, n)] = close[min(699, n - 1)]                                   # a flat stretch: log of a zero mean stays finite
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 10.0, size=n))
    ts = pd.date_range(start, periods=n, freq="1min", tz=tz)
    return pd.DataFrame({"datetime": ts, "open": open_, "high": np.maximum(open_, close) + spread,
                         "low": np.minimum(open_, close) - spread, "close": close,
                         "volume": rng.gamma(2.0, 20.0, size=n)})


def _prepared(raw, **overrides):
    from neural_trade.data.processor import DataProcessor

    cfg = Config().override(VARIANCE_CONTEXT=True, **overrides)
    cfg.validate()
    dp = DataProcessor(cfg)
    df = dp.preprocess(raw.copy())
    return cfg, dp, df


def _reference(close, timestamps, t):
    """The 7 features of bar t by plain loops over bars 0 .. t (NaN where a window lacks history)."""
    out = []
    for w in RV_WINDOWS:
        if t < w:
            out.append(np.nan)
            continue
        r2 = [np.log(close[j] / close[j - 1]) ** 2 for j in range(t - w + 1, t + 1)]
        out.append(np.log(np.mean(r2) + 1e-12))
    ts = pd.Timestamp(timestamps[t])
    ts = ts.tz_convert("UTC") if ts.tzinfo is not None else ts
    angle = 2 * np.pi * (ts.hour + ts.minute / 60.0) / 24.0
    return np.array(out + [np.sin(angle), np.cos(angle), float(ts.dayofweek >= 5)])


# ----------------------------------------------------------------------------------------------- the features

@pytest.mark.parametrize("tz", ["UTC", None, "Europe/Moscow"])
def test_feature_values_match_a_numpy_reference(tz):
    raw = _bars(n=1700, tz=tz)
    df = pd.DataFrame({"timestamp": raw["datetime"], "Close": raw["close"]})
    feats = bar_context(df)
    assert feats.shape == (1700, len(VARIANCE_CONTEXT_FEATURES)) == (1700, 7)
    close = raw["close"].to_numpy()
    for t in (0, 14, 15, 59, 60, 239, 240, 705, 719, 1439, 1440, 1699):
        ref = _reference(close, list(raw["datetime"]), t)
        np.testing.assert_allclose(feats[t], ref, rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=f"bar {t}")
    # missing exactly where a window needs a return before the first bar
    for k, w in enumerate(RV_WINDOWS):
        assert np.isnan(feats[:w, k]).all() and np.isfinite(feats[w:, k]).all()
    assert np.isfinite(feats[:, 4:]).all()


def test_time_features_are_utc():
    """21:30 Saturday Moscow time is 18:30 Saturday UTC; 01:00 Monday Moscow is 22:00 Sunday UTC."""
    ts = pd.to_datetime(["2025-10-11 21:30", "2025-10-13 01:00", "2025-10-13 12:00"]).tz_localize("Europe/Moscow")
    feats = bar_context(pd.DataFrame({"timestamp": ts, "Close": [1.0, 1.0, 1.0]}))
    hours = np.array([18.5, 22.0, 9.0])
    np.testing.assert_allclose(feats[:, 4], np.sin(2 * np.pi * hours / 24), atol=1e-12)
    np.testing.assert_allclose(feats[:, 5], np.cos(2 * np.pi * hours / 24), atol=1e-12)
    assert feats[:, 6].tolist() == [1.0, 1.0, 0.0]


def test_features_are_causal():
    """Changing any bar after t leaves the features at t bit-for-bit unchanged (for every t checked)."""
    raw = _bars(n=2000, seed=3)
    df = pd.DataFrame({"timestamp": raw["datetime"], "Close": raw["close"]})
    base = bar_context(df)
    rng = np.random.default_rng(7)
    for t in (0, 100, 1439, 1440, 1600, 1998):
        changed = df.copy()
        changed.loc[t + 1:, "Close"] = changed.loc[t + 1:, "Close"] * rng.uniform(0.5, 2.0, size=len(df) - t - 1)
        changed.loc[t + 1:, "timestamp"] = changed.loc[t + 1:, "timestamp"] + pd.Timedelta(hours=5)
        after = bar_context(changed)
        np.testing.assert_array_equal(after[:t + 1], base[:t + 1])
        assert not np.array_equal(after[t + 1:], base[t + 1:], equal_nan=True)   # the change is real


def test_context_rides_as_constant_channels_of_the_decision_bar():
    raw = _bars(n=400)
    df = pd.DataFrame({"timestamp": raw["datetime"], "Close": raw["close"]})
    anchors = np.array([61, 200, 400])
    ctx = context_at(df, anchors)
    np.testing.assert_array_equal(ctx, bar_context(df)[anchors - 1].astype(np.float32))
    X = np.zeros((3, 60, 5), dtype=np.float32)
    Xc = append_context(X, ctx)
    assert Xc.shape == (3, 60, 12)
    np.testing.assert_array_equal(Xc[:, :, :5], X)
    for i in range(3):
        np.testing.assert_array_equal(Xc[i, :, 5:], np.broadcast_to(ctx[i], (60, 7)))


# ------------------------------------------------------------------------- the data path: standardisation

def test_standardisation_uses_training_anchors_only_and_fills_missing_history():
    raw = _bars(n=3000)
    cfg, dp, df = _prepared(raw, MAX_SEQUENCE_COUNT=100_000, N_FOLDS=3)
    out = dp.prepare_datasets(df, df["Close"].to_numpy(dtype="float32"))
    X_train = out[0]
    norm = dp.normalizer
    fold = dp.fold
    lo, hi = dp._plan.read(dp._plan.fold(cfg.FOLD_INDEX))
    anchors = dp._plan.anchors[lo:hi]
    raw_ctx = context_at(df, anchors).astype(np.float64)
    train = raw_ctx[fold.train]
    np.testing.assert_allclose(norm.context_mean, np.nanmean(train, axis=0), rtol=1e-6)
    np.testing.assert_allclose(norm.context_std, np.nanstd(train, axis=0), rtol=1e-5)
    # the model windows carry 5 series + 7 standardised context channels, constant along the window
    assert X_train.shape[-1] == 12
    z = X_train[:, -1, 5:]
    np.testing.assert_array_equal(X_train[:, 0, 5:], z)
    missing = np.isnan(train)
    assert missing[:, 3].any(), "the first training anchors lack 1,440 bars of history"
    assert (z[missing] == 0.0).all()                              # filled with the training mean
    np.testing.assert_allclose(np.mean(z[~missing[:, 3], 3]), 0.0, atol=1e-5)
    # the count of sequences with missing history per block is recorded (artifacts/meta.json via the normaliser)
    assert norm.context_missing == {"train": int(missing.any(axis=1).sum()), "val": 0, "cal": 0, "test": 0}
    record = norm.to_dict()["variance_context"]
    assert record["features"] == list(VARIANCE_CONTEXT_FEATURES)
    assert record["n_missing_history"]["train"] == norm.context_missing["train"] > 0
    # the validation and calibration blocks are standardised with the training statistics
    np.testing.assert_allclose(dp.val_block["X"][:, -1, 5:],
                               (raw_ctx[fold.val] - norm.context_mean) / norm.context_std, rtol=1e-4, atol=1e-5)


def test_planted_values_outside_the_training_block_do_not_move_the_statistics():
    raw = _bars(n=3000)
    cfg, dp, df = _prepared(raw, MAX_SEQUENCE_COUNT=100_000, N_FOLDS=3)
    dp.prepare_datasets(df, df["Close"].to_numpy(dtype="float32"))
    lo, hi = dp._plan.read(dp._plan.fold(cfg.FOLD_INDEX))
    last_train_bar = int(dp._plan.anchors[lo:hi][dp.fold.train[-1]] - 1)
    base = (dp.normalizer.context_mean, dp.normalizer.context_std)

    planted = raw.copy()
    rows = planted.index > last_train_bar
    for col in ("open", "high", "low", "close"):
        planted.loc[rows, col] = planted.loc[rows, col] * np.linspace(0.3, 4.0, rows.sum())
    _, dp2, df2 = _prepared(planted, MAX_SEQUENCE_COUNT=100_000, N_FOLDS=3)
    dp2.prepare_datasets(df2, df2["Close"].to_numpy(dtype="float32"))
    assert (dp2.normalizer.context_mean, dp2.normalizer.context_std) == base

    # the check is sensitive: the same plant inside the training block moves them
    inside = raw.copy()
    rows = (inside.index > last_train_bar - 400) & (inside.index <= last_train_bar)
    inside.loc[rows, "close"] = inside.loc[rows, "close"] * np.linspace(0.3, 4.0, rows.sum())
    _, dp3, df3 = _prepared(inside, MAX_SEQUENCE_COUNT=100_000, N_FOLDS=3)
    dp3.prepare_datasets(df3, df3["Close"].to_numpy(dtype="float32"))
    assert dp3.normalizer.context_mean != base[0]


def test_normaliser_round_trip_and_missing_fill():
    from neural_trade.data.scaling import WindowNormalizer
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(0)
    series = ("open", "high", "low", "close", "volume")
    ctx = rng.normal(2.0, 3.0, size=(50, 7))
    ctx[:5, 3] = np.nan
    X = append_context(rng.uniform(1, 2, size=(50, 10, 5)), ctx)
    norm = WindowNormalizer.fit("window_relative", X, StandardScaler().fit(rng.normal(size=(100, 1))),
                                input_series=series, n_context=7)
    norm.context_missing = {"train": 5}
    back = WindowNormalizer.from_dict(norm.to_dict())
    assert back == norm
    lc = X[:, -1, 3]
    np.testing.assert_array_equal(back.transform(X, lc), norm.transform(X, lc))
    z = norm.transform(X, lc)[:, -1, 5:]
    assert (z[:5, 3] == 0.0).all() and np.isfinite(z).all()
    with pytest.raises(ValueError, match="variance-context"):
        norm.transform(X[..., :5], lc)


def test_switch_off_keeps_the_normaliser_record_and_the_config_default():
    from neural_trade.data.scaling import WindowNormalizer

    assert Config().VARIANCE_CONTEXT is True and Config().variance_context_size() == 7  # the default since D-073
    assert Config(VARIANCE_CONTEXT=False).variance_context_size() == 0
    d = WindowNormalizer("window_relative", 2.0, None, ("close", "volume"), 3.0).to_dict()
    assert "variance_context" not in d          # artifacts/meta.json unchanged with the switch off


def test_config_refuses_close_only_input_and_other_models():
    with pytest.raises(InvalidConfigurationError, match="multi-series"):
        Config().override(VARIANCE_CONTEXT=True, INPUT_SERIES=["close"]).validate()
    with pytest.raises(InvalidConfigurationError, match="gru_attention"):
        Config().override(VARIANCE_CONTEXT=True, MODEL_NAME="gru_small").validate()
    assert Config().override(VARIANCE_CONTEXT=True).variance_context_size() == 7


def test_a_window_cache_without_the_context_is_refused_clearly():
    """The screen's window cache (data_key) does not carry the features: that path refuses the switch."""
    raw = _bars(n=1500)
    cfg, dp, df = _prepared(raw, MAX_SEQUENCE_COUNT=600)
    built = dp.build_windows(df["Close"].to_numpy(dtype="float32"), df)
    with pytest.raises(ValueError, match="VARIANCE_CONTEXT is on: pass context="):
        dp.prepare_datasets_from_windows(*built[:4], X_model=built[4])


def test_inference_windows_carry_the_context():
    from neural_trade.data.windowing import first_anchor, make_inference_input_windows

    raw = _bars(n=1600)
    cfg, dp, df = _prepared(raw)
    X, lc, _ = make_inference_input_windows(cfg, df)
    start = first_anchor(cfg.LOOKBACK, cfg.EXTENDED_TREND_PERIODS)
    assert X.shape == (len(df) - start + 1, cfg.LOOKBACK, 12)
    feats = bar_context(df).astype(np.float32)
    np.testing.assert_array_equal(X[-1, 0, 5:], feats[-1])          # the newest window: its last bar's features
    np.testing.assert_array_equal(X[:, -1, 5:], feats[start - 1:])


def test_split_arrays_model_windows_carry_the_context(tmp_path):
    from neural_trade.data.processor import split_arrays

    raw = _bars(n=2000)
    raw.to_csv(tmp_path / "bars.csv", index=False)
    cfg = Config().override(VARIANCE_CONTEXT=True, CSV_PATH=str(tmp_path / "bars.csv"), MAX_SEQUENCE_COUNT=900)
    arrays = split_arrays(cfg)
    feats = bar_context(arrays["df"]).astype(np.float32)
    for name in ("train", "val", "cal", "test"):
        b = arrays[name]
        assert b["X_model"].shape[-1] == 12 and b["X"].ndim == 2
        np.testing.assert_array_equal(b["X_model"][:, -1, 5:], feats[b["anchor_bar"]])


# --------------------------------------------------------------------------------------------- the model

def _model(tf, on, seed=0):
    from neural_trade.registries.models import Models
    from neural_trade.utils.seeding import seed_everything

    cfg = Config().override(VARIANCE_CONTEXT=on, MAX_SEQUENCE_COUNT=600, BATCH_SIZE=16)
    cfg.validate()
    tf.keras.backend.clear_session()
    seed_everything(seed)
    return cfg, Models.build(cfg.MODEL_NAME, cfg)


def test_at_initialisation_the_switch_on_model_equals_the_switch_off_model(tf):
    cfg, off = _model(tf, False)
    _, on = _model(tf, True)
    assert off.input_shape == (None, cfg.LOOKBACK, 5) and on.input_shape == (None, cfg.LOOKBACK, 12)
    w_off = {w.name: w.numpy() for w in off.weights}
    w_on = {w.name.replace("_pre/", "/"): w.numpy() for w in on.weights}
    extra = sorted(set(w_on) - set(w_off))
    assert extra == [f"variance_h{i}_context/kernel:0" for i in range(3)]
    assert sorted(set(w_off) - set(w_on)) == []
    for name, value in w_off.items():
        np.testing.assert_array_equal(w_on[name], value, err_msg=name)    # same seed -> same initial weights
    for name in extra:
        assert w_on[name].shape == (7, 1) and not w_on[name].any()        # exactly zero, no bias
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, cfg.LOOKBACK, 5)).astype("float32")
    ctx = rng.normal(0.0, 3.0, size=(16, 7)).astype("float32")
    y_off = off(x, training=False)
    y_on = on(append_context(x, ctx), training=False)
    for a, b in zip(y_off, y_on):
        np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_the_context_reaches_only_the_variance_heads(tf):
    cfg, on = _model(tf, True)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(8, cfg.LOOKBACK, 5)).astype("float32")
    for i in range(3):
        on.get_layer(f"variance_h{i}_context").set_weights([np.full((7, 1), 0.2, dtype=np.float32)])
    a = on(append_context(x, rng.normal(size=(8, 7))), training=False)
    b = on(append_context(x, rng.normal(size=(8, 7))), training=False)
    for k, (ya, yb) in enumerate(zip(a, b)):
        same = np.array_equal(ya.numpy(), yb.numpy())
        assert same == (k % 3 != 2 or k == 9), f"output {k}"          # only the variance outputs move


def test_switch_off_builds_todays_graph(tf):
    """No context layer and today's input shape (the numbers: scripts/golden_run.py verify)."""
    cfg, off = _model(tf, False)
    names = [layer.name for layer in off.layers]
    assert not [n for n in names if "context" in n or n.endswith("_pre") or n == "input_series_channels"]
    assert off.get_layer("variance_h0").__class__.__name__ == "Dense"


def test_predictor_refuses_windows_without_the_context_channels(tf, tmp_path):
    from neural_trade.serving.predictor import Predictor

    cfg, on = _model(tf, True)

    class _Bundle:
        config = cfg

    p = Predictor(_Bundle(), model=on)
    with pytest.raises(ValueError, match="variance-context channels"):
        p.predict(np.ones((2, cfg.LOOKBACK, 5), dtype="float32"))


@pytest.mark.slow
def test_trained_run_serves_the_same_variance_through_the_predictor(tmp_path, tf):
    """Train one tiny epoch with the switch on, then the Predictor (predict_frame on the raw bars) gives the
    reported test variances; with non-zero context kernels the comparison is sensitive to the features."""
    import os

    from neural_trade.data.processor import split_arrays
    from neural_trade.data.windowing import first_anchor
    from neural_trade.serving.predictor import Predictor
    from neural_trade.training.trainer import _predict_heads, train_and_evaluate

    raw = _bars(n=3000)
    raw.to_csv(tmp_path / "bars.csv", index=False)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        cfg = Config(EPOCHS=1, BATCH_SIZE=16, MAX_SEQUENCE_COUNT=1200, PATIENCE=1, EARLY=1, VARIANCE_CONTEXT=True,
                     CSV_PATH=str(tmp_path / "bars.csv"), MODEL_PATH=str(tmp_path / "w.h5"),
                     SCALER_PATH=str(tmp_path / "s.joblib"), ARTIFACTS_DIR=str(tmp_path / "artifacts"))
        result = train_and_evaluate(config=cfg, epochs=1, force=True, calibrate=False, save_artifacts=True)
    finally:
        os.chdir(cwd)
    p = Predictor.from_artifacts(tmp_path / "artifacts")
    assert p.bundle.normalizer.context_mean == result.normalizer.context_mean
    for i in range(3):
        k = np.linspace(-0.3, 0.3, 7, dtype=np.float32).reshape(7, 1)
        result.model.get_layer(f"variance_h{i}_context").set_weights([k])
        p.model.get_layer(f"variance_h{i}_context").set_weights([k])
    reported = _predict_heads(result.model, result.X_test_seq, len(result.y_test), result.target_scaler, cfg)
    test = split_arrays(result.config)["test"]
    start = first_anchor(cfg.LOOKBACK, cfg.EXTENDED_TREND_PERIODS)
    batch, _df, _anchors = p.predict_windows_frame(raw, batch_size=cfg.BATCH_SIZE)
    rows = test["anchor_bar"] - (start - 1)
    for h in reported["variance"]:
        np.testing.assert_allclose(batch.variance_scaled[h][rows], reported["variance"][h], rtol=1e-4)
    # sensitivity: without the features (zeroed context channels) the served variance differs
    windows = np.array(p.bundle.normalizer.transform(test["X_model"], test["last_close"]))
    proper = p.model.predict(tf.data.Dataset.from_tensor_slices(windows).batch(16), verbose=0)
    windows[..., 5:] = 0.0
    moved = p.model.predict(tf.data.Dataset.from_tensor_slices(windows).batch(16), verbose=0)
    assert not np.allclose(np.asarray(moved[2]), np.asarray(proper[2]), rtol=1e-3)
    np.testing.assert_array_equal(np.asarray(moved[0]), np.asarray(proper[0]))   # the price head ignores them


@pytest.mark.stability
def test_train_steps_with_extreme_context_stay_finite_and_train_the_context_kernel(tf):
    """Strict mode (masks off): a few real train steps of gru_attention with the switch on and context values at
    +-8 standard deviations give finite losses and gradients, and the gradient reaches the zero-initialised kernel."""
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.training.optim import build_optimizers
    from neural_trade.utils.seeding import seed_everything

    cfg = Config().override(VARIANCE_CONTEXT=True, INPUT_SERIES=["close", "volume"], INDICATOR_FAMILIES={},
                            MA_SPANS=[5], MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}], RSI_PERIODS=[14],
                            BB_PERIODS=[20], BATCH_SIZE=32, STRICT_LOSS_MASKS=True)
    cfg.validate()
    tf.keras.backend.clear_session()
    seed_everything(0)
    base = Models.build(cfg.MODEL_NAME, cfg)
    opt = build_optimizers(cfg)
    m = CustomTrainModel(base_model=base, pred_scale=1.0, pred_mean=0.0, config=cfg, indicator_optimizer=opt.indicator,
                         inputs=base.inputs, outputs=base.outputs)
    m.compile(optimizer=opt.main)
    rng = np.random.default_rng(0)
    n = 128
    x = np.stack([rng.normal(0.0, 1.0, size=(n, cfg.LOOKBACK)), rng.uniform(0.5, 2.0, size=(n, cfg.LOOKBACK))], -1)
    ctx = rng.choice([-8.0, 8.0], size=(n, 7))
    X = append_context(x.astype("float32"), ctx)
    y = rng.normal(0.0, 1.0, size=(n, 3)).astype("float32")
    lc = np.full((n, 1), 100_000.0, dtype="float32")
    ext = rng.normal(0.0, 1.0, size=(n, 3)).astype("float32")
    ds = tf.data.Dataset.from_tensor_slices((X, y, lc, ext)).batch(32)
    hist = m.fit(ds, epochs=1, verbose=0)
    assert np.isfinite(hist.history["loss"]).all()
    assert float(m.nonfinite_grad_steps.result()) == 0.0
    for i in range(3):
        k = m.get_layer(f"variance_h{i}_context").get_weights()[0]
        assert np.isfinite(k).all() and np.abs(k).max() > 0.0
