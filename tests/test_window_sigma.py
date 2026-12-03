"""NT-107: scale-free inputs, ``Config.WINDOW_NORMALIZER = 'window_sigma'`` (B_model_indicators.md 5.2, 7 item 14;
acc_recheck_v1 REPORT C1).

Pinned here:

* the window scale ``u`` (the numpy twin against a plain loop; the in-graph scale against the numpy twin; the floor;
  a non-finite window) and the level-free sigma feature;
* the normaliser: window_relative's channels unchanged, the standardised feature as one constant channel at the end,
  statistics from the training windows only, the record (artifacts/meta.json) and its round trip;
* the Config: the default stays ``window_relative`` (no STORED_CONFIG_FILL row needed), the refusals;
* the graph: doubling every price gives the network bit-identical inputs; switch off, today's graph (the numbers and
  the traced train_step: ``scripts/golden_run.py verify`` and ``runs/impl_logs/nt-107/graph_signature.py``);
* criterion 1: the served dollar predictions are in the old path's units (a window whose own scale equals the
  training scale is served exactly as the old path serves it) and follow each window's scale, through the Predictor
  and the trainer's own prediction path alike; doubling every price doubles the served dollars and keeps P(up);
* the fits that run before the first step (trunk standardisation, the direction skip) read the sigma feature;
* a trained run served through the Predictor (slow) and finite training on flat and wild windows (stability).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from neural_trade.core.config import STORED_CONFIG_FILL, Config
from neural_trade.core.exceptions import InvalidConfigurationError

SERIES = ("open", "high", "low", "close", "volume")
STEPS = [10, 15, 20]
HB = 15.0                                   # the mean of the reference horizons (bars)


def _windows(n=48, length=60, seed=0, price=50_000.0, bps=8.0, flat=()):
    """Raw OHLCV windows [n, length, 5] (float32), a random walk of ``bps`` per bar around ``price``; the windows in
    ``flat`` have every price equal to their last close (scale 0, at the floor)."""
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0.0, bps * 1e-4, size=(n, length)), axis=1))
    open_ = np.concatenate([close[:, :1], close[:, :-1]], axis=1)
    spread = np.abs(rng.normal(0.0, 4.0, size=(n, length)))
    high, low = np.maximum(open_, close) + spread, np.minimum(open_, close) - spread
    volume = rng.gamma(2.0, 20.0, size=(n, length))
    W = np.stack([open_, high, low, close, volume], axis=-1).astype(np.float32)
    for i in flat:
        W[i, :, :4] = W[i, -1, 3]
    return W


def _with_context(W, seed=1):
    """The raw windows with 7 raw variance-context channels appended (VARIANCE_CONTEXT is on by default)."""
    from neural_trade.data.variance_context import append_context

    rng = np.random.default_rng(seed)
    return append_context(W, rng.normal(-14.0, 1.0, size=(W.shape[0], 7)))


def _target_scaler(scale=40.0, mean=0.3):
    from sklearn.preprocessing import StandardScaler

    s = StandardScaler()
    s.mean_, s.scale_, s.var_, s.n_features_in_ = np.array([mean]), np.array([scale]), np.array([scale ** 2]), 1
    return s


def _fit(W, kind="window_sigma", n_context=7, scale=40.0, mean=0.3, floor=0.05):
    from neural_trade.data.scaling import WindowNormalizer

    kw = dict(horizon_steps=STEPS, sigma_floor=floor, last_close=W[:, -1, 3]) if kind == "window_sigma" else {}
    return WindowNormalizer.fit(kind, W, _target_scaler(scale, mean), input_series=SERIES,
                                **({"n_context": n_context} if n_context else {}), **kw)


# ------------------------------------------------------------------------------------- the scale and the feature

def test_window_scale_is_the_rms_one_bar_change_times_sqrt_mean_horizon():
    from neural_trade.data.scaling import window_sigma_dollars

    rng = np.random.default_rng(0)
    c = 100.0 + np.cumsum(rng.normal(size=(5, 60)), axis=1)
    c[3] = 100.0                      # flat: below the floor
    c[4, 10] = np.nan                 # a hole: missing, not floored
    u, floored = window_sigma_dollars(c, HB, 0.5)
    for i in range(3):
        ref = math.sqrt(sum((c[i, j] - c[i, j - 1]) ** 2 for j in range(1, 60)) / 59.0) * math.sqrt(HB)
        assert u[i] == pytest.approx(ref, rel=1e-12) and not floored[i]
    assert u[3] == 0.5 and floored[3]
    assert np.isnan(u[4]) and not floored[4]
    with pytest.raises(ValueError, match="close windows"):
        window_sigma_dollars(c[:, :1], HB, 0.5)


def test_the_sigma_feature_is_level_free_and_reads_the_relative_volatility():
    from neural_trade.data.scaling import window_sigma_feature

    close = _windows()[..., 3].astype(np.float64)
    lc = close[:, -1]
    f = window_sigma_feature(close, lc, HB, 1e-9)
    np.testing.assert_allclose(window_sigma_feature(close * 3.0, lc * 3.0, HB, 1e-9), f, rtol=0, atol=1e-12)
    wider = lc[:, None] + 2.0 * (close - lc[:, None])          # every move twice as large, the same last close
    np.testing.assert_allclose(window_sigma_feature(wider, lc, HB, 1e-9), f + math.log(2.0), atol=1e-9)
    bad = lc.copy()
    bad[:3] = (0.0, -1.0, np.nan)
    assert np.isnan(window_sigma_feature(close, bad, HB, 1e-9)[:3]).all()


# ------------------------------------------------------------------------------------------------ the normaliser

@pytest.mark.parametrize("n_context", [0, 7])
def test_normaliser_keeps_window_relatives_channels_and_appends_the_standardised_feature(n_context):
    from neural_trade.data.scaling import window_sigma_feature

    W = _windows(flat=(5,))
    if n_context:
        W = _with_context(W)
    lc = W[:, -1, 3]
    rel, ws = _fit(W, "window_relative", n_context), _fit(W, n_context=n_context)
    out = ws.transform(W, lc)
    assert out.dtype == np.float32 and out.shape == (W.shape[0], 60, 5 + n_context + 1)
    np.testing.assert_array_equal(out[..., :-1], rel.transform(W, lc))     # window_relative's channels, bit for bit
    f = window_sigma_feature(W[..., 3], lc, HB, 0.05 * 40.0)
    assert ws.sigma_mean == pytest.approx(f.mean(), rel=1e-12) and ws.sigma_std == pytest.approx(f.std(), rel=1e-12)
    np.testing.assert_allclose(out[:, 0, -1], (f - f.mean()) / f.std(), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(out[..., -1], np.broadcast_to(out[:, :1, -1], out.shape[:2]))  # constant in time
    assert ws.sigma_floored_count(W) == 1                                  # the flat window
    assert (ws.sigma_horizon_bars, ws.sigma_floor) == (HB, 0.05)


def test_normaliser_record_round_trips_and_other_kinds_keep_theirs():
    from neural_trade.data.scaling import WINDOW_SIGMA_FEATURE, WindowNormalizer

    W = _with_context(_windows())
    ws = _fit(W)
    ws.sigma_floored = {"train": 0, "val": 2, "cal": 0, "test": 1}
    ws.context_missing = {"train": 0}            # the processor always sets it (from_dict reads an absent one as {})
    record = json.loads(json.dumps(ws.to_dict()))                         # through JSON, as artifacts/meta.json
    assert record["kind"] == "window_sigma"
    assert record["window_sigma"] == {"feature": WINDOW_SIGMA_FEATURE, "train_mean": ws.sigma_mean,
                                      "train_std": ws.sigma_std, "horizon_bars": HB, "floor": 0.05,
                                      "n_floored": {"train": 0, "val": 2, "cal": 0, "test": 1}}
    back = WindowNormalizer.from_dict(record)
    assert back == ws
    np.testing.assert_array_equal(back.transform(W, W[:, -1, 3]), ws.transform(W, W[:, -1, 3]))
    assert "window_sigma" not in _fit(W, "window_relative").to_dict()   # the default record is unchanged
    record.pop("window_sigma")
    with pytest.raises(ValueError, match="lacks its 'window_sigma' statistics"):
        WindowNormalizer.from_dict(record)


def test_normaliser_refuses_what_it_cannot_scale():
    from neural_trade.data.scaling import WindowNormalizer

    W = _windows(n=8)
    with pytest.raises(ValueError, match="multi-series"):
        WindowNormalizer.fit("window_sigma", W[..., 3], _target_scaler(), horizon_steps=STEPS, sigma_floor=0.05)
    with pytest.raises(ValueError, match="HORIZON_STEPS"):
        WindowNormalizer.fit("window_sigma", W, _target_scaler(), input_series=SERIES, sigma_floor=0.05)
    with pytest.raises(ValueError, match="WINDOW_SIGMA_FLOOR"):
        WindowNormalizer.fit("window_sigma", W, _target_scaler(), input_series=SERIES, horizon_steps=STEPS)
    ws = _fit(W, n_context=0)
    with pytest.raises(ValueError, match="multi-series"):
        ws.transform(W[..., 3], W[:, -1, 3])
    with pytest.raises(ValueError, match="channels"):
        ws.transform(_with_context(W), W[:, -1, 3])                     # fit without the context channels


# --------------------------------------------------------------------------------------------------- the Config

def test_the_default_is_unchanged_and_the_config_refuses_what_the_model_cannot_build():
    assert Config().WINDOW_NORMALIZER == "window_relative"
    assert "WINDOW_NORMALIZER" not in STORED_CONFIG_FILL and "WINDOW_SIGMA_FLOOR" not in STORED_CONFIG_FILL
    assert Config(WINDOW_NORMALIZER="window_sigma").WINDOW_SIGMA_FLOOR == 0.05
    with pytest.raises(InvalidConfigurationError, match="multi-series"):
        Config(WINDOW_NORMALIZER="window_sigma", INPUT_SERIES=["close"], VARIANCE_CONTEXT=False)
    with pytest.raises(InvalidConfigurationError, match="gru_attention"):
        Config(WINDOW_NORMALIZER="window_sigma", MODEL_NAME="gru_small", VARIANCE_CONTEXT=False)
    with pytest.raises(InvalidConfigurationError, match="LOOKBACK >= 2"):
        Config(WINDOW_NORMALIZER="window_sigma", LOOKBACK=1, MOMENTUM_CLIP_MAX=60.0)
    with pytest.raises(InvalidConfigurationError, match="WINDOW_SIGMA_FLOOR"):
        Config(WINDOW_NORMALIZER="window_sigma", WINDOW_SIGMA_FLOOR=0.0)


# ------------------------------------------------------------------------------------------------- the data path

def _bars(n=3000, seed=0, flat=None):
    rng = np.random.default_rng(seed)
    close = 50_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=n)))
    if flat is not None:
        close[flat[0]:flat[1]] = close[flat[0] - 1]
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 10.0, size=n))
    if flat is not None:
        spread[flat[0]:flat[1]] = 0.0
    ts = pd.date_range("2025-10-10 21:07:00", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame({"datetime": ts, "open": open_, "high": np.maximum(open_, close) + spread,
                         "low": np.minimum(open_, close) - spread, "close": close,
                         "volume": rng.gamma(2.0, 20.0, size=n)})


def test_the_data_path_fits_on_the_training_block_and_records_the_floor(tmp_path):
    from neural_trade.data.processor import DataProcessor, split_arrays
    from neural_trade.data.scaling import window_sigma_dollars

    raw = _bars(flat=(2700, 2800))       # a flat stretch late in the data: whole windows at the scale floor
    raw.to_csv(tmp_path / "bars.csv", index=False)
    cfg = Config().override(WINDOW_NORMALIZER="window_sigma", MAX_SEQUENCE_COUNT=100_000, N_FOLDS=3,
                            CSV_PATH=str(tmp_path / "bars.csv"))
    dp = DataProcessor(cfg)
    df, close = dp.load_and_prepare_data()
    X_train = dp.prepare_datasets(df, close)[0]
    norm = dp.normalizer
    assert norm.kind == "window_sigma" and X_train.shape[-1] == 5 + 7 + 1
    blocks = split_arrays(cfg)
    train = blocks["train"]
    ref = norm.sigma_feature(train["X_model"], train["last_close"])
    np.testing.assert_allclose(X_train[:, 0, -1], ref, rtol=1e-6, atol=1e-6)
    assert abs(float(ref.mean())) < 1e-4 and float(ref.std()) == pytest.approx(1.0, rel=1e-4)   # train-standardised
    floored = {name: int(window_sigma_dollars(blocks[name]["X_model"][..., 3], HB, 0.05 * norm.scale)[1].sum())
               for name in ("train", "val", "cal", "test")}
    assert norm.sigma_floored == floored and sum(floored.values()) > 0
    assert norm.to_dict()["window_sigma"]["n_floored"] == floored
    np.testing.assert_allclose(dp.val_block["X"][:, 0, -1],
                               norm.sigma_feature(blocks["val"]["X_model"], blocks["val"]["last_close"]), atol=1e-6)

    assert floored["train"] == 0
    # bars after the training block and its labels never move the statistics (the labels set the target scale, and
    # with it the floor); the same change inside the block does
    last_train_bar = int(train["anchor_bar"][-1])
    base = (norm.sigma_mean, norm.sigma_std)
    for rows, moves in ((raw.index > last_train_bar + max(STEPS), False),
                        ((raw.index > last_train_bar - 400) & (raw.index <= last_train_bar), True)):
        planted = raw.copy()
        for col in ("open", "high", "low", "close"):
            planted.loc[rows, col] = planted.loc[rows, col] * np.linspace(0.3, 4.0, rows.sum())
        planted.to_csv(tmp_path / "planted.csv", index=False)
        dp2 = DataProcessor(cfg.copy(CSV_PATH=str(tmp_path / "planted.csv")))
        dp2.prepare_datasets(*dp2.load_and_prepare_data())
        assert ((dp2.normalizer.sigma_mean, dp2.normalizer.sigma_std) != base) == moves
        if not moves:
            assert dp2.normalizer.scale == norm.scale and dp2.normalizer.sigma_floored["train"] == 0


# ------------------------------------------------------------------------------------------------------ the model

def _model(tf, normalizer, seed=0, **overrides):
    from neural_trade.registries.models import Models
    from neural_trade.utils.seeding import seed_everything

    cfg = Config().override(WINDOW_NORMALIZER=normalizer, **overrides)
    tf.keras.backend.clear_session()
    seed_everything(seed)
    return cfg, Models.build(cfg.MODEL_NAME, cfg)


def test_switch_off_builds_todays_graph(tf):
    """No window_sigma layer and today's input (the numbers and the traced train_step: golden run, graph_signature)."""
    cfg, off = _model(tf, "window_relative")
    assert off.input_shape == (None, cfg.LOOKBACK, 12)
    assert not [ly.name for ly in off.layers if "window_sigma" in ly.name or ly.name.endswith("_rescaled")]


def test_switch_on_graph_reads_the_sigma_feature_in_the_trunk_meta_and_skip(tf):
    cfg, on = _model(tf, "window_sigma")
    assert on.input_shape == (None, cfg.LOOKBACK, 13)
    names = {ly.name for ly in on.layers}
    assert {"window_sigma_scale", "window_sigma_series", "window_sigma_feature", "window_sigma_trunk_input"} <= names
    assert {f"{k}_h{i}_rescaled" for k in ("price", "variance") for i in range(3)} <= names
    assert on.get_layer("meta_adjust").input_shape == (None, 2 * 5 + 1)
    assert on.get_layer("direction_skip_features").output_shape == (None, 8)
    from neural_trade.models.layers.trunk_input_norm import find_trunk_input_norm

    assert find_trunk_input_norm(on).num_channels == on.get_layer("learnable_indicators").output_shape[-1] + 1


def test_the_in_graph_scale_equals_the_numpy_twin(tf):
    from neural_trade.data.scaling import window_sigma_dollars
    from neural_trade.models.gru_attention import window_scale

    W = _windows(n=12, flat=(2,))
    s = 40.0
    x = ((W[..., 3] - W[:, -1:, 3]) / s).astype(np.float32)
    u_np, floored = window_sigma_dollars(W[..., 3], HB, 0.05 * s)
    u = window_scale(tf.constant(x), HB, 0.05).numpy()[:, 0]
    np.testing.assert_allclose(u, u_np / s, rtol=2e-5)
    assert floored[2] and u[2] == pytest.approx(0.05) and not floored[[0, 1, 3]].any()
    x[3, 7] = np.nan
    assert window_scale(tf.constant(x), HB, 0.05).numpy()[3, 0] == 1.0     # a non-finite window: the training scale
    xt = tf.constant(x[:2])
    with tf.GradientTape() as tape:
        tape.watch(xt)
        out = window_scale(xt, HB, 0.05)
    grad = tape.gradient(out, xt, unconnected_gradients=tf.UnconnectedGradients.ZERO)
    assert not np.any(grad.numpy())                                     # a statistic of the data: held fixed


def test_doubling_every_price_gives_the_network_bit_identical_inputs(tf):
    cfg, on = _model(tf, "window_sigma")
    W = _with_context(_windows())
    W2 = W.copy()
    W2[..., :4] *= 2.0                   # the same relative moves at twice the price level (volume, context kept)
    norm = _fit(W)
    probe = tf.keras.Model(on.inputs, [on.get_layer(n).output for n in
                                       ("window_sigma_series", "window_sigma_scale", "window_sigma_feature")])
    a = [t.numpy() for t in probe(norm.transform(W, W[:, -1, 3]))]
    b = [t.numpy() for t in probe(norm.transform(W2, W2[:, -1, 3]))]
    np.testing.assert_array_equal(a[0], b[0])        # what every layer after the split reads
    np.testing.assert_array_equal(b[1], 2.0 * a[1])  # the window scale follows the price level exactly
    np.testing.assert_array_equal(a[2], b[2])        # the sigma feature is level-free


# ------------------------------------------------------------------------------- criterion 1: the served units

def _constant_heads(model, cfg, price, var):
    """Every horizon's price head outputs ``price[i]`` and its variance head ``var[i]`` before any window rescale."""
    for i in range(len(cfg.HORIZON_STEPS)):
        dense = model.get_layer(f"price_h{i}")
        dense.set_weights([np.zeros_like(dense.kernel.numpy()), np.array([price[i]], np.float32)])
        name = f"variance_h{i}_pre" if cfg.VARIANCE_CONTEXT else f"variance_h{i}"
        dense = model.get_layer(name)
        b = math.log(math.expm1(var[i]))                                  # softplus(b) = var
        dense.set_weights([np.zeros_like(dense.kernel.numpy()), np.array([b], np.float32)])


def _predictor(cfg, model, norm, scale=40.0, mean=0.3):
    from neural_trade.serving.predictor import Predictor
    from neural_trade.training.artifacts import ArtifactBundle

    return Predictor(ArtifactBundle(cfg, scale, mean, norm), model=model)


STEP = 2.0                       # the one-bar close change of the unit-scale windows (dollars, exact in float32)
S_UNIT = STEP * math.sqrt(HB)    # the target scale at which those windows' own scale u is exactly 1


def _unit_scale_window(n=4, price=1024.0, seed=3):
    """Raw OHLCV windows whose one-bar close changes are all +-STEP (integer prices, exact in float32): at the
    target scale S_UNIT their own scale u is 1."""
    rng = np.random.default_rng(seed)
    close = price + np.cumsum(rng.choice([-STEP, STEP], size=(n, 60)), axis=1)
    W = np.stack([close, close + 1.0, close - 1.0, close, rng.gamma(2.0, 20.0, size=(n, 60))], axis=-1)
    return W.astype(np.float32)


def test_served_predictions_are_dollars_in_the_old_paths_units(tf):
    """The heads are set to the same constants in both models. The old path (window_relative) serves
    p * s + mean dollars and a sigma of sqrt(v) * s dollars for every window. The switch-on path serves exactly
    that for windows whose own scale equals the target scale (u = 1), and u times the move (u^2 times the variance)
    for any other window: the same dollar units, rescaled by each window's own scale."""
    from neural_trade.training.trainer import _predict_heads

    s, mean = S_UNIT, 0.3
    price, var = [0.25, -0.5, 1.0], [0.6, 1.0, 1.4]
    unit = _with_context(_unit_scale_window())
    other = _with_context(_windows(n=8, price=20_000.0, bps=3.0))       # u about 3
    fit_on = np.concatenate([unit, other])
    cfg_off, off = _model(tf, "window_relative")
    cfg_on, on = _model(tf, "window_sigma")
    for cfg, model in ((cfg_off, off), (cfg_on, on)):
        _constant_heads(model, cfg, price, var)
    p_off = _predictor(cfg_off, off, _fit(fit_on, "window_relative", scale=s, mean=mean), s, mean)
    p_on = _predictor(cfg_on, on, _fit(fit_on, scale=s, mean=mean), s, mean)

    def served(p, X):
        batch = p.predict(X, X[:, -1, 3], calibrated=False)
        return batch.delta, batch.sigma, batch.variance_scaled

    probe = tf.keras.Model(on.inputs, on.get_layer("window_sigma_scale").output)
    for X in (unit, other):
        d_off, sig_off, _ = served(p_off, X)
        d_on, sig_on, v_on = served(p_on, X)
        u = probe(p_on.bundle.normalizer.transform(X, X[:, -1, 3])).numpy()[:, 0].astype(np.float64)
        for i, h in enumerate(("h0", "h1", "h2")):
            np.testing.assert_allclose(d_off[h], price[i] * s + mean, rtol=1e-6)         # the old path: dollars
            np.testing.assert_allclose(sig_off[h], math.sqrt(var[i]) * s, rtol=1e-6)
            np.testing.assert_allclose(d_on[h], price[i] * u * s + mean, rtol=1e-5)    # the switch: u times it
            np.testing.assert_allclose(sig_on[h], math.sqrt(var[i]) * u * s, rtol=1e-5)
            np.testing.assert_allclose(v_on[h], var[i] * u ** 2, rtol=1e-5)
        if X is unit:
            np.testing.assert_allclose(u, 1.0, rtol=1e-5)
            for h in ("h0", "h1", "h2"):     # u = 1: the switch serves exactly what the old path serves
                np.testing.assert_allclose(d_on[h], d_off[h], rtol=1e-5)
                np.testing.assert_allclose(sig_on[h], sig_off[h], rtol=1e-5)
        else:
            assert u.min() < 0.9 or u.max() > 1.1                 # these windows are off the training scale
        # the training path reports the same dollars as serving (shared heads_to_predictions)
        Xn = p_on.bundle.normalizer.transform(X, X[:, -1, 3])
        reported = _predict_heads(on, Xn, len(X), _target_scaler(s, mean), cfg_on)
        for h in ("h0", "h1", "h2"):
            np.testing.assert_array_equal(reported["delta"][h], d_on[h])
            np.testing.assert_array_equal(reported["variance"][h], v_on[h])


def test_doubling_every_price_doubles_the_served_dollars_and_keeps_p_up(tf):
    """With non-trivial weights: the same relative moves at twice the price level are served as twice the dollar
    move and twice the dollar sigma, with the same P(up). The old path does not have this property."""
    s, mean = 40.0, 0.3
    W = _with_context(_windows(n=16, bps=6.0))
    W2 = W.copy()
    W2[..., :4] *= 2.0
    rng = np.random.default_rng(5)
    results = {}
    for kind in ("window_sigma", "window_relative"):
        cfg, model = _model(tf, kind)
        for i in range(3):     # make P(up) depend on the input (the default starts the head at 0.5 exactly)
            for name in (f"direction_h{i}_logit", f"direction_h{i}_skip"):
                layer = model.get_layer(name)
                layer.set_weights([rng.normal(0.0, 0.5, size=w.shape).astype(np.float32) for w in layer.get_weights()])
        p = _predictor(cfg, model, _fit(W, kind, scale=s, mean=mean), s, mean)
        results[kind] = [p.predict(X, X[:, -1, 3], calibrated=False) for X in (W, W2)]
    one, two = results["window_sigma"]
    for h in ("h0", "h1", "h2"):
        np.testing.assert_array_equal(two.direction_prob[h], one.direction_prob[h])
        assert np.ptp(one.direction_prob[h]) > 1e-3
        np.testing.assert_allclose(two.delta[h] - mean, 2.0 * (one.delta[h] - mean), rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(two.sigma[h], 2.0 * one.sigma[h], rtol=1e-6)
    off1, off2 = results["window_relative"]
    assert not all(np.allclose(off2.direction_prob[h], off1.direction_prob[h]) for h in ("h0", "h1", "h2"))


# --------------------------------------------------------------------- the fits before the first training step

def test_the_fits_before_the_first_step_read_the_sigma_feature(tf):
    from neural_trade.models.layers.direction_skip import FEATURES_LAYER, _features, fit_direction_skip
    from neural_trade.models.layers.trunk_input_norm import find_trunk_input_norm, fit_trunk_input_norm

    cfg, on = _model(tf, "window_sigma")
    W = _with_context(_windows(n=64, bps=10.0))
    lc = W[:, -1, 3]
    X = _fit(W).transform(W, lc)
    summary = fit_trunk_input_norm(on, X)
    norm = find_trunk_input_norm(on)
    assert summary["n_channels"] == norm.num_channels
    sigma = X[:, 0, -1].astype(np.float64)
    assert float(norm.mean.numpy()[-1]) == pytest.approx(sigma.mean(), abs=1e-5)
    assert float(norm.std.numpy()[-1]) == pytest.approx(sigma.std(), rel=1e-4)
    feats = _features(on, FEATURES_LAYER, X, 64)
    np.testing.assert_allclose(feats[:, -1], sigma, rtol=1e-6)        # the skip's 8th feature is the sigma feature
    rng = np.random.default_rng(2)
    y = rng.normal(0.0, 40.0, size=(64, 3))
    out = fit_direction_skip(on, cfg, X, y, lc)
    assert out is not None and set(out["logistic"]) == {"h0", "h1", "h2"}


# ------------------------------------------------------------------------------------- a trained run, served

@pytest.mark.slow
def test_a_trained_switch_on_run_serves_its_reported_predictions(tmp_path, tf):
    """One tiny epoch with the switch on; the Predictor, from the saved bundle and the raw bars (predict_frame's
    path), serves the test block's reported dollar deltas, P(up) and variances."""
    import os

    from neural_trade.data.processor import split_arrays
    from neural_trade.data.windowing import first_anchor
    from neural_trade.serving.predictor import Predictor
    from neural_trade.training.trainer import train_and_evaluate

    raw = _bars()
    raw.to_csv(tmp_path / "bars.csv", index=False)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        cfg = Config(EPOCHS=1, BATCH_SIZE=16, MAX_SEQUENCE_COUNT=1200, PATIENCE=1, EARLY=1,
                     WINDOW_NORMALIZER="window_sigma", CSV_PATH=str(tmp_path / "bars.csv"),
                     MODEL_PATH=str(tmp_path / "w.h5"), SCALER_PATH=str(tmp_path / "s.joblib"),
                     ARTIFACTS_DIR=str(tmp_path / "artifacts"))
        result = train_and_evaluate(config=cfg, epochs=1, force=True, calibrate=False, save_artifacts=True)
    finally:
        os.chdir(cwd)
    p = Predictor.from_artifacts(tmp_path / "artifacts")
    assert p.bundle.normalizer == result.normalizer and result.normalizer.kind == "window_sigma"
    assert set(result.normalizer.sigma_floored) == {"train", "val", "cal", "test"}
    meta = json.loads((tmp_path / "artifacts" / "meta.json").read_text(encoding="utf-8"))
    assert meta["normalizer"]["window_sigma"]["n_floored"] == result.normalizer.sigma_floored
    test = split_arrays(result.config)["test"]
    start = first_anchor(cfg.LOOKBACK, cfg.EXTENDED_TREND_PERIODS)
    batch, _df, _anchors = p.predict_windows_frame(raw, batch_size=cfg.BATCH_SIZE)
    rows = test["anchor_bar"] - (start - 1)
    for h in ("h0", "h1", "h2"):
        np.testing.assert_allclose(batch.delta_raw[h][rows], result.predictions["delta"][h], rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(batch.direction_prob[h][rows], result.predictions["direction_prob"][h], atol=1e-5)
        np.testing.assert_allclose(batch.variance_scaled[h][rows], result.predictions["variance"][h], rtol=1e-4)
    # with the trained weights, every served dollar sigma is the head's own variance times the window's scale squared
    probe = tf.keras.Model(p.model.inputs, [p.model.get_layer(n).output for n in
                                            ("variance_h1_clip", "window_sigma_scale")])
    v_head, u = (t.numpy()[:, 0].astype(np.float64)
                 for t in probe(p.bundle.normalizer.transform(test["X_model"], test["last_close"])))
    assert np.ptp(u) > 0.0
    np.testing.assert_allclose(batch.sigma["h1"][rows], np.sqrt(v_head * u ** 2) * p.bundle.pred_scale, rtol=1e-4)


# ------------------------------------------------------------------------------------------------ stability

@pytest.mark.stability
def test_train_steps_on_flat_and_wild_windows_stay_finite(tf):
    """Strict mode (masks off): real train steps of gru_attention with the switch on, on windows at the scale floor
    (flat), at the training scale and 50 times wilder, with sigma features at +-8, give finite losses, gradients and
    outputs; the flat windows sit at the floor."""
    from neural_trade.data.variance_context import append_context
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.training.optim import build_optimizers
    from neural_trade.utils.seeding import seed_everything

    cfg = Config().override(WINDOW_NORMALIZER="window_sigma", INPUT_SERIES=["close", "volume"], INDICATOR_FAMILIES={},
                            MA_SPANS=[5], MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}], RSI_PERIODS=[14],
                            BB_PERIODS=[20], BATCH_SIZE=32, STRICT_LOSS_MASKS=True)
    tf.keras.backend.clear_session()
    seed_everything(0)
    base = Models.build(cfg.MODEL_NAME, cfg)
    opt = build_optimizers(cfg)
    m = CustomTrainModel(base_model=base, pred_scale=1.0, pred_mean=0.0, config=cfg, indicator_optimizer=opt.indicator,
                         inputs=base.inputs, outputs=base.outputs)
    m.compile(optimizer=opt.main)
    rng = np.random.default_rng(0)
    n = 96
    walk = np.cumsum(rng.normal(0.0, 1.0 / math.sqrt(HB), size=(n, cfg.LOOKBACK)), axis=1)
    close = (walk - walk[:, -1:]) * np.repeat([0.0, 1.0, 50.0], n // 3)[:, None]        # flat, normal, wild
    x = np.stack([close, rng.uniform(0.5, 2.0, size=(n, cfg.LOOKBACK))], axis=-1)
    X = append_context(x.astype("float32"), rng.normal(size=(n, 7)))
    X = np.concatenate([X, np.broadcast_to(rng.choice([-8.0, 8.0], size=(n, 1, 1)), (n, cfg.LOOKBACK, 1))], axis=-1)
    X = X.astype("float32")
    u = tf.keras.Model(base.inputs, base.get_layer("window_sigma_scale").output)(X).numpy()[:, 0]
    np.testing.assert_allclose(u[:n // 3], cfg.WINDOW_SIGMA_FLOOR, rtol=1e-6)
    y = rng.normal(0.0, 1.0, size=(n, 3)).astype("float32")
    lc = np.full((n, 1), 100_000.0, dtype="float32")
    ext = rng.normal(0.0, 1.0, size=(n, 3)).astype("float32")
    hist = m.fit(tf.data.Dataset.from_tensor_slices((X, y, lc, ext)).batch(32), epochs=1, verbose=0)
    assert np.isfinite(hist.history["loss"]).all()
    assert float(m.nonfinite_grad_steps.result()) == 0.0
    assert all(np.isfinite(o.numpy()).all() for o in base(X, training=False))
