"""NT-136: every indicator channel declares its range or natural scale, and ``Config.INDICATOR_NORMALIZE`` maps it to
about unit scale from the declaration alone (``indicators.ChannelSpec``, ``channel_affine``).

Before, the layer handed the trunk RSI, MFI, %K, %D, ADX and the DI lines at 0-100 and CCI at +-100 and beyond, beside
price channels of about 1: the 0-100 channels dominate the Bi-GRU's pre-activations at initialisation unless
TRUNK_INPUT_NORM standardises them (D-073's default does; then the declared map is absorbed by its statistics).
Criterion 2's measurement, switch off and on, is runs/impl_logs/nt-392/scale_measure.*; the switch on is tested here.

The composition with the warm-up fill (NT-392), the ratio floor (NT-369) and the volume floor (NT-394) is tested at the
four corners that matter: all off (today), the normalisation alone, the warm-up fill with the ratio floor, and all
four on.
"""
from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from neural_trade.core.config import STORED_CONFIG_FILL, Config
from neural_trade.indicators import (ChannelSpec, FamilyContext, IndicatorFamily, Indicators, ParamSpec,
                                     channel_affine, indicator_instances, num_learnable_logits)
from neural_trade.models.layers import LearnableIndicators

L = 60
CORNERS = {
    "off": {},
    "normalize": {"INDICATOR_NORMALIZE": True},
    "warmup_floor": {"INDICATOR_WARMUP": "fill", "INDICATOR_RATIO_FLOOR": 1e-4},
    "all_on": {"INDICATOR_WARMUP": "fill", "INDICATOR_RATIO_FLOOR": 1e-4, "INDICATOR_VOLUME_FLOOR": 1e-3,
               "INDICATOR_NORMALIZE": True},
}


# ---------------------------------------------------------------------------------------------- the declarations
@pytest.mark.parametrize("name", sorted(Indicators.list_names()))
def test_every_registered_family_declares_each_channels_range_or_scale(name):
    """Criterion 1: each channel of each registered family declares exactly one of a range and a scale, and the map it
    implies is finite with a positive scale (``channel_affine`` raises otherwise)."""
    fam = Indicators.get(name)
    for ch in fam.channels:
        center, scale = channel_affine(ch)
        assert np.isfinite(center) and np.isfinite(scale) and scale > 0, (name, ch)


def test_the_declared_maps():
    def affine(family, channel):
        return channel_affine(next(c for c in Indicators.get(family).channels if c.name == channel))

    for fam, ch in (("rsi", "rsi"), ("mfi", "mfi"), ("stoch", "stoch_k"), ("stoch", "stoch_d"), ("adx", "adx"),
                    ("adx", "plus_di"), ("adx", "minus_di")):
        assert affine(fam, ch) == (50.0, 50.0), (fam, ch)
    assert affine("willr", "willr") == (-50.0, 50.0)
    assert affine("macd", "macd_cross") == (0.0, 1.0)
    assert affine("cci", "cci") == (0.0, 100.0)
    assert affine("bb", "bb_percent") == (0.5, 0.5)
    assert affine("obv", "obv_osc") == (0.0, 2.0)
    for fam in ("ma", "bb", "keltner", "vwap", "donchian", "atr", "macd"):     # the input price unit
        for ch in Indicators.get(fam).channels:
            if ch.name not in ("bb_percent", "macd_cross"):
                assert channel_affine(ch) == (0.0, 1.0), (fam, ch.name)


@pytest.mark.parametrize("spec", [ChannelSpec("none"), ChannelSpec("both", value_range=(0, 1), scale=1.0),
                                  ChannelSpec("empty", value_range=(1.0, 1.0)), ChannelSpec("neg", scale=-1.0),
                                  ChannelSpec("inf", scale=float("inf")),
                                  ChannelSpec("centred_range", value_range=(0, 1), center=0.5)])
def test_a_channel_without_a_sound_declaration_is_refused(spec):
    with pytest.raises(ValueError, match=spec.name):
        channel_affine(spec)


class _Undeclared(IndicatorFamily):
    name = "undeclared"
    inputs = ("close",)
    params = (ParamSpec("period", default=4.0, minimum=2.0),)
    channels = (ChannelSpec("undeclared_ema"),)

    def stage1(self, ctx: FamilyContext, alphas, cache):
        return {"ema": (ctx.close, alphas["period"])}

    def outputs(self, ctx, alphas, s1, s2, cache):
        return [s1["ema"]]


@pytest.fixture
def undeclared_family():
    Indicators.register(name="undeclared", description="a family without channel declarations")(_Undeclared())
    yield
    Indicators.remove("undeclared")


def test_the_layer_refuses_an_undeclared_channel_only_when_it_normalises(undeclared_family):
    """With the switch on, a family whose channel declares neither a range nor a scale stops the layer's build with
    the channel's name; with it off (today) the family works as before."""
    off = Config(INDICATOR_FAMILIES={"undeclared": [4]})
    layer = LearnableIndicators(off)
    out = layer([tf.zeros([2, L, 5]), tf.zeros([2, num_learnable_logits(off)])])
    assert out.shape[-1] == 32          # the four close families' 30 channels, the raw close, the undeclared one
    on = Config(INDICATOR_FAMILIES={"undeclared": [4]}, INDICATOR_NORMALIZE=True)
    with pytest.raises(ValueError, match="undeclared_ema"):
        LearnableIndicators(on)([tf.zeros([2, L, 5]), tf.zeros([2, num_learnable_logits(on)])])


# ---------------------------------------------------------------------------------------------- the layer
def _windows(n=8, seed=0):
    """[n, L, 5] OHLCV windows in the model input's units (window-relative prices, volume around its mean 1)."""
    rng = np.random.default_rng(seed)
    close = np.cumsum(rng.normal(0.0, 0.15, (n, L)), axis=1)
    close -= close[:, -1:]
    up, down = np.abs(rng.normal(0.0, 0.1, (2, n, L)))
    open_ = np.concatenate([close[:, :1], close[:, :-1]], axis=1)
    vol = rng.lognormal(0.0, 0.5, (n, L))
    return np.stack([open_, close + up, close - down, close, vol], axis=-1).astype(np.float32)


def _columns(cfg):
    out = []
    for name, insts in indicator_instances(cfg).items():
        fam = Indicators.get(name)
        out += [(f"{name}[{i}].{ch.name}", channel_affine(ch)) for i in range(len(insts)) for ch in fam.channels]
    return out + [("close_raw", (0.0, 1.0))]


def _out(cfg, x, meta=None):
    layer = LearnableIndicators(cfg)
    n = num_learnable_logits(cfg)
    meta = tf.zeros([x.shape[0], n]) if meta is None else meta
    return layer([tf.constant(x), meta]).numpy()


def test_the_switch_maps_each_channel_by_its_declaration_and_nothing_else():
    """On, each channel is (x - center) / scale of its value off, the raw close untouched; off is today's output."""
    x = _windows()
    cfg_on = Config(INDICATOR_NORMALIZE=True)
    off, on = _out(Config(), x), _out(cfg_on, x)
    cols = _columns(cfg_on)
    assert off.shape == on.shape == (8, L, len(cols))
    for k, (name, (center, scale)) in enumerate(cols):
        np.testing.assert_allclose(on[..., k], (off[..., k] - center) / scale, rtol=1e-6, atol=1e-6, err_msg=name)


def test_the_config_field_is_off_by_default():
    assert Config().INDICATOR_NORMALIZE is False
    assert "INDICATOR_NORMALIZE" not in STORED_CONFIG_FILL
    assert Config.from_stored_dict({}).INDICATOR_NORMALIZE is False
    cfg = Config()
    built = LearnableIndicators(cfg)
    cfg.override(INDICATOR_NORMALIZE=True)            # read once, when the layer is made
    assert built.normalize is False


# ---------------------------------------------------------------------------------------------- criterion 2, on
def _bundled_windows(n=256, seed=136):
    """``n`` seeded training windows of the default fold on the bundled file, normalised as the model sees them."""
    from neural_trade.data.processor import split_arrays
    from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler

    cfg = Config()
    blocks = split_arrays(cfg)
    series = list(cfg.INPUT_SERIES)
    xm = blocks["train"]["X_model"][..., :len(series)]          # without the variance-context channels (NT-306)
    norm = WindowNormalizer.fit("window_relative", xm, fit_target_scaler(blocks["train"]["y"]), input_series=series)
    idx = np.sort(np.random.default_rng(seed).choice(len(xm), size=n, replace=False))
    return norm.transform(xm[idx], blocks["train"]["last_close"][idx])


def gru_preactivations(x, units=64, seed=0):
    """The update and reset gates' pre-activations of a freshly initialised Bi-GRU (Keras defaults, as the model
    builds it: glorot-uniform kernel, orthogonal recurrent kernel, zero biases, reset_after) on ``x`` [B, L, C]:
    ``(z, r)``, each [2, B, L, units] (forward and backward direction)."""
    tf.keras.utils.set_random_seed(seed)
    zs, rs = [], []
    for backward in (False, True):
        gru = tf.keras.layers.GRU(units, return_sequences=True, go_backwards=backward)
        gru.build((None,) + tuple(x.shape[1:]))
        kernel, rec, bias = (w.numpy().astype(np.float64) for w in gru.weights)
        seq = x[:, ::-1] if backward else x
        h = np.zeros((x.shape[0], units))
        xin = seq.astype(np.float64) @ kernel + bias[0]
        z_pre, r_pre = [], []
        for t in range(x.shape[1]):
            hr = h @ rec + bias[1]
            z = xin[:, t, :units] + hr[:, :units]
            r = xin[:, t, units:2 * units] + hr[:, units:2 * units]
            zg, rg = 1.0 / (1.0 + np.exp(-z)), 1.0 / (1.0 + np.exp(-r))
            hh = np.tanh(xin[:, t, 2 * units:] + rg * hr[:, 2 * units:])
            h = zg * h + (1.0 - zg) * hh
            z_pre.append(z)
            r_pre.append(r)
        zs.append(np.stack(z_pre, axis=1))
        rs.append(np.stack(r_pre, axis=1))
    return np.stack(zs), np.stack(rs)


@pytest.mark.data
def test_with_the_switch_on_every_channel_is_about_unit_scale_and_the_gru_gates_stay_unsaturated():
    """Criterion 2, switch on, on 256 seeded windows of the bundled file (TRUNK_INPUT_NORM none, where the map is not
    absorbed): every channel's RMS is at most 5, and fewer than 5% of the Bi-GRU's update and reset pre-activations
    lie beyond |4| at initialisation. The same measurement with the switch off (RSI, MFI, ADX near 50 and above:
    most pre-activations saturated) is in runs/impl_logs/nt-392/scale_measure.*."""
    x = _bundled_windows()
    cfg = Config(INDICATOR_NORMALIZE=True)
    out = _out(cfg, x)
    rms = np.sqrt(np.mean(np.square(out.astype(np.float64)), axis=(0, 1)))
    names = [n for n, _ in _columns(cfg)]
    assert rms.max() <= 5.0, sorted(zip(rms.round(2), names))[-5:]
    z, r = gru_preactivations(out)
    assert np.mean(np.abs(z) > 4.0) < 0.05, np.mean(np.abs(z) > 4.0)
    assert np.mean(np.abs(r) > 4.0) < 0.05, np.mean(np.abs(r) > 4.0)


# ---------------------------------------------------------------------------------------------- the four corners
@pytest.mark.parametrize("corner", sorted(CORNERS))
def test_matrix_and_scan_agree_at_the_corners(corner):
    """The batched matrix EWMA and the per-request scan agree (float32 round-off) at each corner, with a per-window
    period shift."""
    x = _windows(4, 7)
    cfg_m, cfg_s = Config(**CORNERS[corner]), Config(EWMA_IMPL="scan", **CORNERS[corner])
    meta = tf.constant(np.random.default_rng(2).uniform(-1, 1, (4, num_learnable_logits(cfg_m))).astype(np.float32))
    a, b = _out(cfg_m, x, meta), _out(cfg_s, x, meta)
    scale = np.maximum(np.abs(b).max(axis=(0, 1)), 1.0)
    assert (np.abs(a - b).max(axis=(0, 1)) / scale).max() < 2e-4, corner


@pytest.mark.parametrize("corner", ["normalize", "all_on"])
def test_the_normalised_corners_keep_every_channel_about_unit_scale(corner):
    """On ordinary windows and on windows whose first bars neither move nor trade (where the warm-up fill and both
    floors act), the normalised channels stay finite with an RMS of at most 5."""
    from tests.test_indicator_ratio_floor import _batch

    flat = _batch("flat_start", 4)
    flat[:, :6, 4] = 0.0                                 # no volume on the flat bars either
    x = np.concatenate([_windows(8, 3), flat])
    out = _out(Config(**CORNERS[corner]), x)
    assert np.isfinite(out).all()
    rms = np.sqrt(np.mean(np.square(out.astype(np.float64)), axis=(0, 1)))
    assert rms.max() <= 5.0, (corner, rms.max())


@pytest.mark.stability
@pytest.mark.parametrize("corner", sorted(CORNERS))
def test_gradients_stay_finite_and_reach_every_period_at_the_corners(corner):
    """D-031 at each corner: the gradient of a loss on the layer's output is finite for every logit, the meta input
    and the window (ordinary windows and flat, volume-free starts), and every learnable period receives one."""
    from tests.test_indicator_ratio_floor import _batch, _noisy

    flat = _noisy(_batch("flat_start", 4))
    flat[:, :6, 4] = 0.0
    cfg = Config(**CORNERS[corner])
    layer = LearnableIndicators(cfg)
    n = num_learnable_logits(cfg)
    x = tf.Variable(np.concatenate([_windows(4, 5), flat]))
    meta = tf.Variable(np.random.default_rng(5).uniform(-0.5, 0.5, (8, n)).astype(np.float32))
    with tf.GradientTape() as tape:
        out = layer([x, meta])
        loss = tf.reduce_mean(tf.square(out / 100.0))
    logits = layer.get_indicator_trainable_variables()
    grads = tape.gradient(loss, logits + [x, meta])
    assert all(g is not None and np.all(np.isfinite(g.numpy())) for g in grads), corner
    assert sum(abs(float(g)) > 0 for g in grads[:n]) == n, corner
