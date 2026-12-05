"""NT-369: the ratio floor of the scale-free indicator channels (``Config.INDICATOR_RATIO_FLOOR``).

The defect (qa-deep on NT-107): RSI (G / (G + L)), CCI ((tp - mean) / mean deviation), ADX/DMI (DX = |+DI - -DI| /
(+DI + -DI), DI = DM / TR) and the Stochastic / Williams %R ((close - low) / range) divide one move statistic by
another; on a flat stretch both are exactly 0 and only an absolute 1e-8 guarded the division, so 1e-6 input noise
swung RSI by 98 points and CCI by about 100 (channels 15 and 71 of the default layer). The EWMA states start at 0 in
every window, so a window whose first bars do not move sits exactly there.

These tests plant flat stretches in an OHLCV window in the model input's units (a random walk of about 0.15
target-scaler units per bar) and add noise bounded by 1e-6, uniform on [-1e-6, 1e-6], to the OHLC channels:

* floor off (the default): the defect, pinned (the planted stretch triggers it);
* floor on (1e-4, the value NT-369 measured): over 200 noise draws per window each channel stays within the bound
  derived for bounded noise (``neural_trade.indicators.base``, "ratio floor"); the flat values are kept (bit for bit
  at input level 0, within float32 rounding divided by the floor elsewhere); a window whose statistics never fall
  below the floor is unchanged bit for bit; below the floor each ratio shrinks linearly to its flat value; and the
  gradients stay finite and reach every learnable period.

Gaussian noise has no fixed bound to test: its largest draw grows with the number of values perturbed (qa-deep on
NT-369: over 200 seeds of N(0, (1e-6)^2) on these plants the Stochastic reached 4.72 points).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import tensorflow as tf

from neural_trade.core.config import STORED_CONFIG_FILL, Config
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.indicators import (FamilyContext, Indicators, compute_reference, indicator_instances,
                                     num_learnable_logits)
from neural_trade.indicators.base import ratio_slack
from neural_trade.models.layers import LearnableIndicators
from tests.pre_d073 import PRE_D073

L = 60
FLOOR = 1e-4
NOISE = 1e-6              # the noise bound eps0: every OHLC value moves by at most this much
DRAWS = 200               # noise draws per planted window in the bound test
#: the stated bounds (NT-369 criterion 2), Lipschitz for noise bounded by eps0 (``indicators/base.py``, "ratio floor"):
#: where the floor binds on a flat stretch, RSI, DI, DX/ADX, %K, %D and %R move by at most 100 * 2 eps0 / F points and
#: CCI by 2 eps0 / (0.015 F); near the floor's edge %K, %R, DI and DX by at most 100 * 4 eps0 / F (numerator and
#: denominator both move), RSI still by 100 * 2 eps0 / F. Measured (runs/impl_logs/nt-369/bounded_noise.log, 200 draws x 8
#: windows): %K, %D, %R <= 1.90, RSI <= 0.81, DI <= 0.48, ADX <= 0.25, CCI <= 0.99; floor off: up to 147.
BOUND_BIND = 100.0 * 2.0 * NOISE / FLOOR      # 2 points
BOUND_EDGE = 100.0 * 4.0 * NOISE / FLOOR      # 4 points
BOUND_CCI = 2.0 * NOISE / (0.015 * FLOOR)     # 1.33 points
#: the guarded families (their channels) and those that never divide one price statistic by another
GUARDED = ("rsi", "cci", "adx", "stoch", "willr")
PLANTS = {
    "flat_start": ((0, 6),),        # the first six bars do not move (the reference data's case: 1.9 % of one-bar
                                     # close moves are exactly 0, and the EWMA states start at 0)
    "flat_middle": ((20, L),),      # every bar from 20 on: the statistics decay geometrically below the floor
    "flat_window": ((0, L),),       # nothing moves at all
}


def _window(seed: int, flat=()):
    """One [L, 5] OHLCV window (open, high, low, close, volume) in target-scaler-like units; the bars of each
    ``flat`` range [a, b) neither move nor have a range (open = high = low = close = the previous close)."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.15, L)
    steps[0] = 0.0
    up = np.abs(rng.normal(0.0, 0.1, L))
    down = np.abs(rng.normal(0.0, 0.1, L))
    volume = rng.lognormal(0.0, 0.5, L)
    for a, b in flat:
        steps[a:b] = 0.0
        up[a:b] = 0.0
        down[a:b] = 0.0
    close = np.cumsum(steps)
    open_ = np.concatenate([[close[0]], close[:-1]])
    return np.stack([open_, close + up, close - down, close, volume], axis=-1).astype(np.float32)


def _batch(plant: str, n: int = 8):
    return np.stack([_window(100 + s, PLANTS[plant]) for s in range(n)])


def _noisy(x, seed=1):
    """``x`` with bounded noise, uniform on [-NOISE, NOISE], added to its OHLC channels."""
    out = x.copy()
    out[..., :4] += np.random.default_rng(seed).uniform(-NOISE, NOISE, out[..., :4].shape).astype(np.float32)
    return out


def _channel_names(cfg):
    names = []
    for name, insts in indicator_instances(cfg).items():
        fam = Indicators.get(name)
        names += [f"{name}[{i}].{ch.name}" for i in range(len(insts)) for ch in fam.channels]
    return names + ["close_raw"]


def _layer(floor: float):
    """The default configuration's layer (OHLCV input, all 14 families, D-047) with the floor set."""
    cfg = Config(INDICATOR_RATIO_FLOOR=floor)
    return cfg, LearnableIndicators(cfg), num_learnable_logits(cfg)


def _run(layer, n_logits, x):
    return layer([tf.constant(x), tf.zeros([x.shape[0], n_logits])]).numpy()


def _responses(floor: float, plant: str):
    cfg, layer, n_logits = _layer(floor)
    x = _batch(plant)
    diff = np.abs(_run(layer, n_logits, x) - _run(layer, n_logits, _noisy(x))).max(axis=(0, 1))
    return dict(zip(_channel_names(cfg), diff.tolist()))


# ---------------------------------------------------------------------------------------------- the defect
def test_the_defect_off_a_flat_start_lets_sub_tick_noise_swing_rsi_cci_and_adx():
    """Floor off (the default): on a window whose first bars do not move, 1e-6 noise swings RSI and ADX by tens of
    points and CCI by more than its textbook scale - the cause NT-369 names: G = L = 0, the mean deviation 0 and
    +DM = -DM = 0, guarded only by an absolute 1e-8."""
    assert Config().INDICATOR_RATIO_FLOOR == 0.0
    resp = _responses(0.0, "flat_start")
    worst = {fam: max(v for k, v in resp.items() if k.startswith(fam + "[")) for fam in ("rsi", "cci", "adx")}
    assert worst["rsi"] > 50.0, worst
    assert worst["cci"] > 10.0, worst
    assert worst["adx"] > 10.0, worst


# ---------------------------------------------------------------------------------------------- the floor
def _bounded_responses(plant: str, windows: int = 4, draws: int = DRAWS):
    """{family.channel: the largest change} of the floored layer under ``draws`` bounded-noise draws per window of the
    plant (one batch, so the 200 draws cost a few layer calls)."""
    cfg, layer, n_logits = _layer(FLOOR)
    x = _batch(plant, windows)
    base = _run(layer, n_logits, x)
    rep = np.repeat(x, draws, axis=0)                                   # window-major: [windows * draws, L, 5]
    rep[..., :4] += np.random.default_rng(11).uniform(-NOISE, NOISE, rep[..., :4].shape).astype(np.float32)
    got = np.concatenate([_run(layer, n_logits, rep[i:i + 400]) for i in range(0, len(rep), 400)])
    diff = np.abs(got.reshape(windows, draws, *base.shape[1:]) - base[:, None]).max(axis=(0, 1, 2))
    out = {}
    for name, v in zip(_channel_names(cfg), diff.tolist()):
        key = name.split("[")[0] + "." + name.split(".")[-1]
        out[key] = max(out.get(key, 0.0), v)
    return out


@pytest.mark.parametrize("plant", sorted(PLANTS))
def test_the_floor_bounds_every_channels_response_to_bounded_noise(plant):
    """Criterion 2: with the floor on, over 200 draws of noise bounded by 1e-6 per window, every floored channel stays
    within its derived bound. On the flat window every statistic is below the floor (BOUND_BIND, CCI BOUND_CCI); the
    other plants also hold cells just above the floor's edge (BOUND_EDGE for %K, %R, DI and DX; RSI keeps BOUND_BIND;
    CCI keeps its own textbook sensitivity there, so BOUND_EDGE is only a regression check for it). The channels that
    are not ratios move by about the noise itself."""
    resp = _bounded_responses(plant)
    tight = plant == "flat_window"
    limits = {"rsi.rsi": BOUND_BIND, "cci.cci": BOUND_CCI if tight else BOUND_EDGE}
    for key in ("stoch.stoch_k", "stoch.stoch_d", "willr.willr", "adx.plus_di", "adx.minus_di", "adx.adx"):
        limits[key] = BOUND_BIND if tight else BOUND_EDGE
    for key, limit in limits.items():    # the bounds are exact in real arithmetic; 1e-5 for float32 rounding
        assert resp[key] <= limit * (1.0 + 1e-5), (plant, key, resp[key], limit)
    for key, v in resp.items():          # MFI's soft gate: at most 100 x 2.5 x 2 eps0 = 5e-4
        if key.split(".")[0] not in GUARDED and key.split(".")[0] != "bb":
            assert v < 1e-3, (key, v)


@pytest.mark.parametrize("level", [0.0, -1.9, 3.7])
def test_the_floor_keeps_the_flat_values(level):
    """On a window where nothing moves, at input level 0 the floor changes no value, bit for bit: RSI 0, CCI 0, DX 0,
    %K 50, %R -50 as today. At a non-zero level float32 rounds the soft extrema and the typical price's mean by about
    one step of the level, which the floor divides by F: %K, %D and %R stay within 2 such steps x 100 / F of their
    flat values (one step is measured: 0.12 points at 1.9, 0.24 at 3.7), CCI within 4 steps / (0.015 F); RSI, DI and
    ADX stay exactly 0. Today's form reads exactly 50 there (its relative range test), but CCI up to 43, because its
    1e-8 guard divides the same rounding."""
    cfg, layer_off, n_logits = _layer(0.0)
    _, layer_on, _ = _layer(FLOOR)
    x = _batch("flat_window")
    x[..., :4] = np.float32(level)
    off, on = _run(layer_off, n_logits, x), _run(layer_on, n_logits, x)
    names = _channel_names(cfg)

    def dev(out, suffix, flat):
        return float(np.abs(out[..., [k for k, n in enumerate(names) if n.endswith("." + suffix)]] - flat).max())

    if level == 0.0:
        assert np.array_equal(off, on)
    step = float(np.spacing(np.float32(abs(level)))) if level else 0.0
    ewma = 1e-5                                   # %D is an EWMA of the 50s: float32 rounds it by about 4e-6
    for suffix, flat, tol in (("stoch_k", 50.0, 2 * 100 * step / FLOOR), ("stoch_d", 50.0, 2 * 100 * step / FLOOR + ewma),
                              ("willr", -50.0, 2 * 100 * step / FLOOR), ("cci", 0.0, 4 * step / (0.015 * FLOOR)),
                              ("rsi", 0.0, 0.0), ("adx", 0.0, 0.0), ("plus_di", 0.0, 0.0), ("minus_di", 0.0, 0.0)):
        assert dev(on, suffix, flat) <= tol, (level, suffix, dev(on, suffix, flat), tol)
    if level:
        assert dev(off, "cci", 0.0) > 1.0                                # today's flat CCI at a non-zero level


def test_the_floor_changes_nothing_where_no_statistic_is_below_it():
    """Criterion 3's mechanism: where every guarded statistic is at least the floor, the added slack is exactly 0 and
    the output is bit for bit today's (a zig-zag whose every one-bar move is 0.6 units: no statistic below 1e-4 after
    bar 0, where every guarded numerator is 0)."""
    leg = np.concatenate([np.full(21, 0.6), np.full(13, -0.6)])
    close = np.cumsum(np.tile(leg, 2)[:L]) - 0.6
    open_ = np.concatenate([[close[0]], close[:-1]])
    vol = 1.0 + 0.8 * np.sin(np.arange(L) / 7.0) ** 2
    x = np.stack([open_, close + 0.12, close - 0.12, close, vol], axis=-1)[None].astype(np.float32)
    x = np.concatenate([x, x * np.float32(1.5)])                    # two scales of the same shape
    _, layer_off, n_logits = _layer(0.0)
    _, layer_on, _ = _layer(FLOOR)
    assert np.array_equal(_run(layer_off, n_logits, x), _run(layer_on, n_logits, x))


FLAT_VALUE = {"rsi": (0.0,), "cci": (0.0,), "adx": (0.0, 0.0, 0.0), "stoch": (50.0, 50.0), "willr": (-50.0,)}


def _reference(family, w, floor):
    fam = Indicators.get(family)
    chans = compute_reference(fam, w[:, 3], {p.name: p.default for p in fam.params},
                              series={"open": w[:, 0], "high": w[:, 1], "low": w[:, 2], "volume": w[:, 4]},
                              ratio_floor=floor)
    return np.stack([c[0] for c in chans]) - np.asarray(FLAT_VALUE[family])[:, None]


@pytest.mark.parametrize("family", GUARDED)
def test_below_the_floor_each_ratio_shrinks_linearly_to_its_flat_value(family):
    """The mechanism the floor claims: when every move of the window is far below F (the planted window's moves times
    1e-5, about 1.5e-6 units), a floored channel's distance from its flat value is proportional to the moves (doubling
    them doubles it: the denominator is held at F). Today's form is scale-free instead: once the moves are above its
    absolute 1e-8 (times 1e-3 here: CCI's 1e-8 sits beside 0.015 x the mean deviation), doubling them keeps the
    ratio - which is why a sub-tick move reads like a real one."""
    base = _window(7, PLANTS["flat_start"])
    ratios = {}
    for floor, scales in ((FLOOR, (1e-5, 2e-5)), (None, (1e-3, 2e-3))):
        dev = []
        for scale in scales:
            w = base.copy()
            w[:, :4] *= np.float32(scale)
            dev.append(_reference(family, w, floor))
        sel = np.abs(dev[0]) > 1e-3 * np.abs(dev[0]).max()
        ratios[floor] = dev[1][sel] / dev[0][sel]
    np.testing.assert_allclose(ratios[FLOOR], 2.0, rtol=2e-2)
    assert np.median(np.abs(ratios[None])) < 1.2, (family, np.median(ratios[None]))


@pytest.mark.stability
def test_the_floor_keeps_gradients_finite_and_reaching_every_learnable_period():
    """D-031 (every indicator stays learnable): with the floor on, on noisy flat-start windows, the gradient of a
    loss on the layer's output is finite for every logit and the input, and every learnable period receives one."""
    cfg, layer, n_logits = _layer(FLOOR)
    x = tf.Variable(_noisy(np.concatenate([_batch("flat_start", 4), _batch("flat_middle", 4)])))
    meta = tf.Variable(np.random.default_rng(5).uniform(-0.5, 0.5, (8, n_logits)).astype(np.float32))
    with tf.GradientTape() as tape:
        out = layer([x, meta])
        loss = tf.reduce_mean(tf.square(out / 100.0))
    logits = layer.get_indicator_trainable_variables()
    assert len(logits) == n_logits
    grads = tape.gradient(loss, logits + [x, meta])
    assert all(g is not None and np.all(np.isfinite(g.numpy())) for g in grads)
    assert sum(abs(float(g)) > 0 for g in grads[:n_logits]) == n_logits


# ---------------------------------------------------------------------------------------------- the plumbing
def test_the_config_field_is_off_by_default_bounded_and_needs_no_stored_fill_row():
    """Default 0 (off, today's graph); a negative or a nonsensical floor is refused; no STORED_CONFIG_FILL row: the
    default did not change, so a stored config without the key reads as off (NT-323's rule)."""
    assert Config().INDICATOR_RATIO_FLOOR == 0.0
    assert "INDICATOR_RATIO_FLOOR" not in STORED_CONFIG_FILL
    assert Config.from_stored_dict({}).INDICATOR_RATIO_FLOOR == 0.0
    Config(INDICATOR_RATIO_FLOOR=FLOOR).validate()
    for bad in (-1e-4, 0.5, math.nan):
        with pytest.raises(InvalidConfigurationError, match="INDICATOR_RATIO_FLOOR"):
            Config(INDICATOR_RATIO_FLOOR=bad).validate()


def test_the_layer_hands_the_configured_floor_to_the_families():
    _, off, _ = _layer(0.0)
    _, on, _ = _layer(FLOOR)
    x = tf.zeros([2, L, 5])
    assert off._context(x).ratio_floor is None
    assert on._context(x).ratio_floor == pytest.approx(FLOOR)
    # read once, when the layer is made: Config.override mutates the object in place, which must not reach a layer
    # that already exists (the same rule as INDICATOR_BOUND_APPLIED and ADAPTIVE_INDICATORS)
    cfg = Config()
    built = LearnableIndicators(cfg)
    cfg.override(INDICATOR_RATIO_FLOOR=FLOOR)
    assert built._context(x).ratio_floor is None
    close_only = LearnableIndicators(Config(INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, INDICATOR_RATIO_FLOOR=FLOOR,
                                            **PRE_D073))
    assert close_only._context(tf.zeros([2, L])).ratio_floor == pytest.approx(FLOOR)


def _layer_columns(cfg):
    """{family instance channel name: column} of the layer's output, e.g. ``"cci[2].cci": 71``."""
    return {name: k for k, name in enumerate(_channel_names(cfg))}


def test_the_discovered_indicators_maths_honours_the_floor_like_the_layer():
    """The view's own copies of the maths (``indicator_lines`` for RSI, ``family_lines`` for the OHLCV families) give
    the layer's floored channels on the same window in input units (price unit 1), and differ from them without the
    floor on the binding cells."""
    from neural_trade.core.indicator_periods import configured_periods
    from neural_trade.visualization import discovered_indicators as DI

    cfg, layer, n_logits = _layer(FLOOR)
    x = _noisy(_batch("flat_start", 1))
    out = _run(layer, n_logits, x)[0]
    col = _layer_columns(cfg)
    periods = configured_periods(cfg)
    close = x[0, :, 3].astype(np.float64)
    view = DI.layer_channels(close, periods, ratio_floor=FLOOR)
    for i in range(3):
        np.testing.assert_allclose(view[:, col[f"rsi[{i}].rsi"]], out[:, col[f"rsi[{i}].rsi"]], rtol=1e-4, atol=2e-3)
    unfloored = DI.indicator_lines(close, periods)["rsi_0"]["rsi"]
    assert np.abs(unfloored - out[:, col["rsi[0].rsi"]]).max() > 10.0
    lines = DI.family_lines(x[0], periods, cfg)
    for fam, ch in (("cci", "cci"), ("adx", "adx"), ("adx", "plus_di"), ("stoch", "stoch_k"), ("willr", "willr")):
        for i in range(3):
            np.testing.assert_allclose(lines[f"{fam}_{i}"][ch], out[:, col[f"{fam}[{i}].{ch}"]], rtol=1e-3, atol=2e-2)
    unfloored = DI.family_lines(x[0], periods, cfg, price_unit=None)
    assert np.abs(unfloored["cci_0"]["cci"] - out[:, col["cci[0].cci"]]).max() > 1.0


def test_the_view_places_the_floor_in_the_raw_windows_price_units(tmp_path):
    """The drawn windows are raw prices. The floor goes in at F x one model-input unit: the target scale (from
    ``target_scale`` or the run's ``artifacts/meta.json``), or with window_sigma the window's own scale u; the ratios
    of a raw window then match the input-unit window's, and do not with the floor left in input units."""
    from neural_trade.core.indicator_periods import configured_periods
    from neural_trade.data.scaling import window_sigma_dollars
    from neural_trade.visualization import discovered_indicators as DI

    cfg = Config(INDICATOR_RATIO_FLOOR=FLOOR)
    s = 250.0
    x = _noisy(_batch("flat_start", 1))[0]
    raw = x.copy()
    raw[:, :4] = (x[:, :4].astype(np.float64) * s).astype(np.float32)
    periods = configured_periods(cfg)
    ref = DI.family_lines(x, periods, cfg)
    scaled = DI.family_lines(raw, periods, cfg, price_unit=s)
    wrong = DI.family_lines(raw, periods, cfg, price_unit=1.0)
    # the scale-free ratios (ADX is not: its soft gate's sharpness is in input units, so on a raw window it differs
    # from the model's channel with or without a floor). The 1e-8 guards stay absolute, so they weigh 1/250 as much
    # on the raw window: about 0.7 % on a floored CCI
    for fam, ch in (("cci", "cci"), ("stoch", "stoch_k"), ("willr", "willr")):
        np.testing.assert_allclose(scaled[f"{fam}_0"][ch], ref[f"{fam}_0"][ch], rtol=1e-2, atol=2e-2)
    assert np.abs(wrong["cci_0"]["cci"] - ref["cci_0"]["cci"]).max() > 1.0

    # where the unit comes from
    assert DI.input_price_unit(Config(), x[:, 3]) == (None, None)
    assert DI.input_price_unit(cfg, raw[:, 3], target_scale=s) == (s, None)
    unit, note = DI.input_price_unit(cfg, raw[:, 3])
    assert unit is None and "ratio floor 0.0001 not drawn" in note
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "metrics.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "artifacts" / "meta.json").write_text(
        '{"normalizer": {"kind": "window_relative", "scale": 123.0}}', encoding="utf-8")
    assert DI.input_price_unit(cfg, raw[:, 3], metrics=tmp_path / "metrics.jsonl") == (123.0, None)
    (tmp_path / "artifacts" / "meta.json").write_text(
        '{"normalizer": {"kind": "window_sigma", "scale": 123.0}}', encoding="utf-8")
    sigma = Config(INDICATOR_RATIO_FLOOR=FLOOR, WINDOW_NORMALIZER="window_sigma")
    want, _ = window_sigma_dollars(raw[None, :, 3].astype(np.float64), float(np.mean(sigma.HORIZON_STEPS)),
                                   sigma.WINDOW_SIGMA_FLOOR * 123.0)
    unit, note = DI.input_price_unit(sigma, raw[:, 3], metrics=tmp_path / "metrics.jsonl")
    assert note is None and unit == pytest.approx(float(want[0]))


def test_family_context_floor_values():
    c = tf.zeros([1, 3])
    assert FamilyContext(c).ratio_floor is None
    assert FamilyContext(c, ratio_floor=0.0).ratio_floor is None
    assert FamilyContext(c, ratio_floor=FLOOR).ratio_floor == FLOOR
    for bad in (-1e-4, math.inf, math.nan):
        with pytest.raises(ValueError):
            FamilyContext(c, ratio_floor=bad)
    assert ratio_slack(None, c) is None
    np.testing.assert_array_equal(ratio_slack(FLOOR, tf.constant([0.0, FLOOR, 1.0])).numpy(),
                                  np.float32([FLOOR, 0.0, 0.0]))
