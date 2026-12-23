"""NT-392: the warm-up fill of the indicator states that start every window from an artificial 0, or from bar 0
alone (``Config.INDICATOR_WARMUP``).

The defect: an EWMA state S_t = sum_{k<=t} a (1 - a)^(t-k) s_k that starts from 0 holds only the observed mass
w_t = 1 - (1 - a)^t of its weight; on a long history the rest sits on the bars before the window. RSI's gains and
losses and ADX/DMI's directional moves are zero-padded at bar 0 (a one-bar move needs the bar before the window), CCI's
mean deviation and Bollinger's variance read a deviation from a mean seeded at bar 0 (0 there), and ADX's DX average
starts from DX 0. So a scale state is too small at the start (CCI after one move is +-1 / (0.015 a), +-1366 at period
40; %B is 0.5 +- 1 / (4 sqrt(a))), and a ratio of two such states has too little data (RSI after one move is 0 or 100).
ATR's EWMA starts from bar 0's range, which then weighs (1 - a)^t, as if it were the whole pre-window history.

``fill`` fills the missing mass with the window's own level: a scale state by S / w_t, a signed pair by its level
split evenly, ATR by the level of bars 0..t with bar 0 weighed as one bar (``indicators/base.py``, "warm-up fill").
The measurement that chose the families and the design: runs/impl_logs/nt-392/ (warmup_tolerance.txt first, then
warmup_reach.*).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import tensorflow as tf

from neural_trade.core.config import STORED_CONFIG_FILL, Config
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.indicators import FamilyContext, Indicators, compute_reference, num_learnable_logits
from neural_trade.indicators.base import observed_mass, seeded_mass, warmup_level, warmup_pair, warmup_seeded
from neural_trade.models.layers import LearnableIndicators
from tests.pre_d073 import PRE_D073

L = 60
#: the families whose states the fill touches (the others start from an observation and keep it, or were measured and
#: left alone: their channels are unchanged)
FILLED = ("rsi", "bb", "cci", "adx", "atr")


def _alpha(period):
    return 2.0 / (period + 1.0)


def _planted(d=0.3, seed=3):
    """One [L, 5] OHLCV window whose first move is known: close 0 -> d, bar 0's range 0.2, bar 1's high 0.05 above and
    low 0.2 below its close; a random walk after that."""
    rng = np.random.default_rng(seed)
    close = np.concatenate([[0.0, d], d + np.cumsum(rng.normal(0.0, 0.15, L - 2))])
    up = np.concatenate([[0.1, 0.05], np.abs(rng.normal(0.0, 0.1, L - 2))])
    down = np.concatenate([[0.1, 0.2], np.abs(rng.normal(0.0, 0.1, L - 2))])
    open_ = np.concatenate([[close[0]], close[:-1]])
    vol = rng.lognormal(0.0, 0.5, L)
    return np.stack([open_, close + up, close - down, close, vol], axis=-1).astype(np.float32)


def _ref(family, w, period, **kw):
    fam = Indicators.get(family)
    periods = {p.name: (period if p.name == "period" else p.default) for p in fam.params}
    chans = compute_reference(fam, w[:, 3], periods,
                              series={"open": w[:, 0], "high": w[:, 1], "low": w[:, 2], "volume": w[:, 4]}, **kw)
    return [np.asarray(c[0], np.float64) for c in chans]


# ---------------------------------------------------------------------------------------------- bar 1, planted
@pytest.mark.parametrize("period", [9.0, 20.0, 40.0])
@pytest.mark.parametrize("d", [0.3, -0.3])
def test_bar_one_after_a_planted_move_off_and_with_the_fill(period, d):
    """Criterion 2's planted window: after one known move, bar 1 reads the closed forms below. Off (the defect,
    pinned): CCI +-1 / (0.015 a), %B 0.5 +- 1 / (4 sqrt(a)), RSI 0 or 100, ATR (1 - a) TR_0 + a TR_1. Fill: CCI
    +-1 / 0.015, %B 0.5 +- 0.25 (the move's own deviation is the filled spread), RSI 50 (1 +- a), DX and ADX a x DX_raw
    (shrunk to 0 by the missing mass), the DI lines 100 ((u + d) / 2 + a (u - d) / 2) / TR_1 with the true range of
    bar 1 alone, ATR ((1 - a) TR_0 + TR_1) / (2 - a). Bar 0 is unchanged."""
    a = _alpha(period)
    w = _planted(d)
    s = np.sign(d)
    off = {f: _ref(f, w, period) for f in FILLED}
    on = {f: _ref(f, w, period, warmup="fill") for f in FILLED}

    # RSI
    assert off["rsi"][0][1] == pytest.approx(100.0 if d > 0 else 0.0, abs=1e-3)
    assert on["rsi"][0][1] == pytest.approx(50.0 * (1.0 + s * a), rel=1e-4)
    # CCI
    assert off["cci"][0][1] == pytest.approx(s / (0.015 * a), rel=1e-3)
    assert on["cci"][0][1] == pytest.approx(s / 0.015, rel=1e-4)
    # Bollinger %B (bb_percent is the fourth channel); the bands' half width is 2 std
    assert off["bb"][3][1] == pytest.approx(0.5 + s / (4.0 * math.sqrt(a)), rel=2e-3)
    assert on["bb"][3][1] == pytest.approx(0.5 + 0.25 * s, rel=1e-3)
    assert on["bb"][1][1] - on["bb"][2][1] == pytest.approx(4.0 * (1.0 - a) * abs(d), rel=1e-3)
    # ADX/DMI: the moves of bar 1, the gate, the true range of bar 1 alone
    h, lo, c = w[:, 1].astype(np.float64), w[:, 2].astype(np.float64), w[:, 3].astype(np.float64)
    udm, ddm = max(h[1] - h[0], 0.0), max(lo[0] - lo[1], 0.0)
    g = 1.0 / (1.0 + math.exp(-10.0 * (udm - ddm)))
    u, dn = udm * g, ddm * (1.0 - g)
    tr1 = max(h[1] - lo[1], abs(h[1] - c[0]), abs(lo[1] - c[0]))
    pdi, ndi, adx = on["adx"]
    assert pdi[1] == pytest.approx(100.0 * ((u + dn) / 2.0 + a * (u - dn) / 2.0) / tr1, rel=1e-4)
    assert ndi[1] == pytest.approx(100.0 * ((u + dn) / 2.0 - a * (u - dn) / 2.0) / tr1, rel=1e-4)
    assert adx[1] == pytest.approx(a * 100.0 * abs(u - dn) / (u + dn), rel=1e-4)
    # ATR: bar 0's range (0.2 here) and bar 1's true range
    tr0 = max(h[0] - lo[0], abs(h[0] - c[0]), abs(lo[0] - c[0]))
    assert tr0 == pytest.approx(0.2, rel=1e-5)
    assert off["atr"][0][1] == pytest.approx((1.0 - a) * tr0 + a * tr1, rel=1e-5)
    assert on["atr"][0][1] == pytest.approx(((1.0 - a) * tr0 + tr1) / (2.0 - a), rel=1e-5)
    # bar 0: every channel keeps today's value there
    for f in FILLED:
        for x_off, x_on in zip(off[f], on[f]):
            assert x_on[0] == x_off[0], (f, x_on[0], x_off[0])


def test_the_fill_leaves_the_states_that_start_from_an_observation_alone():
    """MA, MACD, VWAP and the soft-extremum families start from an observed value (a price level, a rolling window)
    and keep it; Keltner's ATR, MFI and OBV were measured and left alone (no reach fell): the fill does not touch
    them, bit for bit."""
    w = _planted()
    for name in Indicators.list_names():
        if name in FILLED:
            continue
        fam = Indicators.get(name)
        periods = {p.name: p.default for p in fam.params}
        series = {"open": w[:, 0], "high": w[:, 1], "low": w[:, 2], "volume": w[:, 4]}
        off = compute_reference(fam, w[:, 3], periods, series=series)
        on = compute_reference(fam, w[:, 3], periods, series=series, warmup="fill")
        for x_off, x_on in zip(off, on):
            assert np.array_equal(x_off, x_on), name


# ---------------------------------------------------------------------------------------------- the maths
def test_the_observed_mass_and_the_two_fills():
    """w_t = 1 - (1 - a)^t with bar 0 at 1; a level fill divides by it; a pair fill keeps the difference, makes the
    total the level, and keeps both non-negative."""
    a = 0.2
    like = tf.zeros([1, 6])
    w = observed_mass(tf.constant(a), like).numpy()[0]
    np.testing.assert_allclose(w, [1.0] + [1.0 - (1.0 - a) ** t for t in range(1, 6)], rtol=1e-6)
    per_window = observed_mass(tf.constant([0.2, 0.5]), tf.zeros([2, 6])).numpy()
    np.testing.assert_allclose(per_window[1], [1.0] + [1.0 - 0.5 ** t for t in range(1, 6)], rtol=1e-6)
    rng = np.random.default_rng(0)
    x = tf.constant(rng.uniform(0, 1, (3, 6)).astype(np.float32))
    y = tf.constant(rng.uniform(0, 1, (3, 6)).astype(np.float32))
    mass = observed_mass(tf.constant(a), x)
    np.testing.assert_allclose(warmup_level(x, mass).numpy(), x.numpy() / w, rtol=1e-6)
    xp, yp = (t.numpy() for t in warmup_pair(x, y, mass))
    np.testing.assert_allclose(xp - yp, x.numpy() - y.numpy(), atol=1e-6)
    np.testing.assert_allclose(xp + yp, (x.numpy() + y.numpy()) / w, rtol=1e-6)
    assert (xp >= x.numpy() - 1e-7).all() and (yp >= y.numpy() - 1e-7).all()
    # the matrix EWMA's clamp: a period so long that alpha rounds below 1e-6 still gives a finite, positive mass
    tiny = observed_mass(tf.constant(1e-9), tf.zeros([1, 60])).numpy()[0]
    assert np.isfinite(tiny).all() and (tiny > 0).all()


def test_the_seeded_fill_is_the_weighted_mean_of_the_observed_values():
    """ATR's fill: bar 0 weighs a (1 - a)^t (one observation) instead of (1 - a)^t, and the total is divided by
    m_t = 1 - (1 - a)^(t + 1); from the EWMA of the series with bar 0 zeroed, so no term cancels. It equals the
    seeded EWMA's form (S_t - (1 - a)^(t + 1) x_0) / m_t, lies between the observed values' min and max, keeps bar 0
    exactly, and moves by at most max |dx| when the values move by dx."""
    a = 0.25
    t = np.arange(8)
    c, m = (v.numpy()[0] for v in seeded_mass(tf.constant(a), tf.zeros([1, 8])))
    np.testing.assert_allclose(c, [1.0] + [a * (1 - a) ** k for k in t[1:]], rtol=1e-6)
    np.testing.assert_allclose(m, [1.0] + [1 - (1 - a) ** (k + 1) for k in t[1:]], rtol=1e-6)
    rng = np.random.default_rng(6)
    x = rng.uniform(0.1, 2.0, (5, 8))

    def ewma(v):
        out = np.empty_like(v)
        out[:, 0] = v[:, 0]
        for k in range(1, v.shape[1]):
            out[:, k] = a * v[:, k] + (1 - a) * out[:, k - 1]
        return out

    weights = seeded_mass(tf.constant(a), tf.zeros([1, 8]))

    def fill(v):
        z = v.copy()
        z[:, 0] = 0.0
        return warmup_seeded(tf.constant(ewma(z), tf.float32), tf.constant(v[:, :1], tf.float32), weights).numpy()

    got = fill(x)
    seeded = ewma(x)
    m_formula = 1 - (1 - a) ** (t + 1)
    want = (seeded - (1 - a) ** (t + 1) * x[:, :1]) / m_formula
    np.testing.assert_allclose(got, want, rtol=1e-5)
    np.testing.assert_array_equal(got[:, 0], x[:, 0].astype(np.float32))
    run_min, run_max = np.minimum.accumulate(x, axis=1), np.maximum.accumulate(x, axis=1)
    assert (got >= run_min - 1e-6).all() and (got <= run_max + 1e-6).all()
    dx = rng.uniform(-1e-3, 1e-3, x.shape)
    assert np.abs(fill(x + dx) - got).max() <= 1e-3 + 1e-6
    # a period at the matrix EWMA's clamp: finite, and bar t's value still a mean of the observed values
    tiny_c, tiny_m = (v.numpy()[0] for v in seeded_mass(tf.constant(1e-9), tf.zeros([1, 60])))
    assert np.isfinite(tiny_c).all() and np.isfinite(tiny_m).all() and (tiny_m > 0).all()


def test_the_pair_fill_is_the_long_history_level_in_expectation_for_independent_moves():
    """Why the level is the right fill for RSI's and ADX's states: for independent moves the long-history state's
    expectation at every bar is the moves' mean, and the filled window state's is too (the missing mass is filled by
    an unbiased estimate), while the unfilled state's is w_t times it."""
    rng = np.random.default_rng(1)
    n, h = 4000, 300
    moves = rng.normal(0.0, 1.0, (n, h + L))
    gains = np.maximum(moves, 0.0)
    a = _alpha(14.0)

    def ewma(x):
        out = np.empty_like(x)
        out[:, 0] = x[:, 0]
        for t in range(1, x.shape[1]):
            out[:, t] = a * x[:, t] + (1 - a) * out[:, t - 1]
        return out

    long_g = ewma(gains)[:, -L:]
    win = gains[:, -L:].copy()
    win[:, 0] = 0.0                       # the window's first move needs the bar before it: zero-padded
    win_g = ewma(win)
    losses = np.maximum(-moves[:, -L:], 0.0)
    losses[:, 0] = 0.0
    win_l = ewma(losses)
    mass = observed_mass(tf.constant(a, tf.float32), tf.zeros([1, L]))
    g_fill, _ = (t.numpy() for t in warmup_pair(tf.constant(win_g, tf.float32), tf.constant(win_l, tf.float32), mass))
    target = long_g.mean(axis=0)[1:]
    np.testing.assert_allclose(g_fill.mean(axis=0)[1:], target, rtol=0.05)
    w = mass.numpy()[0][1:]
    np.testing.assert_allclose(win_g.mean(axis=0)[1:], w * target, rtol=0.05)
    assert win_g.mean(axis=0)[1] < 0.2 * target[0]


def test_the_fill_keeps_every_di_line_and_ratio_in_its_range():
    """A filled directional move is at most the filled true range (a bar's +DM and -DM are each at most its true
    range, and both are smoothed over the same bars 1..t), so +DI and -DI stay in [0, 100]; RSI, DX and ADX too, with
    and without the ratio floor; on windows whose first bar has almost no range (where filling the moves alone, against
    a true range seeded at bar 0, would read DI far above 100)."""
    rng = np.random.default_rng(4)
    for seed in range(20):
        w = _planted(float(rng.normal(0.0, 0.3)), seed)
        w[0, 1] = w[0, 3] + 1e-5                      # bar 0: high and low within 1e-5 of its close
        w[0, 2] = w[0, 3] - 1e-5
        for floor in (None, 1e-4):
            for period in (7.0, 14.0, 28.0):
                pdi, ndi, adx = _ref("adx", w, period, warmup="fill", ratio_floor=floor)
                rsi, = _ref("rsi", w, period, warmup="fill", ratio_floor=floor)
                for name, x in (("pdi", pdi), ("ndi", ndi), ("adx", adx), ("rsi", rsi)):
                    assert x.min() >= -1e-4 and x.max() <= 100.0 + 1e-3, (seed, floor, period, name, x.min(), x.max())


# ---------------------------------------------------------------------------------------------- the layer
def _layer(**kw):
    cfg = Config(**kw)
    return cfg, LearnableIndicators(cfg), num_learnable_logits(cfg)


def _run(layer, n_logits, x, meta=None):
    meta = tf.zeros([x.shape[0], n_logits]) if meta is None else meta
    return layer([tf.constant(x), meta]).numpy()


def test_matrix_and_scan_agree_with_the_fill_on():
    """The batched matrix EWMA and the per-request scan give the same filled channels (float32 round-off), with a
    per-window period shift (the layer's meta adjustment)."""
    x = np.stack([_planted(d, s) for s, d in enumerate((0.3, -0.2, 0.05, 0.4))])
    _, mat, n_logits = _layer(INDICATOR_WARMUP="fill")
    _, scan, _ = _layer(INDICATOR_WARMUP="fill", EWMA_IMPL="scan")
    meta = tf.constant(np.random.default_rng(2).uniform(-1, 1, (4, n_logits)).astype(np.float32))
    a, b = _run(mat, n_logits, x, meta), _run(scan, n_logits, x, meta)
    scale = np.maximum(np.abs(b).max(axis=(0, 1)), 1.0)
    assert (np.abs(a - b).max(axis=(0, 1)) / scale).max() < 2e-4


@pytest.mark.stability
def test_the_fill_keeps_gradients_finite_and_reaching_every_learnable_period():
    """D-031 (every indicator stays learnable): with the fill on, alone and with the ratio floor, the gradient of a
    loss on the layer's output is finite for every logit, the meta input and the window, and every learnable period
    receives one; on ordinary windows and on windows whose first bars do not move (where every filled state is 0)."""
    from tests.test_indicator_ratio_floor import _batch, _noisy

    x0 = np.concatenate([np.stack([_planted(d, s) for s, d in enumerate((0.3, -0.2, 0.05, 0.4))]),
                         _noisy(_batch("flat_start", 4))])
    for kw in ({"INDICATOR_WARMUP": "fill"}, {"INDICATOR_WARMUP": "fill", "INDICATOR_RATIO_FLOOR": 1e-4}):
        _, layer, n_logits = _layer(**kw)
        x = tf.Variable(x0)
        meta = tf.Variable(np.random.default_rng(5).uniform(-0.5, 0.5, (8, n_logits)).astype(np.float32))
        with tf.GradientTape() as tape:
            out = layer([x, meta])
            loss = tf.reduce_mean(tf.square(out / 100.0))
        logits = layer.get_indicator_trainable_variables()
        assert len(logits) == n_logits
        grads = tape.gradient(loss, logits + [x, meta])
        assert all(g is not None and np.all(np.isfinite(g.numpy())) for g in grads), kw
        assert sum(abs(float(g)) > 0 for g in grads[:n_logits]) == n_logits, kw


# ---------------------------------------------------------------------------------------------- the plumbing
def test_the_config_field_is_off_by_default_and_names_its_modes():
    """Default 'off' (today's graph); 'fill' in any case is accepted; anything else is refused; no STORED_CONFIG_FILL
    row (the default did not change, so a stored config without the key reads as off, NT-323's rule)."""
    assert Config().INDICATOR_WARMUP == "off"
    assert "INDICATOR_WARMUP" not in STORED_CONFIG_FILL
    assert Config.from_stored_dict({}).INDICATOR_WARMUP == "off"
    Config(INDICATOR_WARMUP="fill").validate()
    Config(INDICATOR_WARMUP="FILL").validate()
    with pytest.raises(InvalidConfigurationError, match="INDICATOR_WARMUP"):
        Config(INDICATOR_WARMUP="burn_in").validate()


def test_the_layer_reads_the_switch_once_and_hands_it_to_the_families():
    x = tf.zeros([2, L, 5])
    _, off, _ = _layer()
    _, on, _ = _layer(INDICATOR_WARMUP="Fill")
    assert off._context(x).warmup_fill is False
    assert on._context(x).warmup_fill is True
    cfg = Config()
    built = LearnableIndicators(cfg)
    cfg.override(INDICATOR_WARMUP="fill")            # Config.override mutates in place: a built layer keeps its value
    assert built._context(x).warmup_fill is False
    close_only = LearnableIndicators(Config(INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, INDICATOR_WARMUP="fill",
                                            **PRE_D073))
    assert close_only._context(tf.zeros([2, L])).warmup_fill is True
    with pytest.raises(ValueError, match="INDICATOR_WARMUP"):
        LearnableIndicators(Config(INDICATOR_WARMUP="sometimes"))


def test_family_context_warmup_values():
    c = tf.zeros([1, 3])
    assert FamilyContext(c).warmup_fill is False
    assert FamilyContext(c, warmup="off").warmup_fill is False
    assert FamilyContext(c, warmup=" FILL ").warmup_fill is True
    with pytest.raises(ValueError, match="warmup"):
        FamilyContext(c, warmup="burn_in")
    tr = FamilyContext(c, high=tf.constant([[2.0, 3.0, 2.5]]), low=tf.constant([[1.0, 2.0, 1.0]]))
    np.testing.assert_array_equal(tr.true_range.numpy(), [[2.0, 3.0, 2.5]])        # the closes are all 0
    np.testing.assert_array_equal(tr.true_range_moves.numpy(), [[0.0, 3.0, 2.5]])
