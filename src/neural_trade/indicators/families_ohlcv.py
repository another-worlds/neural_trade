"""The ten OHLCV indicator families (NT-047, D-031): range / volatility (ATR, Stochastic,
Williams %R, Keltner), volume (OBV, VWAP, MFI) and trend strength / channels (ADX/DMI, CCI,
Donchian).

Every family is fully learnable (owner, D-031): its periods are trainable logits like the
NT-046 four. Where the textbook form is not differentiable, a smooth version replaces it:

* rolling max / min -> the smooth rolling extremum of ``base`` (a Boltzmann-weighted
  average over an exact fractional rolling window, its sharpness relative to the window's
  own range, so scale- and level-invariant; differentiable in the period through the
  window-edge weight; window mode now, the decayed series forms come after A/B-1, D-037),
  used by Stochastic, Williams %R and Donchian (%K and %R clipped to their textbook
  ranges);
* sign branches (OBV's sign(dClose), MFI's up/down split, ADX's +DM/-DM selection) ->
  ``tanh`` / ``sigmoid`` gates at ``SOFT_SIGN_SHARPNESS`` (the MACD soft-cross scale).

Smoothing convention: like NT-046's four, every rolling average is the EWMA with
``alpha = 2 / (period + 1)`` (the textbook EMA), including where the textbook description
uses an SMA or Wilder smoothing; the tolerance tests state this
(tests/registries/test_indicators_ohlcv.py). The families read the model's NORMALISED
input (OHLC window-relative, volume scaled by the train-mean volume,
``neural_trade.data.scaling``); each form below is shift- and scale-invariant in price
(differences and ratios of differences) or uses the volume only through ratios, except the
price-drawn channels (Keltner, VWAP, Donchian), which are in window-relative price units
like the NT-046 MA and Bollinger lines.

The scale-free ratios (Stochastic %K, Williams %R, the ADX/DMI lines, CCI) take the ratio
floor of NT-369 when ``Config.INDICATOR_RATIO_FLOOR`` is on (``FamilyContext.ratio_floor``;
``neural_trade.indicators.base``, "ratio floor"); off (the default) they are today's forms.
MFI and VWAP divide by the volume EWMA, which price moves never bring near 0, so they take
no price-unit floor; a stretch without volume does, and ``Config.INDICATOR_VOLUME_FLOOR`` floors
that EWMA in volume units (NT-394, ``FamilyContext.volume_floor``; "volume floor" in base).
The warm-up fill (NT-392, ``Config.INDICATOR_WARMUP``, ``FamilyContext.warmup_fill``; "warm-up
fill" in base) touches the states that start from an artificial 0 (CCI's mean deviation; ADX's
directional moves, true range and DX average) and ATR's true range, which starts from bar 0's
range alone. Keltner's ATR, MFI and OBV were measured and are left alone.

Each family declares its M(eps) (D-037): the bars after which the output's dependence on
the state at the start is below eps, at the maximal slowing per-window shift. The
cumulative OBV level would never forget the window start, so the OBV family outputs the
OBV oscillator (OBV minus its own EWMA), in which the level cancels and only
geometrically-decayed increments remain; its declared M carries a factor 2 of headroom for
the amplitude of the cancelled level (pinned by the empirical offset-invariance test).
"""
from __future__ import annotations

from typing import List

import tensorflow as tf

from .base import (
    ChannelSpec,
    FamilyContext,
    IndicatorFamily,
    ParamSpec,
    SOFT_SIGN_SHARPNESS,
    Stage,
    m_single_ewma,
    m_soft_extremum,
    ratio_slack,
    soft_rolling_extremum,
    warmup_level,
    warmup_mass,
    warmup_pair,
    warmup_seeded,
    warmup_seeded_mass,
)
from .registry import Indicators



def _position_in_range(value, low, high, empty, floor=None):
    """(value - low) / (high - low), scale- and level-invariant: a window whose range is zero
    (up to float32 resolution of its level) returns ``empty`` instead of dividing by ~0; the
    division never sees a zero denominator, so the gradient stays finite.

    ``floor`` (NT-369, ``FamilyContext.ratio_floor``; ``None`` = off, the form above): the range
    is floored at F instead, ``(value - low + empty * s) / (high - low + s)`` with the slack
    ``s = relu(F - (high - low))``. That is ``empty + (value - mid) / max(range, F)``: exactly
    today's ratio where the range is at least F, and on a narrower range a position that
    shrinks continuously to ``empty`` (the flat window's value) instead of switching to it.

    The cost of that continuity: a range below F now answers to noise in proportion to it, at
    most 100 * 2 eps0 / F points on a flat stretch (``neural_trade.indicators.base``, "ratio
    floor"), where the relative test above snapped it to exactly ``empty``: on the reference
    windows the largest %K response to Gaussian noise of sd 1e-6 went from 0.0125 to 1.25 points. For the same
    reason an exactly flat window at a non-zero input level reads ``empty`` within one or two
    float32 steps of the level divided by F (the soft extrema's rounding; 0.12 points at a level
    of 1.9, and two steps on 8 of the 403 levels qa-deep tried, 0.48 points at -3.51), not
    exactly ``empty``."""
    den = high - low
    if floor is not None:
        slack = ratio_slack(floor, den)
        return (value - low + empty * slack) / (den + slack)
    has_range = den > 1e-7 * (tf.abs(high) + tf.abs(low)) + 1e-30
    ratio = (value - low) / tf.where(has_range, den, tf.ones_like(den))
    return tf.where(has_range, ratio, tf.zeros_like(ratio) + empty)


class ATRFamily(IndicatorFamily):
    """Learnable ATR: EWMA of the true range (its own panel).

    The true range max(high - low, |high - prev close|, |low - prev close|) is exact
    (differentiable in the inputs almost everywhere, and the learnable period never enters
    it); only the smoothing is learnable.

    The EWMA starts at bar 0's range, high - low (no close before the window), which then
    weighs (1 - a)^t, as if it were the whole history before the window. Under the warm-up
    fill (NT-392) it weighs as one observation and the total is divided by the weight
    observed (``warmup_seeded``): the EWMA reads the true range over bars 1..t and bar 0's
    range is added back, so no term cancels at a small alpha. Bar 0 is unchanged.
    """

    name = "atr"
    inputs = ("high", "low", "close")
    params = (ParamSpec("period", default=14.0, minimum=2.0),)
    channels = (ChannelSpec("atr", scale=1.0),)   # NT-136: the input price unit
    draw = "panel"

    def stage1(self, ctx: FamilyContext, alphas, cache) -> Stage:
        tr = ctx.true_range_moves if ctx.warmup_fill else ctx.true_range
        return {"atr": (tr, alphas["period"])}

    def outputs(self, ctx, alphas, s1, s2, cache) -> List[tf.Tensor]:
        atr = s1["atr"]
        if ctx.warmup_fill:   # NT-392: bar 0's range weighs as one observation, the total by the weight observed
            atr = warmup_seeded(atr, ctx.true_range[:, :1], warmup_seeded_mass(cache, alphas, "period", atr))
        return [atr]

    def m_eps(self, periods, eps=1e-3, logit_shift=-0.5) -> int:
        return m_single_ewma(periods["period"], eps, logit_shift)


class StochasticFamily(IndicatorFamily):
    """Learnable stochastic oscillator: %K over soft rolling extrema, %D its EWMA.

    %K = 100 (close - LL) / (HH - LL + eps) with HH / LL the smooth rolling max of the
    high / min of the low over the learnable k_period window (soft_rolling_extremum),
    clipped to [0, 100] (the soft extrema lie inside the hard ones, so the raw ratio can
    leave the range at the window's extreme); %D is the d_period EWMA of %K."""

    name = "stoch"
    inputs = ("high", "low", "close")
    params = (ParamSpec("k_period", default=14.0, minimum=2.0),
              ParamSpec("d_period", default=3.0, minimum=2.0))
    channels = (ChannelSpec("stoch_k", value_range=(0.0, 100.0)), ChannelSpec("stoch_d", value_range=(0.0, 100.0)))
    draw = "panel"

    def stage1(self, ctx: FamilyContext, alphas, cache) -> Stage:
        # %K is cached and REUSED by outputs: computing it twice would change the gradient
        # aggregation order (the determinism NOTE in base.py)
        hh = soft_rolling_extremum(ctx.high, alphas["k_period"], +1.0)
        ll = soft_rolling_extremum(ctx.low, alphas["k_period"], -1.0)
        # clipped to the textbook [0, 100]: the soft extrema lie inside the hard ones, so the
        # raw ratio can leave the range when the close sits at the window's extreme
        cache["k"] = tf.clip_by_value(100.0 * _position_in_range(ctx.close, ll, hh, 0.5, ctx.ratio_floor),
                                      0.0, 100.0)
        return {"d": (cache["k"], alphas["d_period"])}

    def outputs(self, ctx, alphas, s1, s2, cache) -> List[tf.Tensor]:
        return [cache["k"], s1["d"]]

    def m_eps(self, periods, eps=1e-3, logit_shift=-0.5) -> int:
        return (m_soft_extremum(periods["k_period"], eps, logit_shift)
                + m_single_ewma(periods["d_period"], eps, logit_shift))


class WilliamsRFamily(IndicatorFamily):
    """Learnable Williams %R over the same soft rolling extrema as the stochastic."""

    name = "willr"
    inputs = ("high", "low", "close")
    params = (ParamSpec("period", default=14.0, minimum=2.0),)
    channels = (ChannelSpec("willr", value_range=(-100.0, 0.0)),)
    draw = "panel"

    def stage1(self, ctx: FamilyContext, alphas, cache) -> Stage:
        return {}

    def outputs(self, ctx, alphas, s1, s2, cache) -> List[tf.Tensor]:
        hh = soft_rolling_extremum(ctx.high, alphas["period"], +1.0)
        ll = soft_rolling_extremum(ctx.low, alphas["period"], -1.0)
        # clipped to the textbook [-100, 0] (see the stochastic %K)
        return [tf.clip_by_value(100.0 * (_position_in_range(ctx.close, ll, hh, 0.5, ctx.ratio_floor) - 1.0),
                                 -100.0, 0.0)]

    def m_eps(self, periods, eps=1e-3, logit_shift=-0.5) -> int:
        return m_soft_extremum(periods["period"], eps, logit_shift)


class KeltnerFamily(IndicatorFamily):
    """Learnable Keltner channel: EWMA middle line +/- 2 ATR (drawn on price).

    The band multiplier stays the textbook 2 (a fixed constant, like Bollinger's 2 sigma:
    ParamSpec covers periods, D-031's learnable parameters are the periods)."""

    name = "keltner"
    inputs = ("high", "low", "close")
    params = (ParamSpec("period", default=20.0, minimum=2.0),
              ParamSpec("atr_period", default=10.0, minimum=2.0))
    channels = (ChannelSpec("kelt_mid", draw="price", scale=1.0), ChannelSpec("kelt_upper", draw="price", scale=1.0),
                ChannelSpec("kelt_lower", draw="price", scale=1.0))
    draw = "price"

    def stage1(self, ctx: FamilyContext, alphas, cache) -> Stage:
        return {"mid": (ctx.close, alphas["period"]),
                "atr": (ctx.true_range, alphas["atr_period"])}

    def outputs(self, ctx, alphas, s1, s2, cache) -> List[tf.Tensor]:
        mid, atr = s1["mid"], s1["atr"]
        return [mid, mid + 2.0 * atr, mid - 2.0 * atr]

    def m_eps(self, periods, eps=1e-3, logit_shift=-0.5) -> int:
        # two independent stage-1 EWMAs: the slower tail dominates
        return max(m_single_ewma(periods["period"], eps, logit_shift),
                   m_single_ewma(periods["atr_period"], eps, logit_shift))


class OBVFamily(IndicatorFamily):
    """Learnable OBV oscillator: soft-signed volume flow, cumulated, minus its own EWMA.

    OBV = cumsum(tanh(k dClose) * volume) (the soft sign of the close move); the output is
    OBV - EWMA(OBV) (the OBV oscillator), in which the cumulative level cancels: only
    geometrically decayed increments remain, so the window start is forgotten (see the
    module docstring on M(eps))."""

    name = "obv"
    inputs = ("close", "volume")
    params = (ParamSpec("period", default=20.0, minimum=2.0),)
    # NT-136: the oscillator is sum_k (1 - a)^(t - k + 1) flow_k, a signed flow in units of the mean one-bar volume;
    # for independent flows of RMS 1 its steady-state RMS is (1 - a) / sqrt(a (2 - a)), 2.12 at the textbook
    # period 20 (1.42 at 10, 3.08 at 40): declared 2
    channels = (ChannelSpec("obv_osc", scale=2.0),)
    draw = "panel"

    def stage1(self, ctx: FamilyContext, alphas, cache) -> Stage:
        diffs = ctx.close[:, 1:] - ctx.close[:, :-1]
        zero = tf.zeros((tf.shape(ctx.close)[0], 1), dtype=ctx.close.dtype)
        flow = tf.concat([zero, tf.tanh(SOFT_SIGN_SHARPNESS * diffs) * ctx.volume[:, 1:]],
                         axis=1)
        cache["obv"] = tf.cumsum(flow, axis=1)
        return {"sig": (cache["obv"], alphas["period"])}

    def outputs(self, ctx, alphas, s1, s2, cache) -> List[tf.Tensor]:
        return [cache["obv"] - s1["sig"]]

    def m_eps(self, periods, eps=1e-3, logit_shift=-0.5) -> int:
        # one EWMA tail, doubled: headroom for the amplitude of the cancelled cumsum level
        return 2 * m_single_ewma(periods["period"], eps, logit_shift)


class VWAPFamily(IndicatorFamily):
    """Learnable rolling VWAP: EWMA(typical price x volume) / EWMA(volume), on price.

    In window-relative units like every price-drawn channel; a zero-volume stretch decays
    both sums, and an all-zero window gives 0 (the last close's level). With the volume floor
    F_v on (NT-394, ``FamilyContext.volume_floor``) the volume EWMA V is floored at F_v and the
    missing weight goes to the bar's own typical price, VWAP = (PV + s tp) / (V + 1e-8 + s) with
    s = relu(F_v - V): a window without volume reads its typical price instead of 0, and bounded
    volume noise moves it by a bounded amount ("volume floor" in base)."""

    name = "vwap"
    inputs = ("high", "low", "close", "volume")
    params = (ParamSpec("period", default=20.0, minimum=2.0),)
    channels = (ChannelSpec("vwap", draw="price", scale=1.0),)
    draw = "price"

    def stage1(self, ctx: FamilyContext, alphas, cache) -> Stage:
        a = alphas["period"]
        return {"pv": (ctx.typical_price * ctx.volume, a), "v": (ctx.volume, a)}

    def outputs(self, ctx, alphas, s1, s2, cache) -> List[tf.Tensor]:
        if ctx.volume_floor is None:   # the floor off: today's ops, bit for bit
            return [s1["pv"] / (s1["v"] + 1e-8)]
        # NT-394: the slack is exactly 0 where the volume EWMA is at least F_v (today's values)
        slack = ratio_slack(ctx.volume_floor, s1["v"])
        return [(s1["pv"] + slack * ctx.typical_price) / (s1["v"] + 1e-8 + slack)]

    def m_eps(self, periods, eps=1e-3, logit_shift=-0.5) -> int:
        # numerator and denominator share one tail; doubled for the ratio's amplification
        return 2 * m_single_ewma(periods["period"], eps, logit_shift)


class MFIFamily(IndicatorFamily):
    """Learnable money flow index: a volume-weighted RSI of the typical price.

    The up/down split is the soft gate sigmoid(k dTP); the flow magnitude is the volume
    (textbook uses typical price x volume, whose price factor is nearly constant within a
    window and cancels in the ratio - the tolerance test quantifies this on a hand-made
    series with a realistic level-to-range ratio).

    With the volume floor F_v on (NT-394, ``FamilyContext.volume_floor``) the total flow (the
    volume EWMA) is floored at F_v and the missing flow is split evenly, MFI = 100 (P + s/2) /
    (V + 1e-8 + s) with s = relu(F_v - V): a window without volume reads 50 (no flow either way)
    instead of 0 ("all outflow"), and bounded volume noise moves it by at most 50 eps0 / F_v points
    where the floor binds, 200 eps0 / F_v at its edge ("volume floor" in base)."""

    name = "mfi"
    inputs = ("high", "low", "close", "volume")
    params = (ParamSpec("period", default=14.0, minimum=2.0),)
    channels = (ChannelSpec("mfi", value_range=(0.0, 100.0)),)
    draw = "panel"

    def stage1(self, ctx: FamilyContext, alphas, cache) -> Stage:
        tp = ctx.typical_price
        diffs = tp[:, 1:] - tp[:, :-1]
        zero = tf.zeros((tf.shape(tp)[0], 1), dtype=tp.dtype)
        up = tf.concat([zero + 0.5, tf.sigmoid(SOFT_SIGN_SHARPNESS * diffs)], axis=1)
        a = alphas["period"]
        return {"pos": (ctx.volume * up, a), "neg": (ctx.volume * (1.0 - up), a)}

    def outputs(self, ctx, alphas, s1, s2, cache) -> List[tf.Tensor]:
        if ctx.volume_floor is None:   # the floor off: today's ops, bit for bit
            return [100.0 * s1["pos"] / (s1["pos"] + s1["neg"] + 1e-8)]
        # NT-394: P + N is the volume EWMA; the slack is exactly 0 where it is at least F_v (today's values)
        total = s1["pos"] + s1["neg"]
        slack = ratio_slack(ctx.volume_floor, total)
        return [100.0 * (s1["pos"] + 0.5 * slack) / (total + 1e-8 + slack)]

    def m_eps(self, periods, eps=1e-3, logit_shift=-0.5) -> int:
        return m_single_ewma(periods["period"], eps, logit_shift)


class ADXFamily(IndicatorFamily):
    """Learnable ADX/DMI: soft-gated directional moves, EWMA-smoothed, ADX = EWMA(DX).

    +DM / -DM keep only the larger of the up-move relu(dHigh) and down-move relu(-dLow)
    through the soft gate sigmoid(k (udm - ddm)); DI = 100 EWMA(DM) / EWMA(TR); ADX is the
    stage-2 EWMA of DX = 100 |+DI - -DI| / (+DI + -DI).

    With the ratio floor F on (NT-369, ``FamilyContext.ratio_floor``) both ratios are floored
    in price units: EWMA(TR) at F under the DI lines, and EWMA(+DM) + EWMA(-DM) at F under DX
    (in DI units that is 100 F / EWMA(TR)), so DX = 100 |EWMA(+DM) - EWMA(-DM)| / F below it and
    a window without directional movement reads DX 0, as it does today, instead of anything
    between 0 and 100 on a sub-tick move.

    With the warm-up fill on (NT-392, ``FamilyContext.warmup_fill``) +DM and -DM (zero-padded at
    bar 0) get their pre-window mass filled by their level split evenly, the true range is
    smoothed over the same observed bars 1..t (``true_range_moves``) and filled by its level, and
    the DX average (which starts from DX 0) by its level. Each filled DM stays at most the
    filled true range (a bar's directional move is at most its true range), so both DI lines
    stay in [0, 100]."""

    name = "adx"
    inputs = ("high", "low", "close")
    params = (ParamSpec("period", default=14.0, minimum=2.0),)
    channels = (ChannelSpec("plus_di", value_range=(0.0, 100.0)), ChannelSpec("minus_di", value_range=(0.0, 100.0)),
                ChannelSpec("adx", value_range=(0.0, 100.0)))
    draw = "panel"

    def stage1(self, ctx: FamilyContext, alphas, cache) -> Stage:
        zero = tf.zeros((tf.shape(ctx.high)[0], 1), dtype=ctx.high.dtype)
        udm = tf.nn.relu(tf.concat([zero, ctx.high[:, 1:] - ctx.high[:, :-1]], axis=1))
        ddm = tf.nn.relu(tf.concat([zero, ctx.low[:, :-1] - ctx.low[:, 1:]], axis=1))
        gate = tf.sigmoid(SOFT_SIGN_SHARPNESS * (udm - ddm))
        a = alphas["period"]
        # NT-392: under the fill the true range is smoothed over the bars whose moves are observed (1..t)
        tr = ctx.true_range_moves if ctx.warmup_fill else ctx.true_range
        return {"pdm": (udm * gate, a), "ndm": (ddm * (1.0 - gate), a), "tr": (tr, a)}

    def stage2(self, ctx, alphas, s1, cache) -> Stage:
        # the DI lines are cached and REUSED by outputs: computing them twice would change
        # the gradient aggregation order (the determinism NOTE in base.py)
        pdm, ndm, trs = s1["pdm"], s1["ndm"], s1["tr"]
        if ctx.warmup_fill:   # NT-392: the pre-window mass of the moves and of the true range, filled
            mass = warmup_mass(cache, alphas, "period", pdm)
            pdm, ndm = warmup_pair(pdm, ndm, mass)
            trs = warmup_level(trs, mass)
        floor = ctx.ratio_floor
        if floor is None:   # the floor off: today's ops, bit for bit
            cache["pdi"] = 100.0 * pdm / (trs + 1e-8)
            cache["ndi"] = 100.0 * ndm / (trs + 1e-8)
            dx = 100.0 * tf.abs(cache["pdi"] - cache["ndi"]) / (cache["pdi"] + cache["ndi"] + 1e-8)
            return {"adx": (dx, alphas["period"])}
        # NT-369: each added slack is exactly 0 where its statistic is at least F (today's values)
        tr = trs + 1e-8 + ratio_slack(floor, trs)
        cache["pdi"] = 100.0 * pdm / tr
        cache["ndi"] = 100.0 * ndm / tr
        di_sum = cache["pdi"] + cache["ndi"]
        # +DI + -DI < 100 F / tr exactly when EWMA(+DM) + EWMA(-DM) < F: the floor in DI units
        dx = 100.0 * tf.abs(cache["pdi"] - cache["ndi"]) / (di_sum + 1e-8
                                                            + ratio_slack(100.0 * floor / tr, di_sum))
        return {"adx": (dx, alphas["period"])}

    def outputs(self, ctx, alphas, s1, s2, cache) -> List[tf.Tensor]:
        adx = s2["adx"]
        if ctx.warmup_fill:   # NT-392: the DX average starts from DX 0 at bar 0: filled by its level
            adx = warmup_level(adx, warmup_mass(cache, alphas, "period", adx))
        return [cache["pdi"], cache["ndi"], adx]

    def m_eps(self, periods, eps=1e-3, logit_shift=-0.5) -> int:
        return 2 * m_single_ewma(periods["period"], eps, logit_shift)


class CCIFamily(IndicatorFamily):
    """Learnable CCI: (tp - EWMA(tp)) / (0.015 x EWMA(|tp - EWMA(tp)|)) (its own panel).

    With the ratio floor F on (NT-369, ``FamilyContext.ratio_floor``) the mean deviation is
    floored at F: below it CCI = (tp - mean) / (0.015 F), which shrinks continuously to the flat
    value 0 instead of reaching +-1 / (0.015 alpha) on a one-ULP move of the typical price.
    The bound |CCI| <= 1 / (0.015 alpha) (|tp - mean| <= mean deviation / alpha) still holds.
    Below the floor CCI answers to noise bounded by eps0 by at most 2 eps0 / (0.015 F) (1.33
    at 1e-6). That includes a window's first bars, where the mean deviation starts at 0 and the
    old form sat at +-1 / (0.015 alpha) and barely moved. On an exactly flat window at a non-zero
    input level it reads 0 within a few float32 steps of the level / (0.015 F) (0.24 at 1.9),
    where the old form's 1e-8 guard turned the same rounding into up to 43.

    The mean deviation reads the deviation from a mean seeded at the window's first typical
    price, so it starts from 0. With the warm-up fill on (NT-392) it is filled by its level, and
    CCI after one move is +-1 / 0.015 = +-66.7 instead of +-1 / (0.015 alpha) (+-1366 at period
    40): the bound above tightens to |CCI| <= w_t / (0.015 alpha), w_t = 1 - (1 - alpha)^t (the
    filled deviation is the old one divided by w_t <= 1)."""

    name = "cci"
    inputs = ("high", "low", "close")
    params = (ParamSpec("period", default=20.0, minimum=2.0),)
    channels = (ChannelSpec("cci", scale=100.0),)   # NT-136: Lambert's band, +-100 around 0
    draw = "panel"

    def stage1(self, ctx: FamilyContext, alphas, cache) -> Stage:
        return {"m": (ctx.typical_price, alphas["period"])}

    def stage2(self, ctx, alphas, s1, cache) -> Stage:
        return {"md": (tf.abs(ctx.typical_price - s1["m"]), alphas["period"])}

    def outputs(self, ctx, alphas, s1, s2, cache) -> List[tf.Tensor]:
        md = s2["md"]
        if ctx.warmup_fill:           # NT-392: the zero-started mean deviation filled by its level
            md = warmup_level(md, warmup_mass(cache, alphas, "period", md))
        if ctx.ratio_floor is None:   # the floor off: today's ops, bit for bit
            return [(ctx.typical_price - s1["m"]) / (0.015 * md + 1e-8)]
        # NT-369: the slack is exactly 0 where the mean deviation is at least F (today's values)
        return [(ctx.typical_price - s1["m"])
                / (0.015 * md + 1e-8 + 0.015 * ratio_slack(ctx.ratio_floor, md))]

    def m_eps(self, periods, eps=1e-3, logit_shift=-0.5) -> int:
        return 2 * m_single_ewma(periods["period"], eps, logit_shift)


class DonchianFamily(IndicatorFamily):
    """Learnable Donchian channel: soft rolling max of the high / min of the low, and the
    middle line, all drawn on price."""

    name = "donchian"
    inputs = ("high", "low")
    params = (ParamSpec("period", default=20.0, minimum=2.0),)
    channels = (ChannelSpec("don_upper", draw="price", scale=1.0), ChannelSpec("don_lower", draw="price", scale=1.0),
                ChannelSpec("don_mid", draw="price", scale=1.0))
    draw = "price"

    def stage1(self, ctx: FamilyContext, alphas, cache) -> Stage:
        return {}

    def outputs(self, ctx, alphas, s1, s2, cache) -> List[tf.Tensor]:
        upper = soft_rolling_extremum(ctx.high, alphas["period"], +1.0)
        lower = soft_rolling_extremum(ctx.low, alphas["period"], -1.0)
        return [upper, lower, (upper + lower) / 2.0]

    def m_eps(self, periods, eps=1e-3, logit_shift=-0.5) -> int:
        return m_soft_extremum(periods["period"], eps, logit_shift)


Indicators.register(name="atr", tags=["volatility", "panel", "default"],
                    description="Learnable ATR (EWMA of the exact true range)")(ATRFamily())
Indicators.register(name="stoch", tags=["momentum", "panel", "default"],
                    description="Learnable stochastic %K/%D over Boltzmann soft extrema")(StochasticFamily())
Indicators.register(name="willr", tags=["momentum", "panel", "default"],
                    description="Learnable Williams %R over Boltzmann soft extrema")(WilliamsRFamily())
Indicators.register(name="keltner", tags=["volatility", "price", "default"],
                    description="Learnable Keltner channel (EWMA middle +/- 2 ATR)")(KeltnerFamily())
Indicators.register(name="obv", tags=["volume", "panel", "default"],
                    description="Learnable OBV oscillator (soft-signed volume flow minus its EWMA)")(OBVFamily())
Indicators.register(name="vwap", tags=["volume", "price", "default"],
                    description="Learnable rolling VWAP (EWMA(tp x vol) / EWMA(vol))")(VWAPFamily())
Indicators.register(name="mfi", tags=["volume", "panel", "default"],
                    description="Learnable money flow index (volume-weighted soft RSI of tp)")(MFIFamily())
Indicators.register(name="adx", tags=["trend", "panel", "default"],
                    description="Learnable ADX/DMI (soft-gated directional moves)")(ADXFamily())
Indicators.register(name="cci", tags=["trend", "panel", "default"],
                    description="Learnable CCI (EWMA mean and mean absolute deviation of tp)")(CCIFamily())
Indicators.register(name="donchian", tags=["trend", "price", "default"],
                    description="Learnable Donchian channel (Boltzmann soft extrema)")(DonchianFamily())
