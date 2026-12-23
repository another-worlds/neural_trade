"""The indicator-family contract (D-031, NT-046).

One registry entry per family. An entry is an :class:`IndicatorFamily` instance that declares

* its **inputs** (which base series of the bar it reads: ``open`` / ``high`` / ``low`` /
  ``close`` / ``volume``; the derived series a :class:`FamilyContext` computes from them,
  such as ``gains`` / ``losses``, ``typical_price`` and ``true_range``, are declared through
  their base series),
* its **learnable parameters** (:class:`ParamSpec`: textbook default and bounds, in bars),
* its **output channels** (:class:`ChannelSpec`) and its **drawing spec** (``draw``: on the
  price chart or in its own panel),
* its **computation** as at most two stages of EWMA requests plus an output map (so the
  model layer can batch every EWMA of every family into two matrix calls, D-018), and
* **M(eps)** (D-037 amendment): the number of bars after which the state's dependence on its
  start is below ``eps``, computed from the current periods after the maximal per-window
  shift (for a single EWMA ``ceil(ln eps / ln(1 - alpha_min))``; cascades add their tails).

The config lists the instances of each family (three per family by default, NT-046);
``neural_trade.indicators.instances.indicator_instances`` reads them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

import tensorflow as tf

#: the largest per-window logit shift ``meta_adjust`` can apply: LearnableIndicators adds
#: ``tanh(...) * META_SCALE`` to each logit, so the shift lies in [-META_SCALE, META_SCALE].
META_SCALE = 0.5

DRAW_TARGETS = ("price", "panel")

#: the base bar series a family may declare in ``inputs`` (order = channel order of the
#: model input; ``Config.INPUT_SERIES`` selects a subsequence containing at least 'close')
BASE_SERIES = ("open", "high", "low", "close", "volume")

#: derived context series -> the base series they are computed from (used by the layer's
#: input check; families declare only base series in ``inputs``)
DERIVED_SERIES = {
    "gains": ("close",),
    "losses": ("close",),
    "typical_price": ("high", "low", "close"),
    "true_range": ("high", "low", "close"),
    "true_range_moves": ("high", "low", "close"),
}

# ------------------------------------------------------------------ soft extremum (NT-047)
#: sharpness of the Boltzmann weighting inside each rolling window, in units of THAT
#: window's own range (max - min over the bars the window holds): a bar one full range below
#: the window's maximum gets weight e^-BETA relative to the maximum. Dimensionless, so the
#: smooth extremum is invariant to the scale and the level of the series (NT-047 repair:
#: the first version used a fixed sharpness per target-scaler unit and saturated on real
#: windows). Larger = closer to the hard rolling max / min.
SOFT_EXTREMUM_BETA = 30.0
#: sharpness of the smooth sign / gate ``tanh(k*dx)`` / ``sigmoid(k*dx)`` used where the
#: textbook indicator branches on the sign of a one-bar move (OBV, MFI, ADX/DMI); the same
#: scale as the MACD soft cross of NT-046
SOFT_SIGN_SHARPNESS = 10.0

# ------------------------------------------------------------------ ratio floor (NT-369)
# The scale-free ratio channels divide one move statistic by another of the same size: RSI
# G / (G + L) (the gain and loss EWMAs), CCI (tp - mean) / (0.015 mean |tp - mean|), ADX's
# DX |+DI - -DI| / (+DI + -DI) and its DI lines DM / TR, the stochastic %K and Williams %R
# (close - low) / (high - low). On a flat stretch both statistics are exactly 0, and the only
# guard was an absolute 1e-8 in the denominator: 1e-8 of the model input's price unit (the
# target scale, $113-$258 on the bundled file's folds) is 1/9000-1/4000 of the $0.01 price tick.
# Any perturbation above it - 1e-6 noise, a float32 rounding difference after rescaling the
# prices - then swings the ratio across its whole range (qa-deep on NT-107: RSI 0 -> 98 and CCI
# by about 100 at 1e-6 input noise). The EWMA states start at 0 in every window (the gains /
# losses and the directional moves are zero-padded, the mean deviation starts at 0), so a
# window whose first bars do not move sits exactly in that state.
#
# Config.INDICATOR_RATIO_FLOOR = F > 0 puts a floor F, in the model input's price units, under
# each such denominator: where the statistic is at least F nothing changes, bit for bit;
# below F the denominator is held at F (the slack ``relu(F - statistic)`` is added to it), so
# the ratio shrinks continuously to the value the channel already had on an exactly flat
# stretch (RSI 0, CCI 0, DX 0, %K 50, %R -50). F = 0 (the default) builds today's graph exactly.
#
# The bound, for noise bounded by |eps| <= eps0 on every OHLC value (Lipschitz, NT-369 repair):
# a one-bar move changes by at most 2 eps0 and EWMA weights sum to at most 1, so G, L, +DM, -DM,
# TR and tp - mean each move by at most 2 eps0. Where the floor binds (denominator held at F):
# RSI and DI move by at most 100 * 2 eps0 / F points, CCI by 2 eps0 / (0.015 F); DX and ADX by
# 100 * 4 eps0 / F (+DM and -DM can move in opposite directions), 100 * 2 eps0 / F on a flat
# stretch; %K and %R by 100 * 2 eps0 / F on a flat stretch, where the soft extrema stay inside
# the noisy values (off one, their Boltzmann weights shift too, and there is no closed bound).
# Just above the floor: RSI keeps 100 * 2 eps0 / F (its change is at most 100 max(|dG|, |dL|) /
# (G + L)); %K, %R, DI and DX move up to 100 * 4 eps0 / F, numerator and denominator both moving;
# CCI keeps its textbook sensitivity. At eps0 = 1e-6, F = 1e-4: 2 points on a flat stretch, at
# most 4 near the floor's edge, CCI 1.33. These hold in real arithmetic and in float32 at input
# level 0; at a non-zero level float32 adds about 1-2 steps of the level * 100 / F (the rounding
# of the soft extrema and of the mean): under corner noise on a flat window at level -1.9, %K and
# %R moved 2.146 points and CCI 1.342 (qa-deep's re-QA of NT-369). Gaussian noise has no fixed
# bound: its largest draw, and the response with it, grow with the number of values perturbed.


def ratio_slack(floor: Optional[float], statistic: tf.Tensor) -> Optional[tf.Tensor]:
    """``relu(floor - statistic)``: how far a ratio's denominator statistic is below the floor
    (NT-369), exactly 0 where it is not; ``None`` when the floor is off (``floor`` None)."""
    if floor is None:
        return None
    return tf.nn.relu(floor - statistic)


# ------------------------------------------------------------------ volume floor (NT-394)
# MFI divides its up-flow EWMA by the total flow EWMA (= the volume EWMA) and VWAP the price-volume EWMA by the volume
# EWMA. On a stretch without volume both are exactly 0 (a window whose first bars have no volume), the same 0/0 as the
# ratio channels of NT-369, guarded by an absolute 1e-8: a volume of 1e-6 of the training mean then swings MFI across its
# whole range by the noise's up/down split, and a signed perturbation (a perturbed zero volume can be negative) makes
# the volume EWMA cross 0, where VWAP is unbounded.
#
# Config.INDICATOR_VOLUME_FLOOR = F_v > 0 (in the model input's volume units: the training block's mean one-bar volume,
# data.scaling.WindowNormalizer.vol_scale) floors the volume EWMA V: the slack s = relu(F_v - V) is added to the
# denominator, and the missing flow is filled at the neutral value, MFI = 100 (P + s/2) / (V + 1e-8 + s) and
# VWAP = (PV + s tp) / (V + 1e-8 + s). Where V >= F_v, s = 0 exactly and both are today's ops, bit for bit; below F_v
# they move continuously toward MFI 50 (no flow in either direction; today's 0 on a zero-volume start reads as "all
# outflow") and toward the bar's own typical price (VWAP - tp = 0). Its own switch, not NT-369's: the unit is volume,
# not price, and NT-395's study judged INDICATOR_RATIO_FLOOR on the price ratios alone.
#
# The bound, for noise bounded by |eps| <= eps0 on every volume value (any sign, so a zero volume may turn negative;
# NT-394): an EWMA's weights sum to at most 1 and the up/down gate lies in (0, 1), so P (the up flow), N = V - P and
# V each move by at most eps0, and P - N = EWMA(v (2 up - 1)) by at most eps0. Where the floor binds (V < F_v, the
# denominator held at F_v): MFI = 50 + 50 (P - N) / F_v moves by at most 50 eps0 / F_v points. At and above the
# floor's edge MFI = 100 P / V, and |d(P / V)| <= (|dP| V + P |dV|) / V^2 <= 2 eps0 / F_v: at most 200 eps0 / F_v
# points. VWAP - tp_t = sum_k w_k v_k (tp_k - tp_t) / (V + s) is a weighted mean of the typical prices' distances
# from the current one, the floor's slack s weighting the current one: where the floor binds it moves by at most
# eps0 R / F_v, above it by at most 2 eps0 R / F_v, R = max_k |tp_k - tp_t| the window's typical-price range so far
# (input price units; first order in eps0 / F_v). At eps0 = 1e-6 and F_v = 1e-3: MFI at most 0.05 points where the
# floor binds and 0.2 at its edge, VWAP at most 0.002 R. Gaussian noise has no fixed bound: its largest draw, and the
# response with it, grow with the number of values perturbed.


# ------------------------------------------------------------------ warm-up fill (NT-392)
# Every window's EWMA states start at the window's first bar. Some start from an artificial 0: RSI's gains and losses
# and ADX's directional moves are zero-padded at bar 0 (a one-bar move needs the bar before the window), and so is the
# true range under ADX here (bar 0's has no previous close); CCI's mean deviation and Bollinger's variance read a
# deviation from a mean that is seeded at bar 0, so their bar-0 input is 0 by construction; ADX's average of DX starts
# from DX 0/0 = 0. Such a state S_t = sum_{k=1..t} a (1 - a)^(t-k) s_k holds only the observed mass
# w_t = 1 - (1 - a)^t of its weight; on a long history the rest, (1 - a)^t, sits on the bars before the window. ATR's
# state starts from one observation instead, bar 0's range, which then carries the whole pre-window weight (1 - a)^t.
#
# Config.INDICATOR_WARMUP = "fill" fills that missing mass with the window's own causal estimate of the state:
#
# * a non-negative statistic (the mean deviation, the variance, ADX's true range, the DX average) by its level,
#   S'_t = S_t / w_t: the observed bars' weighted mean, exact in expectation when the statistic is stationary. It
#   removes the start's missing mass: CCI at bar 1 is +-1/0.015 = +-66.7 for any move instead of +-1 / (0.015 a)
#   (+-1366 at period 40), Bollinger's %B 0.5 +- 0.25 instead of 0.5 +- 1 / (4 sqrt(a));
# * a signed pair x, y (gains and losses, +DM and -DM) by the level split evenly,
#   x' = (x - y) / 2 + (x + y) / (2 w_t), y' = (y - x) / 2 + (x + y) / (2 w_t): the pair's total is its level and its
#   difference is kept. Its ratio is shrunk to the neutral value by the missing mass, RSI' = 50 + w_t (RSI - 50) and
#   DX' = w_t DX, where the mass alone would cancel (RSI after one move is 0 or 100 by its sign; with the fill
#   50 (1 +- a)). One-minute returns carry almost no sign memory, so the pre-window split is best guessed even;
# * ATR's true-range EWMA, seeded at bar 0's range (which lacks the gap from the close before the window), by the
#   level of bars 0..t (``warmup_seeded``): the seed's weight (1 - a)^t, standing for the whole pre-window history,
#   becomes one observation's, a (1 - a)^t, and the total is divided by the weight observed. At bar 1 ATR is
#   ((1 - a) TR_0 + TR_1) / (2 - a) instead of (1 - a) TR_0 + a TR_1.
#
# Bar 0 is left as it is (w_0 = 0: no observation, every state there is 0 or its seed). The other states that start
# from an observation keep it: a price level's EWMA (MA, MACD's legs, the means of Bollinger, Keltner and CCI, VWAP)
# starts at the window's first price, which is the best in-window guess of the average before a random walk's window;
# OBV's oscillator and MACD's line are signed flows whose fill is their neutral 0, which their start already is.
# Three candidates were measured and left out, because no channel's median reach fell and some rose: Keltner's ATR
# filled like ATR's, MFI's money flows given the volume's level split evenly, and OBV's oscillator divided by its
# mass. The measurement behind these choices is runs/impl_logs/nt-392/ (warmup_tolerance.txt, its rule fixed first;
# warmup_reach_*). The fill is causal (bar t reads bars <= t), bounded (each filled state is a weighted mean of
# observed values) and differentiable in the period; it composes with the floors above: the filled states move by at
# most the 2 eps0 per state that the ratio floor's bound assumes.
WARMUP_MODES = ("off", "fill")


def observed_mass(alpha, like: tf.Tensor) -> tf.Tensor:
    """``w_t = 1 - (1 - a)^t`` for the bars ``t`` of ``like`` ``[B, L]``, with bar 0 set to 1 (its state is unchanged by
    the fill): ``[B, L]`` for a per-window ``alpha`` ``[B]``, ``[1, L]`` for a scalar. ``alpha`` is clamped as the
    matrix EWMA clamps it (``[1e-6, 1 - 1e-6]``), so ``log1p(-a)`` stays finite (NT-392)."""
    import neural_trade.utils.math as mh

    a = tf.clip_by_value(tf.cast(alpha, tf.float32), mh._EWMA_ALPHA_CLAMP, 1.0 - mh._EWMA_ALPHA_CLAMP)
    a = tf.reshape(a, [-1, 1])
    n = like.shape[1] if like.shape[1] is not None else tf.shape(like)[1]
    t = tf.range(n, dtype=tf.float32)[None, :]
    return -tf.math.expm1(t * tf.math.log1p(-a)) + tf.one_hot(0, n, dtype=tf.float32)[None, :]


def warmup_mass(cache: dict, alphas: Mapping[str, tf.Tensor], param: str, like: tf.Tensor) -> tf.Tensor:
    """One instance's :func:`observed_mass` for its parameter ``param``, computed once and kept in the instance's
    ``cache`` (the determinism NOTE below: a later method reuses the same op)."""
    key = f"warmup_mass_{param}"
    if key not in cache:
        cache[key] = observed_mass(alphas[param], like)
    return cache[key]


def warmup_level(state: tf.Tensor, mass: tf.Tensor) -> tf.Tensor:
    """A zero-started non-negative state filled by its level: ``state / w_t`` (NT-392; ``mass`` from
    :func:`observed_mass`, so bar 0 is unchanged)."""
    return state / mass


def warmup_pair(x: tf.Tensor, y: tf.Tensor, mass: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """A zero-started signed pair filled by its level split evenly: ``(x - y)/2 + (x + y)/(2 w_t)`` and
    ``(y - x)/2 + (x + y)/(2 w_t)`` (NT-392; ``mass`` from :func:`observed_mass`, so bar 0 is unchanged). The total
    is the pair's level and the difference is kept, so ``x' - y' = x - y`` and ``x', y' >= 0`` when ``x, y >= 0``."""
    level = (x + y) / mass
    half = (x - y) / 2.0
    return half + level / 2.0, level / 2.0 - half


def seeded_mass(alpha, like: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """``(c_t, m_t) = (a (1 - a)^t, 1 - (1 - a)^(t + 1))``: the EWMA weight of bar 0 counted as one observation and the
    weight of bars ``0..t`` together, both set to 1 at bar 0, each shaped as :func:`observed_mass` (NT-392; ``alpha``
    clamped the same way). The weights of :func:`warmup_seeded`."""
    import neural_trade.utils.math as mh

    a = tf.clip_by_value(tf.cast(alpha, tf.float32), mh._EWMA_ALPHA_CLAMP, 1.0 - mh._EWMA_ALPHA_CLAMP)
    a = tf.reshape(a, [-1, 1])
    n = like.shape[1] if like.shape[1] is not None else tf.shape(like)[1]
    t = tf.range(n, dtype=tf.float32)[None, :]
    log_q = tf.math.log1p(-a)
    c = a * tf.exp(t * log_q)
    m = -tf.math.expm1((t + 1.0) * log_q)
    one = tf.ones_like(m[:, :1])
    return tf.concat([one, c[:, 1:]], axis=1), tf.concat([one, m[:, 1:]], axis=1)


def warmup_seeded_mass(cache: dict, alphas: Mapping[str, tf.Tensor], param: str,
                       like: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """One instance's :func:`seeded_mass` for its parameter ``param``, computed once and kept in the instance's
    ``cache``, as :func:`warmup_mass`."""
    key = f"warmup_seeded_{param}"
    if key not in cache:
        cache[key] = seeded_mass(alphas[param], like)
    return cache[key]


def warmup_seeded(moves: tf.Tensor, seed: tf.Tensor, weights: Tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
    """A state that starts from its bar-0 observation ``seed`` (``[B, 1]``) filled by the level of bars ``0..t``:
    ``(Z_t + c_t seed) / m_t`` (NT-392; ``weights = (c, m)`` from :func:`seeded_mass`), ``moves`` = ``Z`` being the
    EWMA of the same series with bar 0 set to 0. In the seeded EWMA ``S_t = Z_t + (1 - a)^t seed`` the seed stands for
    the whole history before the window; here it weighs as one observation, ``a (1 - a)^t``, and the total is
    divided by the weight observed, so the value is the observed values' weighted mean, which is
    ``(S_t - (1 - a)^(t + 1) seed) / m_t`` without that form's cancellation at a small ``a``. Bar 0 is the seed
    exactly (``Z_0 = 0``, ``c_0 = m_0 = 1``)."""
    c, m = weights
    return (moves + c * seed) / m


# ------------------------------------------------------------------ declared channel scale (NT-136)
# Every channel declares the range it lives in (a bounded oscillator: RSI (0, 100), Williams %R (-100, 0), MACD's soft
# cross (-1, 1)) or its natural scale (an unbounded channel: CCI's textbook band +-100, Bollinger's %B 0.5 +- 0.5
# inside the bands, the price channels in the model input's price unit, the OBV oscillator's volume flow). With
# Config.INDICATOR_NORMALIZE on, the layer maps each channel by its declaration alone, (x - center) / scale (a range
# (lo, hi) is center (lo + hi) / 2 and scale (hi - lo) / 2), so the 0-100 channels stop entering the trunk at 50 +- 50
# beside price channels of about 1. Nothing is fitted on data; a channel declared at center 0 and scale 1 is left as it
# is (no op). Off (the default) the layer builds today's graph.


@dataclass(frozen=True)
class ParamSpec:
    """One learnable parameter of a family: an EWMA period in bars, by default.

    ``default`` is the textbook value; ``minimum`` / ``maximum`` bound the learned period
    (``maximum=None``: the configured ceiling, ``MOMENTUM_CLIP_MAX`` or ``LOOKBACK`` today).

    ``kind`` says what the learned value MEANS, for code that clips or reports it
    (``LearnableIndicators.clip_learned_periods`` / ``._alpha`` / ``._report_entries``, NT-106):
    ``'period'`` (default; an EWMA period in bars - the period<->alpha<->logit transform
    applies, and MOMENTUM_CLIP_MIN/MAX bound it) or ``'ratio'`` (a dimensionless fraction in
    (0, 1); its logit maps to the value directly through ``sigmoid``, with its own bound, not
    MOMENTUM_CLIP_MIN/MAX's period-space one - see ``MACDRatioFamily``'s ``'ratio'`` param).
    Such code must branch on this field, not guess a parameter's meaning from its name.
    """

    name: str
    default: float
    minimum: float = 2.0
    maximum: Optional[float] = None
    kind: str = "period"


@dataclass(frozen=True)
class ChannelSpec:
    """One output channel of a family instance, where it is drawn, and its declared range or scale (NT-136).

    A channel declares exactly one of ``value_range`` ``(lo, hi)``, the interval a bounded channel lives in (RSI
    ``(0, 100)``), and ``scale``, the natural size of an unbounded channel around ``center`` (CCI: 100 around 0; a
    price channel: 1, the model input's price unit). :func:`channel_affine` turns the declaration into the
    ``(center, scale)`` that ``Config.INDICATOR_NORMALIZE`` applies; tests/test_indicator_scale.py fails for a
    registered family whose channels declare neither."""

    name: str
    draw: str = "panel"  # 'price' (overlaid on the price chart) or 'panel' (its own panel)
    value_range: Optional[Tuple[float, float]] = None
    scale: Optional[float] = None
    center: float = 0.0


def channel_affine(spec: ChannelSpec) -> Tuple[float, float]:
    """``(center, scale)`` of a channel's declaration (NT-136): a range ``(lo, hi)`` gives ``((lo + hi) / 2,
    (hi - lo) / 2)``, a scale gives ``(center, scale)``; the normalised channel is ``(x - center) / scale``.

    Raises ``ValueError`` for a channel that declares neither or both, a range that is not finite and increasing,
    a scale that is not finite and positive, or a centre given with a range."""
    if (spec.value_range is None) == (spec.scale is None):
        raise ValueError(f"channel {spec.name!r} must declare exactly one of value_range and scale (NT-136), "
                         f"got value_range={spec.value_range!r}, scale={spec.scale!r}")
    if spec.value_range is not None:
        lo, hi = (float(v) for v in spec.value_range)
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            raise ValueError(f"channel {spec.name!r}: value_range must be finite with lo < hi, got {spec.value_range!r}")
        if spec.center != 0.0:
            raise ValueError(f"channel {spec.name!r}: a value_range sets its own centre; got center={spec.center!r}")
        return (lo + hi) / 2.0, (hi - lo) / 2.0
    scale, center = float(spec.scale), float(spec.center)
    if not (math.isfinite(scale) and scale > 0.0 and math.isfinite(center)):
        raise ValueError(f"channel {spec.name!r}: scale must be finite and > 0 and center finite, "
                         f"got scale={spec.scale!r}, center={spec.center!r}")
    return center, scale


class FamilyContext:
    """The tensors one forward pass shares between the families.

    ``close`` is the (window-relative) close sequence ``[B, L]``. ``open`` / ``high`` /
    ``low`` / ``volume`` are the other bar series when the model input carries them
    (``Config.INPUT_SERIES``, NT-047); reading an absent one raises. Derived series are
    computed lazily and CACHED, so every consumer shares one op (the determinism NOTE
    below): ``gains`` / ``losses`` (zero-padded one-bar up/down close moves, as RSI reads
    them), ``prev_close`` (the close shifted one bar, first bar repeated),
    ``typical_price`` ((high + low + close) / 3) and ``true_range``
    (max(high - low, |high - prev_close|, |low - prev_close|); the first bar's true range
    is high - low).

    ``ratio_floor`` (NT-369, ``Config.INDICATOR_RATIO_FLOOR``) is the floor F under the
    denominators of the scale-free ratio channels, in the price units of these series; ``None``
    (or 0) is off, today's graph (see "ratio floor" at the top of this module).

    ``warmup`` (NT-392, ``Config.INDICATOR_WARMUP``: ``"off"`` or ``"fill"``; ``None`` is off) fills
    the pre-window mass of the EWMA states that start from an artificial 0 ("warm-up fill" above);
    ``volume_floor`` (NT-394, ``Config.INDICATOR_VOLUME_FLOOR``, in the volume series' units; ``None``
    or 0 is off) floors MFI's and VWAP's volume EWMA ("volume floor" above). Off, both build today's
    graph. ``true_range_moves`` is the true range with bar 0 set to 0 (bar 0's needs the close before
    the window), the series ADX smooths under the fill.
    """

    def __init__(self, close: tf.Tensor, open: Optional[tf.Tensor] = None,  # noqa: A002
                 high: Optional[tf.Tensor] = None, low: Optional[tf.Tensor] = None,
                 volume: Optional[tf.Tensor] = None, *, ratio_floor: Optional[float] = None,
                 warmup: Optional[str] = None, volume_floor: Optional[float] = None):
        self.close = close
        self._series = {"open": open, "high": high, "low": low, "volume": volume}
        self._cache: Dict[str, tf.Tensor] = {}
        floor = float(ratio_floor) if ratio_floor is not None else 0.0
        if not (math.isfinite(floor) and floor >= 0.0):
            raise ValueError(f"ratio_floor must be a finite number >= 0 (0 = off), got {ratio_floor!r}")
        self.ratio_floor: Optional[float] = floor if floor > 0.0 else None
        mode = "off" if warmup is None else str(warmup).strip().lower()
        if mode not in WARMUP_MODES:
            raise ValueError(f"warmup must be one of {WARMUP_MODES} (None = off), got {warmup!r}")
        #: NT-392: True when the zero-started EWMA states get their pre-window mass filled
        self.warmup_fill: bool = mode == "fill"
        vfloor = float(volume_floor) if volume_floor is not None else 0.0
        if not (math.isfinite(vfloor) and vfloor >= 0.0):
            raise ValueError(f"volume_floor must be a finite number >= 0 (0 = off), got {volume_floor!r}")
        self.volume_floor: Optional[float] = vfloor if vfloor > 0.0 else None

    def _base(self, name: str) -> tf.Tensor:
        t = self._series.get(name)
        if t is None:
            raise ValueError(f"the model input carries no {name!r} series: add it to "
                             "Config.INPUT_SERIES (NT-047)")
        return t

    @property
    def open(self) -> tf.Tensor:
        return self._base("open")

    @property
    def high(self) -> tf.Tensor:
        return self._base("high")

    @property
    def low(self) -> tf.Tensor:
        return self._base("low")

    @property
    def volume(self) -> tf.Tensor:
        return self._base("volume")

    def available(self) -> Tuple[str, ...]:
        """The base series this context carries (close always; the rest when present)."""
        return tuple(["close"] + [n for n in ("open", "high", "low", "volume")
                                  if self._series.get(n) is not None])

    def _split_moves(self) -> None:
        x = self.close
        diffs = x[:, 1:] - x[:, :-1]
        zero = tf.zeros((tf.shape(x)[0], 1), dtype=x.dtype)
        self._cache["gains"] = tf.concat(
            [zero, tf.where(diffs > 0, diffs, tf.zeros_like(diffs))], axis=1)
        self._cache["losses"] = tf.concat(
            [zero, tf.where(diffs < 0, -diffs, tf.zeros_like(diffs))], axis=1)

    @property
    def gains(self) -> tf.Tensor:
        if "gains" not in self._cache:
            self._split_moves()
        return self._cache["gains"]

    @property
    def losses(self) -> tf.Tensor:
        if "losses" not in self._cache:
            self._split_moves()
        return self._cache["losses"]

    @property
    def prev_close(self) -> tf.Tensor:
        if "prev_close" not in self._cache:
            x = self.close
            self._cache["prev_close"] = tf.concat([x[:, :1], x[:, :-1]], axis=1)
        return self._cache["prev_close"]

    @property
    def typical_price(self) -> tf.Tensor:
        if "typical_price" not in self._cache:
            self._cache["typical_price"] = (self.high + self.low + self.close) / 3.0
        return self._cache["typical_price"]

    @property
    def true_range(self) -> tf.Tensor:
        if "true_range" not in self._cache:
            pc = self.prev_close
            self._cache["true_range"] = tf.maximum(
                self.high - self.low,
                tf.maximum(tf.abs(self.high - pc), tf.abs(self.low - pc)))
        return self._cache["true_range"]

    @property
    def true_range_moves(self) -> tf.Tensor:
        if "true_range_moves" not in self._cache:
            tr = self.true_range
            self._cache["true_range_moves"] = tf.concat([tf.zeros_like(tr[:, :1]), tr[:, 1:]], axis=1)
        return self._cache["true_range_moves"]


def alpha_from_period(period: float) -> float:
    """EWMA smoothing factor of a period in bars (``alpha = 2 / (period + 1)``)."""
    return 2.0 / (float(period) + 1.0)


def shifted_alpha(period: float, logit_shift: float = 0.0) -> float:
    """``sigmoid(logit(alpha) + logit_shift)``: the alpha after a per-window logit shift."""
    alpha = min(max(alpha_from_period(period), 1e-12), 1.0 - 1e-12)
    logit = math.log(alpha / (1.0 - alpha)) + float(logit_shift)
    return 1.0 / (1.0 + math.exp(-logit))


def m_single_ewma(period: float, eps: float = 1e-3, logit_shift: float = -META_SCALE) -> int:
    """M(eps) of one EWMA: bars until the start state's weight ``(1 - alpha)^M`` is below eps.

    ``logit_shift`` defaults to the maximal *slowing* shift (-META_SCALE), the worst case of
    the per-window adaptation (D-037: ``alpha_min = sigmoid(min logit - 0.5)``).
    """
    alpha = shifted_alpha(period, logit_shift)
    if alpha >= 1.0 - 1e-12:
        return 1
    return int(math.ceil(math.log(eps) / math.log(1.0 - alpha)))


# An EWMA request: {key: (sequence [B, L], alpha [B] or scalar)}. Stage-2 requests may read
# stage-1 results, so cascades (MACD signal, Bollinger variance) stay batchable.
Stage = Dict[str, Tuple[tf.Tensor, tf.Tensor]]

# NOTE on determinism: the engine batches the requests of every instance into one matrix
# call per stage, ordered family by family and, inside a family, request key by request key
# across its instances. That grouping, and tensors computed once and cached (below), keep
# the gradient aggregation order of the pre-NT-046 layer, so training is reproduced
# bit-for-bit (scripts/golden_run.py), not only the forward pass.


class IndicatorFamily:
    """Base class of the registered families (one instance registered per family)."""

    #: registry key ('ma', 'macd', 'rsi', 'bb', ...)
    name: str = ""
    #: which context series the family reads
    inputs: Tuple[str, ...] = ("close",)
    #: the learnable parameters of one instance, in declaration (meta-adjust column) order
    params: Tuple[ParamSpec, ...] = ()
    #: the output channels of one instance, in output order
    channels: Tuple[ChannelSpec, ...] = ()
    #: where the family is drawn by default ('price' or 'panel')
    draw: str = "panel"

    # ------------------------------------------------------------------ configuration
    def parse_instance(self, value) -> Dict[str, float]:
        """A config instance (a scalar period, or a dict of parameter periods) -> full mapping.

        Missing parameters of a dict instance take their textbook defaults."""
        if isinstance(value, Mapping):
            out = {p.name: float(value.get(p.name, p.default)) for p in self.params}
            unknown = set(value) - {p.name for p in self.params}
            if unknown:
                raise ValueError(f"indicator family '{self.name}': unknown parameters {sorted(unknown)}")
            return out
        if len(self.params) != 1:
            raise ValueError(f"indicator family '{self.name}' takes {len(self.params)} parameters; "
                             f"got the scalar {value!r}")
        return {self.params[0].name: float(value)}

    # ------------------------------------------------------------------ naming
    def logit_name(self, index: int, param: str) -> str:
        """The weight name of instance ``index``'s ``param`` logit (stable: bundles load by it)."""
        return f"{self.name}_{index}_{param}"

    def learned_name(self, index: int, param: str) -> str:
        """The reporting key of the learned period (``get_learned_parameters`` and telemetry)."""
        if len(self.params) == 1:
            return f"{self.name}_period_{index}"
        return f"{self.name}_{index}_{param}"

    # ------------------------------------------------------------------ computation
    # ``cache`` is a per-instance dict the engine passes to all three methods: a tensor a
    # later method reuses (MACD's line) is computed ONCE and cached, never recomputed - a
    # duplicate op would change the gradient aggregation order (see the NOTE above).
    def stage1(self, ctx: FamilyContext, alphas: Dict[str, tf.Tensor], cache: dict) -> Stage:
        """The EWMA requests that read only the context series."""
        raise NotImplementedError

    def stage2(self, ctx: FamilyContext, alphas: Dict[str, tf.Tensor],
               s1: Dict[str, tf.Tensor], cache: dict) -> Stage:
        """The EWMA requests that read stage-1 results (empty for most families)."""
        return {}

    def outputs(self, ctx: FamilyContext, alphas: Dict[str, tf.Tensor],
                s1: Dict[str, tf.Tensor], s2: Dict[str, tf.Tensor], cache: dict) -> List[tf.Tensor]:
        """The channel tensors ``[B, L]`` of one instance, in ``channels`` order."""
        raise NotImplementedError

    # ------------------------------------------------------------------ warm-up (D-037)
    def m_eps(self, periods: Mapping[str, float], eps: float = 1e-3,
              logit_shift: float = -META_SCALE) -> int:
        """Bars after which the output's dependence on the start state is below ``eps``.

        ``periods`` maps each parameter to its current period. The default is conservative
        (the sum of every parameter's single-EWMA tail); families with a known tighter
        composition override it."""
        return sum(m_single_ewma(periods[p.name], eps, logit_shift) for p in self.params)


# ------------------------------------------------------------------ soft extremum (NT-047)
# The smooth rolling max / min: for bar t and learned period p, a Boltzmann-weighted average
# over an EXACT rolling window of p bars (fractional p: the oldest bar enters with weight
# p - floor(p), which makes the value differentiable in the period),
#     soft_ext_t = sum_k m_tk e^{+-beta x_k / r_t} x_k / sum_k m_tk e^{+-beta x_k / r_t},
# with r_t the window's own range (max - min over the bars it holds, a temperature only:
# stop_gradient); the exponent is taken against the window's hard extreme (it cancels in the
# ratio). The exponent is dimensionless and lies in [-beta, 0], so the form is invariant to
# the scale and the level of the series, cannot overflow for any beta, and needs no clip.
# It is a convex combination of the window's values, so it always lies inside the window's
# range and forgets a peak the moment the peak leaves the window. Causal: bar t reads only
# bars k <= t. Computed as one [B, L, L] weight tensor per call (the same size as the
# layer's batched EWMA matrices; no gathers, whose scatter-add gradients are not
# reproducible on the CPU).


def soft_rolling_extremum(series: tf.Tensor, alpha: tf.Tensor, sign: float) -> tf.Tensor:
    """Smooth rolling max (``sign`` +1) / min (-1) of ``series`` ``[B, L]`` over the
    learned period ``2 / alpha - 1`` bars (``alpha`` scalar or ``[B]``), truncated at the
    window start like the textbook expanding-start rolling extremum."""
    x = tf.cast(series, tf.float32)
    a = tf.clip_by_value(tf.cast(alpha, tf.float32), 1e-6, 1.0 - 1e-6)
    a = a + tf.zeros_like(x[:, 0])                                  # scalar or [B] -> [B]
    p = 2.0 / a - 1.0                                               # learned period, bars
    n = tf.shape(x)[1]
    idx = tf.range(n)
    lag = tf.cast(idx[None, :] - idx[:, None], tf.float32)          # [L(t), L(k)]: k - t
    causal = tf.cast(lag <= 0.0, tf.float32)
    m = tf.clip_by_value(lag[None] + p[:, None, None], 0.0, 1.0) * causal[None]  # [B, L, L]
    inside = m > 0.0
    xk = x[:, None, :] + tf.zeros_like(m)                           # [B, L, L]
    xt = x[:, :, None] + tf.zeros_like(m)
    hi = tf.reduce_max(tf.where(inside, xk, xt), axis=2)            # the window's range
    lo = tf.reduce_min(tf.where(inside, xk, xt), axis=2)
    r = tf.stop_gradient(hi - lo + 1e-6 * (tf.abs(hi) + tf.abs(lo)) + 1e-12)
    ext = tf.stop_gradient(hi if sign > 0 else lo)                  # the window's hard extreme
    # exponent sign * beta * (x_k - extreme) / range, in [-beta, 0] inside the window (0 outside,
    # where m = 0): every weight is at most 1, for any beta and any scale of the series
    d = tf.where(inside, sign * (xk - ext[:, :, None]), tf.zeros_like(m))
    w = m * tf.exp(SOFT_EXTREMUM_BETA * d / r[:, :, None])
    return tf.reduce_sum(w * xk, axis=2) / tf.reduce_sum(w, axis=2)  # den > 0: the extreme bar


def m_soft_extremum(period: float, eps: float = 1e-3, logit_shift: float = -META_SCALE) -> int:
    """M(eps) of one soft rolling extremum: the window itself (the learned period after the
    maximal slowing shift), plus the fractional edge bar and one bar of headroom."""
    alpha = shifted_alpha(period, logit_shift)
    return int(math.ceil(2.0 / alpha - 1.0)) + 2


def compute_reference(family: IndicatorFamily, close, periods: Mapping[str, float],
                      logit_shift: float = 0.0, *, series: Optional[Mapping[str, "object"]] = None,
                      ratio_floor: Optional[float] = None, warmup: Optional[str] = None,
                      volume_floor: Optional[float] = None):
    """Eagerly compute one instance's channels with fixed periods (scan EWMAs, no layer).

    ``close`` is ``[L]`` or ``[B, L]``; ``series`` optionally maps the other base series
    ('open' / 'high' / 'low' / 'volume') to arrays of the same shape (NT-047); ``ratio_floor``
    is the ratio channels' floor (NT-369, ``Config.INDICATOR_RATIO_FLOOR``; ``None`` = off),
    ``warmup`` the warm-up fill (NT-392, ``Config.INDICATOR_WARMUP``; ``None`` = off) and
    ``volume_floor`` the volume floor (NT-394, ``Config.INDICATOR_VOLUME_FLOOR``; ``None`` = off).
    The channels are the family's own, before the layer's optional normalisation (NT-136,
    :func:`channel_affine`). Used by the offset-invariance tests of M(eps) and by drawing code that
    needs a family's channels outside the model."""
    import numpy as np

    import neural_trade.utils.math as mh

    def _prep(arr):
        a = np.asarray(arr, dtype=np.float32)
        return tf.constant(a[None, :] if a.ndim == 1 else a)

    extra = {k: _prep(v) for k, v in (series or {}).items()}
    ctx = FamilyContext(_prep(close), **extra, ratio_floor=ratio_floor, warmup=warmup,
                        volume_floor=volume_floor)
    alphas = {p.name: tf.constant(shifted_alpha(periods[p.name], logit_shift), tf.float32)
              for p in family.params}
    cache: dict = {}
    s1 = {k: mh.ewma_sequence(seq, a) for k, (seq, a) in family.stage1(ctx, alphas, cache).items()}
    s2 = {k: mh.ewma_sequence(seq, a) for k, (seq, a) in family.stage2(ctx, alphas, s1, cache).items()}
    return [t.numpy() for t in family.outputs(ctx, alphas, s1, s2, cache)]
