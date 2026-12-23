"""The discovered indicators on price: each learned indicator next to the same indicator at its textbook period.

VISION "What every run delivers": the indicators the network learned are the product, drawn on the price
chart next to the textbook defaults. This is the first comprehension view (D-027); D-014 applies in full.

:func:`discovered_indicators` (registry entry) draws, for one window of a block (the ``LOOKBACK`` bars the
model reads, ending at its decision bar):

* the block's close (one point per window) with the chosen window marked;
* a grid, one row per family (moving average, Bollinger bands, RSI, MACD) and one column per copy
  (#0 / #1 / #2): the learned indicator (solid) against the same indicator at its configured textbook period
  (dashed; ``MA_SPANS``, ``MACD_SETTINGS``, ``RSI_PERIODS``, ``BB_PERIODS``), on price for the moving averages
  and Bollinger bands, in their own panels for RSI and MACD;
* how each base period moved over training (metrics.jsonl, from the recorded start), against its textbook
  value, and, in a strip right of the last epoch, how the period the model applies varies per window: 5-95%
  and the middle 50% of the block's windows, their median, this window's period and the served base period;
  a copy whose applied period is longer than the window (``LOOKBACK`` bars) in some windows is flagged there
  with a triangle on the window's length (NT-058: its EWMA has not warmed up by the window's last bar);
* a table of learned against textbook periods and their change (:func:`discovered_table`, which the notebook
  also shows as a DataFrame), with the share of windows applied beyond the window and the same flag.

*Learned* is the period the served model applied to this window: the base logit plus
``0.5 * tanh(meta_adjust)`` of the window, turned into bars
(:func:`~neural_trade.visualization.indicator_evolution.applied_periods`; ``learned="base"`` draws the base
periods instead, meta_adjust = 0, what metrics.jsonl logs). *Textbook* is the configured period the copy
starts from. Colour = copy, as in the period figures of :mod:`indicator_evolution` (horizon colours are for
horizons only); solid = learned, dashed = textbook; dotted is not used (it means training everywhere).

What is drawn is what the network computes (NT-403). Every line, learned and textbook, of every family, is the
model's own indicator layer run on this window as the model receives it, and mapped back to the panel's units
(:class:`~neural_trade.visualization.indicator_channels.WindowIndicators`):

* the window is normalised as the model normalises it: the run's window normaliser (``(x - last close) / scale``,
  the volume ``/ vol_scale``; with ``WINDOW_NORMALIZER = "window_sigma"`` also the division by the window's own
  scale u), from ``normalizer=``, ``target_scale=``, the applied periods (``applied_periods`` records the served
  model's normaliser) or the run's ``artifacts/meta.json`` next to ``metrics``;
* a fresh layer of the run's config runs it at the drawn periods (meta_adjust 0, the logits set from the periods),
  so the families, ``EWMA_IMPL``, the ratio floor ``INDICATOR_RATIO_FLOOR`` (NT-369), the warm-up fill
  ``INDICATOR_WARMUP`` (NT-392), the volume floor ``INDICATOR_VOLUME_FLOOR`` (NT-394), ``INDICATOR_BOUND_APPLIED``,
  ``MACD_PARAM`` and the soft gates of OBV, MFI and ADX/DMI act exactly as in the model (``INDICATOR_NORMALIZE``'s
  map, NT-136, is undone per channel): their sharpness
  (``SOFT_SIGN_SHARPNESS``) is per model price unit, which is why recomputing them on raw quote-currency windows
  drew other lines (NT-403);
* each channel goes back to its panel's units: price levels (moving averages, Bollinger, Keltner, VWAP, Donchian)
  as ``value * P + last close``, price changes (MACD, ATR) as ``value * P``, the OBV oscillator as
  ``value * vol_scale``, and the bounded channels (RSI, %B, stochastic, Williams %R, MFI, DMI, ADX, CCI) as they are,
  where P is one model price unit in quote currency (the scale; with ``window_sigma`` the scale times u).

When no normaliser is found (or it is the legacy ``per_lag_standard``), the layer runs on the window minus its last
close in quote currency and the subtitle says so (the soft gates and the ratio floor are then not at the model's
scale; the four close-only families are scale-free apart from their 1e-8 guards).

The maths of those four, written out (``models/layers/learnable_indicators.py``; :func:`indicator_lines` is its
numpy twin, which tests/test_viz_indicators.py pins to the layer):

* EWMA (``utils/math.ewma_sequence``; ``ewma_sequence_matrix`` is the same recurrence unrolled, alpha clamped
  to [1e-6, 1 - 1e-6]): ``alpha = 2 / (period + 1)``, ``ema[0] = x[0]``,
  ``ema[t] = alpha * x[t] + (1 - alpha) * ema[t - 1]``. It starts at the window's first bar, because the layer
  sees only the window: at the window's last bar the seed close still weighs ``(1 - alpha) ** (LOOKBACK - 1)``
  (14% for a 60-bar period in a 60-bar window).
* moving average: ``ema(close, p)``.
* MACD: ``line = ema(close, fast) - ema(close, slow)``, ``signal = ema(line, signal)``,
  ``histogram = line - signal`` (the layer also reads ``tanh(10 * histogram)`` of its input).
* RSI: gains and losses are ``max(+-diff(close), 0)`` with a leading 0;
  ``RSI = 100 - 100 / (1 + ema(gains, p) / (ema(losses, p) + 1e-8))``. The smoothing is the same EWMA
  (alpha = 2 / (p + 1)), not Wilder's 1 / p, for the learned and the textbook line alike (the figure says so).
* Bollinger: ``mid = ema(close, p)``, ``var = ema((close - mid) ** 2, p)``, ``std = sqrt(var + 1e-8)``,
  ``upper / lower = mid +- 2 std``, ``%B = (close - lower) / (4 std + 1e-8)``.

Families beyond the four (ATR, stochastic, Williams %R, Keltner, OBV, VWAP, MFI, ADX, CCI, Donchian, and any family
added later) need the model's multi-series window: pass ``ohlcv`` (the block's ``X_model``, ``[N, LOOKBACK, C]`` in
``Config.INPUT_SERIES`` order), or those rows are named in the subtitle instead of being left empty.
:func:`family_lines` and :func:`layer_channels` stay as eager twins of the layer for one window and for the four
(tests use them); the figure no longer draws from them.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from neural_trade.core.indicator_periods import MACD_ROLES, configured_periods
from neural_trade.visualization import theme as T
from neural_trade.visualization.indicator_channels import WindowIndicators, run_normalizer, stored_normalizer
from neural_trade.visualization.indicator_evolution import (
    BEYOND_MARK, BEYOND_WINDOW, COPY_COLORS, FAMILY_DISPLAY, RSI_NOTE, SERVED_LINE, STRIP_FILL, WINDOW_LINE,
    applied_frame, beyond_text, beyond_window, clip_bounds, config_for, display_name, epoch_numbers, epoch_ticks,
    family_columns, find_start, log_range, log_ticks, name_key, numeric, parse_family_name, parse_name, path_of,
    period_frame, row_label, served_epoch, share_text,
)

__all__ = ["discovered_indicators", "discovered_table", "ewma", "family_lines", "indicator_lines",
           "input_price_unit", "layer_channels", "pick_window"]

LEARNED_DASH = T.VAL_DASH          # solid: the learned indicator
# The same indicator at its textbook period is a reference: dashed, with an explicit pattern (plotly's "dash"
# draws as one block in a 30 px legend key, analytics_confidence.REF_DASH). Dotted means training everywhere.
TEXTBOOK_DASH = "6px,4px"
FAMILIES = ("ma", "bb", "rsi", "macd")          # the original rows, in their legend order; further
                                                # families are appended in registry order
PREFIX = {"ma": "ma_period_", "macd": "macd_", "rsi": "rsi_period_", "bb": "bb_period_"}
FAMILY_OF = {v: k for k, v in PREFIX.items()}
FAMILY_NAME = FAMILY_DISPLAY                     # the original four's display names (indicator_evolution)
# the period panels (family, MACD role), in reading order: one panel per learned quantity
PERIOD_GROUPS = (("ma", None), ("rsi", None), ("bb", None), ("macd", "fast"), ("macd", "slow"), ("macd", "signal"))
WINDOW_PICKS = ("last", "typical", "longest", "shortest")
RSI_LEVELS = (30.0, 70.0)
SIGNAL_COLOR = T.INK_2                          # the MACD signal line (the MACD line takes the copy colour)
CLOSE_LINE = dict(color=T.INK_2, width=1.2)
THIS_WINDOW = dict(symbol="x", size=9, color=T.INK, line=dict(color=T.PAPER, width=1))
BASE_MARK = dict(symbol="circle-open", size=9, color=T.INK_2, line=dict(width=1.5))
MEDIAN_MARK = dict(symbol="diamond", size=10, line=dict(color=T.PAPER, width=1))
BOUND_LINE = dict(color=T.NEUTRAL, width=1, dash="5px,4px")    # the clip bounds of the base periods
TABLE_HEADING = ("<b>Learned against textbook periods</b> · bars; the change against the textbook period in "
                 "brackets")

_ALPHA_CLAMP = 1e-6                             # = utils.math._EWMA_ALPHA_CLAMP (that module imports TensorFlow)
_EPS = 1e-8                                     # the layer's guards (RSI, Bollinger)
_ROW_PX = {"overview": 96, "ma": 190, "bb": 210, "rsi": 140, "macd": 165, "period": 172}
# between rows: the tick labels and x title of the panel above, then the next panel's two-line heading (its
# title above its keys, so a heading fits one panel of a 1100 px output)
_GAP_PX = 86
_TABLE_HEADER_PX, _TABLE_ROW_PX = 40, 21        # the header has room for two lines (it wraps at 1100 px)
#: the table's relative column widths. At an 1100 px output no indicator label wraps (a wrapped label makes its
#: row taller, and the table, sized for one line per row, then scrolls its last rows out of the saved figure: the
#: three Keltner atr_period labels hid the Donchian rows) and no header needs more than its two lines
TABLE_COLUMN_WIDTHS = (1.6, 0.75, 1.2, 1.15, 0.8, 1.05, 0.8, 1.45, 1.0)
_MARGIN_T, _MARGIN_B = 248, 40
_TOP_LEGEND_PX = 62                             # the figure-wide legend ends this far above the first panel: its heading
                                                # is a title line and a key row (NT-023), about 49 px up
_MACD_LINES = ("line", "signal", "hist")        # the MACD channels, in the layer's order


# ---------------------------------------------------------------------------------- the model's indicator maths
def _alpha(period) -> np.ndarray:
    return np.clip(2.0 / (np.asarray(period, dtype=float) + 1.0), _ALPHA_CLAMP, 1.0 - _ALPHA_CLAMP)


def ewma(x, period) -> np.ndarray:
    """The layer's EWMA along the last axis: ``alpha = 2 / (period + 1)``, ``ema[0] = x[0]``,
    ``ema[t] = alpha * x[t] + (1 - alpha) * ema[t - 1]``. ``period``: a number, or one per series
    (broadcast to ``x.shape[:-1]``, e.g. the period each window was given)."""
    x = np.asarray(x, dtype=float)
    a = np.broadcast_to(_alpha(period), x.shape[:-1])
    out = np.empty_like(x)
    out[..., 0] = x[..., 0]
    for t in range(1, x.shape[-1]):
        out[..., t] = a * x[..., t] + (1.0 - a) * out[..., t - 1]
    return out


def _instances(names) -> Dict[str, List[int]]:
    """{family: [copy index, ...]} for the period names present (MACD counts once per copy)."""
    out: Dict[str, List[int]] = {f: [] for f in FAMILIES}
    for name in names:
        prefix, idx, _ = parse_name(str(name))
        fam = FAMILY_OF.get(prefix)
        if fam is not None and idx not in out[fam]:
            out[fam].append(idx)
    return {f: sorted(v) for f, v in out.items()}


def _names_of(fam: str, idx: int) -> List[str]:
    if fam == "macd":
        return [f"macd_{idx}_{r}" for r in MACD_ROLES]
    if fam in PREFIX:
        return [f"{PREFIX[fam]}{idx}"]
    family = _family_obj(fam)
    return [family.learned_name(idx, p.name) for p in family.params]


def _period_name(fam: str, idx: int, role: Optional[str]) -> str:
    names = _names_of(fam, idx)
    if role is None:
        return names[0]
    if fam == "macd":
        return names[MACD_ROLES.index(role)]
    return next(n for n in names if n.endswith(f"_{role}"))


def _observed_mass(period, shape, n: int) -> np.ndarray:
    """NT-392's ``w_t = 1 - (1 - a)^t`` with bar 0 set to 1 (``indicators.base.observed_mass``), ``[..., n]`` for the
    windows of ``shape``; ``a`` is :func:`_alpha` (the same clamp)."""
    a = np.broadcast_to(_alpha(period), shape)[..., None]
    w = -np.expm1(np.arange(n, dtype=float) * np.log1p(-a))
    w[..., 0] = 1.0
    return w


def _warmup_fill(warmup: Optional[str]) -> bool:
    mode = "off" if warmup is None else str(warmup).strip().lower()
    if mode not in ("off", "fill"):
        raise ValueError(f"warmup must be 'off' or 'fill' (Config.INDICATOR_WARMUP, NT-392), got {warmup!r}")
    return mode == "fill"


def indicator_lines(close, periods, *, ratio_floor: Optional[float] = None,
                    warmup: Optional[str] = None) -> Dict[str, Dict[str, np.ndarray]]:
    """Every indicator of ``periods`` on the close window(s) ``close`` (``[..., T]``), by the layer's formulas.

    ``periods``: {metrics name: period in bars} (``ma_period_0``, ``macd_0_fast`` / ``_slow`` / ``_signal``,
    ``rsi_period_0``, ``bb_period_0`` ...; a Series row of :func:`applied_periods` works), each a number or one
    value per window. Returns ``{"ma_0": {"ma"}, "macd_0": {"line", "signal", "hist"}, "rsi_0": {"rsi"},
    "bb_0": {"mid", "upper", "lower", "std", "pct_b"}, ...}``; a MACD copy needs all three of its periods.
    ``ratio_floor``: the RSI floor of ``Config.INDICATOR_RATIO_FLOOR`` (NT-369) in the units of ``close``; ``None``
    (or 0) is off, the formula above. ``warmup``: ``Config.INDICATOR_WARMUP`` (NT-392; ``None`` or ``"off"`` is
    off): ``"fill"`` fills RSI's gains and losses (their level split evenly) and Bollinger's variance (its level) by
    the observed mass ``1 - (1 - alpha)^t``, as the families do. A numpy twin of the four close-only families, which
    are scale-free apart from their 1e-8 guards, in their own units (the layer's ``INDICATOR_NORMALIZE`` map is not
    applied); the figure draws the model's own layer since NT-403
    (:class:`~neural_trade.visualization.indicator_channels.WindowIndicators`)."""
    x = np.asarray(close, dtype=float)
    floor = float(ratio_floor) if ratio_floor else 0.0
    fill = _warmup_fill(warmup)
    per = {str(k): np.asarray(v, dtype=float) for k, v in dict(periods).items() if v is not None}
    diffs = np.diff(x, axis=-1)
    zero = np.zeros(x.shape[:-1] + (1,))
    gains = np.concatenate([zero, np.where(diffs > 0, diffs, 0.0)], axis=-1)
    losses = np.concatenate([zero, np.where(diffs < 0, -diffs, 0.0)], axis=-1)
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for fam, idxs in _instances(per).items():
        for i in idxs:
            names = _names_of(fam, i)
            if not all(n in per and np.all(np.isfinite(per[n])) for n in names):
                continue
            p = [per[n] for n in names]
            if fam == "ma":
                lines = {"ma": ewma(x, p[0])}
            elif fam == "macd":
                line = ewma(x, p[0]) - ewma(x, p[1])
                sig = ewma(line, p[2])
                lines = {"line": line, "signal": sig, "hist": line - sig}
            elif fam == "rsi":
                g, lo = ewma(gains, p[0]), ewma(losses, p[0])
                if fill:   # NT-392: the pre-window mass, filled by the level split evenly (indicators.base.warmup_pair)
                    level = (g + lo) / _observed_mass(p[0], x.shape[:-1], x.shape[-1])
                    half = (g - lo) / 2.0
                    g, lo = half + level / 2.0, level / 2.0 - half
                # NT-369: the slack max(F - (G + L), 0) is exactly 0 where the movement is at least the floor
                den = lo + _EPS + (np.maximum(floor - (g + lo), 0.0) if floor > 0.0 else 0.0)
                lines = {"rsi": 100.0 - 100.0 / (1.0 + g / den)}
            else:
                mid = ewma(x, p[0])
                var = ewma((x - mid) ** 2, p[0])
                if fill:   # NT-392: the zero-started variance filled by its level (indicators.base.warmup_level)
                    var = var / _observed_mass(p[0], x.shape[:-1], x.shape[-1])
                std = np.sqrt(var + _EPS)
                lines = {"mid": mid, "upper": mid + 2.0 * std, "lower": mid - 2.0 * std, "std": std,
                         "pct_b": (x - (mid - 2.0 * std)) / (4.0 * std + _EPS)}
            out[f"{fam}_{i}"] = lines
    return out


def layer_channels(close, periods, *, ratio_floor: Optional[float] = None,
                   warmup: Optional[str] = None) -> np.ndarray:
    """The indicator layer's output channels for ``close`` (``[..., T]``, in the units the layer is given) at
    ``periods``: ``[..., T, C]`` in the layer's order - every MA copy; per MACD copy line, signal, histogram,
    ``tanh(10 * histogram)``; every RSI copy; per Bollinger copy mid, upper, lower, %B; the input itself
    (31 channels with the default 3 copies per family). ``ratio_floor``: ``Config.INDICATOR_RATIO_FLOOR``, in the
    layer's units (NT-369); ``warmup``: ``Config.INDICATOR_WARMUP`` (NT-392). The layer's output with
    ``Config.INDICATOR_NORMALIZE`` off: on, the layer maps each channel by ``indicators.channel_affine`` (NT-136)."""
    x = np.asarray(close, dtype=float)
    lines = indicator_lines(x, periods, ratio_floor=ratio_floor, warmup=warmup)
    inst = _instances(periods)
    chans = [lines[f"ma_{i}"]["ma"] for i in inst["ma"]]
    for i in inst["macd"]:
        m = lines[f"macd_{i}"]
        chans += [m[k] for k in _MACD_LINES] + [np.tanh(10.0 * m["hist"])]
    chans += [lines[f"rsi_{i}"]["rsi"] for i in inst["rsi"]]
    for i in inst["bb"]:
        b = lines[f"bb_{i}"]
        chans += [b["mid"], b["upper"], b["lower"], b["pct_b"]]
    return np.stack(chans + [x], axis=-1)


def _family_obj(name: str):
    """One registered family. Imported here so the numpy path of this module stays free of TensorFlow."""
    import neural_trade.indicators  # noqa: F401  (registers the families)
    from neural_trade.indicators.registry import Indicators

    return Indicators.get(name)


def _registry_names() -> List[str]:
    import neural_trade.indicators  # noqa: F401
    from neural_trade.indicators.registry import Indicators

    return list(Indicators.registry)


def _draws_on_price(fam: str) -> bool:
    family = _family_obj(fam)
    return family.draw == "price" or any(ch.draw == "price" for ch in family.channels)


def _extra_families(names) -> List[str]:
    """Registered families beyond the original four that ``names`` actually logs, registry order."""
    found = []
    for name in names:
        fam, _, _ = parse_family_name(str(name))
        if fam and fam not in FAMILIES and fam not in found:
            found.append(fam)
    if not found:
        return []
    order = _registry_names()
    return [fam for fam in order if fam in found] + [fam for fam in found if fam not in order]


def _context_size(config) -> int:
    size = getattr(config, "variance_context_size", None)
    return int(size()) if callable(size) else 0


def family_lines(window_ohlcv, periods, config, *, price_unit: Optional[float] = 1.0,
                 volume_unit: Optional[float] = 1.0) -> Dict[str, Dict[str, np.ndarray]]:
    """Channels of every configured family on one window, from that family's ``outputs``.

    ``window_ohlcv`` is ``[L]`` (close only) or ``[L, C]`` in ``config.INPUT_SERIES`` order.
    Each period becomes an alpha through ``logit_from_period`` and ``alpha_from_logit``, the
    same pair ``LearnableIndicators`` uses when meta_adjust is 0. One eager window, no live
    weights: textbook lines are this function at the textbook periods, not a swap of a model's
    logits. The original four families stay on :func:`indicator_lines` (numpy, no TensorFlow).
    A family whose inputs the window does not carry is left out.

    ``price_unit``: one model-input price unit in the window's price units, where the ratio floor
    ``Config.INDICATOR_RATIO_FLOOR`` (NT-369, input units) is placed: ``1`` for a window that is already the model's
    normalised input; for a raw window, the run's target scale, or with ``window_sigma`` the window's own scale u, in
    quote currency (:func:`input_price_unit`). ``None`` draws the ratios without the floor. ``volume_unit``: the same
    for the volume floor ``Config.INDICATOR_VOLUME_FLOOR`` (NT-394, model-input volume units): ``1`` for the model's
    input, the run's volume scale for a raw window, ``None`` for MFI and VWAP without the floor. The warm-up fill
    ``Config.INDICATOR_WARMUP`` (NT-392) is the config's. The channels are the families' own, in their own units: the
    layer's ``Config.INDICATOR_NORMALIZE`` map (NT-136) is not applied.

    It runs the families on the window as given. On a raw window in quote currency the soft gates of OBV, MFI and
    ADX/DMI (``indicators/base.SOFT_SIGN_SHARPNESS``, per model price unit) act at the wrong scale, which is the
    defect NT-403 removed from the figure: it now draws through
    :class:`~neural_trade.visualization.indicator_channels.WindowIndicators`. Give this helper the model's input.
    """
    import tensorflow as tf

    import neural_trade.utils.math as mh
    from neural_trade.indicators import DERIVED_SERIES, FamilyContext, indicator_instances

    window = np.asarray(window_ohlcv, dtype=np.float32)
    series_names = list(getattr(config, "INPUT_SERIES", None) or ["close"])
    if window.ndim == 1:
        cols = {"close": window}
    elif window.ndim == 2 and window.shape[-1] in (len(series_names),
                                                   len(series_names) + _context_size(config)):
        # the variance-context channels (NT-306, default since D-073) ride after the series channels: not indicator input
        cols = {name: window[:, i] for i, name in enumerate(series_names)}
    else:
        raise ValueError(f"window must be [L] or [L, C] in INPUT_SERIES order with C = {len(series_names)} (the series) or "
                         f"{len(series_names) + _context_size(config)} (series + variance-context channels), got {window.shape}")

    def prep(arr):
        return tf.constant(np.asarray(arr, dtype=np.float32)[None, :])

    floor = float(getattr(config, "INDICATOR_RATIO_FLOOR", 0.0) or 0.0)
    vfloor = float(getattr(config, "INDICATOR_VOLUME_FLOOR", 0.0) or 0.0)
    ctx = FamilyContext(prep(cols["close"]), **{k: prep(v) for k, v in cols.items() if k != "close"},
                        ratio_floor=floor * float(price_unit) if (floor > 0.0 and price_unit) else None,
                        warmup=str(getattr(config, "INDICATOR_WARMUP", "off") or "off"),
                        volume_floor=vfloor * float(volume_unit) if (vfloor > 0.0 and volume_unit) else None)
    available = set(ctx.available())
    per = {str(k): float(v) for k, v in dict(periods or {}).items() if v is not None and np.isfinite(v)}
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for name, raw in indicator_instances(config).items():
        family = _family_obj(name)
        missing = (set(family.inputs) - available
                   - {d for d, req in DERIVED_SERIES.items() if set(req) <= available})
        if missing:
            continue
        for i, inst in enumerate(family.parse_instance(v) for v in raw):
            alphas = {}
            for p in family.params:
                period = per.get(family.learned_name(i, p.name), inst[p.name])
                alphas[p.name] = mh.alpha_from_logit(mh.logit_from_period(tf.constant(period, tf.float32), 1e-8))
            cache: dict = {}
            s1 = {k: mh.ewma_sequence(seq, a) for k, (seq, a) in family.stage1(ctx, alphas, cache).items()}
            s2 = {k: mh.ewma_sequence(seq, a) for k, (seq, a) in family.stage2(ctx, alphas, s1, cache).items()}
            chans = family.outputs(ctx, alphas, s1, s2, cache)
            out[f"{name}_{i}"] = {spec.name: np.asarray(t.numpy()[0], dtype=float) for spec, t in
                                  zip(family.channels, chans)}
    return out


def input_price_unit(config, close_window, *, target_scale: Optional[float] = None,
                     metrics=None) -> Tuple[Optional[float], Optional[str]]:
    """``(unit, note)``: one model-input price unit in the raw window's price units, where the drawing places the ratio
    floor ``Config.INDICATOR_RATIO_FLOOR`` (NT-369), or None.

    The floor is in the model input's units: the target scale with ``window_relative``, the window's own scale u
    with ``window_sigma`` (the model divides each window by it). The drawn windows are raw prices, so the unit is the
    target scale in quote currency, or u in quote currency (``data.scaling.window_sigma_dollars`` on this window's
    close, the model's numpy twin). The target scale is ``target_scale``, else the run's ``artifacts/meta.json`` next
    to ``metrics``. ``(None, None)`` with the floor off; ``(None, note)`` when the unit cannot be found, and the
    ratio channels are then drawn without the floor."""
    floor = float(getattr(config, "INDICATOR_RATIO_FLOOR", 0.0) or 0.0)
    if floor <= 0.0:
        return None, None
    kind = str(getattr(config, "WINDOW_NORMALIZER", "window_relative"))
    scale = float(target_scale) if target_scale else None
    if scale is None:
        rec = stored_normalizer(metrics)
        if rec is not None:
            scale = float(rec.get("scale") or 0.0) or None
            kind = str(rec.get("kind", kind))
    missing = f"ratio floor {floor:g} not drawn (the run's target scale is unknown)"
    if scale is None or not math.isfinite(scale) or scale <= 0.0:
        return None, missing
    if kind == "window_relative":
        return scale, None
    if kind == "window_sigma":
        from neural_trade.data.scaling import window_sigma_dollars

        steps = [float(h) for h in config.HORIZON_STEPS]
        u, _ = window_sigma_dollars(np.asarray(close_window, dtype=np.float64).reshape(1, -1), sum(steps) / len(steps),
                                    float(config.WINDOW_SIGMA_FLOOR) * scale)
        return (float(u[0]), None) if np.isfinite(u[0]) and u[0] > 0 else (None, missing)
    return None, f"ratio floor {floor:g} not drawn ({kind} has no single price unit)"


# ---------------------------------------------------------------------------------- which window
def pick_window(window, n: int, applied=None) -> int:
    """Index of the window to draw among ``n``: an int (negative counts from the end), ``"last"`` (or None),
    or, with the applied periods, ``"typical"`` (the window whose applied periods are closest to the block's
    medians, in log space), ``"longest"`` / ``"shortest"`` (the largest / smallest mean applied / base ratio:
    where meta_adjust stretches or shrinks the periods most)."""
    if n < 1:
        raise ValueError("no windows to pick from")
    if window is None or (isinstance(window, str) and window == "last"):
        return n - 1
    if isinstance(window, (int, np.integer)) and not isinstance(window, bool):
        w = int(window) + (n if int(window) < 0 else 0)
        if not 0 <= w < n:
            raise ValueError(f"window {window} is outside the block's {n:,} windows")
        return w
    if window in WINDOW_PICKS:
        app = applied_frame(applied)
        if app is None:
            raise ValueError(f"window={window!r} needs the applied periods (applied=)")
        cols = [c for c in app.columns if parse_name(str(c))[0]]
        logp = np.log(np.clip(app[cols].to_numpy(float), 1e-6, None))
        if window == "typical":
            return int(np.nanargmin(((logp - np.nanmedian(logp, axis=0)) ** 2).sum(axis=1)))
        base = app.attrs.get("base") or {}
        ref = (np.log([float(base.get(c, np.nan)) for c in cols]) if base
               else np.nanmedian(logp, axis=0))
        shift = np.nanmean(logp - ref, axis=1)
        return int(np.nanargmax(shift) if window == "longest" else np.nanargmin(shift))
    raise ValueError(f"window must be an index or one of {WINDOW_PICKS}, got {window!r}")


# ---------------------------------------------------------------------------------- what is drawn
@dataclass
class _View:
    """Everything the figure and the table read, gathered once so the two always agree."""

    config: object
    names: List[str]
    textbook: Dict[str, float]
    base: Dict[str, float]
    base_source: str
    app: Optional[pd.DataFrame]
    w: Optional[int]
    drawn: Dict[str, float]
    drawn_kind: str
    df: Optional[pd.DataFrame]
    epochs: np.ndarray
    init: Dict[str, float]
    source: Optional[str]
    served: Optional[float]
    block: str
    n: int
    lookback: Optional[int]
    notes: List[str] = field(default_factory=list)


def _status_epoch(path: Optional[Path]) -> Optional[float]:
    """The served epoch (1-based) from the run's status.json next to metrics.jsonl, or None."""
    if path is None:
        return None
    f = path.with_name("status.json")
    try:
        e = json.loads(f.read_text(encoding="utf-8")).get("weights_epoch")
        return float(e) if e is not None else None
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def _gather(applied, config, metrics, window, start, learned, n_windows, block) -> _View:
    config = config_for(metrics, config)
    textbook = configured_periods(config)
    app = applied_frame(applied)
    df = period_frame(metrics) if metrics is not None else None
    cols = sorted(family_columns(df), key=name_key) if df is not None else []
    x = epoch_numbers(df) if df is not None else np.zeros(0)
    init, source = find_start(path_of(metrics), config, start)
    notes: List[str] = []
    served = None
    if df is not None and len(cols) and len(x):
        if app is not None and app.attrs.get("base"):
            served = served_epoch(df, cols, x, app)       # the logged epoch whose periods are the served base
            if served is None:
                notes.append("the served base periods match no epoch of metrics.jsonl")
        else:
            served = _status_epoch(path_of(metrics))
    base, base_source = {}, ""
    if app is not None and app.attrs.get("base"):
        base, base_source = {k: float(v) for k, v in app.attrs["base"].items()}, "served weights"
    elif df is not None and len(cols) and len(x):
        hit = np.where(x == served)[0] if served is not None else []
        row = int(hit[-1]) if len(hit) else len(x) - 1
        base = {c: float(numeric(df[c])[row]) for c in cols}
        base_source = f"epoch {int(x[row])} of metrics.jsonl" + ("" if len(hit) else " (the last)")
    names = sorted({str(k) for k in (*textbook, *base, *(app.columns if app is not None else ()))
                    if parse_family_name(str(k))[0]}, key=name_key)
    n = len(app) if app is not None else int(n_windows or 0)
    w = pick_window(window, n, app) if n else None
    if learned == "applied" and app is not None and w is not None:
        drawn = {c: float(app[c].iloc[w]) for c in app.columns if c in names}
        kind = "applied"
    else:
        drawn, kind = dict(base), "base"
        if learned == "applied" and base:
            notes.append("no applied periods given: the learned lines use the base periods")
    if not base:
        notes.append("no learned periods given (pass applied= or metrics=)")
    lookback = getattr(config, "LOOKBACK", None) if config is not None else None
    blk = block or (app.attrs.get("block") if app is not None else None) or "input"
    return _View(config, names, textbook, base, base_source, app, w, drawn, kind, df, x, init, source, served,
                 blk, n, lookback, notes)


def _pct(a, b) -> float:
    return 100.0 * (a / b - 1.0) if np.isfinite(a) and np.isfinite(b) and b else np.nan


def _table(v: _View) -> pd.DataFrame:
    lo_b, hi_b = clip_bounds(v.config)
    rows = {}
    for c in v.names:
        t, b = float(v.textbook.get(c, np.nan)), float(v.base.get(c, np.nan))
        row = {"indicator": row_label(c), "textbook": t, "learned (served base)": b,
               "base vs textbook %": _pct(b, t)}
        if v.app is not None and c in v.app.columns:
            a = v.app[c].to_numpy(float)
            a = a[np.isfinite(a)]
            p5, p50, p95 = np.percentile(a, [5, 50, 95]) if len(a) else (np.nan,) * 3
            row.update({"applied median": p50, "median vs textbook %": _pct(p50, t), "applied p5": p5,
                        "applied p95": p95, "this window": float(v.app[c].iloc[v.w]) if v.w is not None else np.nan})
            if v.lookback:
                share = beyond_window(a, v.lookback)
                row["applied > lookback, % of windows"] = share
                row["beyond window"] = BEYOND_MARK if share > 0 else ""
        if v.df is not None and c in v.df.columns:
            traj = numeric(v.df[c])
            s0 = v.init.get(c)
            both = np.concatenate([[s0] if s0 is not None else [], traj]).astype(float)
            ok = both[np.isfinite(both)]
            row.update({"training min": float(ok.min()) if len(ok) else np.nan,
                        "training max": float(ok.max()) if len(ok) else np.nan})
        if lo_b and hi_b and np.isfinite(b) and b > 0:
            row["base near a clip bound"] = ("ceiling" if hi_b / b - 1 <= 0.05 else "floor" if b / lo_b - 1 <= 0.05
                                             else "")
        rows[c] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    if len(out):
        out.index.name = "period"
    what = (f"applied = the period each of the {v.n:,} {v.block} windows gets (served weights); "
            f"this window = #{v.w:,}" if v.app is not None and v.w is not None else "no applied periods given")
    beyond = (f"; {BEYOND_MARK} = applied longer than the {v.lookback:g}-bar window in some windows (the EWMA has "
              "not warmed up there)" if v.lookback and v.app is not None else "")
    out.attrs.update(block=v.block, n=v.n, window=v.w, served_epoch=v.served, base_source=v.base_source,
                     caption=f"Periods in bars. textbook = the configured start; learned (served base) = the "
                             f"trained logit with meta_adjust = 0 ({v.base_source or 'unknown'}); {what}{beyond}.")
    return out


def discovered_table(applied=None, config=None, *, metrics=None, window="last", start=None) -> pd.DataFrame:
    """Learned against textbook periods, one row per learned period (index = the metrics name, model order).

    Columns: ``indicator``; ``textbook`` (the configured period); ``learned (served base)`` and
    ``base vs textbook %``; with ``applied`` (:func:`applied_periods` on a block's windows): ``applied median``
    and ``median vs textbook %``, ``applied p5`` / ``applied p95``, ``this window`` (the ``window`` of
    :func:`pick_window`), ``applied > lookback, % of windows`` (an EWMA longer than the window has not
    warmed up at its end) and ``beyond window`` (the flag, NT-058: a triangle when that share is above 0);
    with ``metrics``: ``training min`` / ``training max`` (start included); with the
    clip bounds of the config: ``base near a clip bound``. ``attrs``: block, n, window, served_epoch, caption.
    The same numbers as the table in :func:`discovered_indicators`."""
    return _table(_gather(applied, config, metrics, window, start, "applied", None, None))


# ---------------------------------------------------------------------------------- figure helpers
def _f32(a):
    return np.asarray(a, dtype=np.float32)


def _p(v) -> str:
    """A period in a key: a whole number as is (a textbook 10), else 3 significant digits with their zeros (a
    learned 10.0 is not the textbook 10; 4.07, 58.9), and no decimals from 100 bars up."""
    if v is None or not np.isfinite(v):
        return "?"
    v = float(v)
    if v == round(v) or v >= 100:
        return f"{v:.0f}"
    return f"{v:#.3g}"


def _periods_text(per: Dict[str, float], fam: str, idx: int) -> str:
    """'4.07' or, for MACD, fast/slow/signal '6.67/32.3/7.29'."""
    return "/".join(_p(per.get(n, np.nan)) for n in _names_of(fam, idx))


def _price_row_px(fam: str) -> int:
    if fam in _ROW_PX:
        return _ROW_PX[fam]
    return 190 if _draws_on_price(fam) else 150


def _y_title(fam: str) -> str:
    known = {"ma": "close", "bb": "close", "rsi": "RSI", "macd": "MACD (price units)"}
    if fam in known:
        return known[fam]
    return "close" if _draws_on_price(fam) else display_name(fam)


def _groups_for(fams: List[str]) -> List[Tuple[str, Optional[str]]]:
    """Period panels: the original six, then one panel per later parameter."""
    groups = [g for g in PERIOD_GROUPS if g[0] in fams]
    for fam in fams:
        if fam in FAMILIES:
            continue
        params = _family_obj(fam).params
        if len(params) == 1:
            groups.append((fam, None))
        else:
            groups.extend((fam, p.name) for p in params)
    return groups


def _one_ohlcv(ohlcv, w: int, n: int) -> np.ndarray:
    ow = np.asarray(ohlcv, dtype=np.float32)
    if ow.ndim == 2:
        ow = ow[None, ...]
    if ow.ndim != 3 or ow.shape[0] != n:
        raise ValueError(f"ohlcv must be [N, L, C] for the same {n} windows, got {tuple(ow.shape)}")
    return ow[int(w)]


def _model_window(config, close_window, ohlcv, w: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """(the raw window the layer is given, its close): the close window for a close-only input; else the model's
    window ``ohlcv[w]``; without one, the close in every price series and a unit volume (only the close-only
    families, which read nothing else, are drawn from it)."""
    series = list(getattr(config, "INPUT_SERIES", None) or ["close"])
    close = np.asarray(close_window, dtype=np.float32)
    if len(series) == 1:
        return close, close
    if ohlcv is not None:
        one = _one_ohlcv(ohlcv, w, n)
        return one, one[:, series.index("close")]
    return np.stack([np.ones_like(close) if s == "volume" else close for s in series], axis=-1), close


def _draw_registered_copy(fig, go, fam, idx, r, c, lid, learned, textbook, series_close, xs, color,
                          learned_name, textbook_name, l_hover, t_hover):
    """One copy of a family beyond the original four: price channels on the close, panel channels alone."""
    key = f"{fam}_{idx}"
    packs = ((learned.get(key), learned_name, LEARNED_DASH, l_hover, f"{key}-l"),
             (textbook.get(key), textbook_name, TEXTBOOK_DASH, t_hover, f"{key}-t"))
    family = _family_obj(fam)
    channels = list(family.channels)
    if family.draw == "price" or any(ch.draw == "price" for ch in channels):
        fig.add_trace(go.Scatter(y=_f32(series_close), **xs, mode="lines", name="close", showlegend=False,
                                 legend=lid, line=CLOSE_LINE,
                                 hovertemplate="close<br>bar %{x}: %{y:,.2f}<extra></extra>"), r, c)
    first = True
    for spec in channels:
        for lines, name, dash, hover, grp in packs:
            if not lines or spec.name not in lines:
                continue
            fig.add_trace(go.Scatter(
                y=_f32(lines[spec.name]), **xs, mode="lines", legend=lid, legendgroup=grp,
                name=name if first else f"{name} {spec.name}", showlegend=bool(first),
                line=dict(color=color, width=2.0 if dash == LEARNED_DASH else 1.6, dash=dash),
                hovertemplate=f"{hover}<br>bar %{{x}}: {spec.name} %{{y:,.4g}}<extra></extra>"), r, c)
        first = False


def _copy_color(idx: int) -> str:
    """Copy #0 / #1 / #2 take the period figures' colours; more copies take the next non-horizon slots."""
    return COPY_COLORS[idx] if idx < len(COPY_COLORS) else T.OTHER_SERIES[idx % len(T.OTHER_SERIES)]


def _key(fig, row, col, legend, name, group, **style):
    """A legend-only entry (drawn nowhere) on the panel at (row, col)."""
    import plotly.graph_objects as go

    fig.add_trace(go.Scatter(x=[None], y=[None], name=name, legend=legend, legendgroup=group, hoverinfo="skip",
                             **style), row, col)


def _time_text(t) -> str:
    try:
        return pd.Timestamp(t).strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return str(t)


# ---------------------------------------------------------------------------------- the figure
def discovered_indicators(data, config=None, *, applied=None, metrics=None, window="last", learned="applied",
                          times=None, block: Optional[str] = None, start=None, height: Optional[int] = None,
                          title: Optional[str] = None, ohlcv=None, target_scale: Optional[float] = None,
                          normalizer=None, **_):
    """The learned indicators on the price of one window, each next to its textbook default (module docstring).

    ``data``: the block's raw close windows ``[N, LOOKBACK]`` as the model reads them (e.g.
    ``split_arrays(cfg)["test"]["X"]``), or one window. ``ohlcv``: the same windows as the model reads
    them, ``[N, LOOKBACK, C]`` in ``Config.INPUT_SERIES`` order (``X_model``); families beyond the
    original four are drawn from it. ``config``: the run's config (textbook periods,
    lookback, clip bounds, the indicator layer's settings; without it, the run's config.yaml next to ``metrics``;
    neither is an error). ``applied``:
    :func:`applied_periods` of the served model on the same windows (its ``attrs["base"]`` holds the served base
    periods). ``metrics``: the run's metrics.jsonl (the periods over training; its period_init.json and
    status.json are read when present). ``window``: see :func:`pick_window`. ``learned``: ``"applied"`` (the
    period the model applied to this window) or ``"base"``. ``times``: the decision-bar time of every window
    (axis labels and the subtitle only). ``block``: the block's name (default: the applied frame's).
    ``normalizer``: the run's window normaliser (a ``WindowNormalizer`` or its ``to_dict`` record), which turns these
    raw windows into the model's input (NT-403); default: ``target_scale`` (the run's target scale in quote currency),
    else the one ``applied`` records (``applied_periods`` takes the served model's), else the run's
    ``artifacts/meta.json`` next to ``metrics`` (:func:`~neural_trade.visualization.indicator_channels.run_normalizer`).
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    X = np.asarray(data, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    n, L = X.shape
    app = applied_frame(applied)
    if app is not None and len(app) != n:
        raise ValueError(f"applied has {len(app)} rows for {n} windows: compute it on the same windows")
    if learned not in ("applied", "base"):
        raise ValueError(f"learned must be 'applied' or 'base', got {learned!r}")
    v = _gather(app, config, metrics, window, start, learned, n, block)
    if v.config is None:
        raise ValueError("the discovered indicators are drawn by the run's own indicator layer, which needs the "
                         "run's config: pass config=, or a metrics path with the run's config.yaml beside it")
    w = int(v.w if v.w is not None else n - 1)
    table = _table(v)
    inst = _instances(v.names)
    extras = _extra_families(v.names)
    for fam in extras:
        inst[fam] = sorted({parse_family_name(n)[1] for n in v.names if parse_family_name(n)[0] == fam})
    drawable = [fam for fam in extras if inst[fam] and ohlcv is not None]
    skipped = [fam for fam in extras if inst[fam] and ohlcv is None]
    if skipped:
        v.notes.append("no OHLCV window, so not drawn: " + ", ".join(skipped))
    fams = [f for f in FAMILIES if inst[f]] + drawable
    groups = _groups_for([f for f in FAMILIES if inst[f]] + [f for f in extras if inst[f]])
    ncols = max([3] + [len(inst[f]) for f in fams])
    n_period_rows = math.ceil(len(groups) / ncols) if groups else 0

    rows = [("overview", None)] + [("price", f) for f in fams] + [("period", k) for k in range(n_period_rows)]
    rows.append(("table", None))
    table_px = _TABLE_HEADER_PX + _TABLE_ROW_PX * max(len(table), 1) + 24    # slack: a table taller than its
    # domain scrolls, which hides its last rows in a saved figure
    px = [(_ROW_PX["overview"] if kind == "overview" else _price_row_px(arg) if kind == "price"
           else _ROW_PX["period"] if kind == "period" else table_px) for kind, arg in rows]
    plot_px = float(sum(px) + _GAP_PX * (len(rows) - 1))
    specs = []
    for kind, arg in rows:
        if kind in ("overview", "table"):
            specs.append([{"type": "table", "colspan": ncols} if kind == "table" else {"colspan": ncols}]
                         + [None] * (ncols - 1))
        elif kind == "price":
            k = len(inst[arg])
            specs.append([{}] * k + [None] * (ncols - k))
        else:
            k = len(groups[arg * ncols:(arg + 1) * ncols])
            specs.append([{}] * k + [None] * (ncols - k))
    fig = make_subplots(rows=len(rows), cols=ncols, specs=specs, row_heights=px, vertical_spacing=_GAP_PX / plot_px,
                        horizontal_spacing=0.055)
    legends: List[Tuple[str, int, int, str]] = []          # (legend id, row, col, heading)

    def new_legend(row, col, heading) -> str:
        lid = f"legend{len(legends) + 2}"
        legends.append((lid, row, col, heading))
        return lid

    # ---- row 1: the block's close with the window marked
    step = max(1, int(getattr(v.config, "WINDOW_STEP", 1) or 1)) if v.config is not None else 1
    close_blk = X[:, -1]
    lg = new_legend(1, 1, f"The {v.block} block: close at each window's decision bar ({n:,} windows)")
    fig.add_trace(go.Scatter(y=_f32(close_blk), x0=0, dx=1, mode="lines", name="close", legend=lg,
                             line=CLOSE_LINE, hovertemplate="window %{x:,}<br>close %{y:,.2f}<extra></extra>"), 1, 1)
    fig.add_vrect(x0=max(w - (L - 1) / step, -0.5), x1=w + 0.5, fillcolor=T.rgba(T.INK, 0.16), line_width=0,
                  layer="below", row=1, col=1)
    fig.add_trace(go.Scatter(x=[w], y=_f32([close_blk[w]]), mode="markers", name=f"this window (#{w:,}, shaded)",
                             legend=lg, marker=THIS_WINDOW,
                             hovertemplate=f"window {w:,}: its {L} bars end here<br>close %{{y:,.2f}}<extra></extra>"),
                  1, 1)
    xa = dict(range=[-0.5, n - 0.5], title_text=None)
    t_arr = None
    if times is not None and len(times) == n:
        t_arr = list(pd.to_datetime(pd.Series(list(times))))
        ticks = sorted(set(np.linspace(0, n - 1, min(n, 6)).round().astype(int).tolist()))
        xa.update(tickvals=ticks, ticktext=[_time_text(t_arr[i]) for i in ticks])
    else:
        xa.update(title_text="window in the block")
    fig.update_xaxes(row=1, col=1, **xa)
    fig.update_yaxes(title_text="close", row=1, col=1)

    # ---- the price grid: family rows, copy columns; learned solid against textbook dashed
    win = X[w]
    offs = np.arange(-(L - 1), 1, dtype=float)
    xs = dict(x0=float(-(L - 1)), dx=1.0)
    # NT-403: every line is the model's own indicator layer on this window as the model receives it (the run's
    # normaliser), at the drawn periods, mapped back to the panel's units (indicator_channels.WindowIndicators)
    one, series_close = _model_window(v.config, win, ohlcv, w, n)
    norm, norm_source = run_normalizer(v.config, normalizer=normalizer, target_scale=target_scale, applied=app,
                                       metrics=metrics)
    on_window = WindowIndicators(one, v.config, normalizer=norm, source=norm_source)
    learned_lines = on_window.lines(v.drawn)
    textbook_lines = on_window.lines(v.textbook, fill=True)
    for note in [on_window.scale_note(fams)] + on_window.notes:
        if note and note not in v.notes:
            v.notes.append(note)
    base_txt = "base" if v.drawn_kind == "base" else "applied to this window"
    for r_off, fam in enumerate(fams):
        r = 2 + r_off
        for c_off, idx in enumerate(inst[fam]):
            c = 1 + c_off
            key, color = f"{fam}_{idx}", _copy_color(idx)
            lid = new_legend(r, c, f"{display_name(fam)} #{idx}")
            lp, tp = _periods_text(v.drawn, fam, idx), _periods_text(v.textbook, fam, idx)
            bp = _periods_text(v.base, fam, idx)
            what = f"{display_name(fam)} #{idx}" + (" (fast/slow/signal)" if fam == "macd" else "")
            l_hover = f"{what} learned: {lp} bars {base_txt} (served base {bp}; textbook {tp})"
            t_hover = f"{what} textbook: {tp} bars (the configured start)"
            L_ = learned_lines.get(key)
            T_ = textbook_lines.get(key)
            if fam in ("ma", "bb"):
                fig.add_trace(go.Scatter(y=_f32(win), **xs, mode="lines", name="close", showlegend=False,
                                         legend=lid, line=CLOSE_LINE,
                                         hovertemplate="close<br>bar %{x}: %{y:,.2f}<extra></extra>"), r, c)
            if fam == "ma":
                for lines, name, dash, width, hover in ((L_, f"learned {lp}", LEARNED_DASH, 2.0, l_hover),
                                                        (T_, f"textbook {tp}", TEXTBOOK_DASH, 1.6, t_hover)):
                    if lines is None:
                        continue
                    fig.add_trace(go.Scatter(y=_f32(lines["ma"]), **xs, mode="lines", name=name, legend=lid,
                                             line=dict(color=color, width=width, dash=dash),
                                             hovertemplate=f"{hover}<br>bar %{{x}}: %{{y:,.2f}}<extra></extra>"), r, c)
            elif fam == "bb":
                if L_ is not None:
                    fig.add_trace(go.Scatter(x=_f32(np.r_[offs, offs[::-1]]),
                                             y=_f32(np.r_[L_["bb_upper"], L_["bb_lower"][::-1]]), mode="lines",
                                             fill="toself", fillcolor=T.rgba(color, 0.12), line=dict(width=0),
                                             showlegend=False, legend=lid, legendgroup=f"{key}-l", hoverinfo="skip",
                                             name="learned band"), r, c)
                for lines, name, dash, grp, hover in ((L_, f"learned {lp}", LEARNED_DASH, f"{key}-l", l_hover),
                                                      (T_, f"textbook {tp}", TEXTBOOK_DASH, f"{key}-t", t_hover)):
                    if lines is None:
                        continue
                    for part in ("upper", "lower"):
                        fig.add_trace(go.Scatter(y=_f32(lines[f"bb_{part}"]), **xs, mode="lines", showlegend=False,
                                                 legend=lid, legendgroup=grp, name=f"{name} {part}",
                                                 line=dict(color=color, width=1.0, dash=dash),
                                                 hovertemplate=f"{hover}<br>bar %{{x}}: {part} band %{{y:,.2f}}"
                                                               f"<extra></extra>"), r, c)
                    fig.add_trace(go.Scatter(
                        y=_f32(lines["bb_mean"]), **xs, mode="lines", name=name, legend=lid, legendgroup=grp,
                        line=dict(color=color, width=1.8, dash=dash),
                        customdata=np.stack([lines["bb_upper"], lines["bb_lower"], lines["bb_percent"]],
                                            axis=-1).astype("float32"),
                        hovertemplate=f"{hover}<br>bar %{{x}}: mid %{{y:,.2f}} · upper %{{customdata[0]:,.2f}} · "
                                      f"lower %{{customdata[1]:,.2f}} · %B %{{customdata[2]:.2f}}<extra></extra>"), r, c)
            elif fam == "rsi":
                # exclude_empty_subplots=False: plotly skips a subplot that has no trace yet
                fig.add_hrect(y0=RSI_LEVELS[0], y1=RSI_LEVELS[1], fillcolor=T.rgba(T.NEUTRAL, 0.07), line_width=0,
                              layer="below", row=r, col=c, exclude_empty_subplots=False)
                for level in RSI_LEVELS:
                    fig.add_hline(y=level, line=dict(color=T.NEUTRAL, width=1), row=r, col=c,
                                  exclude_empty_subplots=False)
                for lines, name, dash, width, hover in ((L_, f"learned {lp}", LEARNED_DASH, 2.0, l_hover),
                                                        (T_, f"textbook {tp}", TEXTBOOK_DASH, 1.6, t_hover)):
                    if lines is None:
                        continue
                    fig.add_trace(go.Scatter(y=_f32(lines["rsi"]), **xs, mode="lines", name=name, legend=lid,
                                             line=dict(color=color, width=width, dash=dash),
                                             hovertemplate=f"{hover}<br>bar %{{x}}: RSI %{{y:.1f}}<extra></extra>"), r, c)
                fig.update_yaxes(range=[-3, 103], tickvals=[0, 30, 50, 70, 100], row=r, col=c)
            elif fam == "macd":
                fig.add_hline(y=0, line=dict(color=T.NEUTRAL, width=1), row=r, col=c, exclude_empty_subplots=False)
                for lines, grp, hollow in ((L_, f"{key}-l", False), (T_, f"{key}-t", True)):
                    if lines is None:
                        continue
                    marker = (dict(color="rgba(0,0,0,0)", line=dict(color=T.rgba(T.INK_2, 0.7), width=1)) if hollow
                              else dict(color=T.rgba(color, 0.38), line=dict(width=0)))
                    fig.add_trace(go.Bar(y=_f32(lines["macd_hist"]), **xs, marker=marker, showlegend=False, legend=lid,
                                         legendgroup=grp, name="histogram",
                                         hovertemplate=(t_hover if hollow else l_hover)
                                         + "<br>bar %{x}: histogram %{y:,.2f}<extra></extra>"), r, c)
                for lines, name, dash, grp, hover in ((L_, f"learned {lp}", LEARNED_DASH, f"{key}-l", l_hover),
                                                      (T_, f"textbook {tp}", TEXTBOOK_DASH, f"{key}-t", t_hover)):
                    if lines is None:
                        continue
                    fig.add_trace(go.Scatter(y=_f32(lines["macd_line"]), **xs, mode="lines", name=name, legend=lid,
                                             legendgroup=grp, line=dict(color=color, width=2.0 if grp.endswith("l")
                                                                        else 1.6, dash=dash),
                                             hovertemplate=f"{hover}<br>bar %{{x}}: MACD %{{y:,.2f}}<extra></extra>"),
                                  r, c)
                    fig.add_trace(go.Scatter(y=_f32(lines["macd_signal"]), **xs, mode="lines", name=f"{name} signal",
                                             showlegend=False, legend=lid, legendgroup=grp,
                                             line=dict(color=SIGNAL_COLOR, width=1.2, dash=dash),
                                             hovertemplate=f"{hover}<br>bar %{{x}}: signal %{{y:,.2f}}<extra></extra>"),
                                  r, c)
            else:
                _draw_registered_copy(fig, go, fam, idx, r, c, lid, learned_lines, textbook_lines,
                                      series_close, xs, color, f"learned {lp}", f"textbook {tp}", l_hover, t_hover)
            fig.update_xaxes(range=[-(L - 1) - 0.8, 0.8], row=r, col=c,
                             title_text=("bars before the decision bar (0 = the window's last bar)"
                                         if fam == fams[-1] else None), title_standoff=4)
            if c == 1:
                fig.update_yaxes(title_text=_y_title(fam), row=r, col=c)

    # ---- the periods over training, and per window (the strip right of the last epoch)
    epochs = v.epochs
    last_x = float(epochs[-1]) if len(epochs) else 0.0
    u = max(1.0, last_x / 20.0)
    has0 = bool(v.init)
    x_lo = -0.6 * u if has0 or not len(epochs) else 1 - 0.6 * u
    max_copies = max([len(inst[g[0]]) for g in groups] + [1])
    strip_x = {k: last_x + u * (1.0 + 0.75 * k) for k in range(max_copies)}
    strip_lo, strip_hi = last_x + 0.45 * u, last_x + u * (1.0 + 0.75 * (max_copies - 1) + 0.55)
    x_hi = strip_hi if v.app is not None else last_x + 0.6 * u
    lo_b, hi_b = clip_bounds(v.config)
    period_row0 = 2 + len(fams)
    used_bound = any_beyond = False
    for gi, (fam, role) in enumerate(groups):
        r, c = period_row0 + gi // ncols, 1 + gi % ncols
        if fam == "macd":
            heading = f"MACD {role} periods over training"
        elif role is None:
            heading = f"{display_name(fam)} periods over training"
        else:
            heading = f"{display_name(fam)} {role} periods over training"
        lid = new_legend(r, c, heading)
        span = []
        panel_beyond = False
        for idx in inst[fam]:
            name = _period_name(fam, idx, role)
            color = _copy_color(idx)
            tb = v.textbook.get(name)
            has_traj = v.df is not None and name in v.df.columns and len(epochs) > 0
            if has_traj:
                vals = numeric(v.df[name])
                s0 = v.init.get(name)
                ok0 = s0 is not None and np.isfinite(s0) and s0 > 0
                xs_e = ([0.0] if ok0 else []) + [float(e) for e in epochs]
                ys_e = np.concatenate([[s0] if ok0 else [], vals]).astype("float32")
                span += ys_e[np.isfinite(ys_e) & (ys_e > 0)].tolist()
                text = (["start"] if ok0 else []) + [f"epoch {int(e)}" for e in epochs]
                fig.add_trace(go.Scatter(
                    x=xs_e, y=T.positive(ys_e), mode="lines+markers", name=f"#{idx}", legend=lid,
                    legendgroup=f"{name}-traj", line=dict(color=color, width=2, dash=LEARNED_DASH),
                    marker=dict(symbol=(["circle-open"] if ok0 else []) + ["circle"] * len(epochs),
                                size=([9] if ok0 else []) + [4 if len(epochs) <= 40 else 0] * len(epochs), color=color),
                    text=text, hovertemplate=f"{row_label(name)} base period<br>%{{text}}: %{{y:.2f}} bars<extra></extra>"),
                    r, c)
            if tb is not None and np.isfinite(tb):
                span.append(float(tb))
                # the copy's key is its trajectory; without one (no metrics) the textbook line carries it, so the
                # panel heading (a legend) is still drawn
                fig.add_trace(go.Scatter(x=[x_lo, x_hi], y=[tb, tb], mode="lines", name=f"#{idx} textbook {tb:g}",
                                         showlegend=not has_traj, legend=lid, legendgroup=f"{name}-traj",
                                         line=dict(color=color, width=1.2, dash=TEXTBOOK_DASH),
                                         hovertemplate=f"{row_label(name)} textbook period {tb:g} bars<extra></extra>"),
                              r, c)
            if v.app is not None and name in v.app.columns:
                a = v.app[name].to_numpy(float)
                a = a[np.isfinite(a) & (a > 0)]
                if len(a):
                    q5, q25, q50, q75, q95 = np.percentile(a, [5, 25, 50, 75, 95])
                    xk = strip_x[inst[fam].index(idx)]
                    span += [q5, q95]
                    for lo_q, hi_q, width in ((q5, q95, 2), (q25, q75, 7)):
                        fig.add_trace(go.Scatter(x=[xk, xk], y=_f32([lo_q, hi_q]), mode="lines", showlegend=False,
                                                 legend=lid, legendgroup=f"{name}-traj", name="applied range",
                                                 line=dict(color=color, width=width), hoverinfo="skip"), r, c)
                    this = float(v.app[name].iloc[w])
                    b = v.base.get(name, np.nan)
                    span += [this] + ([b] if np.isfinite(b) and b > 0 else [])
                    txt = (f"{row_label(name)} over {len(a):,} {v.block} windows: median {q50:.2f} bars, middle 50% "
                           f"{q25:.1f}-{q75:.1f}, 5-95% {q5:.1f}-{q95:.1f}<br>this window (#{w:,}) {this:.2f} · "
                           f"served base {b:.2f} · textbook {_p(tb)}")
                    fig.add_trace(go.Scatter(x=[xk], y=_f32([q50]), mode="markers", showlegend=False, legend=lid,
                                             legendgroup=f"{name}-traj", name="applied median",
                                             marker=dict(color=color, **MEDIAN_MARK), text=[txt],
                                             hovertemplate="%{text}<extra></extra>"), r, c)
                    if np.isfinite(b) and b > 0:
                        fig.add_trace(go.Scatter(x=[xk], y=_f32([b]), mode="markers", showlegend=False, legend=lid,
                                                 legendgroup=f"{name}-traj", name="served base", marker=BASE_MARK,
                                                 text=[txt], hovertemplate="%{text}<extra></extra>"), r, c)
                    fig.add_trace(go.Scatter(x=[xk], y=_f32([this]), mode="markers", showlegend=False, legend=lid,
                                             legendgroup=f"{name}-traj", name="this window", marker=THIS_WINDOW,
                                             text=[txt], hovertemplate="%{text}<extra></extra>"), r, c)
                    # NT-058: applied beyond the window in some windows: a triangle on the window's length
                    share = beyond_window(a, v.lookback)
                    if share > 0:
                        panel_beyond = any_beyond = True
                        span.append(float(v.lookback))
                        fig.add_trace(go.Scatter(
                            x=[xk], y=_f32([v.lookback]), mode="markers", showlegend=False, legend=lid,
                            legendgroup=f"{name}-traj", name="applied > window", marker=BEYOND_WINDOW,
                            text=[f"{row_label(name)}: applied period longer than the {v.lookback:g}-bar window in "
                                  f"{share_text(share)} of the {len(a):,} {v.block} windows (the EWMA has not "
                                  "warmed up there)"],
                            hovertemplate="%{text}<extra></extra>"), r, c)
        if v.app is not None:
            fig.add_vrect(x0=strip_lo, x1=strip_hi, fillcolor=STRIP_FILL, line_width=0, layer="below", row=r, col=c)
        if panel_beyond:
            fig.add_trace(go.Scatter(x=[strip_lo, strip_hi], y=[float(v.lookback)] * 2, mode="lines",
                                     showlegend=False, legend=lid, name="window", hoverinfo="skip", line=WINDOW_LINE),
                          r, c)
        if v.served is not None and len(epochs):
            fig.add_vline(x=v.served, line=SERVED_LINE, row=r, col=c)
        # the clip bounds of the BASE periods (applied periods are not clipped): drawn when a base period nears one
        room = {"ceiling": [], "floor": []}
        base_vals = [v.base.get(nm) for nm in v.names if parse_family_name(nm)[0] == fam
                     and (role is None or parse_family_name(nm)[2] == role)]
        base_vals = [b for b in base_vals if b is not None and np.isfinite(b) and b > 0]
        for bound, near, word in ((hi_b, bool(hi_b) and bool(base_vals) and max(base_vals) >= 0.8 * hi_b, "ceiling"),
                                  (lo_b, bool(lo_b) and bool(base_vals) and min(base_vals) <= 1.5 * lo_b, "floor")):
            if not near:
                continue
            used_bound = True
            room[word].append((bound, 18.0))
            span.append(bound)
            fig.add_trace(go.Scatter(x=[x_lo, last_x + 0.3 * u], y=[bound, bound], mode="lines", showlegend=False,
                                     legend=lid, name=f"clip {word}", hoverinfo="skip", line=BOUND_LINE), r, c)
            sp = fig.get_subplot(r, c)
            fig.add_annotation(x=last_x, y=math.log10(bound), xref=sp.xaxis.plotly_name.replace("axis", ""),
                               yref=sp.yaxis.plotly_name.replace("axis", ""), showarrow=False, xanchor="right",
                               yanchor="bottom" if word == "ceiling" else "top", yshift=2 if word == "ceiling" else -2,
                               text=f"clip {word} {bound:g}" + (" = lookback" if v.lookback and bound == v.lookback
                                                                else ""),
                               font=dict(size=10, color=T.MUTED), bgcolor=T.SURFACE, borderpad=1)
        panel_px = _ROW_PX["period"]
        lo_v, hi_v = (min(span), max(span)) if span else (1.0, 10.0)
        lo_l, hi_l = log_range(lo_v, hi_v, panel_px, room["ceiling"], room["floor"])
        ticks = log_ticks(10 ** lo_l, 10 ** hi_l, panel_px)
        fig.update_yaxes(type="log", range=[lo_l, hi_l], tickvals=ticks, ticktext=[f"{t:g}" for t in ticks],
                         title_text="period, bars (log)" if c == 1 else None, row=r, col=c)
        tv, tt = epoch_ticks(int(last_x), has0) if len(epochs) else ([], [])
        if v.app is not None:        # the strip's label takes the place of the epoch ticks next to it
            keep = [(a, b) for a, b in zip(tv, tt) if a <= last_x - 1.2 * u or a == 0]
            tv, tt = [a for a, _ in keep] + [(strip_lo + strip_hi) / 2], [b for _, b in keep] + ["windows"]
        fig.update_xaxes(range=[x_lo, x_hi], tickvals=tv, ticktext=tt, title_text="epoch", title_standoff=4,
                         row=r, col=c)

    # ---- the table: learned against textbook
    fig.add_trace(_table_trace(go, table, v), len(rows), 1)

    # ---- figure-wide keys (legend-only, parked on the block panel's axes)
    learned_key = ("learned: the period the served model applied to this window" if v.drawn_kind == "applied"
                   else "learned: the base period (meta_adjust = 0)")
    _key(fig, 1, 1, "legend", learned_key, "k-learned", mode="lines", line=dict(color=T.INK_2, width=2,
                                                                                  dash=LEARNED_DASH))
    _key(fig, 1, 1, "legend", "textbook: the configured period", "k-textbook", mode="lines",
         line=dict(color=T.INK_2, width=2, dash=TEXTBOOK_DASH))
    if "macd" in fams:
        _key(fig, 1, 1, "legend", "MACD signal line", "k-signal", mode="lines", line=dict(color=SIGNAL_COLOR, width=1.2))
        _key(fig, 1, 1, "legend", "MACD histogram (filled = learned, hollow = textbook)", "k-hist", mode="markers",
             marker=dict(symbol="square", size=11, color=T.rgba(T.INK_2, 0.38), line=dict(color=T.INK_2, width=1)))
    if "rsi" in fams:
        _key(fig, 1, 1, "legend", "RSI 30 / 70", "k-rsi", mode="lines", line=dict(color=T.NEUTRAL, width=1))
    if v.served is not None and len(epochs):
        _key(fig, 1, 1, "legend", f"served weights (epoch {int(v.served)})", "k-served", mode="lines", line=SERVED_LINE)
    if v.app is not None:
        _key(fig, 1, 1, "legend", f"per window ({n:,} {v.block} windows): 5-95%", "k-p90", mode="lines",
             line=dict(color=T.INK_2, width=2))
        _key(fig, 1, 1, "legend", "middle 50%", "k-iqr", mode="lines", line=dict(color=T.INK_2, width=7))
        _key(fig, 1, 1, "legend", "median applied period", "k-med", mode="markers",
             marker=dict(color=T.INK_2, **MEDIAN_MARK))
        _key(fig, 1, 1, "legend", "this window", "k-this", mode="markers", marker=THIS_WINDOW)
        _key(fig, 1, 1, "legend", "served base period", "k-base", mode="markers", marker=BASE_MARK)
    if any_beyond:
        _key(fig, 1, 1, "legend", f"applied > the {v.lookback:g}-bar window in some windows", "k-beyond",
             mode="lines+markers", line=WINDOW_LINE, marker=BEYOND_WINDOW)
    if used_bound:
        _key(fig, 1, 1, "legend", "clip bound (base periods)", "k-bound", mode="lines", line=BOUND_LINE)

    _empty_notes(fig, v)
    fig_height = int(height or plot_px + _MARGIN_T + _MARGIN_B)
    T.apply(fig, title=title or "Discovered indicators: learned against the textbook periods", height=fig_height,
            subtitle=_subtitle(v, n, L, w, t_arr, rsi="rsi" in fams))
    for lid, r, c, heading in legends:
        T.panel_legend(fig, lid, r, c, heading)
        fig.update_layout({lid: dict(title=dict(side="top"))})            # the title above its keys
    sp = fig.get_subplot(len(rows), 1)                        # the table's domain (a SubplotDomain: x, y)
    fig.add_annotation(x=sp.x[0], y=sp.y[1] + 0.002, xref="paper", yref="paper", xanchor="left",
                       yanchor="bottom", showarrow=False, font=dict(size=12, color=T.INK_2), text=TABLE_HEADING)
    plot_h = max(fig_height - _MARGIN_T - _MARGIN_B, 100)
    fig.update_layout(margin=dict(t=_MARGIN_T, b=_MARGIN_B, l=70, r=24), barmode="overlay", bargap=0.1,
                      legend=dict(y=1 + _TOP_LEGEND_PX / plot_h, yanchor="bottom", x=0, xanchor="left",
                                  itemsizing="trace", itemwidth=40))
    return fig


def _table_trace(go, table: pd.DataFrame, v: _View):
    def num(x, fmt=".2f"):
        return format(x, fmt) if x is not None and np.isfinite(x) else "n/a"

    def chg(x):
        return f"{x:+.1f}%" if x is not None and np.isfinite(x) else "n/a"

    def col(name):
        return table[name] if name in table.columns else pd.Series(np.nan, index=table.index)

    # short labels: none wraps to more than two lines in a 1100 px output (the header row is two lines high)
    header = ["indicator", "textbook", "learned: served base", "median applied", "applied 5-95%",
              f"this window #{v.w:,}" if v.w is not None else "this window", "training min-max",
              f"applied > window ({v.lookback:g} bars)" if v.lookback else "applied > window",
              "base near a clip bound"]
    cells = [
        table["indicator"].tolist() if "indicator" in table.columns else [],
        [num(x, "g") for x in col("textbook")],
        [f"{num(b)} ({chg(d)})" for b, d in zip(col("learned (served base)"), col("base vs textbook %"))],
        [f"{num(m)} ({chg(d)})" for m, d in zip(col("applied median"), col("median vs textbook %"))],
        [f"{num(a, '.1f')}-{num(b, '.1f')}" for a, b in zip(col("applied p5"), col("applied p95"))],
        [num(x) for x in col("this window")],
        [f"{num(a, '.1f')}-{num(b, '.1f')}" for a, b in zip(col("training min"), col("training max"))],
        [beyond_text(x) for x in col("applied > lookback, % of windows")],
        [str(x) if isinstance(x, str) and x else "" for x in (table["base near a clip bound"] if "base near a clip bound"
                                                              in table.columns else [""] * len(table))],
    ]
    colors = [[_copy_color(parse_family_name(c)[1]) for c in table.index]] + [[T.INK] * len(table)] * (len(header) - 1)
    beyond = col("applied > lookback, % of windows").to_numpy(float)
    colors[7] = [T.WARNING if np.isfinite(s) and s > 0 else T.INK for s in beyond]   # the flag's status colour
    return go.Table(
        columnwidth=list(TABLE_COLUMN_WIDTHS),
        header=dict(values=header, fill_color=T.SURFACE, line_color=T.GRID, height=_TABLE_HEADER_PX,
                    align=["left"] + ["right"] * (len(header) - 1), font=dict(size=12, weight="bold", color=T.INK)),
        cells=dict(values=cells, fill_color=T.PAPER, line_color=T.GRID, height=_TABLE_ROW_PX,
                   align=["left"] + ["right"] * (len(header) - 1), font=dict(size=11.5, color=colors)))


def _empty_notes(fig, v: _View):
    """A note in the middle of any panel left without a trace (a family missing from this run)."""
    for yref in T.empty_panels(fig):
        ax = fig.layout["yaxis" + yref[1:]]
        xd = fig.layout["xaxis" + (ax.anchor or "x")[1:]].domain or (0, 1)
        yd = ax.domain or (0, 1)
        fig.add_annotation(x=(xd[0] + xd[1]) / 2, y=(yd[0] + yd[1]) / 2, xref="paper", yref="paper",
                           showarrow=False, text="; ".join(v.notes) or "not in this run",
                           font=dict(color=T.MUTED, size=12))


def _subtitle(v: _View, n: int, L: int, w: int, t_arr, rsi: bool = False) -> str:
    """Four lines, each short enough for a 1100 px output."""
    end = f" ending {_time_text(t_arr[w])}" if t_arr is not None else ""
    served = f"served weights = epoch {int(v.served)}" if v.served is not None else "served epoch unknown"
    line1 = f"{v.block} block, window #{w:,} of {n:,}: its {L} bars{end} · {served}"
    line2 = ("solid = learned: " + ("the period the served model applied to this window (base logit + "
                                    "0.5·tanh(meta_adjust))" if v.drawn_kind == "applied"
                                    else "the base period (meta_adjust = 0)")
             + " · dashed = textbook: the configured period")
    line3 = ("colour = copy #0 / #1 / #2 · each line is the model's own indicator layer on this window as the model "
             "receives it, from its first bar")
    line4 = " · ".join(["periods in bars, log scale"] + ([RSI_NOTE] if rsi else [])
                       + (["right of the last epoch: the period of each window"] if v.app is not None else []))
    if v.notes:
        line4 += " · " + "; ".join(v.notes)
    return "<br>".join((line1, line2, line3, line4))
