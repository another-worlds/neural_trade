"""What the model's indicator layer computes on one drawn window, in the units of the panel that draws it (NT-403).

The discovered-indicators view (:mod:`~neural_trade.visualization.discovered_indicators`) draws each learned
indicator next to the same indicator at its textbook period. Its lines must be what the network computes, so
:class:`WindowIndicators` runs the model's own indicator layer on the window as the model receives it, and maps
every channel back into the units of its panel:

1. **The model's input.** The run's window normaliser (``data/scaling.WindowNormalizer``) turns the raw window
   into the model input: each price series becomes ``(x - last close) / scale``, the volume ``x / vol_scale``.
   With ``Config.WINDOW_NORMALIZER = "window_sigma"`` the model then divides the price series by the window's
   own scale u (``models/gru_attention.window_scale``), in the ops of the graph's ``_split_window_sigma``.
2. **The layer.** A fresh layer of the run's config (the class ``Config.LAYERS["indicators"]`` names) gets its
   period logits from the drawn periods (the layer's report ``period = 2 / (alpha + 1e-8) - 1`` inverted exactly;
   MACD under ``MACD_PARAM = "ratio"``: the slow and signal periods and the ratio ``r = (fast - 1) / (slow - 1)``),
   and meta_adjust 0, so each copy runs at exactly the drawn period. Every setting the layer reads from the config acts here because the layer
   reads it: the families and their instances, ``EWMA_IMPL``, ``INDICATOR_RATIO_FLOOR`` (NT-369),
   ``INDICATOR_WARMUP`` (NT-392), ``INDICATOR_VOLUME_FLOOR`` (NT-394), ``INDICATOR_BOUND_APPLIED``,
   ``MACD_PARAM``, and the soft gates of OBV, MFI and ADX/DMI, whose sharpness
   (``indicators/base.SOFT_SIGN_SHARPNESS``) is per model price unit, not per unit of quote currency. With
   ``INDICATOR_NORMALIZE`` (NT-136) the layer gives ``(x - center) / scale`` per channel, and the view maps it
   back by ``indicators.channel_affine`` before step 3.
3. **Back to the panel.** One model price unit P is ``scale`` units of quote currency (``window_sigma``:
   ``scale * u``). A price level reads ``c * P + last close``, a price change ``c * P``, a volume flow (the OBV
   oscillator) ``c * vol_scale``; the bounded and unit-free channels (RSI, %B, the stochastic, Williams %R, MFI,
   the DMI lines, ADX, CCI, the MACD soft cross) are drawn as they are. :data:`CHANNEL_UNITS` gives the unit of
   every registered channel (a test keeps it complete); a channel missing from it is a price level when its
   family draws it on price, and is otherwise drawn in the model's units with a note.

The normaliser comes from, in order: ``normalizer=``; ``target_scale=`` (a window-relative scale in quote
currency); the applied periods of :func:`~neural_trade.visualization.indicator_evolution.applied_periods`
(``attrs["normalizer"]``, the served model's own); the run's ``artifacts/meta.json`` next to its metrics file.
Without one, or with the legacy ``per_lag_standard`` (it has no per-window price unit), the layer runs on the
window minus its last close in quote currency (P = 1), and :attr:`WindowIndicators.notes` says that the soft gates
and the ratio floor then act at the wrong scale.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

__all__ = ["CHANGE", "CHANNEL_UNITS", "LAYER_SETTINGS", "LEVEL", "SCALE_FREE", "UNITLESS", "VOLUME", "ModelUnits",
           "WindowIndicators", "model_input", "run_normalizer", "stored_normalizer"]

LEVEL = "price level"           # c * P + last close (a moving average, a band, VWAP, a channel line)
CHANGE = "price change"         # c * P (MACD lines, ATR)
VOLUME = "volume flow"          # c * vol_scale (the OBV oscillator)
UNITLESS = "unit-free"          # as it is (bounded oscillators, ratios, the MACD soft cross)

#: The unit of each channel the registered families output (``ChannelSpec.name``), for mapping it back from the
#: model's input units. tests/test_viz_indicators.py fails when a registered family has a channel not listed here.
CHANNEL_UNITS: Dict[str, str] = {
    "ma": LEVEL,
    "macd_line": CHANGE, "macd_signal": CHANGE, "macd_hist": CHANGE, "macd_cross": UNITLESS,
    "rsi": UNITLESS,
    "bb_mean": LEVEL, "bb_upper": LEVEL, "bb_lower": LEVEL, "bb_percent": UNITLESS,
    "atr": CHANGE,
    "stoch_k": UNITLESS, "stoch_d": UNITLESS,
    "willr": UNITLESS,
    "kelt_mid": LEVEL, "kelt_upper": LEVEL, "kelt_lower": LEVEL,
    "obv_osc": VOLUME,
    "vwap": LEVEL,
    "mfi": UNITLESS,
    "plus_di": UNITLESS, "minus_di": UNITLESS, "adx": UNITLESS,
    "cci": UNITLESS,
    "don_upper": LEVEL, "don_lower": LEVEL, "don_mid": LEVEL,
}

#: The Config fields the indicator layer and its families read (``models/layers/learnable_indicators.py``,
#: ``indicators/instances.py``), and what this module does about each. The layer runs here as it runs in the model,
#: so a setting that changes what it computes in its own units needs nothing; a setting that changes the UNITS of its
#: input or of its output channels needs a change to :func:`model_input` or :data:`CHANNEL_UNITS`.
#: tests/test_viz_indicators.py fails when the layer reads a field that is not listed, so a new switch (NT-136's
#: channel scaling, for one) is looked at here before the view draws it.
LAYER_SETTINGS: Dict[str, str] = {
    "INPUT_SERIES": "the input's channels: model_input builds them in this order",
    "LOOKBACK": "the window length; the drawn window is the model's",
    "EWMA_IMPL": "read by the layer (matrix or scan EWMAs)",
    "INDICATOR_GRAD_MULT": "the backward pass only",
    "FREEZE_INDICATOR_PERIODS": "the logits are assigned here either way",
    "ADAPTIVE_INDICATORS": "meta_adjust is 0 here; the drawn period is already the applied one",
    "INDICATOR_BOUND_APPLIED": "read by the layer: a period beyond the bound is clipped as in the model",
    "INDICATOR_RATIO_FLOOR": "read by the layer, in its input's units (NT-369)",
    "INDICATOR_WARMUP": "read by the layer: the warm-up fill of its zero-started states (NT-392), drawn as computed",
    "INDICATOR_VOLUME_FLOOR": "read by the layer, in its input's volume units (NT-394)",
    "INDICATOR_NORMALIZE": "read by the layer, (x - center) / scale per channel (NT-136): lines() maps each channel "
                           "back to its own unit by indicators.channel_affine",
    "MACD_PARAM": "read by the layer; the ratio MACD's logits are set from fast / slow / signal",
    "INDICATOR_L2": "a regulariser: training only",
    "MOMENTUM_CLIP_MIN": "the bound of INDICATOR_BOUND_APPLIED",
    "momentum_clip_max": "the bound of INDICATOR_BOUND_APPLIED",
    "MA_SPANS": "the instances (the textbook periods)",
    "MACD_SETTINGS": "the instances (the textbook periods)",
    "RSI_PERIODS": "the instances (the textbook periods)",
    "BB_PERIODS": "the instances (the textbook periods)",
    "INDICATOR_FAMILIES": "the instances (the textbook periods)",
}

#: The four close-only families: their channels map back exactly for any price unit P (apart from the 1e-8 guards), so
#: they need no note when the run's normaliser is unknown.
SCALE_FREE = ("ma", "macd", "rsi", "bb")
_PRICE_SERIES = ("open", "high", "low", "close")
_REPORT_EPS = 1e-8              # the layer reports a period as 2 / (alpha + 1e-8) - 1 (LearnableIndicators._report_entries)
_MACD_SLOW_FLOOR = 2.0          # the ratio MACD's effective slow period is at least this (indicators/families.py)
_ALPHA_MIN = 1e-12              # keeps an alpha (or the ratio MACD's r) inside (0, 1) for a finite logit


@dataclass(frozen=True)
class ModelUnits:
    """How the model's input units read in the drawn window's units."""

    kind: str                   # the normaliser's kind ("window_relative", "window_sigma"), else "unknown" / its kind
    price: float                # P: quote currency per model price unit (scale; window_sigma: scale * u)
    volume: float               # window volume per model volume unit (the run's vol_scale)
    last_close: float           # the level a price level is measured from (the window's last close)
    source: str                 # where the normaliser came from
    known: bool                 # False: P is not the model's (no normaliser, or per_lag_standard), P = 1


# ---------------------------------------------------------------------------------- the run's normaliser
def stored_normalizer(metrics) -> Optional[dict]:
    """The run's normaliser record (``artifacts/meta.json`` -> ``normalizer``) next to a metrics path, or None."""
    if not (isinstance(metrics, (str, Path)) or hasattr(metrics, "read_text")):
        return None
    f = Path(str(metrics)).with_name("artifacts") / "meta.json"
    try:
        rec = json.loads(f.read_text(encoding="utf-8")).get("normalizer")
    except (OSError, ValueError, AttributeError):
        return None
    return rec if isinstance(rec, dict) else None


def run_normalizer(config, *, normalizer=None, target_scale: Optional[float] = None, applied=None,
                   metrics=None) -> Tuple[Optional[object], str]:
    """``(WindowNormalizer or None, where it came from)``: ``normalizer`` (one, or its ``to_dict`` record);
    ``target_scale`` (the window-relative scale in quote currency, with the kind of the run's record or the
    config); the applied periods' ``attrs["normalizer"]``; the run's ``artifacts/meta.json`` next to ``metrics``."""
    from neural_trade.data.scaling import WindowNormalizer

    def load(rec, source):
        try:
            return WindowNormalizer.from_dict(dict(rec)), source
        except (KeyError, TypeError, ValueError):
            return None, f"{source} (unreadable)"

    if normalizer is not None:
        return load(normalizer, "normalizer=") if isinstance(normalizer, Mapping) else (normalizer, "normalizer=")
    stored = stored_normalizer(metrics)
    if target_scale:
        scale = float(target_scale)
        if not (math.isfinite(scale) and scale > 0.0):
            return None, f"target_scale={target_scale!r} (not a positive number)"
        kind = str((stored or {}).get("kind") or getattr(config, "WINDOW_NORMALIZER", "window_relative"))
        series = list(getattr(config, "INPUT_SERIES", None) or ["close"])
        vol = float((stored or {}).get("vol_scale") or 1.0)
        return WindowNormalizer(kind, scale, None, tuple(series) if len(series) > 1 else None, vol), "target_scale="
    rec = getattr(applied, "attrs", {}).get("normalizer") if applied is not None else None
    if isinstance(rec, Mapping):
        return load(rec, "the applied periods (the served model's normaliser)")
    if stored is not None:
        return load(stored, "the run's artifacts/meta.json")
    return None, "unknown"


# ---------------------------------------------------------------------------------- the model's input
def _series(config) -> List[str]:
    return list(getattr(config, "INPUT_SERIES", None) or ["close"])


def _divide_by_window_scale(x: np.ndarray, config, series: List[str]) -> Tuple[np.ndarray, float]:
    """``window_sigma``: the model divides each price series by the window's own scale u (``[L, C]`` window-relative
    in, ``(x / u, u)`` out): the ops of ``models/gru_attention._split_window_sigma``, on one window."""
    import tensorflow as tf

    from neural_trade.models.gru_attention import window_scale

    steps = [float(h) for h in config.HORIZON_STEPS]
    t = tf.constant(x[None], dtype=tf.float32)                                 # [1, L, C]
    u = window_scale(t[:, :, series.index("close")], sum(steps) / len(steps), float(config.WINDOW_SIGMA_FLOOR))
    mask = tf.constant([0.0 if name == "volume" else 1.0 for name in series], dtype=tf.float32)
    factor = (1.0 / u)[:, :, None] * mask + (1.0 - mask)                       # [1, 1, C]: 1 for the volume
    return (t * factor).numpy()[0], float(u.numpy()[0, 0])


def model_input(window, config, normalizer=None, *, source: str = "", last_close: Optional[float] = None
                ) -> Tuple[np.ndarray, ModelUnits]:
    """``(x, units)``: the window as the indicator layer receives it, and how its units read in the window's.

    ``window``: one raw window, ``[L]`` close (a close-only input) or ``[L, C]`` in ``Config.INPUT_SERIES`` order
    (C may include the variance-context channels that follow the series: the layer does not read them). ``x`` is
    ``[L]`` or ``[L, len(INPUT_SERIES)]`` float32. ``last_close``: the level the model measures from (default: the
    window's last close, which is the block's ``last_close``)."""
    series = _series(config)
    w = np.asarray(window)
    multi = len(series) > 1
    if multi:
        if w.ndim != 2 or w.shape[1] < len(series):
            raise ValueError(f"window must be [L, C] in INPUT_SERIES order {series}, got {w.shape}")
        part = w[:, :len(series)].astype(np.float32)
        close = part[:, series.index("close")]
    else:
        if w.ndim == 2 and w.shape[1] >= 1:
            w = w[:, 0]
        if w.ndim != 1:
            raise ValueError(f"window must be [L] close (INPUT_SERIES {series}), got {w.shape}")
        part = close = w.astype(np.float32)
    lc = np.asarray([close[-1] if last_close is None else last_close], dtype=np.float32)
    kind = str(getattr(normalizer, "kind", "")) if normalizer is not None else ""
    if kind in ("window_relative", "window_sigma"):
        base = replace(normalizer, kind="window_relative", context_mean=None, context_std=None, context_missing=None)
        x = base.transform(part[None], lc)[0]
        vol = float(base.vol_scale) if multi and "volume" in series else 1.0
        price = float(base.scale)
        if kind == "window_sigma":
            if not multi:
                raise ValueError("WINDOW_NORMALIZER 'window_sigma' needs a multi-series INPUT_SERIES")
            x, u = _divide_by_window_scale(x, config, series)
            price *= u
        return np.asarray(x, dtype=np.float32), ModelUnits(kind, price, vol, float(lc[0]), source, True)
    # no usable normaliser: the window minus its last close, in quote currency (P = 1)
    if multi:
        x = part.copy()
        for j, name in enumerate(series):
            if name in _PRICE_SERIES:
                x[:, j] = part[:, j] - lc[0]
    else:
        x = part - lc[0]
    return x.astype(np.float32), ModelUnits(kind or "unknown", 1.0, 1.0, float(lc[0]), source, False)


# ---------------------------------------------------------------------------------- the layer
@dataclass(frozen=True)
class _Copy:
    name: str                   # the config's family name (indicator_instances: "macd" also under MACD_PARAM ratio)
    family: object              # the registered family the layer builds (``macd_ratio`` under MACD_PARAM ratio)
    index: int
    instance: dict              # family.parse_instance of the configured instance


def _copies(config) -> List[_Copy]:
    """Every configured family copy, in the order ``LearnableIndicators.build`` creates their logits."""
    import neural_trade.indicators  # noqa: F401  (registers the families)
    from neural_trade.indicators import indicator_instances
    from neural_trade.indicators.registry import Indicators

    ratio = str(getattr(config, "MACD_PARAM", "independent")).lower() == "ratio"
    out = []
    for name, raw in indicator_instances(config).items():
        family = Indicators.get("macd_ratio" if (name == "macd" and ratio) else name)
        out.extend(_Copy(name, family, i, family.parse_instance(value)) for i, value in enumerate(raw))
    return out


def _finite(v) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _logit(alpha: float) -> float:
    """``log(alpha / (1 - alpha))`` in float64, alpha kept inside (0, 1)."""
    a = min(max(float(alpha), _ALPHA_MIN), 1.0 - _ALPHA_MIN)
    return math.log(a) - math.log1p(-a)


def _period_logit(period: float) -> float:
    """The logit whose alpha the layer reports as ``period``: its report ``2 / (alpha + 1e-8) - 1`` inverted exactly, in
    float64, so a drawn applied period gives back the alpha the model applied (one float32 rounding when assigned)."""
    return _logit(2.0 / (float(period) + 1.0) - _REPORT_EPS)


class WindowIndicators:
    """The model's indicator layer on one window, at any periods, in the panel's units.

    ``WindowIndicators(window, config, normalizer=...)`` builds the window's model input (:func:`model_input`) and a
    fresh layer once; :meth:`lines` then sets the layer's period logits and returns every copy's channels.
    :attr:`notes` holds what the figure must say about the lines (a family whose logits cannot be set from periods;
    a channel without a known unit); :meth:`scale_note`, whether the units are the model's."""

    def __init__(self, window, config, *, normalizer=None, source: str = "", last_close: Optional[float] = None):
        import tensorflow as tf

        from neural_trade.indicators import channel_affine, num_learnable_logits
        from neural_trade.models.layers_registry import Layers

        self.config = config
        self.x, self.units = model_input(window, config, normalizer, source=source, last_close=last_close)
        self.copies = _copies(config)
        self.notes: List[str] = []
        # NT-136: with INDICATOR_NORMALIZE the layer gives (x - center) / scale per channel; lines() maps it back
        self._affines = ([[channel_affine(spec) for spec in c.family.channels] for c in self.copies]
                         if bool(getattr(config, "INDICATOR_NORMALIZE", False)) else None)
        self.layer = Layers.for_role(config, "indicators", config)
        self._meta = tf.zeros([1, int(num_learnable_logits(config))], dtype=tf.float32)
        self._x = tf.constant(self.x[None], dtype=tf.float32)
        self.layer([self._x, self._meta])                                  # builds the layer
        self._vars = list(self.layer.get_indicator_trainable_variables())
        want = [c.family.logit_name(c.index, p.name) for c in self.copies for p in c.family.params]
        got = [v.name.split("/")[-1].split(":")[0] for v in self._vars]
        if got != want:
            raise ValueError("the indicator layer's period logits are not the configured copies' "
                             f"(expected {want[:4]}..., got {got[:4]}...): the view cannot set them")
        self._init = [float(v.numpy()) for v in self._vars]              # the configured (textbook) logits

    def scale_note(self, families=None) -> Optional[str]:
        """What a figure drawing ``families`` (default: every configured one) must say when the units are not the
        model's, or None. The four close-only families map back exactly whatever P is (apart from their 1e-8
        guards); the soft gates (OBV, MFI, ADX/DMI) and the ratio and volume floors (NT-369, NT-394) do not."""
        if self.units.known:
            return None
        names = {c.name for c in self.copies} if families is None else set(families)
        floor = float(getattr(self.config, "INDICATOR_RATIO_FLOOR", 0.0) or 0.0)
        vfloor = float(getattr(self.config, "INDICATOR_VOLUME_FLOOR", 0.0) or 0.0)
        if floor <= 0.0 and vfloor <= 0.0 and names <= set(SCALE_FREE):
            return None
        why = ("is per_lag_standard, which has no price unit per window" if self.units.kind == "per_lag_standard"
               else "is unknown (pass normalizer= or the run's metrics path)")
        on = [name for name, value in (("ratio", floor), ("volume", vfloor)) if value > 0.0]
        floors = f" and the {' and '.join(on)} floor{'s' if len(on) > 1 else ''}" if on else ""
        return (f"the run's window normaliser {why}: 1 model unit = 1 quote unit here, so the soft gates "
                f"(OBV, MFI, ADX/DMI){floors} are not at the model's scale")

    def _logits(self, copy: _Copy, periods: Mapping[str, float], fill: bool) -> Optional[List[float]]:
        """The copy's logit values in its params' order, or None when ``periods`` lacks one and ``fill`` is off.

        A period is the layer's own report of an alpha, inverted exactly (:func:`_period_logit`); a missing one with
        ``fill`` is the configured instance's. The ratio MACD (``MACD_PARAM = "ratio"``) is reported as fast / slow /
        signal with ``fast = 1 + r (slow - 1)``: its ratio logit is ``logit(r)``, ``r = (fast - 1) / (slow - 1)``."""
        fam, i, inst = copy.family, copy.index, copy.instance
        if getattr(fam, "applied_report", None) is not None:
            if fam.name != "macd_ratio":
                if not fill:
                    note = f"{copy.name}: its reported periods do not set its logits, so only the textbook line is drawn"
                    if note not in self.notes:
                        self.notes.append(note)
                    return None
                return [_period_logit(inst[p.name]) for p in fam.params]
            got = {r: periods.get(f"macd_{i}_{r}") for r in ("fast", "slow", "signal")}
            if not all(_finite(v) for v in got.values()):
                # the configured instance, as the layer starts (its 'ratio' is a pseudo-period of r)
                return [_period_logit(inst[p.name]) for p in fam.params] if fill else None
            slow = max(float(got["slow"]), _MACD_SLOW_FLOOR)               # the family's effective slow period
            vals = {"slow": _period_logit(slow), "ratio": _logit((float(got["fast"]) - 1.0) / (slow - 1.0)),
                    "signal": _period_logit(got["signal"])}
            return [vals[p.name] for p in fam.params]
        out = []
        for p in fam.params:
            v = periods.get(fam.learned_name(i, p.name))
            if not _finite(v):
                if not fill:
                    return None
                v = inst[p.name]
            out.append(_period_logit(v))
        return out

    def _unit(self, copy: _Copy, spec) -> Optional[str]:
        unit = CHANNEL_UNITS.get(spec.name)
        if unit is None and (spec.draw == "price" or getattr(copy.family, "draw", None) == "price"):
            unit = LEVEL                                # drawn on price: a price level
        if unit is None:
            note = f"{copy.name} {spec.name}: no unit is known for this channel, so it is drawn in the model's units"
            if note not in self.notes:
                self.notes.append(note)
        return unit

    def lines(self, periods: Optional[Mapping[str, float]], *, fill: bool = False) -> Dict[str, Dict[str, np.ndarray]]:
        """``{"<family>_<copy>": {channel: values [L] in the panel's units}}`` at ``periods`` ({metrics name: bars};
        the four historical names and every family's ``learned_name``; MACD by fast / slow / signal in either
        ``MACD_PARAM``). A copy whose periods are not all in ``periods`` is left out, unless ``fill``: then it takes
        its configured (textbook) instance, as the layer starts."""
        periods = {str(k): v for k, v in dict(periods or {}).items()}
        values, keep = [], []
        for copy in self.copies:
            n = len(copy.family.params)
            got = self._logits(copy, periods, fill)
            keep.append(got is not None)
            values.extend(got if got is not None else self._init[len(values):len(values) + n])
        for var, value in zip(self._vars, values):
            var.assign(value)
        out = np.asarray(self.layer([self._x, self._meta]).numpy()[0], dtype=np.float64)    # [L, channels + 1]
        n_channels = sum(len(c.family.channels) for c in self.copies)
        if out.shape[-1] != n_channels + 1:
            raise ValueError(f"the indicator layer gave {out.shape[-1]} channels, the families declare {n_channels} + 1")
        u, lines, k = self.units, {}, 0
        for j, (copy, ok) in enumerate(zip(self.copies, keep)):
            chans = {}
            for m, spec in enumerate(copy.family.channels):
                c, unit = out[:, k], self._unit(copy, spec)
                k += 1
                if self._affines is not None:            # NT-136: the channel in its own unit again
                    center, scale = self._affines[j][m]
                    c = c * scale + center
                chans[spec.name] = (c * u.price + u.last_close if unit == LEVEL else c * u.price if unit == CHANGE
                                    else c * u.volume if unit == VOLUME else c)
            if ok:
                lines[f"{copy.name}_{copy.index}"] = chans
        return lines
