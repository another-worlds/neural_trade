"""Trading strategies: the notebook strategies as classes with their knobs as fields, plus baselines.

A strategy sees one bar's signals at that bar's CLOSE and returns an :class:`Order` (filled by the
engine at the next open) or ``None``; while a position is open, ``exit_signal`` may request an
exit (also filled at the next open). Take-profit and stop-loss levels on the order are enforced
by the engine on each bar's high/low.

Ported from the notebooks, with these fixes:
* ThresholdSpikeStrategy (trade.ipynb): its "agreement" was ``max(up, down)/3 >= 0.67`` - with
  three votes that silently meant unanimity and ignored the trade's side. It is now
  ``min_agreeing_horizons`` deltas pointing the SAME way as the trade. TP/SL were computed and
  never used; they are now enforced.
* EnhancedMultiHorizonStrategy (inference.ipynb): ``quality_ok`` ignored its require_* knobs;
  the stop was ``price - scaled_sigma * 1.5 * price`` (about -50% of the price); both fixed.
* LiberalStrategy (inference.ipynb, two identical cells): entry thresholds below 0.5 let a
  LONG fire on a bearish signal; the consensus must now match the side
  (``require_consensus_side``, on by default for both multi-horizon strategies).

Two kinds of strategy (NT-077; docs/research/2026-09-29-strategy-architectures/README.md section 5.1):

* **discrete** (``Strategy``): one all-or-nothing position at a time, opened by an ``Order`` and closed
  by a stop, a target, ``exit_signal`` or ``max_hold``;
* **exposure** (``ExposureStrategy``): a signed target exposure in [-max_abs_exposure,
  max_abs_exposure] (units of equity), decided every ``decide_every`` bars at the close and traded
  at the next open only when it differs from the held (drifted) exposure by more than ``band``
  (to the target, or to the band's edge with ``trade_to_band_edge``). ``backtest.run_backtest``
  dispatches it to ``backtest.run_exposure_backtest``.

``FittedOnCalibration`` gives a strategy the ``from_calibration(cal_signalframe, **params)`` path the
registry uses (``params.build_strategy``): every threshold named in ``fitted_fields`` is set by
``fit`` from the calibration block's SignalFrame only. The variance-driven strategies of the research
note live in ``strategy/variance_strategies.py``.
"""
from __future__ import annotations

import dataclasses
import inspect
import numbers
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np

from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.core.registry import BaseRegistry
from neural_trade.strategy.signals import SignalFrame
from neural_trade.strategy.trades import Order


def _refuse_unless(strategy: str, key: str, value, ok, what: str) -> None:
    """Refuse ``value`` of ``key`` unless it is a finite real number (not a bool) for which ``ok`` holds (NT-500)."""
    good = (isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))
            and np.isfinite(float(value)) and ok(float(value)))
    if not good:
        raise InvalidConfigurationError(f"strategy {strategy!r}: {key} must be {what}, got {value!r}")


class Strategy:
    name: ClassVar[str] = "strategy"
    max_hold: int = 30
    # True when the strategy reads no model head (only prices): it can be scored by a scenario that trains
    # no network (``run.train: false``, NT-033), where every head is a neutral placeholder.
    price_only: ClassVar[bool] = False

    def warmup(self) -> int:
        """Bars at the start with no decisions (trailing features still filling)."""
        return 0

    def decide(self, s: SignalFrame, t: int) -> Optional[Order]:
        raise NotImplementedError

    def exit_signal(self, s: SignalFrame, t: int, side: str, bars_held: int, entry_price: float,
                    order: Order) -> Optional[str]:
        return None


class FittedOnCalibration:
    """Mixin: thresholds fitted on the CALIBRATION block's SignalFrame (``from_calibration``).

    ``fitted_fields`` names the dataclass fields ``fit`` sets; a value passed for one is refused, naming
    the key (NT-151: the fit would overwrite it, so a hand-set value could only be lost without a word).
    """

    fitted_fields: ClassVar[Tuple[str, ...]] = ()

    @classmethod
    def from_calibration(cls, calibration, **params):
        if not isinstance(calibration, SignalFrame):
            raise InvalidConfigurationError(
                f"strategy {getattr(cls, 'name', cls.__name__)!r} is fitted on the calibration block's SignalFrame, "
                f"got {type(calibration).__name__}")
        refuse_fitted(cls, params)
        return cls(**params).fit(calibration)

    def fit(self, calibration: SignalFrame):
        """Set every threshold in ``fitted_fields`` from ``calibration`` (only). Returns self."""
        return self


def fitted_params(cls) -> Tuple[str, ...]:
    """The parameters a strategy class sets from the calibration block itself: its ``fitted_fields``, and the
    three entry lines of ``calibrated_quantile`` (``derived_fields``). Empty for a strategy without
    ``from_calibration``."""
    if not hasattr(cls, "from_calibration"):
        return ()
    return tuple(dict.fromkeys((*getattr(cls, "derived_fields", ()), *getattr(cls, "fitted_fields", ()))))


def refuse_fitted(cls, params) -> None:
    """Raise ``InvalidConfigurationError`` naming every key of ``params`` that ``cls`` sets from the calibration
    block (``fitted_params``): such a value would be overwritten by the fit (NT-151)."""
    keys = [k for k in params if k in fitted_params(cls)]
    if keys:
        name = getattr(cls, "name", cls.__name__)
        raise InvalidConfigurationError(
            f"strategy {name!r} sets {keys} from the calibration block; they cannot be passed as parameters"
            + (" (set entry_quantile instead)" if "entry_quantile" in {f.name for f in dataclasses.fields(cls)}
               else ""))


@dataclass
class ExposureStrategy(FittedOnCalibration, Strategy):
    """A target-exposure strategy (the exposure mode; module docstring and ``run_exposure_backtest``).

    ``target(s, t, current)`` returns the signed target exposure decided at bar t's close from
    ``s[:t+1]`` only; ``current`` is the exposure held at that close (after drift). A non-finite
    target means "no decision". The engine clips the target to +-``max_abs_exposure``.
    """

    name: ClassVar[str] = "exposure"
    decide_every: int = 60           # bars between decisions (decides at t % decide_every == 0)
    band: float = 0.10               # no-trade band, in exposure units
    trade_to_band_edge: bool = False  # trade only to the band's edge instead of to the target
    max_abs_exposure: float = 1.0    # spot: 1.0, no leverage

    def target(self, s: SignalFrame, t: int, current: float) -> float:
        raise NotImplementedError

    def decide(self, s, t):
        return None                  # the exposure engine calls target(), never decide()


class Strategies(BaseRegistry):
    """Registry of strategy classes (outside the nine component registries)."""

    registry = {}
    strict = True
    default = "calibrated_quantile"

    @classmethod
    def validate_component(cls, component: Any) -> bool:
        return inspect.isclass(component) and issubclass(component, Strategy)


def search_field(default, low, high, *, log: bool = False, step=None):
    """A dataclass field whose search range is declared beside its default (NT-033).

    The range uses the keys of a scenario's ``search:`` block (``low``, ``high``, ``log``, ``step``) so
    :func:`strategy_search_space` hands a sweep the same rule it reads for a Config field. A parameter
    without it is fixed, not searched. ``step`` makes an integer parameter a grid of that spacing."""
    rule = {"low": low, "high": high, "log": bool(log)}
    if step is not None:
        rule["step"] = step
    return dataclasses.field(default=default, metadata={"search": rule})


def strategy_search_space(name: str) -> Dict[str, Dict[str, Any]]:
    """``{param: {low, high, log[, step]}}`` for the parameters a strategy declares searchable
    (:func:`search_field`), in declaration order; ``{}`` when it declares none."""
    cls = Strategies.get(name)
    if not dataclasses.is_dataclass(cls):
        return {}
    return {f.name: dict(f.metadata["search"]) for f in dataclasses.fields(cls) if "search" in f.metadata}


def _side(sign: int) -> str:
    return "LONG" if sign > 0 else "SHORT"


@Strategies.register(name="threshold_spike", tags=["notebook", "trade.ipynb"])
@dataclass
class ThresholdSpikeStrategy(Strategy):
    """Primary-horizon (h1 at three horizons) direction threshold with a variance-spike veto and exit
    (trade.ipynb)."""

    name: ClassVar[str] = "threshold_spike"
    p_long: float = 0.65
    p_short: float = 0.35
    min_confidence: float = 0.5          # confidence = 1 / (1 + var_h1)
    exit_long_below: float = 0.45
    exit_short_above: float = 0.55
    min_agreeing_horizons: int = 2
    tp_pct: float = 0.015
    sl_pct: float = 0.01
    max_hold: int = 30
    warmup_bars: int = 20

    def warmup(self) -> int:
        return self.warmup_bars

    def decide(self, s, t):
        p, conf = s.p[t, s.primary], 1.0 / (1.0 + s.var_scaled[t, s.primary])
        if s.var_spike[t] or conf <= self.min_confidence:
            return None
        for sign, ok in ((1, p > self.p_long), (-1, p < self.p_short)):
            if ok and s.agreeing_horizons(sign)[t] >= self.min_agreeing_horizons:
                c = s.close[t]
                return Order(_side(sign), 1.0, tp=c * (1 + sign * self.tp_pct), sl=c * (1 - sign * self.sl_pct),
                             reason="threshold", max_hold=self.max_hold)
        return None

    def exit_signal(self, s, t, side, bars_held, entry_price, order):
        if s.var_spike[t]:
            return "SPIKE"
        p = s.p[t, s.primary]
        if (side == "LONG" and p < self.exit_long_below) or (side == "SHORT" and p > self.exit_short_above):
            return "REV"
        return None


@Strategies.register(name="enhanced_multi_horizon", tags=["notebook", "inference.ipynb", "default"])
@dataclass
class EnhancedMultiHorizonStrategy(Strategy):
    """Confidence-weighted multi-horizon consensus; delta-based take-profit, sigma-based stop."""

    name: ClassVar[str] = "enhanced_multi_horizon"
    min_agreement: float = 0.50
    min_signal_strength: float = 0.15
    base_entry_threshold: float = 0.45
    min_confidence: float = 0.15
    require_magnitude_coherence: bool = False
    require_direction_alignment: bool = False
    require_consensus_side: bool = True
    size_base: float = 0.5
    size_confidence_mult: float = 0.3
    size_strength_mult: float = 0.2
    tp1_delta_mult: float = 0.5
    tp2_delta_mult: float = 1.0
    sl_vol_mult: float = 1.5
    tp1_min_bars: int = 5
    reversal_long: float = 0.40
    reversal_short: float = 0.60
    incoherence_min_bars: int = 3
    max_hold: int = 30
    min_move_sigma: float = 0.5   # floor on the move that sizes the take-profits, in predicted h1 sigmas
    # The entry tiers (NT-016; fields since NT-151, with the values the code had): "high" when the mean
    # confidence and the strength are strictly above the high lines, "standard" when strictly above the
    # standard lines, else "low"; each tier's threshold is base_entry_threshold minus / plus its offset.
    high_tier_confidence: float = 0.7
    high_tier_strength: float = 0.5
    standard_tier_confidence: float = 0.5
    standard_tier_strength: float = 0.35
    high_tier_threshold_reduction: float = 0.05
    low_tier_threshold_increase: float = 0.07

    def __post_init__(self):
        # NT-500: the tier lines compare with the mean confidence and the strength, both in [0, 1], and the offsets
        # move the threshold down (high) and up (low); a NaN fails every comparison and would silently mean "low"
        for key in ("high_tier_confidence", "high_tier_strength", "standard_tier_confidence",
                    "standard_tier_strength"):
            _refuse_unless(self.name, key, getattr(self, key), lambda v: 0.0 <= v <= 1.0, "a number in [0, 1]")
        for key in ("high_tier_threshold_reduction", "low_tier_threshold_increase"):
            _refuse_unless(self.name, key, getattr(self, key), lambda v: v >= 0.0, "a finite number >= 0")

    def _tier(self, s, t) -> Tuple[str, float]:
        """The entry tier at bar t and its entry threshold on the weighted direction: "high" (a lower
        threshold, base - ``high_tier_threshold_reduction``), "standard" (base) or "low" (a higher one,
        base + ``low_tier_threshold_increase``). NT-016, NT-151."""
        conf, strength = s.avg_confidence[t], s.strength[t]
        if conf > self.high_tier_confidence and strength > self.high_tier_strength:
            return "high", self.base_entry_threshold - self.high_tier_threshold_reduction
        if conf > self.standard_tier_confidence and strength > self.standard_tier_strength:
            return "standard", self.base_entry_threshold
        return "low", self.base_entry_threshold + self.low_tier_threshold_increase

    def _threshold(self, s, t):
        return self._tier(s, t)[1]

    def decide(self, s, t):
        quality = ((not self.require_magnitude_coherence or s.magnitude_coherent[t])
                   and (not self.require_direction_alignment or s.direction_aligned[t]))
        if not quality or s.agreement[t] < self.min_agreement or s.avg_confidence[t] < self.min_confidence:
            return None
        if s.strength[t] < self.min_signal_strength:
            return None
        # d1 stays the served delta (D-051). Coherence flags may use the raw heads; this entry does not.
        (tier, thr), wdir, d1 = self._tier(s, t), s.weighted_direction[t], s.delta[t, s.primary]
        size = float(np.clip(self.size_base + s.avg_confidence[t] * self.size_confidence_mult
                             + s.strength[t] * self.size_strength_mult, 0.1, 1.0))
        for sign, ok in ((1, wdir > thr and d1 > 0), (-1, wdir < 1.0 - thr and d1 < 0)):
            if ok and (not self.require_consensus_side or s.consensus[t] == sign):
                move = max(abs(d1), self.min_move_sigma * s.sigma[t, s.primary])
                return Order(_side(sign), size, tp=sign * move * self.tp2_delta_mult,
                             sl=-sign * s.volatility[t] * self.sl_vol_mult, tp_is_offset=True, reason="consensus",
                             max_hold=self.max_hold,
                             info={"tp1_offset": move * self.tp1_delta_mult, "confidence": s.avg_confidence[t],
                                   "tier": tier})
        return None

    def exit_signal(self, s, t, side, bars_held, entry_price, order):
        sign = 1 if side == "LONG" else -1
        tp1 = order.info.get("tp1_offset")
        if tp1 is not None and bars_held >= self.tp1_min_bars and sign * (s.close[t] - entry_price) >= tp1:
            return "TP1"
        p1 = s.p[t, s.primary]
        if (side == "LONG" and p1 < self.reversal_long) or (side == "SHORT" and p1 > self.reversal_short):
            return "REV_H1"
        if not s.magnitude_coherent[t] and bars_held >= self.incoherence_min_bars:
            return "INCOH"
        return None


@Strategies.register(name="liberal", tags=["notebook", "inference.ipynb"])
@dataclass
class LiberalStrategy(Strategy):
    """The notebook's 'liberal' variant: low thresholds, delta-based TP and SL.

    Two entry tiers (``Order.info['tier']``, NT-016): "high" (confidence, strength and agreement at the
    high-quality lines: the threshold is lowered by ``high_quality_threshold_reduction``) and "standard"
    (the base threshold). The notebook's third, low-quality tier (a raised threshold) could not trade on
    finite signals: it applied exactly when the minimum confidence, strength or agreement failed, which
    refuses the entry, so it and its knob ``low_quality_threshold_increase`` were removed (NT-016, D-029).
    Only a NaN among the three, where every comparison is false, passed the refusal and traded at that tier;
    the code today takes the standard tier there. ``SignalFrame.build`` gives no NaN for finite predictions,
    but a hand-built frame or NaN predictions can."""

    name: ClassVar[str] = "liberal"
    require_magnitude_coherence: bool = False
    require_direction_alignment: bool = True
    require_consensus_side: bool = True
    min_agreement: float = 0.40
    min_signal_strength: float = 0.10
    min_confidence: float = 0.10
    base_entry_threshold: float = 0.35
    high_quality_threshold_reduction: float = 0.15
    high_quality_confidence: float = 0.60
    high_quality_strength: float = 0.20
    standard_quality_agreement: float = 0.50
    tp1_delta_mult: float = 0.5
    tp2_delta_mult: float = 1.0
    sl_delta_mult: float = 0.5
    tp1_min_bars: int = 3
    max_hold: int = 30
    # Floor on the move that sizes TP/SL, in predicted h1 sigmas: with a zero (shrunk or flat) delta
    # the stop sat at the entry price and every trade stopped out in its entry bar.
    min_move_sigma: float = 0.5

    def decide(self, s, t):
        if (self.require_magnitude_coherence and not s.magnitude_coherent[t]) or \
                (self.require_direction_alignment and not s.direction_aligned[t]):
            return None
        conf, strength, agree = s.avg_confidence[t], s.strength[t], s.agreement[t]
        if strength < self.min_signal_strength or conf < self.min_confidence or agree < self.min_agreement:
            return None
        if conf >= self.high_quality_confidence and strength >= self.high_quality_strength \
                and agree >= self.standard_quality_agreement:
            tier, thr = "high", self.base_entry_threshold - self.high_quality_threshold_reduction
        else:
            tier, thr = "standard", self.base_entry_threshold
        d1 = max(abs(s.delta[t, s.primary]), self.min_move_sigma * s.sigma[t, s.primary])  # served h1 (D-051)
        wdir = s.weighted_direction[t]
        for sign, ok in ((1, wdir > thr), (-1, wdir < 1.0 - thr)):
            if ok and (not self.require_consensus_side or s.consensus[t] == sign):
                return Order(_side(sign), 1.0, tp=sign * d1 * self.tp2_delta_mult, sl=-sign * d1 * self.sl_delta_mult,
                             tp_is_offset=True, reason="liberal", max_hold=self.max_hold,
                             info={"tp1_offset": d1 * self.tp1_delta_mult, "tier": tier})
        return None

    def exit_signal(self, s, t, side, bars_held, entry_price, order):
        sign = 1 if side == "LONG" else -1
        tp1 = order.info.get("tp1_offset")
        if tp1 is not None and bars_held >= self.tp1_min_bars and sign * (s.close[t] - entry_price) >= tp1:
            return "TP1"
        return None


@Strategies.register(name="calibrated_quantile", tags=["calibrated", "default-for-weak-edges"])
@dataclass
class QuantileSignalStrategy(Strategy):
    """Trade only the model's most convinced bars, with thresholds set on the CALIBRATION block.

    The notebook strategies use fixed probability lines (a horizon "votes" beyond 0.55 / 0.45).
    A calibrated head with a weak edge almost never crosses them, so they never trade. Here the
    entry lines are quantiles of the confidence-weighted P(up) on the calibration block
    (``from_calibration``): long above its ``entry_quantile``, short below ``1 - entry_quantile``,
    optionally only when the h1 price head points the same way. Exit after ``max_hold`` bars (the
    h1 horizon by default), on the stop (``sl_sigma`` x predicted sigma), or when the signal crosses
    back through the calibration median.
    """

    name: ClassVar[str] = "calibrated_quantile"
    # set by ``from_calibration`` from the calibration block; refused as parameters (NT-151)
    derived_fields: ClassVar[Tuple[str, ...]] = ("long_above", "short_below", "median")
    long_above: float = 0.55
    short_below: float = 0.45
    median: float = 0.5
    entry_quantile: float = 0.9
    require_delta_agreement: bool = False
    sl_sigma: float = 2.0
    size: float = 1.0
    max_hold: int = 15

    def __post_init__(self):
        # NT-079: a quantile outside (0.5, 1) puts the long line at or below the short line (or asks for a
        # quantile that does not exist); refused here, so a study's grid is checked at load without a cal block
        q = self.entry_quantile
        if isinstance(q, bool) or not isinstance(q, numbers.Real) or not 0.5 < float(q) < 1.0:
            raise InvalidConfigurationError(f"strategy 'calibrated_quantile': entry_quantile must be a number in "
                                            f"(0.5, 1), got {q!r}")
        # NT-500: a NaN, zero or negative size or hold passed the load check and crashed the rescore later
        _refuse_unless(self.name, "size", self.size, lambda v: v > 0.0, "a finite number > 0")
        if self.max_hold is not None:
            _refuse_unless(self.name, "max_hold", self.max_hold, lambda v: v >= 1 and float(v).is_integer(),
                           "a whole number >= 1")

    @classmethod
    def from_calibration(cls, calibration, entry_quantile: float = 0.9, **kwargs) -> "QuantileSignalStrategy":
        """``calibration``: the calibration block's SignalFrame, or a stored quantile table
        ``{quantile: weighted-direction value}`` (ArtifactBundle meta "weighted_direction_quantiles")."""
        refuse_fitted(cls, kwargs)
        cls(entry_quantile=entry_quantile)          # the range check before any quantile is read
        if isinstance(calibration, SignalFrame):
            w = np.asarray(calibration.weighted_direction, dtype=float)
            q = lambda x: float(np.quantile(w, x))  # noqa: E731
        else:
            table = {round(float(k), 6): float(v) for k, v in dict(calibration).items()}
            missing = [x for x in (entry_quantile, 1.0 - entry_quantile, 0.5) if round(x, 6) not in table]
            if missing:
                raise ValueError(f"quantile table lacks {missing}; it has {sorted(table)}")
            q = lambda x: table[round(x, 6)]  # noqa: E731
        return cls(long_above=q(entry_quantile), short_below=q(1.0 - entry_quantile), median=q(0.5),
                   entry_quantile=entry_quantile, **kwargs)

    def decide(self, s, t):
        w = s.weighted_direction[t]
        for sign, ok in ((1, w > self.long_above), (-1, w < self.short_below)):
            if ok and (not self.require_delta_agreement or np.sign(s.delta[t, s.primary]) == sign):
                return Order(_side(sign), self.size, sl=-sign * self.sl_sigma * s.sigma[t, s.primary], tp_is_offset=True,
                             reason="quantile", max_hold=self.max_hold)
        return None

    def exit_signal(self, s, t, side, bars_held, entry_price, order):
        w = s.weighted_direction[t]
        if (side == "LONG" and w < self.median) or (side == "SHORT" and w > self.median):
            return "REV"
        return None


# ------------------------------------------------------------------ baselines
@Strategies.register(name="buy_and_hold", tags=["baseline"])
@dataclass
class BuyAndHold(Strategy):
    """Long at the first bar, held to the end."""

    name: ClassVar[str] = "buy_and_hold"
    price_only: ClassVar[bool] = True
    max_hold: int = 10 ** 9

    def decide(self, s, t):
        return Order("LONG", 1.0, reason="buy_and_hold", max_hold=self.max_hold) if t == 0 else None


@Strategies.register(name="always_flat", tags=["baseline"])
@dataclass
class AlwaysFlat(Strategy):
    """Never trades (the zero line every strategy must beat after costs)."""

    name: ClassVar[str] = "always_flat"
    price_only: ClassVar[bool] = True

    def decide(self, s, t):
        return None


@Strategies.register(name="random_signal", tags=["baseline"])
@dataclass
class RandomSignal(Strategy):
    """Random side at a fixed entry rate, holding time and position size (the 'same frequency' null
    model; ``backtest.random_same_frequency`` sets all three from the strategy it is compared with)."""

    name: ClassVar[str] = "random_signal"
    price_only: ClassVar[bool] = True
    trade_rate: float = 0.05
    hold_bars: int = 10
    seed: int = 0
    size_frac: float = 1.0        # fraction of equity per entry, as Order.size_frac

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)
        self._draws: Tuple[np.ndarray, np.ndarray] = (np.array([]), np.array([]))
        self.max_hold = self.hold_bars

    def decide(self, s, t):
        if len(self._draws[0]) != len(s):
            self._draws = (self._rng.uniform(size=len(s)), self._rng.integers(0, 2, size=len(s)))
        if self._draws[0][t] < self.trade_rate:
            return Order("LONG" if self._draws[1][t] else "SHORT", self.size_frac, reason="random",
                         max_hold=self.hold_bars)
        return None
