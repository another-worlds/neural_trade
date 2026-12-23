"""Strategy parameters from YAML/dicts, with unknown knobs rejected (a typo must not silently
fall back to a default)."""
from __future__ import annotations

import dataclasses
import difflib
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.strategy.backtest import BacktestConfig
from neural_trade.strategy.strategies import Strategies, Strategy


# Knobs a strategy once had, by (strategy name, knob): why each went. A stored params file that still sets one is
# told so, instead of a close-match suggestion that may name a different knob (the removed low-tier increase
# raised the entry threshold; its closest match, high_quality_threshold_reduction, lowers it). NT-129.
_REMOVED_KNOBS: Dict[tuple, str] = {
    ("liberal", "low_quality_threshold_increase"):
        "it was removed with liberal's low-quality tier, which could not trade on finite signals (NT-016, D-029); "
        "drop it from the parameters",
}


def _check_keys(cls, params: Mapping[str, Any], what: str) -> None:
    known = {f.name for f in dataclasses.fields(cls)}
    for key in params:
        if key not in known:
            removed = _REMOVED_KNOBS.get((getattr(cls, "name", None), key))
            if removed is not None:
                raise InvalidConfigurationError(f"unknown {what} parameter {key!r}: {removed}")
            hint = difflib.get_close_matches(key, sorted(known), n=1)
            raise InvalidConfigurationError(
                f"unknown {what} parameter {key!r}" + (f" (did you mean {hint[0]!r}?)" if hint else ""))


def build_strategy(name: str, params: Optional[Mapping[str, Any]] = None, *, calibration=None) -> Strategy:
    """Build a registered strategy. ``calibration`` (the calibration block's SignalFrame or a stored
    quantile table) is required by strategies whose thresholds come from it (``from_calibration``)."""
    cls = Strategies.get(name)
    params = dict(params or {})
    _check_keys(cls, params, f"strategy {name!r}")
    if hasattr(cls, "from_calibration"):
        if calibration is None:
            raise InvalidConfigurationError(f"strategy {name!r} sets its thresholds on the calibration block: "
                                            "pass calibration= (its SignalFrame or a stored quantile table)")
        for fixed in ("long_above", "short_below", "median", *getattr(cls, "fitted_fields", ())):
            params.pop(fixed, None)
        return cls.from_calibration(calibration, **params)
    return cls(**params)


def build_backtest_config(params: Optional[Mapping[str, Any]] = None, *,
                          cost_profile: Optional[Mapping[str, float]] = None) -> BacktestConfig:
    """A BacktestConfig from ``params``. ``cost_profile`` (fee_bps, half_spread_bps, slippage_bps: the setup's
    per-instrument profile, ``core.costs.cost_profile_of(config)``) supplies the cost defaults, so a backtest
    reads the costs from the run's setup; an explicit ``params`` entry overrides it (NT-041)."""
    params = {**{k: float(v) for k, v in dict(cost_profile or {}).items()}, **dict(params or {})}
    if "minutes_per_year" in params:
        raise InvalidConfigurationError(
            "backtest.minutes_per_year was removed (NT-113): annualisation is bar_minutes through "
            "strategy.performance.periods_per_year(bar_minutes, calendar) (a named calendar; '24/7' is "
            "the MVP default, 525,600 minutes/year), not a separate minutes-per-year knob. Set bar_minutes "
            "instead (a live caller reads it from the run's own stored bar size).")
    _check_keys(BacktestConfig, params, "backtest")
    return BacktestConfig(**params)


def load_params(path: Union[str, Path]) -> Dict[str, Any]:
    """``{strategy: name, params: {...}, backtest: {...}}`` from a YAML file."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(data) - {"strategy", "params", "backtest"}
    if unknown:
        raise InvalidConfigurationError(f"unknown top-level keys in {path}: {sorted(unknown)}")
    return data


def from_file(path: Union[str, Path]):
    """``(strategy, backtest_config)`` built from a params YAML."""
    data = load_params(path)
    return (build_strategy(data.get("strategy", Strategies.default), data.get("params")),
            build_backtest_config(data.get("backtest")))
