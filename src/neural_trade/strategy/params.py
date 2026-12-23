"""Strategy parameters from YAML/dicts, with unknown knobs rejected (a typo must not silently
fall back to a default)."""
from __future__ import annotations

import dataclasses
import difflib
import numbers
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np

from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.strategy.backtest import BacktestConfig
from neural_trade.strategy.strategies import Strategies, Strategy, refuse_fitted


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


def _check_values(cls, params: Mapping[str, Any], what: str) -> None:
    """Refuse a value whose kind does not match its field's default (NT-079): text or a bool for a number, a
    number for a switch, a non-text for a text choice. A field whose default is None takes anything here (its
    class checks it). Ranges are the class's own (``__post_init__``)."""
    defaults = {f.name: f.default for f in dataclasses.fields(cls)}
    for key, value in params.items():
        default = defaults.get(key, dataclasses.MISSING)
        if default is dataclasses.MISSING or default is None:
            continue
        if isinstance(default, bool):
            ok = isinstance(value, (bool, np.bool_))
            kind = "true or false"
        elif isinstance(default, numbers.Real):
            ok = isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))
            kind = "a number"
        elif isinstance(default, str):
            ok = isinstance(value, str)
            kind = "text"
        else:
            continue
        if not ok:
            raise InvalidConfigurationError(f"{what} parameter {key!r} must be {kind}, got {value!r}")


def build_strategy(name: str, params: Optional[Mapping[str, Any]] = None, *, calibration=None) -> Strategy:
    """Build a registered strategy. ``calibration`` (the calibration block's SignalFrame or a stored
    quantile table) is required by strategies whose thresholds come from it (``from_calibration``).

    Refused, naming the key (``InvalidConfigurationError``): an unknown parameter, a value of the wrong kind,
    and a threshold the strategy sets from the calibration block itself (``fitted_params``: calibrated_quantile's
    ``long_above`` / ``short_below`` / ``median`` and every ``fitted_fields`` entry; NT-151, until then dropped
    without a word)."""
    cls = Strategies.get(name)
    params = dict(params or {})
    _check_keys(cls, params, f"strategy {name!r}")
    _check_values(cls, params, f"strategy {name!r}")
    if hasattr(cls, "from_calibration"):
        refuse_fitted(cls, params)
        if calibration is None:
            raise InvalidConfigurationError(f"strategy {name!r} sets its thresholds on the calibration block: "
                                            "pass calibration= (its SignalFrame or a stored quantile table)")
        return cls.from_calibration(calibration, **params)
    return cls(**params)


def check_strategy_params(name: str, params: Optional[Mapping[str, Any]] = None) -> None:
    """Check ``params`` for strategy ``name`` without a calibration block (NT-079): every check of
    ``build_strategy`` and the class's own range checks (``__post_init__``), the fit left out. A strategy
    without ``from_calibration`` is simply built."""
    cls = Strategies.get(name)
    params = dict(params or {})
    _check_keys(cls, params, f"strategy {name!r}")
    _check_values(cls, params, f"strategy {name!r}")
    refuse_fitted(cls, params)
    try:
        cls(**params)
    except InvalidConfigurationError:
        raise                       # already names the strategy and the key
    except (TypeError, ValueError) as exc:
        raise InvalidConfigurationError(f"strategy {name!r}: {exc}") from exc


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


def resolve_strategy(data: Mapping[str, Any], strategy: Optional[str] = None,
                     source: str = "the params file") -> Tuple[str, Dict[str, Any]]:
    """``(strategy name, its params)`` from a params document (``load_params``) and an optional strategy named
    elsewhere (the CLI's ``--strategy``). The document's ``params`` belong to its own ``strategy`` (the default
    strategy when it names none): naming another strategy beside them is refused, naming both strategies
    (NT-151; ``--strategy liberal --params enhanced_default.yaml`` applied enhanced's knobs to liberal). A
    document with no ``params`` (costs only) goes with any strategy."""
    own = data.get("strategy") or Strategies.default
    params = dict(data.get("params") or {})
    name = strategy or own
    if params and name != own:
        raise InvalidConfigurationError(
            f"{source} sets params for strategy {own!r}, not {name!r}: drop --strategy, or use a params file "
            f"whose 'strategy' is {name!r}")
    return name, params


def backtest_params(data: Mapping[str, Any], *, random_seeds: Optional[int] = None) -> Dict[str, Any]:
    """The ``backtest`` section of a params document, with ``random_seeds`` from elsewhere (the CLI's
    ``--random-seeds``) only when that is given: otherwise the document's own ``random_seeds``, or
    ``BacktestConfig``'s default (NT-151)."""
    out = dict(data.get("backtest") or {})
    if random_seeds is not None:
        out["random_seeds"] = int(random_seeds)
    return out
