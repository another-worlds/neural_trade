"""Typed configuration: one flat dataclass (remediation plan section B2).

Flat on purpose: the code base reads ``cfg.LAMBDA_HD``-style names in hundreds of
places; grouping lives in field metadata (``group``), which drives the grouped YAML and
the docs, not in nested sub-objects.

    cfg = Config()                                 # defaults, validated
    cfg = Config(EPOCHS=5, LR=3e-4)                # keyword construction
    cfg = cfg.override(LAMBDA_HD=0.0)              # validated update, unknown keys rejected
    cfg = Config.from_yaml("configs/default.yaml") # flat keys == field names
    cfg.to_yaml("run/config.yaml")

Every setting of the pre-package ``model.Config`` keeps its name and default value.

Every field also declares, in its metadata, a unit (``UNITS``), a range (``ge`` / ``gt`` /
``le`` / ``lt``) or a set of ``choices`` where one applies, whether a sweep may tune it and
whether it is deprecated. ``Config.field_specs()`` returns them as :class:`FieldSpec` objects
(for the control panel and the sweep search spaces), ``Config.validate`` enforces the ranges and
choices, and ``docs/guide/config-reference.md`` is generated from them by
``scripts/gen_config_reference.py``.
"""
from __future__ import annotations

import difflib
import logging
import math
import numbers
import typing
import warnings
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Tuple

from .exceptions import InvalidConfigurationError
from .unsigned import config_problems as _unsigned_config_problems

_log = logging.getLogger(__name__)

#: the roles of Config.LAYERS (the keys Layers.for_role is asked for)
_LAYER_ROLES = ("indicators", "positional_encoding", "vacuum_noise", "energy_gate")
#: the loss weights a schedule may set: training.lambdas._LAMBDA_VARIABLE_KEYS, copied because the config
#: layer must not import training (pinned equal by tests/test_config.py)
_SCHEDULABLE_LAMBDA_KEYS = ('short', 'point', 'long', 'extended_trend', 'dir', 'var', 'vol',
                            'crps', 'soft_ece', 't_perp', 'casimir', 'hd', 'ife', 'vac_overflow', 'pnl',
                            'trend_outer', 'dir_outer', 'nll_outer', 'coherence_outer', 'unsigned')
#: Values of the keys whose default changed, as they were before the change (D-073, NT-323). A stored run's or
#: bundle's config.yaml that does not record one was written before the default changed (or before the key existed),
#: so it means this value: :meth:`Config.from_stored_dict`. Add a row here whenever a default changes.
STORED_CONFIG_FILL = {"DIRECTION_SKIP_INIT": "glorot", "DIRECTION_SKIP_STANDARDIZE": False,
                      "DIRECTION_DEEP_ZERO_INIT": False, "VARIANCE_CONTEXT": False,
                      "TRUNK_INPUT_NORM": "none", "LAMBDA_EXTENDED_TREND": 0.1,
                      # NT-333 (D-081): every run before the key existed was watched with the v1 thresholds file
                      "MONITOR_THRESHOLDS": "v1"}

#: The project root (``src/neural_trade/core/config.py`` -> the checkout), for the relative files below.
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
#: The frozen training-monitor thresholds files that ``Config.MONITOR_THRESHOLDS`` names by version, relative to the
#: project root (NT-327: v1; NT-333: v2; NT-357: v3; D-064, D-081). ``training/monitor.py`` pins each file's sha256.
MONITOR_THRESHOLDS_FILES = {"v1": "configs/monitor_thresholds_v1.yaml", "v2": "configs/monitor_thresholds_v2.yaml",
                            "v3": "configs/monitor_thresholds_v3.yaml"}


#: ``MONITOR_THRESHOLDS`` paths that a STORED config named and that do not exist here (NT-366): a run directory or a
#: bundle recorded the file its run read, and the file may be gone since (another machine, a moved checkout).
#: :meth:`Config.from_stored_dict` loads such a config with a warning and the path kept as text, and
#: :meth:`Config.validate` then accepts that text (so a copy of the stored config loads too), while a config written
#: by hand that names a missing file is still refused. The trainer would still refuse the path when it builds the
#: monitor (``load_thresholds``), before any step.
_STORED_MISSING_THRESHOLDS: set = set()


_DATA_END_FIELDS = frozenset({"DATA_END", "DATA_END_PROTECTED_DAYS"})   # NT-091: a change drops the stored mark


def _note_stored_missing_thresholds(value) -> None:
    """Record ``value`` in :data:`_STORED_MISSING_THRESHOLDS`, with one warning, when it is a ``.yaml`` path (not a
    version) whose file does not exist (NT-366)."""
    if not isinstance(value, str) or not value or value != value.strip() or value in MONITOR_THRESHOLDS_FILES:
        return
    if Path(value).suffix.lower() not in (".yaml", ".yml") or monitor_thresholds_file(value).is_file():
        return
    if value not in _STORED_MISSING_THRESHOLDS:
        warnings.warn(f"the stored config's MONITOR_THRESHOLDS={value!r} names a file that does not exist here "
                      f"({monitor_thresholds_file(value)}); the config is loaded with the path kept as text, but a "
                      "monitor cannot be built from it", UserWarning, stacklevel=3)
    _STORED_MISSING_THRESHOLDS.add(value)


def monitor_thresholds_file(value) -> Path:
    """The file a ``Config.MONITOR_THRESHOLDS`` value names. A version (``"v1"``, ``"v2"``) is its file under the
    project root. Any other value is a path: as given (absolute, or relative to the working directory) when that file
    exists, else relative to the project root (a committed scenario names it relative to the checkout, while a notebook
    runs in ``notebooks/``). The file is not required to exist here; :meth:`Config.validate` refuses a missing one."""
    text = str(value)
    if text in MONITOR_THRESHOLDS_FILES:
        return _PROJECT_ROOT / MONITOR_THRESHOLDS_FILES[text]
    path = Path(text).expanduser()
    if path.is_absolute() or path.is_file():
        return path
    return _PROJECT_ROOT / path

#: Config.EPOCH_SELECT_METRIC (NT-103, D-053) -> the epoch-log value the served epoch minimises. EarlyStopping,
#: model_checkpoint and the trainer's served epoch follow it (training/callbacks.py, training/trainer.py), and so do
#: the readers of "the best epoch" (visualization/training_dashboard.py, notebook/longrun.py).
EPOCH_SELECT_KEYS: Dict[str, str] = {"val_loss": "val_loss", "proper_scores": "val_proper_scores"}
#: The objectives whose LossComponents carry the direction BCE and the CRPS that val_dir_loss and val_crps_loss log.
PROPER_SCORE_OBJECTIVES = ("custom_loss", "pnl_utility")


def epoch_select_key(source=None) -> str:
    """The epoch-log key a run's served epoch minimises (NT-103): ``source`` is a Config, a stored config dict, a
    metric name or None. A source without ``EPOCH_SELECT_METRIC`` (every run before NT-103) selected on ``val_loss``."""
    if source is None or isinstance(source, str):
        name = source or "val_loss"
    elif isinstance(source, dict):
        name = source.get("EPOCH_SELECT_METRIC") or "val_loss"
    else:
        name = getattr(source, "EPOCH_SELECT_METRIC", None) or "val_loss"
    if name not in EPOCH_SELECT_KEYS:
        raise InvalidConfigurationError(f"EPOCH_SELECT_METRIC must be one of {list(EPOCH_SELECT_KEYS)}, got {name!r}")
    return EPOCH_SELECT_KEYS[name]


#: the variance-context features of Config.VARIANCE_CONTEXT (NT-306), in channel order; computed by
#: data/variance_context.py, read by the variance heads of models/gru_attention.py
VARIANCE_CONTEXT_FEATURES = ("log_rv_15", "log_rv_60", "log_rv_240", "log_rv_1440",
                             "tod_sin", "tod_cos", "weekend")

GROUPS = (
    "data", "horizons", "training", "calibration", "loss_weights", "physics",
    "indicators", "architecture", "stability", "direction", "variance", "paths",
    "registries", "optimizers", "ops",
)

# The unit vocabulary of the field metadata. Time is either "bars" (of the resampled series) or
# wall-clock "minutes", so fields configured in wall-clock time (NT-041) can say which they are.
UNITS: Dict[str, str] = {
    "bars": "bars of the (resampled) price series",
    "minutes": "wall-clock minutes",
    "sequences": "input windows (one sequence per anchor bar)",
    "epochs": "training epochs",
    "steps": "optimizer steps (training batches)",
    "count": "a plain count",
    "fraction": "a share between 0 and 1",
    "bps": "basis points (1/10,000 of the price)",
    "weight": "a dimensionless multiplier of a loss term",
    "dimensionless": "a dimensionless number",
    "scaled": "target-scaler units (the standardised price delta)",
    "scaled^2": "squared target-scaler units (a variance)",
    "quote": "quote currency of the instrument (USDT on the reference setup)",
    "index": "a position in a list (negative counts from the end)",
    "seed": "a random seed",
    "flag": "true or false",
    "name": "one of the listed names",
    "key": "a registry key or a Config field name, checked when the registries load",
    "path": "a file or directory path",
    "mapping": "a nested mapping (see the doc)",
    "timestamp": "an ISO-8601 timestamp (naive timestamps are read as UTC)",
    "days": "a number of calendar days",
}


@dataclass(frozen=True)
class FieldSpec:
    """The machine-readable metadata of one Config field.

    ``minimum`` / ``maximum`` bound a number, or every number inside a list or dict value (for
    example each entry of HORIZON_STEPS); ``None`` means unbounded. ``step`` and ``log`` are hints
    for widgets and search spaces and are not enforced. ``choices`` lists the valid names of a
    string field (compared case-insensitively when ``ignore_case``).
    """
    name: str
    group: str
    doc: str
    unit: Optional[str]
    type: str
    default: Any
    nullable: bool = False
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    min_inclusive: bool = True
    max_inclusive: bool = True
    step: Optional[float] = None
    log: bool = False
    choices: Optional[Tuple[str, ...]] = None
    ignore_case: bool = False
    tunable: bool = False
    deprecated: bool = False
    # NT-325 (D-074, the preflight): a knob is a hyperparameter whose effect the preflight census must see
    # (every tunable field, and any field declared with knob=True). ``inactive_when`` declares the
    # configurations in which a knob does nothing, with the reason: a tuple of {"when": {field: values},
    # "reason": text} rules, a rule applying when EVERY listed field has one of its values. ``census_exempt``
    # is the reason a knob cannot be observed on the census's tiny batch (it acts on the data pipeline or on
    # a callback). Only PATIENCE has a read-back (from the plateau callback, in the effective-config check);
    # BATCH_SIZE and RESAMPLE_MINUTES have none: the data-layer tests cover them. A ``when`` value may also be
    # ``Lacks(name)``: the rule applies when the list-valued field does not contain ``name``.
    knob: bool = False
    inactive_when: Tuple[Dict[str, Any], ...] = ()
    census_exempt: Optional[str] = None

    @property
    def is_knob(self) -> bool:
        """True for a field the preflight census must find an effect for."""
        return bool(self.tunable or self.knob)

    def inactive_rule(self, values) -> Tuple[Optional[str], bool]:
        """``(reason, strict)`` of the first declared rule that applies under ``values`` (a mapping of Config
        field names to values, e.g. ``Config.to_dict()``), or ``(None, True)``. A rule with an empty ``when``
        applies always. A strict rule says the field does nothing here, so the census fails when it finds an
        effect at any of its stages (a stale declaration); a non-strict one says the effect cannot show at
        initialisation (a hinge that is 0 there): an observed effect is fine, and the census looks for it at the
        activated state of the hinges, where a knob without one fails like an undeclared knob (NT-338)."""
        for rule in self.inactive_when:
            if all(v.matches(values.get(k)) if isinstance(v, Lacks) else values.get(k) in v
                   for k, v in rule["when"].items()):
                return rule["reason"], bool(rule.get("strict", True))
        return None, True

    def inactive_reason(self, values) -> Optional[str]:
        """The declared reason this field does nothing under ``values``, or ``None`` (see :meth:`inactive_rule`)."""
        return self.inactive_rule(values)[0]

    @property
    def has_range(self) -> bool:
        return self.minimum is not None or self.maximum is not None

    @property
    def per_item(self) -> bool:
        """True when the range applies to each number inside a list or dict value."""
        return self.type.startswith(("List", "Dict", "list", "dict"))

    def range_text(self) -> str:
        """The range or the choices as text: ``[1, 1440]``, ``(0, 0.5)``, ``>= 0``, ``one of a, b``."""
        if self.choices is not None:
            return "one of " + ", ".join(self.choices) + (" (any case)" if self.ignore_case else "")
        if not self.has_range:
            return ""
        lo, hi = self.minimum, self.maximum
        if lo is not None and hi is not None:
            text = (f"{'[' if self.min_inclusive else '('}{_num(lo)}, "
                    f"{_num(hi)}{']' if self.max_inclusive else ')'}")
        elif lo is not None:
            text = f"{'>=' if self.min_inclusive else '>'} {_num(lo)}"
        else:
            text = f"{'<=' if self.max_inclusive else '<'} {_num(hi)}"
        return ("each " if self.per_item else "") + text

    def check(self, value) -> Optional[str]:
        """``None`` when ``value`` satisfies the declared range or choices, otherwise the reason
        (naming the field). A field without a range or choices accepts any value here."""
        if self.choices is None and not self.has_range:
            return None
        if value is None:
            return None if self.nullable else f"{self.name}=None is not allowed ({self.range_text()})"
        if self.choices is not None:
            valid = [c.lower() for c in self.choices] if self.ignore_case else list(self.choices)
            if (str(value).lower() if self.ignore_case else value) not in valid:
                return f"{self.name}={value!r} is not one of {', '.join(self.choices)}"
            return None
        for x in _numbers_in(value):
            if x is None:
                return f"{self.name}={value!r} is not a number"
            if not self._in_range(x):
                return f"{self.name}={value!r} is outside its range {self.range_text()}"
        return None

    def _in_range(self, x) -> bool:
        if math.isnan(float(x)):
            return False
        if self.minimum is not None and (x < self.minimum if self.min_inclusive else x <= self.minimum):
            return False
        if self.maximum is not None and (x > self.maximum if self.max_inclusive else x >= self.maximum):
            return False
        return True


def _num(x) -> str:
    return f"{x:g}" if isinstance(x, float) else str(x)


def _numbers_in(value):
    """Every number inside ``value`` (a number, or a list / dict of them); ``None`` for a non-number."""
    if isinstance(value, numbers.Real):
        yield value
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _numbers_in(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _numbers_in(v)
    else:
        yield None


class Lacks:
    """A ``FieldSpec.inactive_when`` condition on a list-valued field: true when the list does not contain ``name``
    (``{"CALLBACKS": Lacks("reduce_lr_on_plateau")}``)."""

    def __init__(self, name: str):
        self.name = name

    def matches(self, value) -> bool:
        return self.name not in (value or [])

    def __repr__(self) -> str:
        return f"Lacks({self.name!r})"


def _f(default, group: str, doc: str = "", *, unit: Optional[str] = None, ge=None, gt=None, le=None, lt=None,
       step=None, log: bool = False, choices=None, ignore_case: bool = False, tunable: bool = False,
       deprecated: bool = False, knob: bool = False, inactive_when=None, census_exempt: Optional[str] = None, **kw):
    """A dataclass field with its group, one-line doc and :class:`FieldSpec` metadata.

    ``ge`` / ``gt`` (lower bound) and ``le`` / ``lt`` (upper bound) declare the valid range,
    ``choices`` the valid names; ``tunable`` marks what a sweep may search and ``deprecated`` a
    legacy field. The metadata arguments are keyword-only, so ``_f(default, group, doc)`` still works.

    ``knob``, ``inactive_when`` and ``census_exempt`` feed the training preflight (NT-325): see
    :class:`FieldSpec`. ``inactive_when`` is a list of ``({field: [values]}, reason)`` pairs, or
    ``({field: [values]}, reason, False)`` for a rule that only says the effect cannot show at initialisation (the
    census then requires it at the activated state of the hinges, NT-338). The first rule that applies counts.
    """
    if (ge is not None and gt is not None) or (le is not None and lt is not None):
        raise ValueError("give at most one of ge / gt and at most one of le / lt")
    meta = {"group": group, "doc": doc, "unit": unit,
            "minimum": gt if gt is not None else ge, "min_inclusive": gt is None,
            "maximum": lt if lt is not None else le, "max_inclusive": lt is None,
            "step": step, "log": bool(log), "choices": tuple(choices) if choices is not None else None,
            "ignore_case": bool(ignore_case), "tunable": bool(tunable), "deprecated": bool(deprecated),
            "knob": bool(knob), "census_exempt": census_exempt,
            "inactive_when": tuple({"when": {k: (v if isinstance(v, Lacks) else tuple(v)) for k, v in rule[0].items()}, "reason": rule[1],
                                    "strict": bool(rule[2]) if len(rule) > 2 else True}
                                   for rule in (inactive_when or ()))}
    if isinstance(default, (list, dict)):
        value = default
        return field(default_factory=lambda: _copy(value), metadata=meta, **kw)
    return field(default=default, metadata=meta, **kw)


def _copy(v):
    if isinstance(v, list):
        return [_copy(x) for x in v]
    if isinstance(v, dict):
        return {k: _copy(x) for k, x in v.items()}
    return v


_DEFAULT_MACD = [
    {"fast": 12, "slow": 26, "signal": 9},
    {"fast": 5, "slow": 35, "signal": 5},
    {"fast": 8, "slow": 17, "signal": 9},
]

# The valid WINDOW_NORMALIZER names; equal to neural_trade.data.scaling.WINDOW_NORMALIZERS (tested),
# repeated here so that importing the Config does not import scikit-learn.
_WINDOW_NORMALIZERS = ("window_relative", "per_lag_standard", "window_sigma")


@dataclass
class Config:
    HOUR: ClassVar[int] = 60
    DAY: ClassVar[int] = 60 * 24

    # Tunable: a model or training hyperparameter a sweep may search (NT-030). Not tunable: data,
    # blocks, targets and folds (trials must be scored on the same blocks), the training budget,
    # component choices (registry keys, loss and calibration switches settled in DECISIONS), paths,
    # seeds, diagnostics, numerical guards, deprecated fields, and knobs without an effect under the
    # default components (FOCAL_* with bce, SGD_* and WEIGHT_DECAY with adam).

    # ------------------------------------------------------------------ data
    CSV_PATH: str = _f("binance_btcusdt_1min_ccxt.csv", "data", "OHLCV CSV (timestamp/datetime, open..volume)",
                       unit="path")
    SYMBOL: str = _f("BTC/USDT", "data", "the instrument (base/quote); figure titles and the dataset spec name it "
                     "(NT-041)", unit="name")
    QUOTE_CURRENCY: str = _f("USDT", "data", "quote currency the prices and the price-delta target are in; "
                             "currency labels of the figures come from here (NT-041)", unit="name")
    LOOKBACK: int = _f(60, "data", "input window length in bars (WINDOW_MINUTES, when set, decides it)",
                       unit="bars", ge=1, le=1440, step=1)
    WINDOW_MINUTES: Optional[float] = _f(None, "data", "input window length in wall-clock minutes; None = use "
                                         "LOOKBACK bars. When set, LOOKBACK = WINDOW_MINUTES / bar size, and a "
                                         "length that is not a whole number of bars is refused (NT-041)",
                                         unit="minutes", gt=0.0)
    INPUT_SERIES: List[str] = _f(["open", "high", "low", "close", "volume"], "data",
                                 "which bar series each input window carries, in this fixed order (a "
                                 "subsequence of open, high, low, close, volume that includes 'close'; "
                                 "['close'] is the pre-NT-047 close-only input, and the model input is then "
                                 "[B, LOOKBACK] instead of [B, LOOKBACK, len(INPUT_SERIES)]); OHLC channels "
                                 "are window-relative, volume has its own train-fit scale "
                                 "(neural_trade.data.scaling)", unit="name")
    FEE_BPS: float = _f(0.0, "data", "the instrument's cost profile: exchange fee per side, basis points of the "
                        "notional (0: no trading costs assumed, D-044). Backtests that build their BacktestConfig "
                        "from a run read it here; a backtest: spec entry overrides it (NT-041)", unit="bps",
                        ge=0.0)
    HALF_SPREAD_BPS: float = _f(0.0, "data", "the instrument's cost profile: half the bid-ask spread per side, "
                                "basis points (0, D-044); see FEE_BPS", unit="bps", ge=0.0)
    SLIPPAGE_BPS: float = _f(0.0, "data", "the instrument's cost profile: slippage per side, basis points "
                             "(0, D-044); see FEE_BPS", unit="bps", ge=0.0)
    WINDOW_STEP: int = _f(1, "data", "stride between consecutive training windows", unit="bars", ge=1, step=1)
    RESAMPLE_MINUTES: int = _f(1, "data", "aggregate to coarser bars (1 = native minute bars); every live "
                               "backtest path annualises Sharpe/Sortino from this bar size (NT-040)",
                               unit="minutes", ge=1, step=1, tunable=True,
                               census_exempt="the bar size resamples the data before windowing and sets the "
                               "metrics' annualisation; no model, loss or optimizer reads it")
    MAX_SEQUENCE_COUNT: int = _f(1440 * 37, "data", "keep only the most recent N sequences (0 = keep all)",
                                 unit="sequences", ge=0, step=1)
    VAL_FRACTION: float = _f(0.066, "data", "validation block size (fraction of sequences)",
                             unit="fraction", gt=0.0, lt=0.5)
    CAL_FRACTION: float = _f(0.066, "data", "calibration block size (fraction of sequences)",
                             unit="fraction", gt=0.0, lt=0.5)
    N_FOLDS: int = _f(5, "data", "TimeSeriesSplit folds; the last fold's test block is reported", unit="count",
                      ge=2, step=1)
    GAP_POLICY: str = _f("drop", "data", "holes in the bar timestamps (more than one bar apart): 'drop' builds no "
                         "input window, past-delta lag or target that spans a hole and records how many windows "
                         "that removed; 'refuse' makes any hole an error; 'ignore' does not look (the behaviour "
                         "before NT-041). The bundled file has no hole, so the default changes nothing there "
                         "(NT-041)", unit="name", choices=("drop", "refuse", "ignore"))
    FOLD_LAYOUT: str = _f("tscv", "data", "how the folds are placed: 'tscv' = scikit-learn TimeSeriesSplit over the "
                          "(MAX_SEQUENCE_COUNT-capped) sequences with VAL_FRACTION / CAL_FRACTION blocks (today); "
                          "'timed' = blocks of TRAIN_MINUTES / VAL_MINUTES / CAL_MINUTES / TEST_MINUTES placed at "
                          "FOLD_STARTS or FOLD_SPACING_DAYS apart, over the whole file (MAX_SEQUENCE_COUNT is "
                          "ignored; only the chosen fold's span is windowed). The purge gap between blocks stays "
                          "(D-005, D-034) (NT-041)", unit="name", choices=("tscv", "timed"))
    TRAIN_MINUTES: float = _f(7 * 1440.0, "data", "timed layout: length of the training block in wall-clock "
                              "minutes (7 days, the owner's reference block)", unit="minutes", gt=0.0)
    VAL_MINUTES: float = _f(2 * 1440.0, "data", "timed layout: length of the validation block in wall-clock minutes",
                            unit="minutes", gt=0.0)
    CAL_MINUTES: float = _f(2 * 1440.0, "data", "timed layout: length of the calibration block in wall-clock "
                            "minutes", unit="minutes", gt=0.0)
    TEST_MINUTES: float = _f(5 * 1440.0, "data", "timed layout: length of the out-of-sample block in wall-clock "
                             "minutes (5 days)", unit="minutes", gt=0.0)
    FOLD_STARTS: Optional[List[str]] = _f(None, "data", "timed layout: the first bar of each fold's training block, "
                                          "oldest first (ISO-8601, naive = UTC); None = folds FOLD_SPACING_DAYS "
                                          "apart, the newest ending at the file's last bar, N_FOLDS of them",
                                          unit="timestamp")
    FOLD_SPACING_DAYS: float = _f(30.0, "data", "timed layout: days between consecutive folds when FOLD_STARTS is "
                                  "None (a spacing below a fold's length makes the folds overlap)", unit="days",
                                  gt=0.0)
    FOLD_INDEX: int = _f(-1, "data", "which purged fold to train/evaluate on (-1 = the latest; walk-forward varies it)",
                         unit="index")

    # NT-088 (screen mode): lets a trial's data end anywhere in history instead of only at the file's
    # newest bar, so a screen can slice quiet/volatile regimes for its mass 6-hour training blocks.
    # The slice is taken from load_and_prepare_data, before MAX_SEQUENCE_COUNT trims from the end of
    # that slice. None (default) is today's behaviour: no slicing, the newest bars are used.
    DATA_END: Optional[str] = _f(None, "data", "end the prepared data at this timestamp instead of the file's "
                                 "newest bar (None = today's behaviour); refused when the slice would reach into "
                                 "the protected dev/test span (DATA_END_PROTECTED_DAYS) of the full file (D-020)",
                                 unit="timestamp")
    DATA_END_PROTECTED_DAYS: float = _f(64.0, "data", "DATA_END is refused when it falls within this many days of "
                                        "the full file's last bar, so a screen trial cannot slice into the "
                                        "long file's dev/test period (D-020)", unit="days", ge=0.0)

    # ------------------------------------------------------------------ horizons
    EXTENDED_TREND_PERIODS: List[int] = _f([10, 15, 20], "horizons",
                                           "lags (bars) of the past-delta momentum features, one per horizon",
                                           unit="bars", ge=1, step=1)
    HORIZON_STEPS: List[int] = _f([10, 15, 20], "horizons", "forecast horizons in bars (h0, h1, h2); "
                                  "HORIZON_MINUTES, when set, decides them", unit="bars", ge=1, step=1)
    HORIZON_MINUTES: Optional[List[float]] = _f(None, "horizons", "forecast horizons in wall-clock minutes; None = "
                                                "use HORIZON_STEPS bars. When set, HORIZON_STEPS = each / bar "
                                                "size, and a horizon that is not a whole number of bars is "
                                                "refused (NT-041)", unit="minutes", gt=0.0)
    EXTENDED_TREND_MINUTES: Optional[List[float]] = _f(None, "horizons", "past-delta lags in wall-clock minutes; "
                                                       "None = use EXTENDED_TREND_PERIODS bars. When set, "
                                                       "EXTENDED_TREND_PERIODS = each / bar size (NT-041)",
                                                       unit="minutes", gt=0.0)

    # ------------------------------------------------------------------ training
    BATCH_SIZE: int = _f(256, "training", "256: a step costs about the same at 64 or 256 on the GPU (launch-bound), so ~3.7x faster epochs",
                         unit="count", ge=16, le=2048, step=1, log=True, tunable=True,
                         census_exempt="sizes the tf.data batches of the run; the census batch has its own size")
    EPOCHS: int = _f(20, "training", "maximum training epochs; EarlyStopping (EARLY) may stop sooner. With "
                     "early_stopping in CALLBACKS the best epoch by EPOCH_SELECT_METRIC is served (D-011, NT-103), "
                     "never one whose validation pass masked a value while another is eligible (NT-481); without it "
                     "the last epoch is served, and model_checkpoint keeps the best", unit="epochs", ge=1, step=1)
    LR: float = _f(1e-3, "training", "main optimizer learning rate", unit="dimensionless", gt=0.0, le=1.0, log=True,
                   tunable=True)
    PATIENCE: int = _f(3, "training", "ReduceLROnPlateau patience (was EPOCHS: disabled)", unit="epochs", ge=0, step=1,
                       tunable=True, census_exempt="a setting of the plateau scheduler callback; the preflight "
                       "reads it back from the callback instead",
                       inactive_when=[({"CALLBACKS": Lacks("reduce_lr_on_plateau")},
                                       "CALLBACKS has no reduce_lr_on_plateau, so no scheduler uses the patience")])
    EARLY: int = _f(6, "training", "EarlyStopping patience on the EPOCH_SELECT_METRIC value (val_loss by default; "
                    "was EPOCHS: disabled)", unit="epochs", ge=0, step=1)
    EPOCH_SELECT_METRIC: str = _f("val_loss", "training",
                                  "what the served epoch minimises (NT-103, D-053): 'val_loss' (D-011) or "
                                  "'proper_scores', logged as val_proper_scores = val_dir_loss / its first-epoch value "
                                  "+ val_crps_loss / its first-epoch value (the direction BCE and the CRPS summed over "
                                  "the horizons, before their weights; first epoch of this fit). EarlyStopping (EARLY) "
                                  "and model_checkpoint follow it; ReduceLROnPlateau stays on val_loss. "
                                  "'proper_scores' needs DIRECTION_LOSS 'bce' and LOSS_NAME custom_loss or "
                                  "pnl_utility; an unusable first-epoch value stops the run, and an epoch whose "
                                  "validation pass masked a non-finite head or term gets no score (NaN)",
                                  unit="name", choices=tuple(EPOCH_SELECT_KEYS))
    SHUFFLE_BUFFER: int = _f(2048, "training", "shuffle buffer of the training dataset, in windows (0 = the whole "
                             "training block: a full reshuffle every epoch); validation is never shuffled",
                             unit="sequences", ge=0, step=1)

    # ------------------------------------------------------------------ calibration (pre-training lambda pass)
    DAMPING: float = _f(0.5, "calibration", "legacy alias; use CALIB_DAMPING", unit="dimensionless", ge=0.0, le=1.0,
                        deprecated=True)
    CALIB_WARMUP_FRACTION: float = _f(0.05, "calibration", "warm-up forward passes (fraction of an epoch)",
                                      unit="fraction", ge=0.0, le=1.0)
    CALIB_SAMPLE_FRACTION: float = _f(0.1, "calibration", "loss-magnitude sampling (fraction of an epoch)",
                                      unit="fraction", ge=0.0, le=1.0)
    CALIB_LAMBDA_MIN: float = _f(0.1, "calibration", "lower clamp of every loss weight the calibration pass rescales",
                                 unit="weight", ge=0.0)
    CALIB_LAMBDA_MAX: float = _f(20.0, "calibration", "upper clamp of every loss weight the calibration pass rescales",
                                 unit="weight", gt=0.0)
    CALIB_VOL_ZERO_TO_FLOOR: bool = _f(True, "calibration", "a configured LAMBDA_VOL of 0 is lifted by the calibration "
                                       "pass to CALIB_LAMBDA_MIN (True: the arm NT-099 tested, D-058); False: 0 stays 0 "
                                       "(vol off, untested; NT-118)", unit="flag")
    CALIB_DAMPING: float = _f(1.0, "calibration", "0 = no change, 1 = full magnitude equalisation",
                              unit="dimensionless", ge=0.0, le=1.0)
    CALIB_DAMPING_POINT: Optional[float] = _f(None, "calibration", "damping of the point-loss weights LAMBDA_SHORT, "
                                              "LAMBDA_POINT and LAMBDA_LONG (None = CALIB_DAMPING)",
                                              unit="dimensionless", ge=0.0, le=1.0)
    CALIB_DAMPING_TREND: Optional[float] = _f(0.0, "calibration", "0: the trend prior is a regulariser, not rescaled",
                                              unit="dimensionless", ge=0.0, le=1.0)
    CALIB_DAMPING_DIR: Optional[float] = _f(None, "calibration", "damping of LAMBDA_DIR (None = CALIB_DAMPING)",
                                            unit="dimensionless", ge=0.0, le=1.0)
    CALIB_DAMPING_VAR: Optional[float] = _f(None, "calibration", "damping of LAMBDA_VAR (None = CALIB_DAMPING)",
                                            unit="dimensionless", ge=0.0, le=1.0)
    CALIB_DAMPING_CRPS: Optional[float] = _f(None, "calibration", "damping of LAMBDA_CRPS, rescaled only when it is "
                                             "> 0 (None = CALIB_DAMPING)", unit="dimensionless", ge=0.0, le=1.0)
    CALIB_DAMPING_ECE: Optional[float] = _f(None, "calibration", "damping of LAMBDA_SOFT_ECE, rescaled only when it "
                                            "is > 0 (None = CALIB_DAMPING)", unit="dimensionless", ge=0.0, le=1.0)
    CALIB_DAMPING_VOL: Optional[float] = _f(None, "calibration", "damping of LAMBDA_VOL (None = CALIB_DAMPING)",
                                            unit="dimensionless", ge=0.0, le=1.0)
    CALIB_DAMPING_PHYSICS: Optional[float] = _f(0.0, "calibration",
                                                "0: bounded physics regularisers are never rescaled",
                                                unit="dimensionless", ge=0.0, le=1.0)
    CALIB_OUTER: bool = _f(False, "calibration", "also calibrate the outer group multipliers", unit="flag")
    CALIB_FAIL_LOUD: bool = _f(False, "calibration",
                               "CALIB_MODE='value': when the calibration pass fails, record "
                               "calib_failed: true (with the error) in calibration_lambdas instead of "
                               "silently restoring the configured lambdas and only warning (NT-111); "
                               "False keeps the pre-NT-111 behaviour byte-for-byte (golden-run default). "
                               "CALIB_MODE='gradient' always records the failure this way, regardless of "
                               "this switch: a run with an uncalibrated trunk must not be scored as if it "
                               "were a normal one.", unit="flag")
    CALIB_MODE: str = _f("value", "calibration",
                         "'value': rescale weights so each term's median value matches the reference "
                         "(today's behaviour, lambda_calibration.py:207-210); 'gradient': rescale so each "
                         "term's gradient norm on the shared trunk (main-group variables minus the price/"
                         "direction/variance head Dense layers) matches the reference (GradNorm-style, "
                         "NT-101), clipped to [CALIB_LAMBDA_MIN, CALIB_LAMBDA_MAX]",
                         unit="name", choices=("value", "gradient"))
    DELTA_SHRINKAGE: bool = _f(True, "calibration",
                               "serve beta x price-head delta, beta = clip(E[yd]/E[d^2], 0, 1) on the calibration block",
                               unit="flag")
    CONFORMAL_SCALE: str = _f("realized_vol", "calibration",
                              "conformal interval scale: 'realized_vol' (window), 'sigma' (the served variance), "
                              "'har' (the HAR reference of calibration/har.py, fitted on the calibration block; "
                              "reads 1440 bars before each decision bar and its hour, refused on a shorter history; "
                              "NT-319) or 'none'",
                              unit="name", choices=("realized_vol", "sigma", "none", "har"))
    VARIANCE_CALIBRATION: str = _f("none", "calibration",
                                   "the served variance (NT-438), fitted on the calibration block only: 'none' "
                                   "serves the variance head; 'scale' multiplies the head's sigma by one k per "
                                   "horizon minimising the CRPS around the served delta; 'har' serves the HAR "
                                   "reference the report scores as 'har' (calibration/har.py; reads 1440 bars "
                                   "before each decision bar and its hour, refused on a shorter history or a "
                                   "calibration block spanning under 2880 bars). The report, the stored "
                                   "predictions, the strategies, the 'sigma' interval scale, the bundle and "
                                   "Predictor all read the served variance",
                                   unit="name", choices=("none", "scale", "har"))

    # ------------------------------------------------------------------ loss weights
    LAMBDA_LOCAL_TREND: float = _f(1.0, "loss_weights", "retired term (always 0 in the objective)", unit="weight",
                                   ge=0.0, deprecated=True)
    LAMBDA_GLOBAL_TREND: float = _f(1.0, "loss_weights", "retired term (always 0 in the objective)", unit="weight",
                                    ge=0.0, deprecated=True)
    LAMBDA_EXTENDED_TREND: float = _f(0.0, "loss_weights", "momentum prior; off by default since D-073 (the hygiene bundle; funnel_night_v1; "
                                      "0.1 was the earlier default)", unit="weight",
                                      ge=0.0, tunable=True)
    LAMBDA_QUANTILE: float = _f(1.0, "loss_weights", "unused (no quantile term in the objective)", unit="weight",
                                ge=0.0, deprecated=True)
    LAMBDA_SHORT: float = _f(1.0, "loss_weights", "point loss weight, h0", unit="weight", ge=0.0, tunable=True)
    LAMBDA_POINT: float = _f(1.0, "loss_weights", "point loss weight, h1", unit="weight", ge=0.0, tunable=True)
    LAMBDA_LONG: float = _f(1.0, "loss_weights", "point loss weight, h2", unit="weight", ge=0.0, tunable=True)
    LAMBDA_DIR: float = _f(1.0, "loss_weights", "direction loss (DIRECTION_LOSS), summed over the horizons",
                           unit="weight", ge=0.0, tunable=True)
    LAMBDA_INTER: float = _f(1.0, "loss_weights", "weight of model.losses (layer regularisers)", unit="weight", ge=0.0,
                             tunable=True,
                             inactive_when=[({"DIRECTION_SKIP": [False], "REG_MOMENTUM_L2": [0.0],
                                              "INDICATOR_L2": [0.0]},
                                             "no layer regulariser is on (no direction skip, REG_MOMENTUM_L2 and "
                                             "INDICATOR_L2 are 0), so model.losses is empty"),
                                            ({"DIRECTION_SKIP_L2": [0.0], "REG_MOMENTUM_L2": [0.0],
                                              "INDICATOR_L2": [0.0]},
                                             "every layer regulariser is 0 (DIRECTION_SKIP_L2, REG_MOMENTUM_L2 and "
                                             "INDICATOR_L2), so model.losses is 0")])
    LAMBDA_VOL: float = _f(0.0, "loss_weights", "prediction-spread vs target-spread penalty (0: the calibration "
                           "pass lifts it to CALIB_LAMBDA_MIN 0.1 while CALIB_VOL_ZERO_TO_FLOOR is on, the arm NT-099 "
                           "tested; without calibration, or with that switch off, a true 0, untested; D-057, D-058)",
                           unit="weight", ge=0.0, tunable=True)
    LAMBDA_VAR: float = _f(1.0, "loss_weights", "Gaussian NLL of the variance heads", unit="weight", ge=0.0,
                           tunable=True)
    LAMBDA_TREND_OUTER: float = _f(1.0, "loss_weights", "outer multiplier of the summed extended-trend terms; "
                                   "rescaled by the calibration pass only with CALIB_OUTER", unit="weight", ge=0.0,
                                   tunable=True,
                                   inactive_when=[({"LAMBDA_EXTENDED_TREND": [0.0]},
                                                   "the trend term is the momentum prior (LAMBDA_EXTENDED_TREND), "
                                                   "which is 0 in this configuration (D-073); its local and global "
                                                   "parts are always 0 in the objective")])
    LAMBDA_DIR_OUTER: float = _f(1.0, "loss_weights", "outer multiplier of the direction loss (LAMBDA_DIR term); "
                                 "rescaled by the calibration pass only with CALIB_OUTER", unit="weight", ge=0.0,
                                 tunable=True)
    LAMBDA_DIR_ALIGN_OUTER: float = _f(0.0, "loss_weights", "direction head vs Gaussian readout alignment",
                                       unit="weight", ge=0.0, tunable=True)
    LAMBDA_COHERENCE: float = _f(1.0, "loss_weights", "weight of the cross-horizon coherence penalty (sign "
                                 "disagreement and magnitude ordering of the price heads)", unit="weight", ge=0.0,
                                 tunable=True)
    LAMBDA_NLL_OUTER: float = _f(1.0, "loss_weights", "outer multiplier of the variance-head NLL (LAMBDA_VAR term); "
                                 "rescaled by the calibration pass only with CALIB_OUTER", unit="weight", ge=0.0,
                                 tunable=True)
    LAMBDA_CRPS: float = _f(1.0, "loss_weights", "weight of the Gaussian CRPS of the price and variance heads, summed "
                            "over the horizons (0 = off)", unit="weight", ge=0.0, tunable=True)
    LAMBDA_SOFT_ECE: float = _f(0.0, "loss_weights", "weight of the differentiable ECE of the direction heads, summed "
                                "over the horizons (0 = off)", unit="weight", ge=0.0, tunable=True)
    LAMBDA_DIR_ALIGN: float = _f(0.7, "loss_weights", "inner weight of the alignment term", unit="weight", ge=0.0,
                                 tunable=True,
                                 inactive_when=[({"LAMBDA_DIR_ALIGN_OUTER": [0.0]},
                                                 "the alignment term is skipped entirely while its outer weight "
                                                 "LAMBDA_DIR_ALIGN_OUTER is 0 (the default)")])
    LAMBDA_PNL: float = _f(0.0, "loss_weights", "weight of the mean-variance P&L utility on the direction heads' "
                           "implied positions (0 = off; NT-087)", unit="weight", ge=0.0, tunable=True,
                           inactive_when=[({"LOSS_NAME": ["custom_loss"]},
                                           "the P&L utility exists only in the pnl_utility objective "
                                           "(LOSS_NAME), not in custom_loss")])
    PNL_GAMMA: float = _f(1.0, "loss_weights", "risk-aversion coefficient of the pnl_utility objective's quadratic "
                          "penalty", unit="dimensionless", gt=0.0, tunable=True,
                          inactive_when=[({"LOSS_NAME": ["custom_loss"]},
                                           "the P&L utility exists only in the pnl_utility objective "
                                           "(LOSS_NAME), not in custom_loss")])
    PNL_COST_BPS: float = _f(0.0, "loss_weights", "round-trip trading cost assumed by the pnl_utility objective "
                             "(matches strategy/variance_strategies.py's DEFAULT_COST; 0 by default, D-044)",
                             unit="bps", ge=0.0, tunable=True,
                             inactive_when=[({"LOSS_NAME": ["custom_loss"]},
                                           "the P&L utility exists only in the pnl_utility objective "
                                           "(LOSS_NAME), not in custom_loss")])
    PNL_SIGMA_SOURCE: str = _f("realized_vol", "loss_weights", "volatility scale for the pnl_utility objective's "
                               "r~ = r_H / sigma_H: 'realized_vol' (causal, equal-weighted std of the input "
                               "window's bar-to-bar RAW-price returns, reconstructed from the normalised window "
                               "via last_close and pred_scale) or 'model' (the variance head, stop-gradient). Not "
                               "an EWMA despite the name once used here (NT-087 repair round 1): every bar in the "
                               "window is weighted equally.", unit="name", choices=("realized_vol", "model"))
    LAMBDA_UNSIGNED: float = _f(1.0, "loss_weights", "NT-320: weight of the unsigned head's loss (UNSIGNED_TARGETS): the "
                                "binary cross-entropy of each (horizon, event) logit, averaged over the batch's labelled "
                                "rows and over the events, summed over the horizons, the shape of the direction term "
                                "(LAMBDA_DIR); calibrated with the other terms. Matters only with UNSIGNED_TARGETS "
                                "non-empty", unit="weight", ge=0.0, tunable=True,
                                inactive_when=[({"UNSIGNED_TARGETS": [[]]},
                                                "no unsigned head: UNSIGNED_TARGETS is empty")])

    # ------------------------------------------------------------------ physics-inspired terms (T-perp / QBOX)
    T_PERP_DIM: int = _f(16, "physics", "width of the perpendicular projection", unit="count", ge=1, step=1,
                         tunable=True)
    LAMBDA_T_PERP: float = _f(0.1, "physics", "batch variance tracks batch residual energy", unit="weight", ge=0.0,
                              tunable=True)
    LAMBDA_CASIMIR: float = _f(0.1, "physics", "disagreeing horizons need variance", unit="weight", ge=0.0,
                               tunable=True,
                               inactive_when=[({}, "a hinge: it needs adjacent horizons that disagree in sign while "
                                               "the predicted variance is below 1; the census saw the term at 0 at "
                                               "initialisation in capacity_v1's control and acc_recheck_h1's "
                                               "chan_norm, so it observes the knob at the activated state of the "
                                               "hinges, where it must show (NT-338)", False)])
    LAMBDA_VAC: float = _f(0.0, "physics", "vacuum bandwidth threshold (0 = off)", unit="scaled", ge=0.0, tunable=True,
                           inactive_when=[({}, "a hinge on the cross-horizon spread of the price heads: the spread "
                                           "is below the threshold at initialisation, so the term is 0 until "
                                           "training spreads the heads; the census observes the knob at the "
                                           "activated state of the hinges, where it must show (NT-338)", False)])
    LAMBDA_HD: float = _f(0.1, "physics", "variance ordered like realised volatility", unit="weight", ge=0.0,
                          tunable=True)
    HD_LOCAL_VOL: str = _f("level_std", "physics",
                           "the per-window volatility statistic LAMBDA_HD's term orders the mean variance head by "
                           "(NT-135). 'level_std' (default, today's graph bit for bit) is the std of the window's "
                           "LOOKBACK close values: a price-level spread, which a steady trend inflates without any "
                           "noise. 'step_std' is the std of the window's LOOKBACK - 1 one-bar close changes x[t] - "
                           "x[t-1], t = 1 .. LOOKBACK - 1, all inside the window (realised volatility, demeaned: a "
                           "steady trend has none, a choppy flat window has much; on the bundled data it ranks the "
                           "future squared move better, Spearman 0.364/0.348/0.342 against 0.318/0.308/0.298 at h = "
                           "10/15/20, docs/research/2026-09-28-cpu-review-sweep/findings/losses-training.md LOSS-3). "
                           "Both read the close channel custom_loss receives: target-scaler units under "
                           "window_relative and window_sigma (the model's division by u is inside the graph, after "
                           "the input), a per-lag z-score of levels under per_lag_standard (its one-bar changes are "
                           "the dollar changes over a scale nearly equal at every lag). Under WINDOW_NORMALIZER "
                           "window_sigma the variance heads already carry u^2 (u: the window's rms one-bar change times "
                           "sqrt(mean HORIZON_STEPS), floored), "
                           "so 'step_std' is close to its minimum by construction while the unit-free variance is "
                           "nearly constant, and acts only on the unit-free variance (tests/test_hd_local_vol.py). "
                           "Chosen at trace time (a Python if), not a tf.cond", unit="name",
                           choices=("level_std", "step_std"))
    LAMBDA_IFE: float = _f(0.1, "physics", "cross-horizon correlation hinge", unit="weight", ge=0.0, tunable=True,
                           inactive_when=[({}, "a hinge on the price heads' cross-horizon correlation above RHO_MAX: "
                                           "the heads are not correlated that strongly at initialisation, so the "
                                           "term is 0 until training correlates them; the census observes the knob "
                                           "at the activated state of the hinges, where it must show (NT-338)",
                                           False)])
    RHO_MAX: float = _f(0.95, "physics", "max allowed cross-horizon correlation", unit="dimensionless", ge=0.0, le=1.0,
                        tunable=True,
                        inactive_when=[({"LAMBDA_IFE": [0.0]},
                                        "the threshold of the IFE hinge, whose weight LAMBDA_IFE is 0: the term is 0 "
                                        "whatever the threshold"),
                                       ({}, "the threshold of the LAMBDA_IFE hinge, which is 0 at initialisation (the "
                                        "heads are not correlated above it yet); the census observes the knob at the "
                                        "activated state of the hinges, where it must show (NT-338)", False)])
    VACUUM_E_MAX: float = _f(1.0, "physics", "per-dimension energy ceiling of the vacuum layer",
                             unit="dimensionless", gt=0.0, tunable=True)
    LAMBDA_VAC_OVERFLOW: float = _f(0.1, "physics", "overflow tracks residual magnitude", unit="weight", ge=0.0,
                                    tunable=True)
    VAC_OVERFLOW_FORM: str = _f("overflow", "physics",
                                "what the vacuum_overflow head carries and what LAMBDA_VAC_OVERFLOW's term pulls it "
                                "towards (NT-126). 'overflow' (default, today's graph bit for bit): the window's mean "
                                "energy of the noise-filled T-perp projection above VACUUM_E_MAX, relu(mean_d h_sat^2 - "
                                "E_max), against the mean absolute residual r over the horizons. The noise that fills "
                                "the projection up to E_max is under stop_gradient, so autodiff misses that more signal "
                                "means less noise: for h = tanh(a z) its gradient sign disagrees with a finite "
                                "difference from a = 1 up, and descent saturates the projection; and the batch mean of "
                                "the overflow stays below about 0.14 against r of about 0.5, so the term cannot fall "
                                "below about 0.5 (runs/impl_logs/nt-126/vac_overflow_sign.txt). 'signal_energy': the "
                                "window's energy of the projection BEFORE the noise, q = mean_d h^2 in [0, 1), against "
                                "t = c (1 - exp(-r / c)), c = min(VACUUM_E_MAX, 1): about r for a small r and always "
                                "below c, so the term "
                                "reaches 0; q is smooth and noise-free, so its gradient is exact; and it is live at "
                                "inference (training=False), where the overflow is 0. Chosen at trace time (a Python "
                                "if), not a tf.cond", unit="name", choices=("overflow", "signal_energy"))

    # ------------------------------------------------------------------ learnable indicators
    MA_SPANS: List[int] = _f([5, 10, 30], "indicators", "initial EWMA periods (bars) of the learnable moving "
                             "averages, one learned period each", unit="bars", ge=1, step=1)
    MACD_SETTINGS: List[Dict[str, int]] = _f(_DEFAULT_MACD, "indicators", "initial fast / slow / signal EWMA "
                                             "periods (bars) of each learnable MACD, three learned periods each",
                                             unit="bars", ge=1, step=1)
    MACD_PARAM: str = _f("independent", "indicators",
                         "MACD fast/slow parametrisation (NT-106, B_model_indicators.md 4.1 and 7 item 8: "
                         "macd_1_fast sat at the floor of 2 in 5/6 runs, a mirror symmetry since fast < slow "
                         "is not enforced); 'independent' (default, today's behaviour) learns fast and slow "
                         "as two separate periods, each floored like every other period by MOMENTUM_CLIP_MIN "
                         "(2 bars) through clip_learned_periods, so a fast leg can never reach the raw price "
                         "(period 1); 'ratio' keeps slow as its own learned period (still bounded by "
                         "MOMENTUM_CLIP_MIN/MAX exactly as 'independent') and replaces the fast period by "
                         "fast = 1 + r * (slow_eff - 1), r in (0, 1) its own learned logit (ParamSpec.kind "
                         "= 'ratio'; sigmoid, not the period transform), slow_eff = max(slow, ~2). This "
                         "construction guarantees fast < slow for any logit or meta_adjust shift and, as r "
                         "-> 0, lets the fast leg reach p = 1 (the raw price) explicitly, instead of "
                         "'independent's hard floor at MOMENTUM_CLIP_MIN. The 'ratio' logit is clipped as "
                         "the fraction it is, not re-floored through the period transform: "
                         "clip_learned_periods and INDICATOR_BOUND_APPLIED's per-window clip (NT-097) keep "
                         "r inside its OWN bound ([1e-3, 1 - 2e-4], learnable_indicators.py's "
                         "_RATIO_CLIP_MIN / _RATIO_CLIP_MAX, independent of MOMENTUM_CLIP_MIN/MAX) instead "
                         "of the period-implied alpha interval - repair round 1 of NT-106: clipping it as a "
                         "period re-floored r into about [0.033, 0.667] at the MOMENTUM_CLIP_MIN/MAX "
                         "defaults (2, 60) and never let the fast leg below about 1.82, defeating the "
                         "switch's purpose. A pre-registered A/B on the identified periods and direction "
                         "AUC (NT-106 point 3) decides whether 'ratio' becomes the default", unit="name",
                         choices=("independent", "ratio"), ignore_case=True)
    RSI_PERIODS: List[int] = _f([9, 14, 21], "indicators", "initial smoothing periods (bars) of the learnable RSIs",
                                unit="bars", ge=1, step=1)
    BB_PERIODS: List[int] = _f([10, 20, 25], "indicators", "initial periods (bars) of the learnable Bollinger bands",
                               unit="bars", ge=1, step=1)
    INDICATOR_FAMILIES: Dict[str, List] = _f({
        "atr": [7, 14, 28],
        "stoch": [{"k_period": 14, "d_period": 3}, {"k_period": 9, "d_period": 3},
                  {"k_period": 21, "d_period": 5}],
        "willr": [7, 14, 28],
        "keltner": [{"period": 20, "atr_period": 10}, {"period": 10, "atr_period": 10},
                    {"period": 40, "atr_period": 20}],
        "obv": [10, 20, 40],
        "vwap": [10, 20, 40],
        "mfi": [7, 14, 28],
        "adx": [7, 14, 28],
        "cci": [10, 20, 40],
        "donchian": [10, 20, 55],
    }, "indicators", "instances of further Indicators-registry families "
                                             "(family name -> list of instances, each a starting period in bars or a "
                                             "dict of parameter periods); naming ma / macd / rsi / bb here overrides "
                                             "the four fields above (neural_trade.indicators.indicator_instances); "
                                             "the default lists the ten OHLCV families of D-031 with 3 instances "
                                             "each ({} = the four close-only families alone); families that read "
                                             "high / low / volume need those series in INPUT_SERIES",
                                             unit="mapping", ge=1)
    ADAPTIVE_INDICATORS: bool = _f(True, "indicators", "shift each learned period per window through the meta_adjust "
                                   "network; off, every applied period in every window equals the family's learned "
                                   "global value (the frozen-twin switch, NT-033/NT-046)", unit="flag")
    FREEZE_INDICATOR_PERIODS: bool = _f(False, "indicators", "the frozen-period twin (NT-033, VISION 'The yardstick' "
                                        "(a)): every period logit stays at its configured (textbook) value, as a "
                                        "non-trainable weight that gets no gradient, no optimizer update and no "
                                        "clip, and the per-window meta_adjust shift is off (it implies "
                                        "ADAPTIVE_INDICATORS = False), so every applied period in every window "
                                        "equals the configured one; the rest of the network is unchanged "
                                        "(same layers and parameter count). Off (default): today's behaviour",
                                        unit="flag")
    INDICATOR_L2: float = _f(0.0, "indicators", "L2 on the indicator logits (pulls every period toward 3 bars, "
                             "not toward its configured start, so a search must not tune it; NT-141)",
                             unit="dimensionless", ge=0.0)
    INDICATOR_LR_MULT: float = _f(5.0, "indicators", "indicator optimizer LR = LR * this", unit="dimensionless",
                                  gt=0.0, log=True, tunable=True,
                                  inactive_when=[({"FREEZE_INDICATOR_PERIODS": [True]},
                                                  "the frozen-period twin has no trainable indicator variable, so "
                                                  "the indicator optimizer has nothing to update")])
    INDICATOR_GRAD_MULT: float = _f(5.0, "indicators", "straight-through gradient scale on the indicator logits' "
                                    "backward pass; Adam normalises gradient magnitude, so this is a no-op under "
                                    "Adam except for how often the indicator group hits GRAD_CLIP_NORM (NT-097, "
                                    "B_model_indicators.md 2.2/7.9: derivation and training/optim.py's module "
                                    "docstring); the math report recommends 1 (remove the multiplier) with "
                                    "INDICATOR_LR_MULT as the one control, decided together with NT-097's other "
                                    "fixes by its pre-registered A/B (point 7) rather than changed here", unit="dimensionless",
                                    gt=0.0, tunable=True)
    MOMENTUM_CLIP_MIN: float = _f(2.0, "indicators", "period floor (1.0 saturated the logit)", unit="bars", gt=0.0)
    MOMENTUM_CLIP_MAX: Optional[float] = _f(None, "indicators", "period ceiling; None -> LOOKBACK", unit="bars",
                                            gt=0.0)
    INDICATOR_BOUND_APPLIED: bool = _f(False, "indicators", "clip the per-window applied logit (base logit + the "
                                       "meta_adjust shift) into [logit(MOMENTUM_CLIP_MAX), logit(MOMENTUM_CLIP_MIN)] "
                                       "before the sigmoid, so the APPLIED period can never leave "
                                       "[MOMENTUM_CLIP_MIN, MOMENTUM_CLIP_MAX] even though the shift itself is "
                                       "unbounded; off (default, today's behaviour) lets it through unclipped "
                                       "(measured on real runs: 1.6-1.8 bars below the floor of 2, up to 74.7 "
                                       "above a ceiling of 60, NT-097 / B_model_indicators.md 2.2, 4.2, 7.5)",
                                       unit="flag")
    INDICATOR_RATIO_FLOOR: float = _f(0.0, "indicators", "floor F under the denominators of the scale-free ratio "
                                      "channels (RSI's total movement, CCI's mean deviation, ADX/DMI's true range and "
                                      "directional movement, the Stochastic and Williams %R range), in the model "
                                      "input's price units (target-scaler units; with WINDOW_NORMALIZER window_sigma "
                                      "the window's own scale u). 0 (default) is off: today's graph, where only an "
                                      "absolute 1e-8 guards them and a flat stretch (both statistics exactly 0, as in "
                                      "every window whose first bars do not move) lets 1e-6 input noise swing RSI by "
                                      "98 and CCI by about 100 (NT-369). F > 0 changes a value only where its "
                                      "statistic is below F, continuously, toward the channel's flat value; 1e-4 (the "
                                      "floor Bollinger's sqrt(var + 1e-8) has always put under its band width; 1-3 "
                                      "price ticks on the bundled file's folds) is the value NT-369 measured. Adopting "
                                      "it as the default needs a paired A/B (D-025)", unit="scaled", ge=0.0, le=0.01)
    # NT-392, NT-394, NT-136: the indicator channels' numerics, three switches beside the ratio floor (default off)
    INDICATOR_WARMUP: str = _f("off", "indicators", "the warm-up of the indicator states that start every window from "
                               "an artificial 0 (RSI's gains and losses, ADX/DMI's directional moves, true range and DX "
                               "average, CCI's mean deviation, Bollinger's variance) or from bar 0 alone (ATR's true "
                               "range; NT-392). 'off' (default) is today's graph; 'fill' fills each such state's "
                               "missing pre-window mass (1 - alpha)^t with the window's own level, so CCI after one "
                               "move reads +-66.7 instead of +-1/(0.015 alpha) (+-1366 at period 40), %B 0.5 +- 0.25 "
                               "instead of 0.5 +- 1/(4 sqrt(alpha)), RSI and DX shrink toward their neutral values by "
                               "1 - (1 - alpha)^t, and ATR weighs bar 0's range as one bar. Keltner's ATR, MFI and OBV "
                               "were measured and are left alone (no reach fell). The measured reach per channel is "
                               "in runs/impl_logs/nt-392/. Adopting it needs a paired A/B (D-025)", unit="name",
                               choices=("off", "fill"), ignore_case=True)
    INDICATOR_VOLUME_FLOOR: float = _f(0.0, "indicators", "floor F_v under the volume EWMA that MFI and VWAP divide "
                                       "by, in the model input's volume units (the training block's mean one-bar "
                                       "volume; NT-394). 0 (default) is off: today's graph, where only an absolute "
                                       "1e-8 guards a window whose first bars have no volume, so 1e-6 of volume noise "
                                       "swings MFI across its range and a signed perturbation makes VWAP unbounded. "
                                       "F_v > 0 changes a value only where the volume EWMA is below F_v, continuously, "
                                       "toward MFI 50 and the bar's typical price; volume noise bounded by eps0 then "
                                       "moves MFI by at most 200 eps0 / F_v points. 1e-3 never binds on the bundled "
                                       "file (its smallest one-bar volume is 4.8e-3 of the mean). Its own switch, not "
                                       "INDICATOR_RATIO_FLOOR's: volume units, not price. Adopting it needs a paired "
                                       "A/B (D-025)", unit="fraction", ge=0.0, le=0.1)
    INDICATOR_NORMALIZE: bool = _f(False, "indicators", "map every indicator channel to about unit scale by its "
                                   "declared range or scale alone, (x - center) / scale, nothing fitted on data "
                                   "(indicators.ChannelSpec, NT-136): the 0-100 oscillators to [-1, 1], CCI / 100, %B "
                                   "to 2 %B - 1, the OBV oscillator / 2; the price channels keep the input price unit. "
                                   "Off (default) is today's graph. TRUNK_INPUT_NORM standardize absorbs the map in "
                                   "the trunk; it shows without it, and in the channel attention before it. Adopting "
                                   "it needs a paired A/B (D-025)", unit="flag")
    META_ADJUST_BIAS: bool = _f(True, "indicators", "bias term of the meta_adjust Dense layer that produces the "
                                "per-window shift (alpha = sigmoid(logit + 0.5*tanh(Wz + c))); the base logit and "
                                "this bias are one unidentifiable direction trained by two different optimizers "
                                "(the indicator and main LR); True (default, today's behaviour) keeps it; the new "
                                "default is decided by NT-097's A/B (point 7), not changed here "
                                "(B_model_indicators.md 2.2, 7.6)", unit="flag")
    LR_SCHEDULE_BOTH_OPTIMIZERS: bool = _f(False, "indicators", "ReduceLROnPlateau's factor also scales the "
                                           "indicator optimizer's learning rate (training.callbacks."
                                           "ReduceLRBothOptimizers), instead of the main optimizer alone; off "
                                           "(default, today's behaviour) leaves the indicator LR at "
                                           "LR * INDICATOR_LR_MULT for the whole run while the main LR decays, so "
                                           "the ratio between them grows 5x-40x (NT-097 / B_model_indicators.md "
                                           "2.2, 7.10)", unit="flag")
    EWMA_IMPL: str = _f("matrix", "indicators", "'matrix' (batched einsum) or 'scan' (reference)", unit="name",
                        choices=("matrix", "scan"), ignore_case=True)

    # ------------------------------------------------------------------ architecture / activations
    REG_MOMENTUM_L2: float = _f(0.0, "architecture", "L2 on the dense towers", unit="dimensionless", ge=0.0,
                                tunable=True,
                                inactive_when=[({"MODEL_NAME": ["linear_indicators"]},
                                                "the linear_indicators model has no dense towers to regularise")])
    ATTENTION_MODE: str = _f("time", "architecture",
                             "the cross-unit attention block after the Bi-GRU (gru_attention.py, "
                             "NT-105, B_model_indicators.md 1.4): 'time' (today) attends over the 128 GRU "
                             "units with the LOOKBACK time positions as each unit's features (513*L + 384 "
                             "parameters: ties the model to the window length); 'channels' attends across "
                             "the indicator channels instead (tokens = channels, run before the GRU on the "
                             "LearnableIndicators output; every channel is summarised by its own mean and "
                             "std over the window, so the block's parameter count depends on the channel "
                             "count, not on LOOKBACK) and gates each channel 0..1 before the GRU; 'none' "
                             "drops the block", unit="name", choices=("time", "channels", "none"),
                             ignore_case=True)
    HEAD_POOL: str = _f("flatten", "architecture",
                        "how the final [B, LOOKBACK, 16] sequence is summarised before the shared dense "
                        "layer (gru_attention.py, NT-105): 'flatten' (today, Flatten -> Dense(32): 512*L + "
                        "32 parameters, ties the model to the window length); 'mean' (GlobalAveragePooling1D "
                        "-> Dense(32), parameter count independent of LOOKBACK); 'attention' (a single "
                        "learned query attends over the LOOKBACK positions, weighted sum -> Dense(32), also "
                        "independent of LOOKBACK)", unit="name", choices=("flatten", "mean", "attention"),
                        ignore_case=True)
    TRUNK_INPUT_NORM: str = _f("standardize", "architecture",
                               "per-channel standardisation of the tensor that enters the first recurrent "
                               "layer of gru_attention / gru_small (NT-305, acc_recheck_v1 H1): 'none' "
                               "(the pre-D-073 graph, no layer added); 'standardize' (default since D-073) applies (x - mean_c) "
                               "/ std_c with mean_c and std_c measured on training-block windows only (at most "
                               "8,192, the indicators at their initial periods) before the first training "
                               "step, floored at 1e-3, frozen as non-trainable weights (saved with "
                               "weights.h5), identical at train and inference (no batch statistics)",
                               unit="name", choices=("none", "standardize"), ignore_case=True)
    TRAIN_METRICS_EVERY: int = _f(10, "training",
                                  "update the training-set diagnostics every N steps (1 = every step); the "
                                  "training loss and all validation metrics are always exact", unit="steps", ge=1,
                                  step=1)
    TANH_SCALE: float = _f(1.0, "architecture", "unused", unit="dimensionless", deprecated=True)
    SIGMOID_SCALE: float = _f(1.0, "architecture", "unused", unit="dimensionless", deprecated=True)
    HUBER_DELTA: float = _f(1.0, "architecture", "unused (CustomTrainModel.huber has no caller; the point "
                            "loss is log(cosh), NT-028)", unit="scaled", gt=0.0, deprecated=True)
    USE_HUBER: bool = _f(True, "architecture", "legacy flag; the point loss is log(cosh)", unit="flag",
                         deprecated=True)

    # ------------------------------------------------------------------ stability
    GRAD_CLIP_NORM: float = _f(20.0, "stability", "global-norm clip, per optimizer group", unit="dimensionless",
                               ge=0.0, knob=True)
    SEEDED_STOCHASTIC_LAYERS: bool = _f(
        False, "stability",
        "dropout (models/gru_attention.py) and VacuumSaturationNoise draw from a resettable "
        "tf.random.Generator per layer instead of TF's legacy stateful random ops, whose per-op "
        "state cannot be reset from Python. False (default) is today's behaviour everywhere the "
        "normal training path runs (scenario run, the golden run): unaffected. Screen mode "
        "(NT-092 phase 2) forces this True on every trial it builds, fresh or reused, so a reused "
        "trial's stochastic layers restart from its own seed instead of continuing whatever trial "
        "ran through the same persistent model before it - the only way phase 2 can match a fresh "
        "run bit-for-bit (docs/RUNBOOK.md 'Screen mode').", unit="flag")
    DETERMINISTIC_GRU: bool = _f(
        False, "stability",
        "build every recurrent layer (models/gru_attention.py, models/gru_small.py) with "
        "unroll=True instead of Keras's cuDNN-eligible defaults, same maths and same weights "
        "layout (NT-074 GPU check, NT-114): on this GPU Keras picks the cuDNN-fused GRU kernel, "
        "and TF 2.10's enable_op_determinism() does not cover it, so same-seed deterministic GPU "
        "runs still diverge at epoch 0 (measured 9.5906/9.7052/9.6122) through the fused kernel's "
        "backward-pass reduction order. unroll=True runs the identical GRU cell as a Python-level "
        "loop, which only uses ops enable_op_determinism() already covers, and gave bit-for-bit "
        "identical val_loss (9.57204818725586) across three processes. False (default) is today's "
        "cuDNN path, unchanged speed and numbers (golden run). The CPU step cost of True is within noise (see "
        "runs/experiments/nt114_cpu_check/); the GPU cost is the experimenter's measurement. It is for pre-registered comparison "
        "studies (D-025) that need genuine GPU reproducibility, not ordinary training.", unit="flag")
    STRICT_LOSS_MASKS: bool = _f(
        False, "stability",
        "turn off every non-finite mask in losses/functions.py (about 46 sites, including the "
        "total itself and pnl_utility's own extra total, not only the ones that feed `total` "
        "directly): a non-finite value anywhere then makes the total non-finite, so train_step's "
        "finite-gradient guard (custom_model.py) sees it and counts the step, instead of the term "
        "being silently zeroed (D-026, NT-036). False (default) is today's behaviour, bit-for-bit "
        "(scripts/golden_run.py verify). True is for the CI stability tests and any run that "
        "wants a loud failure instead of a silent zero.", unit="flag")
    LOSS_SAFE_STD: bool = _f(
        False, "stability",
        "guard every batch std inside the loss (vacuum_bandwidth_loss, hyper_decoherence_"
        "coupling_loss, information_flow_entropy_loss, vol_loss) with sqrt(variance + 1e-12) "
        "instead of tf.math.reduce_std's unguarded sqrt(variance) (NT-096, D-045, A_losses.md "
        "section 3). tf.math.reduce_std differentiates sqrt at the raw variance: d/dvar "
        "sqrt(var) = 1/(2*sqrt(var)) is infinite at var = 0, so a batch-constant head gives an "
        "infinite (NaN after the division) gradient. Confirmed by direct probe: only vol_loss "
        "(a plain function of std, abs(pred_std - actual_std)) produces an observable NaN "
        "gradient at the exact degenerate point; hyper_decoherence_coupling_loss and "
        "information_flow_entropy_loss are quotients ((a-mean(a))/std(a)) whose numerator is "
        "also exactly 0 there, which cancels the NaN algebraically, and vacuum_bandwidth_loss's "
        "relu(cross_std - lambda_vac) has zero local gradient away from its kink - but all three "
        "still have an UNBOUNDED (though finite) gradient arbitrarily close to that point, which "
        "this guard also bounds. False (default) is today's behaviour, bit-for-bit "
        "(scripts/golden_run.py verify): chosen at trace time in Python, not a tf.cond, because "
        "wrapping these call sites even in a structurally inert tf.cond was found to measurably "
        "change a real run's trajectory (the same CPU floating-point reduction-order sensitivity "
        "documented for STRICT_LOSS_MASKS/NT-037's guard sites). True adopts the guard; the "
        "golden run then diverges from the False baseline starting at the first affected "
        "gradient (confirmed: identical divergence whether the added epsilon is 1e-12 or 0.0, "
        "i.e. the cause is the extra graph node, not the guard's value) - a later study (batched "
        "with NT-099) may adopt True as the default once judged under D-025.", unit="flag")
    COHERENCE_MAGNITUDE_ONLY: bool = _f(
        False, "stability",
        "coherence_penalty keeps only the magnitude-ordering sub-term (NT-096 repair round 2, "
        "D-045), dropping dir_disagree_loss and target_smoothness_loss. Both are zero-gradient "
        "everywhere (dir_disagree_loss compares tf.sign(price_h*) with tf.equal, both "
        "non-differentiable; target_smoothness_loss reads only the labels' tf.sign), so dropping "
        "them changes no gradient - but dir_disagree_loss's VALUE is NOT a per-batch constant: "
        "it depends on the price heads' sign agreement and moves as the weights train (QA of "
        "repair round 1: its own val_loss contribution moved from 0.2197 to 0.1793 between the "
        "golden run's two epochs, against a real 20-epoch run's near-best-epoch val_loss gaps of "
        "about 0.06), so it can change the served epoch (D-011), EarlyStopping and "
        "ReduceLROnPlateau on a real run. target_smoothness_loss alone IS a true per-batch "
        "constant (labels only). False (default) is today's exact three-term graph, bit-for-bit "
        "(scripts/golden_run.py verify): chosen at trace time in Python, not a tf.cond (same "
        "reasoning as LOSS_SAFE_STD). True computes only magnitude_loss, still divided by 3.0 "
        "(the old three-term average's weight on it, so this path's own gradient is also "
        "unchanged from the three-term form - tests/test_custom_loss.py::"
        "test_coherence_dead_parts_removal_does_not_change_any_gradient compares both settings); "
        "the dropped terms' mask counters (MASK_TERM_NAMES is static either way) simply read 0 "
        "instead of being removed. A later study (batched with NT-099) may adopt True as the "
        "default once judged under D-025.", unit="flag")
    PROBE_GRADIENTS: bool = _f(
        False, "stability",
        "per-loss-term gradient probe (NT-037; on the CPU about 1.7-2x a probe-off run of the tiny "
        "cell, NT-340, not D-026's unmeasured 'about 10%'): every PROBE_EVERY training "
        "steps, one Jacobian of the stacked terms on a persistent tape (training=False, so it never perturbs "
        "dropout/noise) measures, per term and per variable group ('trunk', 'head', "
        "'indicator' - CustomTrainModel._probe_groups_of), its share of that group's gradient "
        "norm, its cosine with the group's total gradient, and (once per group) the mean and "
        "worst pairwise cosine conflict between any two terms; the value share is reported once, "
        "ungrouped. Logged into metrics.jsonl as probe_*. Off by default: the probe subgraph is "
        "never built when this is False (no probe_* key is written, no per-step cost).",
        unit="flag")
    PROBE_EVERY: int = _f(50, "stability",
                          "run the per-loss-term gradient probe every N training steps when "
                          "PROBE_GRADIENTS is on", unit="steps", ge=1, step=1)
    PREFLIGHT: str = _f(
        "block", "stability",
        "the training preflight (NT-325, D-074), run before the first training step: it compares the effective "
        "configuration (loss weights after calibration, learning rates, clip, optimizer settings) with the "
        "requested one, and checks that every knob (tunable field) changes the initial loss, a gradient, the "
        "weights or the first optimizer updates on a fixed tiny CPU batch, unless the field is declared inactive "
        "in this configuration with a reason. 'block' (default) stops the run before training on a violation; "
        "'warn' only logs it. 'warn' is for exploration: the run records it in preflight.json and status.json "
        "and the paired comparator refuses a verdict on it. Written to preflight.json in the run directory "
        "(docs/RUNBOOK.md 'Preflight: reading preflight.json'). A stored config without the key reads as "
        "'block': whether a preflight ran is in the run's preflight.json, not here.",
        unit="name", choices=("block", "warn"))
    MONITOR_MODE: str = _f(
        "on", "stability",
        "the training monitor's mode for this run (NT-334; the detectors of NT-327, D-074, thresholds in the frozen "
        "file MONITOR_THRESHOLDS names). 'on' (default): every detector runs and a hard alarm stops the run. "
        "'soft': every detector runs and every alarm is recorded, but none stops the run (a hard alarm is written "
        "with severity 'soft' and its detail says so); for stress studies, LR range tests and stability-harness "
        "cases. 'off': no detector runs (no monitor callback, no alarms.jsonl, no monitor.json). The mode is "
        "recorded in monitor.json and in status.json ('monitor_mode'). A stored config without the key reads as "
        "'on'.",
        unit="name", choices=("on", "soft", "off"))
    MONITOR_THRESHOLDS: str = _f(
        "v2", "stability",
        "the frozen thresholds file the training monitor reads (NT-333, D-081; a frozen file never changes, D-064). "
        "'v2' (default): configs/monitor_thresholds_v2.yaml, calibrated on 18 healthy runs of the default network "
        "since NT-323. 'v1': configs/monitor_thresholds_v1.yaml, NT-327's, calibrated on 166 healthy stored runs. "
        "'v3': configs/monitor_thresholds_v3.yaml (NT-357), v2 plus per-layout thresholds for the two overfitting "
        "detectors (the reference and the Binance timed layout; any other layout keeps v2's values). "
        "Otherwise the path of another frozen .yaml file (a new version is a new file, named by the study that uses "
        "it), read as given when that file exists, else relative to the project root; a missing file is refused "
        "(a stored config that names one loads with a warning and the path kept as text, NT-366). "
        "v1, v2 and v3 have the same hard alarms; v2 differs from v1 in six soft thresholds. monitor.json records the "
        "file, its sha256 and the run's layout. A stored config without the key reads as 'v1', the file every earlier "
        "run used "
        "(STORED_CONFIG_FILL). A version whose hard alarms equal v1's is not part of a cell's resume identity "
        "(NT-083): the monitor changes no trained number, and only a hard alarm stops a cell. A path is (NT-366): its "
        "file may stop a cell where another would not.",
        unit="name")

    # ------------------------------------------------------------------ direction
    FOCAL_ALPHA: float = _f(0.5, "direction", "weight of the DOWN class", unit="fraction", ge=0.0, le=1.0)
    FOCAL_GAMMA: float = _f(2.0, "direction", "focusing exponent of the focal loss (only with DIRECTION_LOSS "
                            "'focal_dice')", unit="dimensionless", ge=0.0)
    DIRECTION_SKIP: bool = _f(True, "direction",
                              "add a linear logit from trailing-return features of the window to each direction head",
                              unit="flag")
    DIRECTION_SKIP_L2: float = _f(1e-4, "direction", "L2 on the direction skip weights", unit="dimensionless",
                                  ge=0.0, tunable=True,
                                  inactive_when=[({"DIRECTION_SKIP": [False]},
                                                  "there is no direction skip to regularise")])
    DIRECTION_DEEP_ZERO_INIT: bool = _f(True, "direction",
                                        "zero-initialise the deep (tower) direction logit's Dense kernel, so each "
                                        "direction head starts exactly at the DIRECTION_SKIP linear logit "
                                        "(has no effect when DIRECTION_SKIP is off: the bias is already 0, and "
                                        "without a skip there is nothing for the deep logit to start from - the "
                                        "head keeps its usual glorot-initialised Dense(1, sigmoid)); default on since "
                                        "D-073 (off reproduces the pre-D-073 head, NT-104)", unit="flag")
    DIRECTION_SKIP_INIT: str = _f("logistic", "direction",
                                  "how the DIRECTION_SKIP kernel starts (NT-307, acc_recheck_v1 C0): 'glorot' "
                                  "(the pre-D-073 random start); 'zero' (the kernel starts at 0); 'logistic' (default since D-073) "
                                  "(before the first training step, per horizon, the skip kernel and the direction "
                                  "head bias are set to an L2 logistic regression of the training-block direction "
                                  "labels, with the loss's deadband mask, on the skip features as the head reads them; "
                                  "penalty DIRECTION_SKIP_L2 against the mean BCE; training block only). Needs "
                                  "DIRECTION_SKIP (validate refuses a non-glorot value without it)",
                                  unit="name", choices=("glorot", "zero", "logistic"), ignore_case=True)
    DIRECTION_SKIP_STANDARDIZE: bool = _f(True, "direction",
                                          "standardise the DIRECTION_SKIP features per feature with training-block "
                                          "statistics measured before the first step, frozen as non-trainable "
                                          "weights saved with weights.h5 (NT-307; the NT-305 pattern); on by default since D-073; "
                                          "off adds no layer. Needs DIRECTION_SKIP (validate refuses it without)",
                                          unit="flag")
    DIRECTION_LOSS: str = _f("bce", "direction",
                             "'bce' (proper scoring rule) or 'focal_dice' (legacy: its optimum is a constant extreme)",
                             unit="name", choices=("bce", "focal_dice"))
    DIR_DEADBAND_BPS: float = _f(5.0, "direction", "|return| below this is neutral and masked", unit="bps", ge=0.0)

    # ------------------------------------------------------------------ variance
    VAR_FLOOR: float = _f(1e-4, "variance", "variance floor (scaled units^2)", unit="scaled^2", gt=0.0, log=True)
    VAR_CAP: float = _f(1e3, "variance", "variance cap for metrics (not applied in the loss)", unit="scaled^2",
                        gt=0.0, log=True)
    DELTA_MAPE_MIN_ABS: float = _f(1.0, "variance", "min |y| ($) for the delta safe-MAPE", unit="quote", ge=0.0)
    NLL_KIND: str = _f("gaussian", "variance",
                       "the NLL term's assumed law (A_losses.md section 5): 'gaussian' (default, today's "
                       "formula, unchanged) or 'student_t' (fixed-dof Student-t, heavier tails, bounded "
                       "mean- and variance-gradients on large residuals, NT-100). The variance head always "
                       "predicts Var[Y|x] in both cases: for student_t the implied scale^2 is derived as "
                       "var * (NLL_STUDENT_DOF - 2) / NLL_STUDENT_DOF so the served variance, conformal "
                       "intervals and CRPS keep their usual meaning regardless of NLL_KIND. Chosen once at "
                       "trace time (a Python if, not tf.cond): the gaussian branch's ops are untouched.",
                       unit="name", choices=("gaussian", "student_t"))
    NLL_STUDENT_DOF: float = _f(5.0, "variance",
                                "fixed degrees of freedom of the student_t NLL (NLL_KIND), unused otherwise; "
                                "must be > 2 so Var[Y|x] = scale^2 * dof / (dof - 2) exists; larger values "
                                "approach the gaussian NLL", unit="dimensionless", gt=2.0)
    VARIANCE_CONTEXT: bool = _f(True, "variance",
                                "NT-306 (acc_recheck_v1 H2): give each horizon's variance head 7 HAR-style features of "
                                "the decision bar t, from bars up to t only (data/variance_context.py): the log trailing "
                                "mean squared log return over 15, 60, 240 and 1,440 bars, sin and cos of the UTC time "
                                "of day and a UTC weekend flag, standardised on the training block's anchors, added as "
                                "a zero-initialised, bias-free linear term to the head's pre-softplus value (the model "
                                "starts exactly as with the switch off). They travel as extra constant channels after "
                                "the INPUT_SERIES channels of the window, which only the variance heads read. Needs a "
                                "multi-series INPUT_SERIES and MODEL_NAME gru_attention; default on since D-073 (off "
                                "reproduces the pre-D-073 heads)", unit="flag")
    UNSIGNED_TARGETS: List[str] = _f([], "variance",
                                     "NT-320: the unsigned events a head predicts, will the move be big in either "
                                     "direction (core/unsigned.py): end_k1, end_k2 (|close[t+s]/close[t] - 1| beyond k "
                                     "trailing sigmas times sqrt(s), sigma the RMS of the 60 one-bar log returns ending "
                                     "at the decision bar t), path_k1, path_k2 (the high or the low of the next s bars "
                                     "beyond the same), big20 (beyond 20 bps). Each event gets one logit per horizon: "
                                     "a linear skip on the 7 VARIANCE_CONTEXT features set to the HAR logistic fitted "
                                     "on the training block, plus a zero-initialised deep logit from the horizon's "
                                     "tower, so the head starts at the logistic (models/unsigned_head.py); loss weight "
                                     "LAMBDA_UNSIGNED. Empty (the default): no head, no extra output, today's graph. "
                                     "Needs VARIANCE_CONTEXT", unit="name")

    # ------------------------------------------------------------------ paths
    MODEL_PATH: str = _f("nn_learnable_indicators_v3.weights.h5", "paths", "weights file: model_checkpoint writes "
                         "the best-validation weights here, and training loads it first when it exists (a warm start, "
                         "NT-049); a RunContext points it into the run directory", unit="path")
    SCALER_PATH: str = _f("scaler_v3.joblib", "paths", "target-scaler file (joblib) written by the data processor and "
                          "after training; an input scaler goes next to it as *_input.joblib; a RunContext points it "
                          "into the run directory", unit="path")
    ARTIFACTS_DIR: str = _f("artifacts", "paths", "where Trainer writes the serving bundle", unit="path")
    PLUGINS_DIR: Optional[str] = _f(None, "paths", "directory of plugin modules to load at startup", unit="path")

    # ------------------------------------------------------------------ registries (component selection)
    MODEL_NAME: str = _f("gru_attention", "registries", "Models registry key", unit="key")
    LOSS_NAME: str = _f("custom_loss", "registries", "Losses objective key", unit="key")
    OPTIMIZER_NAME: str = _f("adam", "registries", "Optimizers key, main network", unit="key")
    INDICATOR_OPTIMIZER_NAME: str = _f("adam", "registries", "Optimizers key, indicator logits", unit="key")
    DATA_LOADER: str = _f("csv", "registries", "DataLoaders key", unit="key")
    PREPROCESSORS: List[str] = _f(["standardize_ohlcv", "sort_dedupe", "resample_bars", "drop_missing_close"],
                                  "registries", "Preprocessors keys, applied in order", unit="key")
    WINDOW_NORMALIZER: str = _f("window_relative", "registries",
                                "input normalisation of the windows (data/scaling.py): 'window_relative' (default) is "
                                "(x - last close) / the training block's target scale; 'per_lag_standard' is the legacy "
                                "close-only per-lag z-score; 'window_sigma' (NT-107, scale-free) divides each window's "
                                "price channels by the window's own scale u (its root-mean-square one-bar close change "
                                "times sqrt(mean HORIZON_STEPS), floored at WINDOW_SIGMA_FLOOR) inside gru_attention, feeds "
                                "the standardised log of u / last close as a feature (trunk, meta_adjust, direction skip) "
                                "and multiplies the price heads by u and the variance heads by u^2, so the targets, the "
                                "losses and the served dollar predictions keep today's units; needs a multi-series "
                                "INPUT_SERIES and MODEL_NAME gru_attention", unit="name", choices=_WINDOW_NORMALIZERS)
    WINDOW_SIGMA_FLOOR: float = _f(0.05, "registries",
                                   "WINDOW_NORMALIZER 'window_sigma' only (NT-107): the floor of a window's scale u, in "
                                   "target-scaler units (a fraction of the training block's pooled target std); a flat "
                                   "or near-flat window is divided by this instead of by about 0, and its heads are "
                                   "rescaled by it; ignored by the other normalisers", unit="scaled", gt=0.0, log=True)
    LAYERS: Dict[str, str] = _f({"indicators": "learnable_indicators", "positional_encoding": "positional_encoding",
                                 "vacuum_noise": "vacuum_saturation_noise", "energy_gate": "energy_gate"},
                                "registries", "Layers keys by role in the architecture", unit="key")
    METRICS: List[str] = _f(["mse", "rmse", "mae", "explained_variance", "corr", "r2", "safe_mape", "smape",
                             "wape", "direction_accuracy", "direction_f1", "mcc", "brier", "ece_pos",
                             "pit_ks", "coverage"], "registries", "Metrics keys, numpy tier (evaluation)", unit="key")
    STEP_METRICS: List[str] = _f(["dir_acc", "dir_sensitivity", "dir_specificity", "dir_bal_acc", "dir_f1",
                                  "dir_mcc", "dir_brier", "dir_ece", "pred_up_rate", "true_up_rate",
                                  "mean_dir_prob"], "registries", "Metrics keys, TF tier (train/test step)", unit="key")
    CALLBACKS: List[str] = _f(["csv_logger", "early_stopping", "model_checkpoint", "tqdm_progress",
                               "params_logger", "reduce_lr_on_plateau"], "registries",
                              "Callbacks keys, in order", unit="key")
    VISUALIZATION: str = _f("plotly_interactive", "registries", "Visualizations key", unit="key")

    # ------------------------------------------------------------------ optimizers
    ADAM_BETA1: float = _f(0.9, "optimizers", "first-moment decay of adam, adamw and nadam", unit="dimensionless",
                           ge=0.0, lt=1.0, tunable=True)
    ADAM_BETA2: float = _f(0.999, "optimizers", "second-moment decay of adam, adamw and nadam",
                           unit="dimensionless", ge=0.0, lt=1.0, tunable=True)
    ADAM_EPSILON: float = _f(1e-7, "optimizers", "Keras default", unit="dimensionless", gt=0.0, log=True)
    WEIGHT_DECAY: float = _f(0.004, "optimizers", "adamw only", unit="dimensionless", ge=0.0, knob=True,
                             inactive_when=[({"OPTIMIZER_NAME": ["adam", "sgd_momentum", "rmsprop", "nadam"],
                                              "INDICATOR_OPTIMIZER_NAME": ["adam", "sgd_momentum", "rmsprop", "nadam"]},
                                             "only the adamw optimizer applies weight decay, and neither the main "
                                             "nor the indicator optimizer is adamw")])
    SGD_MOMENTUM: float = _f(0.9, "optimizers", "momentum of the sgd_momentum optimizer", unit="dimensionless",
                             ge=0.0, le=1.0)
    SGD_NESTEROV: bool = _f(True, "optimizers", "Nesterov momentum for the sgd_momentum optimizer", unit="flag")

    # ------------------------------------------------------------------ ops
    LOSS_WEIGHT_SCHEDULE: Optional[Dict[str, Any]] = _f(None, "ops",
                                                   "{'lambda_hd': {epoch: value, ...}, ...} for the lambda_schedule callback",
                                                   unit="mapping")
    ABLATE_LAMBDAS: List[str] = _f([], "ops", "LAMBDA_* names forced to 0 after calibration (ablation)", unit="key")
    SEED: int = _f(42, "ops", "global seed set by train_and_evaluate", unit="seed", ge=0, step=1)

    # ================================================================== behaviour
    def __post_init__(self):
        for name in ("EXTENDED_TREND_PERIODS", "HORIZON_STEPS", "UNSIGNED_TARGETS"):   # UNSIGNED_TARGETS: NT-320
            if isinstance(getattr(self, name), tuple):
                setattr(self, name, list(getattr(self, name)))
        self.validate()

    # --------------------------------------------------------------- metadata
    @classmethod
    def field_specs(cls) -> Dict[str, FieldSpec]:
        """Every field's :class:`FieldSpec` (group, doc, unit, range or choices, tunable, deprecated), in
        declaration order."""
        cached = _SPECS.get(cls)
        if cached is None:
            hints = typing.get_type_hints(cls)
            cached = {}
            for f in fields(cls):
                m = f.metadata
                default = f.default if f.default is not MISSING else f.default_factory()
                hint = hints[f.name]
                nullable = typing.get_origin(hint) is typing.Union and type(None) in typing.get_args(hint)
                cached[f.name] = FieldSpec(
                    name=f.name, group=m.get("group", "ops"), doc=m.get("doc", ""), unit=m.get("unit"),
                    type=str(f.type), default=default, nullable=nullable,
                    minimum=m.get("minimum"), maximum=m.get("maximum"),
                    min_inclusive=m.get("min_inclusive", True), max_inclusive=m.get("max_inclusive", True),
                    step=m.get("step"), log=m.get("log", False), choices=m.get("choices"),
                    ignore_case=m.get("ignore_case", False), tunable=m.get("tunable", False),
                    deprecated=m.get("deprecated", False), knob=m.get("knob", False),
                    inactive_when=m.get("inactive_when", ()), census_exempt=m.get("census_exempt"))
            _SPECS[cls] = cached
        return dict(cached)

    # --------------------------------------------------------------- wall-clock lengths (NT-041)
    def _resolve_wall_clock(self) -> None:
        """Set LOOKBACK, HORIZON_STEPS and EXTENDED_TREND_PERIODS (bars) from WINDOW_MINUTES,
        HORIZON_MINUTES and EXTENDED_TREND_MINUTES (wall-clock minutes) over the bar size
        RESAMPLE_MINUTES, for each one that is set. Run by every validate(), so a constructor, an
        override, a copy and a YAML load all resolve alike; a length that is not a whole number of
        bars is refused. With none set nothing changes (the bar-count fields are the setting)."""
        pairs = (("WINDOW_MINUTES", "LOOKBACK", False), ("HORIZON_MINUTES", "HORIZON_STEPS", True),
                 ("EXTENDED_TREND_MINUTES", "EXTENDED_TREND_PERIODS", True))
        from .dataset_spec import minutes_to_bars

        for minutes_name, bars_name, is_list in pairs:
            minutes = getattr(self, minutes_name)
            if minutes is None:
                continue
            bar = self.RESAMPLE_MINUTES
            if is_list:
                setattr(self, bars_name, [minutes_to_bars(m, bar, minutes_name) for m in minutes])
            else:
                setattr(self, bars_name, minutes_to_bars(minutes, bar, minutes_name))

    # --------------------------------------------------------------- validation
    def validate(self) -> None:
        """Raise :class:`InvalidConfigurationError` (a ``ValueError``) on invalid settings: the
        cross-field rules below, then every field's declared range or choices (``field_specs``)."""
        def bad(msg):
            raise InvalidConfigurationError(msg)

        self._resolve_wall_clock()
        if self.LOOKBACK <= 0:
            bad("LOOKBACK must be positive")
        if self.LOOKBACK > 1440:
            bad("LOOKBACK should not exceed 1 day for minute data")
        if self.BATCH_SIZE < 16 or self.BATCH_SIZE > 2048:
            bad("BATCH_SIZE should be between 16 and 2048")
        if self.LR <= 0 or self.LR > 1.0:
            bad("LR should be >0 and <=1.0")
        if self.EPOCHS < 1:
            bad("EPOCHS must be >=1")
        if not self.HORIZON_STEPS or any(h <= 0 for h in self.HORIZON_STEPS):
            bad("HORIZON_STEPS must be non-empty list of positive ints")
        if not self.EXTENDED_TREND_PERIODS or any(t <= 0 for t in self.EXTENDED_TREND_PERIODS):
            bad("EXTENDED_TREND_PERIODS must be non-empty list of positive ints")
        if len(self.HORIZON_STEPS) != len(self.EXTENDED_TREND_PERIODS):
            bad(f"HORIZON_STEPS ({self.HORIZON_STEPS}) length must match "
                f"EXTENDED_TREND_PERIODS ({self.EXTENDED_TREND_PERIODS}) "
                "for semantic consistency (DataProcessor CRITICAL + extended_trend_loss).")
        if len(self.HORIZON_STEPS) < 2:
            # NT-042 (D-022): any number of horizon towers from two up (core/horizons.py); the
            # pairwise physics terms and the coherence checks need at least one neighbouring pair.
            bad("HORIZON_STEPS needs at least 2 entries (the pairwise terms need a neighbouring pair)")
        if any(a >= b for a, b in zip(self.HORIZON_STEPS, self.HORIZON_STEPS[1:])):
            bad("HORIZON_STEPS should be strictly ascending (a tie makes a pairwise physics term degenerate)")
        if self.EXTENDED_TREND_PERIODS != sorted(self.EXTENDED_TREND_PERIODS):
            bad("EXTENDED_TREND_PERIODS should be ascending")
        if self.VAR_FLOOR != 1e-4:
            _log.warning("Config.VAR_FLOOR=%s (expected 1e-4). Using the provided value.", self.VAR_FLOOR)
        if self.VAR_CAP <= self.VAR_FLOOR:
            bad("VAR_CAP must be > VAR_FLOOR")
        if self.LAMBDA_VAC > 0:
            _log.warning("Config.LAMBDA_VAC > 0: vacuum_bandwidth_loss is active (default is off).")
        if self.FOLD_LAYOUT == "timed":
            from .dataset_spec import minutes_to_bars

            for name in ("TRAIN_MINUTES", "VAL_MINUTES", "CAL_MINUTES", "TEST_MINUTES"):
                minutes_to_bars(getattr(self, name), self.RESAMPLE_MINUTES, name)
            if self.FOLD_STARTS is not None:
                import pandas as _pd

                if not self.FOLD_STARTS:
                    bad("FOLD_STARTS must list at least one timestamp (or be None)")
                try:
                    starts = [_pd.Timestamp(t) for t in self.FOLD_STARTS]
                except (ValueError, TypeError) as exc:
                    bad(f"FOLD_STARTS has an unreadable timestamp: {exc}")
                if any((a.tzinfo is None) != (starts[0].tzinfo is None) for a in starts):
                    bad("FOLD_STARTS mixes timestamps with and without a timezone")
                if any(b <= a for a, b in zip(starts, starts[1:])):
                    bad("FOLD_STARTS must be strictly ascending")
        if not 0.0 < self.VAL_FRACTION < 0.5 or not 0.0 < self.CAL_FRACTION < 0.5:
            bad("VAL_FRACTION and CAL_FRACTION must be in (0, 0.5)")
        if self.N_FOLDS < 2:
            bad("N_FOLDS must be >= 2")
        if not -self.N_FOLDS <= self.FOLD_INDEX < self.N_FOLDS:
            bad(f"FOLD_INDEX must be in [-{self.N_FOLDS}, {self.N_FOLDS - 1}]")
        if self.DIR_DEADBAND_BPS < 0:
            bad("DIR_DEADBAND_BPS must be >= 0")
        if self.DIRECTION_LOSS not in ("bce", "focal_dice"):
            bad(f"DIRECTION_LOSS must be 'bce' or 'focal_dice', got {self.DIRECTION_LOSS!r}")
        if self.EPOCH_SELECT_METRIC == "proper_scores":
            self._validate_proper_scores(bad)
        if self.NLL_KIND not in ("gaussian", "student_t"):
            bad(f"NLL_KIND must be 'gaussian' or 'student_t', got {self.NLL_KIND!r}")
        if self.NLL_STUDENT_DOF <= 2.0:
            bad(f"NLL_STUDENT_DOF must be > 2 (so the Student-t variance exists), got {self.NLL_STUDENT_DOF}")
        if int(self.TRAIN_METRICS_EVERY) < 1:
            bad("TRAIN_METRICS_EVERY must be >= 1")
        if self.CONFORMAL_SCALE not in ("none", "sigma", "realized_vol", "har"):
            bad(f"CONFORMAL_SCALE must be 'none', 'sigma', 'realized_vol' or 'har', got {self.CONFORMAL_SCALE!r}")
        if self.VARIANCE_CALIBRATION not in ("none", "scale", "har"):
            bad(f"VARIANCE_CALIBRATION must be 'none', 'scale' or 'har', got {self.VARIANCE_CALIBRATION!r}")
        if self.PNL_GAMMA <= 0:
            bad("PNL_GAMMA must be > 0")
        if self.PNL_COST_BPS < 0:
            bad("PNL_COST_BPS must be >= 0")
        if self.PNL_SIGMA_SOURCE not in ("realized_vol", "model"):
            bad(f"PNL_SIGMA_SOURCE must be 'realized_vol' or 'model', got {self.PNL_SIGMA_SOURCE!r}")
        elif (self.LOSS_NAME == "pnl_utility" and self.PNL_SIGMA_SOURCE == "realized_vol"
              and self.WINDOW_NORMALIZER == "per_lag_standard"):
            # NT-090: realized_vol rebuilds the raw closes as x * pred_scale + last close, which only a window-relative
            # close channel allows; a per-lag z-score of price levels cannot be inverted from the window alone
            bad("LOSS_NAME 'pnl_utility' with PNL_SIGMA_SOURCE 'realized_vol' rebuilds the raw closes from the window "
                "(x * pred_scale + last close), which WINDOW_NORMALIZER 'per_lag_standard' (a per-lag z-score of price "
                "levels) does not allow: its sigma would be on another scale (NT-090). Use 'window_relative' or "
                "'window_sigma', or PNL_SIGMA_SOURCE 'model'")
        if str(self.EWMA_IMPL).lower() not in ("matrix", "scan"):
            bad(f"EWMA_IMPL must be 'matrix' or 'scan', got {self.EWMA_IMPL!r}")
        if str(self.MACD_PARAM).lower() not in ("independent", "ratio"):
            bad(f"MACD_PARAM must be 'independent' or 'ratio', got {self.MACD_PARAM!r}")
        if (str(self.TRUNK_INPUT_NORM).lower() != "none"
                and str(self.MODEL_NAME or "gru_attention") not in ("gru_attention", "gru_small")):
            bad(f"TRUNK_INPUT_NORM={self.TRUNK_INPUT_NORM!r} needs a recurrent trunk (MODEL_NAME gru_attention "
                f"or gru_small), got MODEL_NAME={self.MODEL_NAME!r}")
        if str(self.DIRECTION_SKIP_INIT).lower() not in ("glorot", "zero", "logistic"):
            bad(f"DIRECTION_SKIP_INIT must be 'glorot', 'zero' or 'logistic', got {self.DIRECTION_SKIP_INIT!r}")
        elif not self.DIRECTION_SKIP and (str(self.DIRECTION_SKIP_INIT).lower() != "glorot"
                                          or self.DIRECTION_SKIP_STANDARDIZE):
            bad(f"DIRECTION_SKIP_INIT={self.DIRECTION_SKIP_INIT!r} / DIRECTION_SKIP_STANDARDIZE="
                f"{self.DIRECTION_SKIP_STANDARDIZE!r} need DIRECTION_SKIP on (NT-307)")
        elif str(self.DIRECTION_SKIP_INIT).lower() == "logistic" and not self.DIRECTION_DEEP_ZERO_INIT:
            # NT-322: with a random deep kernel the head does not start at the fit (qa-deep on NT-307: |initial
            # P(up) - fitted P(up)| up to 0.51 on the reference data), so the fitted start would be wasted
            bad(f"DIRECTION_SKIP_INIT={self.DIRECTION_SKIP_INIT!r} needs DIRECTION_DEEP_ZERO_INIT on (NT-322): with a "
                "glorot deep direction kernel the head does not start at the fitted P(up); with "
                "DIRECTION_DEEP_ZERO_INIT off use 'glorot' or 'zero'")
        canonical = ("open", "high", "low", "close", "volume")
        series = list(self.INPUT_SERIES or [])
        if "close" not in series:
            bad(f"INPUT_SERIES must include 'close', got {series}")
        if [s for s in canonical if s in series] != series or len(set(series)) != len(series):
            bad(f"INPUT_SERIES must be a subsequence of {list(canonical)} without repeats, got {series}")
        if self.VARIANCE_CONTEXT:
            # NT-306: the context rides as extra channels of the 3-D window, built into gru_attention only
            if len(series) < 2:
                bad("VARIANCE_CONTEXT needs a multi-series INPUT_SERIES (its features ride as extra channels "
                    f"of the [B, LOOKBACK, C] window), got {series}")
            if self.MODEL_NAME != "gru_attention":
                bad(f"VARIANCE_CONTEXT is built into MODEL_NAME 'gru_attention' only, got {self.MODEL_NAME!r}")
        for problem in _unsigned_config_problems(self):   # NT-320: UNSIGNED_TARGETS (core/unsigned.py)
            bad(problem)
        if self.WINDOW_NORMALIZER == "window_sigma":
            # NT-107: the sigma feature rides as an extra channel of the 3-D window; the per-window division and the
            # output rescale are built into gru_attention only
            if len(series) < 2:
                bad("WINDOW_NORMALIZER 'window_sigma' needs a multi-series INPUT_SERIES (its sigma feature rides as an "
                    f"extra channel of the [B, LOOKBACK, C] window), got {series}")
            if self.LOOKBACK < 2:
                bad(f"WINDOW_NORMALIZER 'window_sigma' needs LOOKBACK >= 2 (a window's scale is its one-bar close "
                    f"changes), got {self.LOOKBACK}")
            if self.MODEL_NAME != "gru_attention":
                bad(f"WINDOW_NORMALIZER 'window_sigma' is built into MODEL_NAME 'gru_attention' only, got "
                    f"{self.MODEL_NAME!r}")
        if not (1 < self.MOMENTUM_CLIP_MIN < self.momentum_clip_max):
            bad("need 1 < MOMENTUM_CLIP_MIN < MOMENTUM_CLIP_MAX (a period of 1 or less saturates the logit)")
        if not self.RHO_MAX < 1.0:  # a closed [0, 1] field range keeps the sweep metadata finite; 1 is refused here
            bad(f"RHO_MAX must be < 1 (the IFE hinge never fires at 1), got {self.RHO_MAX}")
        if self.CALIB_LAMBDA_MIN > self.CALIB_LAMBDA_MAX:
            bad(f"CALIB_LAMBDA_MIN ({self.CALIB_LAMBDA_MIN}) must be <= CALIB_LAMBDA_MAX ({self.CALIB_LAMBDA_MAX})")
        self._validate_indicator_periods(bad)
        self._validate_loss_weight_schedule(bad)
        missing_roles = [r for r in _LAYER_ROLES if r not in (self.LAYERS or {})]
        if missing_roles:
            bad(f"LAYERS must name every architecture role; missing {missing_roles} "
                f"(roles: {list(_LAYER_ROLES)})")
        negative = [k for k, v in self.lambda_weights().items() if v < 0]
        if negative:
            bad(f"loss weights must be >= 0: {negative}")
        unknown_ablate = [n for n in self.ABLATE_LAMBDAS if n not in self.lambda_weights()]
        if unknown_ablate:
            bad(f"ABLATE_LAMBDAS names unknown LAMBDA_* fields: {unknown_ablate}")
        self._validate_monitor_thresholds(bad)
        # The declared range or choices of every field (FieldSpec), after the rules above so their
        # established messages still win where both apply.
        problems = [msg for spec in self.field_specs().values()
                    if (msg := spec.check(getattr(self, spec.name))) is not None]
        if problems:
            bad("; ".join(problems))
        # Deprecated fields have no effect on the objective or the training path (NT-028, D-029):
        # a config that still sets one away from its default is warned, not refused, so old
        # configs keep loading.
        for spec in self.field_specs().values():
            if spec.deprecated and getattr(self, spec.name) != spec.default:
                warnings.warn(
                    f"Config.{spec.name} is deprecated and has no effect (default {spec.default!r})",
                    DeprecationWarning, stacklevel=2)
        from neural_trade.core.guard import check_config
        check_config(self)   # NT-038: failing regions (refused) and the GPU-memory warning

    def _validate_monitor_thresholds(self, bad) -> None:
        """``MONITOR_THRESHOLDS`` (NT-333) is a version of :data:`MONITOR_THRESHOLDS_FILES` or the path of an existing
        ``.yaml`` file (:func:`monitor_thresholds_file`), so a typo is refused before any training, not when the
        monitor is built. The one exception is a path a stored config named whose file is gone
        (:data:`_STORED_MISSING_THRESHOLDS`, NT-366): it is kept as text, and building a monitor from it still fails.
        Plain Python: the config layer does not import the training package."""
        value = self.MONITOR_THRESHOLDS
        names = ", ".join(repr(v) for v in MONITOR_THRESHOLDS_FILES)
        if not isinstance(value, str) or not value or value != value.strip():
            bad(f"MONITOR_THRESHOLDS must be {names} or the path of a thresholds .yaml file, got {value!r}")
        if value in MONITOR_THRESHOLDS_FILES:
            return
        if Path(value).suffix.lower() not in (".yaml", ".yml"):
            bad(f"MONITOR_THRESHOLDS={value!r} is neither a version ({names}) nor the path of a .yaml file")
        path = monitor_thresholds_file(value)
        if not path.is_file() and value not in _STORED_MISSING_THRESHOLDS:
            bad(f"MONITOR_THRESHOLDS={value!r}: no such file ({path}); a relative path is read from the working "
                "directory, else from the project root")

    def _validate_indicator_periods(self, bad) -> None:
        """Every configured starting period must be at least MOMENTUM_CLIP_MIN (refused) and at most the
        resolved ceiling (warned: the clip would move it on the first step) and a MACD's fast period is below its slow
        one. Plain Python on the raw fields: the config layer does not import the indicators package."""
        lo, hi = self.MOMENTUM_CLIP_MIN, self.momentum_clip_max
        groups = {"MA_SPANS": self.MA_SPANS, "MACD_SETTINGS": self.MACD_SETTINGS,
                  "RSI_PERIODS": self.RSI_PERIODS, "BB_PERIODS": self.BB_PERIODS}
        for fam, insts in (self.INDICATOR_FAMILIES or {}).items():
            groups[f"INDICATOR_FAMILIES[{fam!r}]"] = insts
        for where, insts in groups.items():
            for inst in insts or []:
                items = inst.items() if isinstance(inst, dict) else [("", inst)]
                for param, value in items:
                    if param == "ratio" or isinstance(value, bool) or not isinstance(value, numbers.Real):
                        continue  # a MACD 'ratio' is a fraction, not a period
                    label = f"{where}: period {param + '=' if param else ''}{value}"
                    if value < lo:
                        bad(f"{label} lies below MOMENTUM_CLIP_MIN={lo}")
                    if value > hi:
                        # Not refused: small-LOOKBACK test and screen configs keep the default periods and
                        # explicit small ceilings are built on purpose (tests); the clip moves the period
                        # (NT-141, reported to the lead).
                        _log.warning("Config: %s lies above the period ceiling %s; the clip will move it",
                                     label, hi)
                if isinstance(inst, dict) and "fast" in inst and "slow" in inst and inst["fast"] >= inst["slow"]:
                    bad(f"{where}: MACD fast ({inst['fast']}) must be below slow ({inst['slow']})")

    def _validate_proper_scores(self, bad) -> None:
        """``EPOCH_SELECT_METRIC: proper_scores`` (NT-103) selects on val_dir_loss and val_crps_loss: refuse every
        setting under which one of them is not a proper score or is not computed. Both are computed on every
        validation step whatever their weights (losses.functions.custom_loss returns the per-horizon direction loss
        and CRPS before LAMBDA_DIR, LAMBDA_DIR_OUTER and LAMBDA_CRPS multiply them), so a zero weight is no such
        setting; the run-time cases (an unusable first epoch, a masked validation step) are the callback's
        (training.callbacks.ProperScores)."""
        if self.DIRECTION_LOSS != "bce":
            bad(f"EPOCH_SELECT_METRIC 'proper_scores' needs DIRECTION_LOSS 'bce', got {self.DIRECTION_LOSS!r}: "
                "val_dir_loss is then the focal + dice loss, which is not a proper scoring rule (its optimum is a "
                "constant extreme, D-006)")
        if self.LOSS_NAME not in PROPER_SCORE_OBJECTIVES:
            bad(f"EPOCH_SELECT_METRIC 'proper_scores' needs LOSS_NAME {' or '.join(PROPER_SCORE_OBJECTIVES)}, got "
                f"{self.LOSS_NAME!r}: only those objectives are known to compute the direction BCE and the CRPS that "
                "val_dir_loss and val_crps_loss log")

    def _validate_loss_weight_schedule(self, bad) -> None:
        """LOSS_WEIGHT_SCHEDULE: ``{'lambda_<k>': {epoch: value}}`` with k a schedulable loss weight and
        integer epochs; the callback assigns by name, so an unknown name must never get through."""
        for name, steps in (self.LOSS_WEIGHT_SCHEDULE or {}).items():
            if not (isinstance(name, str) and name.startswith("lambda_")
                    and name[len("lambda_"):] in _SCHEDULABLE_LAMBDA_KEYS):
                bad(f"LOSS_WEIGHT_SCHEDULE: unknown loss weight {name!r}; known: "
                    f"{['lambda_' + k for k in _SCHEDULABLE_LAMBDA_KEYS]}")
            if not isinstance(steps, dict) or not steps:
                bad(f"LOSS_WEIGHT_SCHEDULE[{name!r}] must be a non-empty {{epoch: value}} mapping")
            for epoch, value in steps.items():
                try:
                    ok = float(epoch).is_integer() and float(epoch) >= 0 and not isinstance(epoch, bool)
                    float(value)
                except (TypeError, ValueError):
                    ok = False
                if not ok:
                    bad(f"LOSS_WEIGHT_SCHEDULE[{name!r}]: epoch {epoch!r} must be a non-negative integer "
                        f"and the value {value!r} a number")

    # --------------------------------------------------------------- derived
    @property
    def momentum_clip_max(self) -> float:
        """The learned-period ceiling, resolved at use: MOMENTUM_CLIP_MAX, or LOOKBACK when it is
        None, so it follows LOOKBACK on every override / copy / yaml path (NT-125; no extra key, D-032)."""
        return float(self.MOMENTUM_CLIP_MAX if self.MOMENTUM_CLIP_MAX is not None else self.LOOKBACK)

    @property
    def effective_var_floor(self) -> float:
        return self.VAR_FLOOR

    def input_series(self) -> Tuple[str, ...]:
        """The bar series of each input window (NT-047); ``('close',)`` = the legacy 2-D input."""
        return tuple(self.INPUT_SERIES or ["close"])

    def variance_context_size(self) -> int:
        """The number of variance-context channels appended to each input window (NT-306): 0 when
        ``VARIANCE_CONTEXT`` is off."""
        return len(VARIANCE_CONTEXT_FEATURES) if self.VARIANCE_CONTEXT else 0

    def close_channel(self) -> int:
        """Index of the close channel inside a multi-series input window."""
        return self.input_series().index("close")

    def lambda_weights(self) -> Dict[str, float]:
        """Every ``LAMBDA_*`` loss weight (the thresholds LAMBDA_VAC / RHO_MAX included as-is)."""
        return {f.name: float(getattr(self, f.name)) for f in fields(self)
                if f.name.startswith("LAMBDA_")}

    # --------------------------------------------------------------- updates
    @classmethod
    def field_names(cls) -> List[str]:
        return [f.name for f in fields(cls)]

    def override(self, **changes) -> "Config":
        """Apply ``changes`` in place (unknown names are an error), re-validate, return self."""
        names = set(self.field_names())
        unknown = [k for k in changes if k not in names]
        if unknown:
            hints = {k: difflib.get_close_matches(k, names, n=3) for k in unknown}
            raise InvalidConfigurationError(
                "unknown Config field(s): " + "; ".join(
                    f"{k}" + (f" (did you mean {', '.join(v)}?)" if v else "") for k, v in hints.items()))
        hints = typing.get_type_hints(type(self))
        before = {k: getattr(self, k) for k in _DATA_END_FIELDS}
        for k, v in changes.items():
            setattr(self, k, _coerce(v, hints[k], k))
        if any(getattr(self, k) != before[k] for k in _DATA_END_FIELDS):
            # NT-091: a stored record moved to another end of data is a new run's choice, so today's protected-span
            # rule applies to it (data.processor.apply_data_end refuses instead of warning)
            self._stored_record = False
        self.validate()
        return self

    def copy(self, **changes) -> "Config":
        """A deep copy, optionally overridden. A copy of a stored record stays one (NT-091, ``from_stored_dict``),
        unless it changes ``DATA_END`` or ``DATA_END_PROTECTED_DAYS`` (:meth:`override`)."""
        new = type(self).from_dict(self.to_dict())
        if getattr(self, "_stored_record", False):
            new._stored_record = True
        return new.override(**changes)

    # --------------------------------------------------------------- serialisation
    def to_dict(self) -> Dict[str, Any]:
        return {f.name: _copy(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any], *, strict: bool = True) -> "Config":
        names = set(cls.field_names())
        unknown = [k for k in data if k not in names]
        if unknown and strict:
            hints = {k: difflib.get_close_matches(k, names, n=3) for k in unknown}
            raise InvalidConfigurationError(f"unknown Config field(s) {unknown}; suggestions: {hints}")
        hints = typing.get_type_hints(cls)
        kwargs = {k: _coerce(v, hints[k], k) for k, v in data.items() if k in names}
        return cls(**kwargs)

    @classmethod
    def from_stored_dict(cls, data: Dict[str, Any], *, strict: bool = True) -> "Config":
        """A Config read back from a run directory or a serving bundle (not a user-authored file).

        A key the stored file does not record is filled with its value before its default first changed
        (:data:`STORED_CONFIG_FILL`), not with today's default: the file was written by a version that did not
        have the key, so the run was trained as if it had that old value. New runs and bundles write every key
        (``to_yaml``), so the fill never applies to them. ``Config()``, ``configs/*.yaml``, a scenario's
        ``base_config`` and CLI configs keep today's defaults."""
        filled = dict(STORED_CONFIG_FILL)
        filled.update(data)
        _note_stored_missing_thresholds(filled.get("MONITOR_THRESHOLDS"))
        cfg = cls.from_dict(filled, strict=strict)
        # NT-091: a stored record is read as it was trained; a validation rule added since (the protected end of the
        # data, data.processor.apply_data_end) warns about it instead of refusing it. Not a field: no identity,
        # hash or file sees it; copy() keeps it.
        cfg._stored_record = True
        return cfg

    @classmethod
    def from_stored_yaml(cls, path) -> "Config":
        """:meth:`from_stored_dict` of a ``config.yaml`` file (see there)."""
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise InvalidConfigurationError(f"{path}: expected a mapping of Config fields")
        return cls.from_stored_dict(data)

    def to_yaml(self, path=None) -> str:
        """Flat YAML (keys = field names), ordered and commented by group."""
        import yaml

        by_group: Dict[str, list] = {g: [] for g in GROUPS}
        for f in fields(self):
            by_group.setdefault(f.metadata.get("group", "ops"), []).append(f)
        out = ["# neural_trade Config - flat keys; see neural_trade/core/config.py for every field"]
        for group, fs in by_group.items():
            if not fs:
                continue
            out.append(f"\n# ---- {group}")
            for f in fs:
                dumped = yaml.safe_dump({f.name: getattr(self, f.name)}, default_flow_style=True,
                                        sort_keys=False, width=10_000).strip()
                if dumped.startswith("{") and dumped.endswith("}"):
                    dumped = dumped[1:-1]
                doc = f.metadata.get("doc")
                out.append(dumped + (f"  # {doc}" if doc else ""))
        text = "\n".join(out) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_yaml(cls, path) -> "Config":
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise InvalidConfigurationError(f"{path}: expected a mapping of Config fields")
        return cls.from_dict(data)


_SPECS: Dict[type, Dict[str, FieldSpec]] = {}


def metadata_problems(cls=Config) -> List[str]:
    """What is missing or inconsistent in a Config class's field metadata (empty = complete):
    a field without a doc or a unit from ``UNITS``, a default outside its own range or choices, a
    log hint without a positive lower bound, or a field that is both tunable and deprecated."""
    problems = []
    for spec in cls.field_specs().values():
        if not str(spec.doc).strip():
            problems.append(f"{spec.name}: no doc")
        if spec.unit not in UNITS:
            problems.append(f"{spec.name}: unit {spec.unit!r} is not in UNITS")
        msg = spec.check(spec.default)
        if msg is not None:
            problems.append(f"{spec.name}: default {msg}")
        if spec.log and (spec.minimum is None or spec.minimum < 0 or (spec.minimum == 0 and spec.min_inclusive)):
            problems.append(f"{spec.name}: a log-scale hint needs a positive lower bound")
        if spec.tunable and spec.deprecated:
            problems.append(f"{spec.name}: tunable and deprecated")
    return problems


def _coerce(value, hint, name):
    """Coerce YAML/CLI values to the annotated type (PyYAML reads '1e-3' as a string)."""
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin is typing.Union and type(None) in args:  # Optional[X]
        if value is None or (isinstance(value, str) and value.strip().lower() in ("none", "null", "")):
            return None
        hint = next(a for a in args if a is not type(None))
        origin, args = typing.get_origin(hint), typing.get_args(hint)
    try:
        if hint is bool:
            if isinstance(value, str):
                v = value.strip().lower()
                if v in ("true", "1", "yes", "on"):
                    return True
                if v in ("false", "0", "no", "off"):
                    return False
                raise ValueError(value)
            return bool(value)
        if hint is int:
            if isinstance(value, float) and not value.is_integer():
                raise ValueError(value)
            if isinstance(value, str):
                f = float(value)
                if not f.is_integer():
                    raise ValueError(value)
                return int(f)
            return int(value)
        if hint is float:
            return float(value)
        if hint is str:
            if value is None:
                raise ValueError(value)  # not Optional: None must not become the string 'None'
            return str(value)
        if origin in (list, List):
            if isinstance(value, str):
                import yaml
                value = yaml.safe_load(value)
            if isinstance(value, tuple):
                value = list(value)
            if not isinstance(value, list):
                raise ValueError(value)
            inner = args[0] if args else Any
            return [_coerce(v, inner, name) if inner in (int, float, str, bool) else v for v in value]
        if origin in (dict, Dict):
            if isinstance(value, str):
                import yaml
                value = yaml.safe_load(value)
            if not isinstance(value, dict):
                raise ValueError(value)
            return dict(value)
    except (TypeError, ValueError) as exc:
        raise InvalidConfigurationError(f"Config.{name}: cannot interpret {value!r} as {hint}") from exc
    return value


__all__ = ["Config", "FieldSpec", "Lacks", "GROUPS", "UNITS", "metadata_problems"]
