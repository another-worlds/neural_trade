"""Scenario and sweep specs of the experiment engine (NT-026).

A scenario says what to train and how to score it, in one YAML file (``configs/scenarios/``):

    schema_version: 1
    name: reference_default          # the run store subtree: <store>/scenarios/<name>/
    description: one line for the reader
    base_config: ../default.yaml     # a flat Config YAML, relative to this file (absent: Config())
    overrides: {EPOCHS: 20}          # Config fields applied to every variant
    variants:                        # named Config override sets (absent: one variant "default")
      default: {}
      no_physics: {LAMBDA_HD: 0.0}
    sweep:                           # optional grid over Config fields, crossed with every variant
      mode: grid
      axes: {LR: [0.001, 0.0003]}
    folds: [-3, -2, -1]              # FOLD_INDEX values; the latest usable fold is the test fold
    seeds: [0, 1, 2]
    strategy: {name: calibrated_quantile, params: {}}   # Strategies registry; knobs fit on cal
    backtest: {random_seeds: 100}    # BacktestConfig fields; the costs default to 0 per side (D-044)
    run: {calibrate: true, save_artifacts: false, indicator_report: false, train: true}
    ensemble: true                   # optional (NT-315): also score each configuration x fold's seeds as one
                                     # ensemble; or {seeds: [0, 1, 2], configurations: [default]}
    # the options for pre-registered studies, each off by default (below):
    seeds_by_fold: {-3: [0], -2: [1], -1: [2]}           # NT-437 (3): in place of seeds:
    lambda_calibration: {mode: once, fold: -4, seed: 0}  # NT-063 (1)
    # run: {cap_extension: true}                         # NT-063 (3)

A **configuration** is one variant at one grid point; a **cell** is one (configuration, fold,
seed), trained into its own run directory. Everything is checked before anything runs:
unknown keys at any level are refused, and :meth:`Scenario.validate` builds every cell's Config
(``Config.override``: unknown fields and invalid values raise). The Config fields the engine
sets itself (FOLD_INDEX and SEED from ``folds`` / ``seeds``; MODEL_PATH, SCALER_PATH and
ARTIFACTS_DIR from the run directory) are refused in overrides, variants and axes.

Hashes (the run store's resume keys): ``config_hash(config)`` of a cell's Config values that are
NOT at their class default (NT-083: a Config field added later, left at its default, does not
change any existing cell's identity; overriding it away from default does); ``settings_hash`` of
what else changes a cell's numbers (strategy, backtest, the calibration pass); ``spec_hash`` of
the whole normalised spec, recorded with every run. Because a cell's meta.json records the
``config_hash`` computed by whatever engine version wrote it, resuming or rescoring a cell never
trusts that recorded value: :func:`config_hash_of_dir` recomputes it from the cell's own
``config.yaml`` (which ``Config.from_stored_yaml`` reads with today's field set, filling in a field that
did not exist back then at its current default, or at its old value for the keys in ``STORED_CONFIG_FILL``), so it is directly comparable with a freshly
computed identity from the current spec.

**Stored cells that no longer match (NT-172).** Measured on every stored scenario (2026-12-23,
``runs/impl_logs/nt-172/``): every field in which a stored cell's identity differs from its spec cell's is a real
difference of configuration, never an artefact of the identity: the six defaults of D-073 (the values before the
change are ``core.config.STORED_CONFIG_FILL``; new runs write every key, so their config.yaml carries the old value
explicitly), ``LAMBDA_SOFT_ECE`` and ``LAMBDA_VOL`` (D-057), ``INDICATOR_FAMILIES`` (D-047), ``PNL_COST_BPS`` (D-044),
``MOMENTUM_CLIP_MAX`` 60 at LOOKBACK 240 (NT-125), and ``BATCH_SIZE`` where a spec was edited after an
out-of-memory attempt. None is normalised: such a cell is another configuration and stays apart. Instead every
reader says why: :func:`identity_difference` and :func:`describe_identity_difference` name the fields with the run's
and the spec's value (the runner's plan, ``PlannedCell.stale``; the rescore's skip reasons).

**Seed ensembles (NT-315).** ``ensemble:`` (``true``, or a mapping of ``seeds`` (default: every seed, at least
two) and ``configurations`` (default: all)) also scores, beside the cells, each configuration x fold's single-seed
cells as one ensemble forecaster, from their stored predictions (experiments.ensemble: no training, CPU only). It is
scoring-side like ``leaderboard:``: not in to_dict(), spec_hash or settings(), so it changes no cell, hash or run id,
and a finished scenario can add it.

**Options for pre-registered studies (NT-063, NT-324, NT-437 (3)).** Each is off by default; a spec without it keeps
every cell, hash and run id (to_dict() and settings() name an option only when it is set). The runner trains the
cells fold-major with the arms in ABBA order inside a fold (NT-324, runner.run_order; no option).

* ``seeds_by_fold: {fold: [seeds]}`` gives each fold its own seeds, the same for every configuration (D-090), in place
  of ``seeds:``; it must name exactly the ``folds``. In the spec hash; the cells' Configs carry their SEED as always.
* ``lambda_calibration: {mode: once, fold: F, seed: S}``: the loss weights are measured once by the trainer's own
  calibration pass on the shared configuration (:meth:`Scenario.measurement_config`: ``base_config`` and
  ``overrides`` at fold F, a dev fold, and seed S) and frozen into every cell (experiments.runner). Needs
  ``run.calibrate`` and ``run.train``; in the settings hash, so a frozen-weights cell is never a self-calibrated
  cell's result. A ``LAMBDA_*`` a variant sets stays the variant's.
* ``EPOCHS`` and ``EARLY`` per arm: Config fields, set in a variant like any other. Early stopping is off for an arm
  that sets ``EARLY`` to at least its ``EPOCHS`` (:func:`early_stopping_of`): every epoch trains and the
  best-validation epoch is served (D-011). A ``CALLBACKS`` list without ``early_stopping`` serves the last epoch.
* ``run: {cap_extension: true}``: a cell that ends at its ``EPOCHS`` cap without early stopping trains once more
  at 2 x ``EPOCHS`` (experiments.runner); in the settings hash.

Extension points (the schema version rises when a key changes meaning): NT-030 adds the optional
``search:`` block (the space `neural-trade sweep` searches; experiments/sweep.py), NT-031 guard-rail
thresholds, NT-038 harness cases.

**Rule-only scenarios (NT-033).** ``run: {train: false}`` trains no network: each cell scores a
price-only strategy (``Strategy.price_only``: the classic TA rules ``ta_ma_cross``, ``ta_rsi``,
``ta_bollinger`` and the baselines) on the same fold layout, the same out-of-sample block, the same
backtest and costs as a trained cell (``experiments.scorer.score_strategy_only``). Such a rule has no
randomness, so the seeds change nothing and a rule-only spec lists one seed. The frozen-period twin
is an ordinary training scenario with ``FREEZE_INDICATOR_PERIODS: true`` in a variant.
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from neural_trade.core.config import Config
from neural_trade.core.exceptions import InvalidConfigurationError

SCHEMA_VERSION = 1
TOP_KEYS = ("schema_version", "name", "description", "base_config", "overrides", "variants", "sweep", "folds",
            "seeds", "strategy", "backtest", "run", "search", "leaderboard", "ensemble", "seeds_by_fold",
            "lambda_calibration")
SWEEP_KEYS = ("mode", "axes")
SWEEP_MODES = ("grid",)                     # NT-030 adds "quick" and "optuna"
STRATEGY_KEYS = ("name", "params")
RUN_KEYS = ("calibrate", "save_artifacts", "indicator_report", "train", "cap_extension")
#: ``lambda_calibration:`` (NT-063 (1)): the loss weights are measured once, on one named dev fold and seed, and
#: frozen into every cell
LAMBDA_CALIBRATION_KEYS = ("mode", "fold", "seed")
LAMBDA_CALIBRATION_MODES = ("once",)
#: The loss weights the calibration pass sets (training.lambda_calibration's ``lambda_*`` result keys) and the
#: Config fields that set them in a run without the pass (training.custom_model.CustomTrainModel); the three outer
#: multipliers only when ``CALIB_OUTER`` rescales them too.
LOSS_WEIGHT_FIELDS = {
    "lambda_short": "LAMBDA_SHORT", "lambda_point": "LAMBDA_POINT", "lambda_long": "LAMBDA_LONG",
    "lambda_extended_trend": "LAMBDA_EXTENDED_TREND", "lambda_dir": "LAMBDA_DIR", "lambda_var": "LAMBDA_VAR",
    "lambda_vol": "LAMBDA_VOL", "lambda_crps": "LAMBDA_CRPS", "lambda_soft_ece": "LAMBDA_SOFT_ECE",
    "lambda_t_perp": "LAMBDA_T_PERP", "lambda_casimir": "LAMBDA_CASIMIR", "lambda_hd": "LAMBDA_HD",
    "lambda_ife": "LAMBDA_IFE", "lambda_trend_outer": "LAMBDA_TREND_OUTER", "lambda_dir_outer": "LAMBDA_DIR_OUTER",
    "lambda_nll_outer": "LAMBDA_NLL_OUTER"}
# NT-031: the leaderboard's guard-rail thresholds. Scoring-side, so they are NOT in to_dict(), spec_hash
# or settings(): changing them never changes a run's identity, only which rows the leaderboard disqualifies.
LEADERBOARD_KEYS = ("max_drawdown", "min_trades", "random_null_percentile", "beat_buy_and_hold",
                    "beat_random_null")
# NT-315: the seed-ensemble option. Scoring-side like the leaderboard block: NOT in to_dict(), spec_hash or settings().
ENSEMBLE_KEYS = ("seeds", "configurations")
# Config fields the engine sets per cell or per run directory.
RESERVED_FIELDS = {"FOLD_INDEX": "set by `folds:`", "SEED": "set by `seeds:`",
                   "MODEL_PATH": "set to the run directory", "SCALER_PATH": "set to the run directory",
                   "ARTIFACTS_DIR": "set to the run directory"}
# BacktestConfig fields the engine sets: the annualisation follows the run's bar size (NT-040).
RESERVED_BACKTEST = {"bar_minutes": "set from the run's RESAMPLE_MINUTES",
                     "minutes_per_year": "removed (NT-113): annualisation is periods_per_year(bar_minutes, "
                                         "calendar), not a separate minutes-per-year knob; set bar_minutes"}
# Strategy knobs that from_calibration strategies set from the calibration block.
DERIVED_STRATEGY_PARAMS = ("long_above", "short_below", "median")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")
CONFIGURATION_NAME_MAX = 64


class ScenarioError(InvalidConfigurationError):
    """A scenario spec is malformed or names an invalid configuration (a ValueError)."""


# ------------------------------------------------------------------ hashing
def canonical_json(obj: Any) -> str:
    """Sorted-key, compact JSON: the input of every engine hash."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def short_hash(obj: Any, n: int = 12) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:n]


_DEFAULT_CONFIG_DICT: Optional[Dict[str, Any]] = None


def _default_config_dict() -> Dict[str, Any]:
    global _DEFAULT_CONFIG_DICT
    if _DEFAULT_CONFIG_DICT is None:
        _DEFAULT_CONFIG_DICT = Config().to_dict()
    return _DEFAULT_CONFIG_DICT


_IDENTITY_EXCLUDED = {"MODEL_PATH", "SCALER_PATH", "ARTIFACTS_DIR"}   # RESERVED_FIELDS set to the
# run directory only after the identity is first computed in Runner.plan() (run_context.RunContext
# .create): a run's config.yaml always has them at that run's own paths, never at their class
# default, so they would make config_hash_of_dir disagree with every cell's own pc.config_hash.
# MONITOR_THRESHOLDS (NT-333, D-081; NT-366): which frozen file the training monitor read. The monitor only detects
# and records, and changes no trained number (tests/test_training_monitor.py), but a HARD alarm stops the run, so
# whether a cell finished can depend on the file. A registered version whose hard alarms equal v1's (v1, v2 and v3
# today: _thresholds_left_out) leaves the identity, so a cell watched with v1 is the same result as one watched with
# v2 (every stored cell reads as v1, STORED_CONFIG_FILL, against today's default v2). Any other value stays in it as
# its text: a path (even to a copy of a frozen file) or a version whose hard alarms differ.
#: The fields of a thresholds file that decide its hard alarms (NT-366): the whole file's switch and step cadence,
#: and per hard detector its entry (threshold, op, params, per-layout values); with per-layout values, the layouts.
_HARD_FILE_KEYS = ("enabled", "every_steps")
#: A detector's severity when its entry does not name one (training/monitor.py: ``divergence`` is hard, the rest soft)
_DEFAULT_HARD = ("divergence",)
_HARD_SIGNATURES: Dict[str, Optional[str]] = {}


def _hard_signature(version: str) -> Optional[str]:
    """The canonical JSON of what decides version ``version``'s hard alarms (:data:`_HARD_FILE_KEYS` and every detector
    whose effective severity is hard, with the file's layouts when one of them has per-layout values); None when its
    file cannot be read. Read once per version from the frozen file (plain YAML: no TensorFlow here)."""
    if version not in _HARD_SIGNATURES:
        import yaml

        from neural_trade.core.config import MONITOR_THRESHOLDS_FILES, monitor_thresholds_file

        sig: Optional[str] = None
        if version in MONITOR_THRESHOLDS_FILES:
            try:
                data = yaml.safe_load(monitor_thresholds_file(version).read_text(encoding="utf-8")) or {}
                det = data.get("detectors") or {}
                hard = {n: s for n, s in det.items() if isinstance(s, dict)
                        and str(s.get("severity", "hard" if n in _DEFAULT_HARD else "soft")) == "hard"}
                body: Dict[str, Any] = {k: data.get(k) for k in _HARD_FILE_KEYS}
                body["hard"] = hard
                if any(s.get("layout_thresholds") for s in hard.values()):
                    body["layouts"] = data.get("layouts")
                sig = canonical_json(body)
            except (OSError, ValueError, AttributeError, TypeError, yaml.YAMLError):
                sig = None
        _HARD_SIGNATURES[version] = sig
    return _HARD_SIGNATURES[version]


def _thresholds_left_out(value) -> bool:
    """Whether a ``MONITOR_THRESHOLDS`` value leaves a cell's identity (NT-366): only a registered version whose hard
    alarms equal v1's (:func:`_hard_signature`). A path, or a version whose file cannot be read, stays in."""
    if not isinstance(value, str):
        return False
    sig = _hard_signature(value)
    return sig is not None and sig == _hard_signature("v1")


def config_identity(config: Config) -> Dict[str, Any]:
    """``config``'s resume/rescore identity (NT-083): its VALUES (field docs and YAML layout do not
    count), but only the fields that differ from ``Config()``'s default, and never the run
    directory's own paths (``_IDENTITY_EXCLUDED``) nor a thresholds version whose hard alarms equal v1's
    (``MONITOR_THRESHOLDS``, NT-366: ``_thresholds_left_out``; a path stays in). A field's identity contribution is the same
    whether it was never set or set back to its own default, so a Config field added later that
    stays at its default leaves every existing cell's identity unchanged; setting it away from
    default changes the identity like any other field does.

    Two caveats follow by design (NT-093; RUNBOOK "Scenario identity"):

    * **A new field whose default changes behaviour leaves old cells done.** A cell stored before the field existed
      reads it back at its default (``Config.from_stored_yaml``), so its identity does not move and a resume skips
      it, although it trained without the new behaviour. A default changed later is different: its old value goes
      into ``core/config.py`` ``STORED_CONFIG_FILL``, the stored cell reads as the old value and trains again.
    * **A removed or tightened field makes old cells run again.** A stored ``config.yaml`` that no longer parses
      (an unknown field, a value now out of range) has no identity (:func:`config_hash_of_dir` returns None), so
      the cell counts as not done and trains again under today's rules.

    A screen's rows (``experiments/screen.py``) record their grid point, slice and seed, and since NT-093 the
    resolved base they trained on (``base-<hash>.json``): a row counts as done only when that base equals the spec's
    today field by field, a changed default included, and then under the identity recomputed from its own values
    (``_finished_keys``). A row written before NT-093 counts under its recorded key only, with the caveats above."""
    defaults = _default_config_dict()
    missing = object()
    values = config.to_dict()
    # NT-125: the period ceiling is resolved at use (None -> LOOKBACK). A stored value equal to this
    # config's own LOOKBACK is the resolved default (old runs wrote it), so it counts as unset; an
    # explicit value different from LOOKBACK stays in the identity.
    ceiling = values.get("MOMENTUM_CLIP_MAX")
    if ceiling is not None and ceiling == values.get("LOOKBACK"):
        values["MOMENTUM_CLIP_MAX"] = None
    return {k: v for k, v in values.items()
            if k not in _IDENTITY_EXCLUDED and v != defaults.get(k, missing)
            and not (k == "MONITOR_THRESHOLDS" and _thresholds_left_out(v))}


def config_hash(config: Config) -> str:
    """Hash of :func:`config_identity`. A cell counts as done for a resume, and is selected for a
    rescore, only when its identity hash matches (see :func:`config_hash_of_dir` for how an
    existing run directory's identity is recomputed, rather than trusted from its meta.json)."""
    return short_hash(config_identity(config))


def config_identity_of_dir(run_dir) -> Optional[Dict[str, Any]]:
    """:func:`config_identity` recomputed from a run directory's ``config.yaml`` (NT-083), instead of
    trusting the ``config_hash`` recorded in its meta.json (computed by whatever engine version
    wrote it, under whatever hash rule was current then). ``Config.from_stored_yaml`` builds the Config
    with today's field set, so a field the cell predates is filled in at its current default (a key whose default
    changed, at its value before the change) and,
    since :func:`config_identity` ignores default-valued fields, does not affect the result: an old
    cell is recognised as done exactly when it should be. Returns None when ``config.yaml`` is
    missing or does not parse as a Config (the caller then treats the run as not matching)."""
    path = Path(run_dir) / "config.yaml"
    try:
        cfg = Config.from_stored_yaml(path)
    except (OSError, InvalidConfigurationError, ValueError):
        return None
    # NT-063: an engine option trains a cell with some fields away from its spec's values (the frozen loss weights of
    # lambda_calibration: once, the doubled EPOCHS of a cap extension). The runner records those fields' spec values
    # in meta.json (engine.spec_values); the identity is the cell's, computed with them. Runs without the record
    # (every run before NT-063) hash their config.yaml as it is.
    try:
        meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
        spec_values = (meta.get("engine") or {}).get("spec_values") if isinstance(meta, dict) else None
    except (OSError, ValueError):
        spec_values = None
    if isinstance(spec_values, dict) and spec_values:
        try:
            cfg = cfg.copy(**spec_values)
        except (InvalidConfigurationError, ValueError, TypeError):
            return None
    return config_identity(cfg)


def config_hash_of_dir(run_dir) -> Optional[str]:
    """:func:`config_hash` recomputed from a run directory (:func:`config_identity_of_dir`, see there); None when its
    ``config.yaml`` is missing or does not parse."""
    identity = config_identity_of_dir(run_dir)
    return None if identity is None else short_hash(identity)


def identity_difference(stored: Mapping[str, Any], wanted: Mapping[str, Any]) -> Dict[str, Tuple[Any, Any]]:
    """The fields in which two :func:`config_identity` dicts differ (NT-172): ``{field: (stored value, wanted value)}``,
    a side that leaves the field at its default reading as today's default value. Empty when the identities match."""
    defaults = _default_config_dict()
    out: Dict[str, Tuple[Any, Any]] = {}
    for k in sorted(set(stored) | set(wanted)):
        a, b = stored.get(k, defaults.get(k)), wanted.get(k, defaults.get(k))
        if (k in stored) != (k in wanted) or a != b:
            out[k] = (a, b)
    return out


def describe_identity_difference(diff: Mapping[str, Tuple[Any, Any]], *, limit: int = 8) -> str:
    """One line naming the fields of :func:`identity_difference` with the run's and the spec's value. A run value that
    is the value a key had before its default changed (``STORED_CONFIG_FILL``) says so: such a run is the old
    configuration, not this cell's result."""
    from neural_trade.core.config import STORED_CONFIG_FILL

    def short(v: Any) -> str:
        text = canonical_json(v)
        return text if len(text) <= 40 else text[:37] + "..."

    parts = []
    for k, (a, b) in list(diff.items())[:limit]:
        old = " (its value before the default changed)" if k in STORED_CONFIG_FILL and a == STORED_CONFIG_FILL[k] else ""
        parts.append(f"{k}: run {short(a)}{old}, spec {short(b)}")
    if len(diff) > limit:
        parts.append(f"and {len(diff) - limit} more")
    return "; ".join(parts)


# ------------------------------------------------------------------ the spec
@dataclass
class StrategySpec:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RunOptions:
    calibrate: bool = True          # the pre-training loss-weight calibration pass (train_and_evaluate)
    save_artifacts: bool = False    # the serving bundle (artifacts/); the checkpoint weights are always kept
    indicator_report: bool = False  # write indicator_report.html; needs save_artifacts (the bundle)
    train: bool = True              # False (NT-033): train no network; a price-only strategy is scored on the
                                    # fold's blocks (scorer.score_strategy_only); calibrate is then unused
    cap_extension: bool = False     # NT-063 (3): a cell that ends at its EPOCHS cap is trained once more at 2 x EPOCHS


@dataclass(frozen=True)
class Configuration:
    """One variant at one grid point: ``params`` are its variant overrides plus axis values."""

    name: str
    variant: str
    params: Dict[str, Any]
    config: Config = field(compare=False, repr=False)


@dataclass(frozen=True)
class Cell:
    configuration: Configuration
    fold: int
    seed: int

    @property
    def key(self) -> str:
        return cell_key(self.configuration.name, self.fold, self.seed)

    def config(self) -> Config:
        """The configuration's Config with this cell's FOLD_INDEX and SEED (validated)."""
        return self.configuration.config.copy(FOLD_INDEX=int(self.fold), SEED=int(self.seed))


def cell_key(configuration: str, fold: int, seed: int) -> str:
    """``<configuration>__f<fold>__s<seed>``, e.g. ``default__f-1__s0`` (safe in a directory name)."""
    return f"{configuration}__f{int(fold)}__s{int(seed)}"


#: The Config.CALLBACKS entries that end training early on a validation metric; both wait ``EARLY`` epochs
#: (training.callbacks.build_early_stopping on val_loss, restoring the best weights; build_mcc_early_stopping on the
#: primary horizon's val_dir_mcc, restoring nothing).
EARLY_STOPPERS = ("early_stopping", "mcc_early_stopping")


def early_stopping_of(config: Config) -> Dict[str, Any]:
    """How a configuration ends its training and which epoch it serves (NT-063 (2), D-011).

    ``EPOCHS`` and ``EARLY`` are Config fields, so an arm sets its own in its variant (or a sweep axis), and they
    enter its config identity like any other field. The states:

    * ``"on"``: a stopper of :data:`EARLY_STOPPERS` is listed and ``EARLY < EPOCHS``: training stops after ``EARLY``
      epochs without improvement, or at ``EPOCHS``.
    * ``"off"``: a stopper is listed and ``EARLY >= EPOCHS``. Keras stops only once ``EARLY`` epochs in a row have
      not improved and never after the first epoch, which improves on nothing, so at most ``EPOCHS - 1`` epochs can
      pass without improvement: the stopper never fires and every one of the ``EPOCHS`` epochs trains. **This is the
      engine's way to switch early stopping off for an arm** (set the arm's ``EARLY`` to its ``EPOCHS``), because
      the stopper stays in place to serve the best-validation epoch, restored after training (D-011,
      trainer._serve_best_weights), as every other arm does.
    * ``"none"``: no stopper is listed (a ``CALLBACKS`` list without ``early_stopping``): every epoch trains and
      the LAST epoch is served, unlike every other run (D-011). Not a way to switch early stopping off for a study.

    ``served`` names the epoch the cell's scores come from: the best-validation epoch when ``early_stopping`` (the
    restoring stopper) is listed, else the last epoch that ran. A run that a training-safety stop ends (the monitor,
    ``metric_threshold``) fails or stops sooner whatever the state.
    """
    callbacks_ = [str(c) for c in (config.CALLBACKS or [])]
    stoppers = [c for c in EARLY_STOPPERS if c in callbacks_]
    epochs, patience = int(config.EPOCHS), int(config.EARLY)
    state = "none" if not stoppers else ("off" if patience >= epochs else "on")
    served = ("best validation epoch (D-011)" if "early_stopping" in stoppers else "last epoch")
    return {"state": state, "epochs": epochs, "patience": patience, "stoppers": stoppers, "served": served}


@dataclass
class Scenario:
    name: str
    folds: List[int]
    seeds: List[int]
    strategy: StrategySpec
    schema_version: int = SCHEMA_VERSION
    description: str = ""
    base_config: Optional[str] = None
    overrides: Dict[str, Any] = field(default_factory=dict)
    variants: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {"default": {}})
    sweep_mode: str = "grid"
    axes: Dict[str, List[Any]] = field(default_factory=dict)
    backtest: Dict[str, Any] = field(default_factory=dict)
    run: RunOptions = field(default_factory=RunOptions)
    search: Dict[str, Any] = field(default_factory=dict)   # NT-030: the search space of `neural-trade sweep`
    leaderboard: Dict[str, Any] = field(default_factory=dict)     # guard-rail thresholds (LEADERBOARD_KEYS)
    # NT-315: {} (off) or {"seeds": [...], "configurations": [...] or None}; scoring-side, outside every hash
    ensemble: Dict[str, Any] = field(default_factory=dict)
    # NT-437 (3), D-090: {} (off: every fold trains every seed of ``seeds``) or {fold: [seeds]} for every fold, the
    # same for every configuration; ``seeds`` is then their union. In to_dict() (so the spec hash) only when set.
    seeds_by_fold: Dict[int, List[int]] = field(default_factory=dict)
    # NT-063 (1): {} (off: each cell runs its own calibration pass when run.calibrate) or {"mode": "once", "fold": F,
    # "seed": S}: the loss weights measured once on the shared configuration and frozen into every cell; in to_dict()
    # and settings() only when set.
    lambda_calibration: Dict[str, Any] = field(default_factory=dict)
    source: Optional[Path] = None           # the spec file (error messages, base_config resolution)
    base_dir: Optional[Path] = None         # where a relative base_config is resolved

    # -------------------------------------------------------------- construction
    @classmethod
    def from_yaml(cls, path) -> "Scenario":
        import yaml

        path = Path(path)
        if not path.is_file():
            raise ScenarioError(f"scenario spec {path} does not exist")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ScenarioError(f"scenario spec {path}: not valid YAML: {exc}") from exc
        return cls.from_dict(data, source=path, base_dir=path.parent)

    @classmethod
    def from_dict(cls, data: Any, *, source=None, base_dir=None) -> "Scenario":
        """Parse and check the structure (keys, types, names); :meth:`validate` checks the Configs."""
        where = str(source) if source is not None else "scenario spec"

        def bad(msg: str):
            raise ScenarioError(f"{where}: {msg}")

        if not isinstance(data, Mapping):
            bad("expected a mapping of scenario keys")
        _refuse_unknown(data, TOP_KEYS, "", bad)
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            bad(f"schema_version must be {SCHEMA_VERSION} (this engine's spec schema), got {version!r}")
        name = data.get("name")
        if not isinstance(name, str) or not NAME_RE.match(name):
            bad(f"name must be 1-48 characters of letters, digits, '.', '_' or '-' (a directory name), got {name!r}")
        description = data.get("description") or ""
        if not isinstance(description, str):
            bad("description must be a string")
        base = data.get("base_config")
        if base is not None and not isinstance(base, str):
            bad(f"base_config must be a path string, got {base!r}")
        overrides = _mapping(data.get("overrides"), "overrides", bad)
        raw_variants = data.get("variants")
        if raw_variants is None:
            variants: Dict[str, Dict[str, Any]] = {"default": {}}
        else:
            if not isinstance(raw_variants, Mapping) or not raw_variants:
                bad("variants must be a non-empty mapping of name -> Config overrides")
            variants = {}
            for vname, vover in raw_variants.items():
                if not isinstance(vname, str) or not NAME_RE.match(vname) or "__" in vname:
                    bad(f"variant name {vname!r} must be 1-48 letters, digits, '.', '_' or '-' without '__'")
                variants[vname] = _mapping(vover, f"variants.{vname}", bad)
        sweep = _mapping(data.get("sweep"), "sweep", bad)
        _refuse_unknown(sweep, SWEEP_KEYS, "sweep.", bad)
        mode = sweep.get("mode", "grid")
        if mode not in SWEEP_MODES:
            bad(f"sweep.mode {mode!r} is not available; this engine runs {list(SWEEP_MODES)} "
                "(quick and optuna modes come with NT-030)")
        axes = _mapping(sweep.get("axes"), "sweep.axes", bad)
        for axis, values in axes.items():
            if not isinstance(values, list) or not values:
                bad(f"sweep.axes.{axis} must be a non-empty list of values")
            if len({canonical_json(v) for v in values}) != len(values):
                bad(f"sweep.axes.{axis} repeats a value")
        folds = _int_list(data.get("folds"), "folds", bad)
        seeds_by_fold = _seeds_by_fold(data.get("seeds_by_fold"), folds, bad)
        if seeds_by_fold:       # NT-437 (3), D-090: each fold its own seeds, the same for every arm
            if data.get("seeds") is not None:
                bad("seeds_by_fold gives every fold its own seeds: leave seeds: out")
            if data.get("search"):
                bad("seeds_by_fold: a sweep (search:) chooses its own seeds, so the two cannot be combined")
            seeds = list(dict.fromkeys(s for f in folds for s in seeds_by_fold[f]))
        else:
            seeds = _int_list(data.get("seeds"), "seeds", bad)
        if any(s < 0 for s in seeds):
            bad(f"seeds must be >= 0, got {seeds}")
        raw_strategy = _mapping(data.get("strategy"), "strategy", bad)
        _refuse_unknown(raw_strategy, STRATEGY_KEYS, "strategy.", bad)
        from neural_trade.strategy.strategies import Strategies

        sname = raw_strategy.get("name", Strategies.default)
        if not isinstance(sname, str):
            bad(f"strategy.name must be a string, got {sname!r}")
        strategy = StrategySpec(sname, _mapping(raw_strategy.get("params"), "strategy.params", bad))
        backtest = _mapping(data.get("backtest"), "backtest", bad)
        search = _mapping(data.get("search"), "search", bad)
        for fname, rule in search.items():
            if rule is not None and not isinstance(rule, Mapping):
                bad(f"search.{fname} must be empty or a mapping of low / high / log / step / choices")
        raw_run = _mapping(data.get("run"), "run", bad)
        _refuse_unknown(raw_run, RUN_KEYS, "run.", bad)
        for key, value in raw_run.items():
            if not isinstance(value, bool):
                bad(f"run.{key} must be true or false, got {value!r}")
        board = _mapping(data.get("leaderboard"), "leaderboard", bad)
        _refuse_unknown(board, LEADERBOARD_KEYS, "leaderboard.", bad)
        for key, value in board.items():
            if key in ("beat_buy_and_hold", "beat_random_null"):
                if not isinstance(value, bool):
                    bad(f"leaderboard.{key} must be true or false, got {value!r}")
            elif value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                        or value != value or value < 0):
                bad(f"leaderboard.{key} must be a number >= 0 (or null to disable), got {value!r}")
        ensemble = _ensemble_option(data.get("ensemble"), seeds, bad)
        if ensemble and raw_run.get("train") is False:
            bad("ensemble: run.train is false, so no cell stores predictions to combine")
        if ensemble and seeds_by_fold:
            short = {f: sorted(set(ensemble["seeds"]) - set(seeds_by_fold[f])) for f in folds}
            short = {f: m for f, m in short.items() if m}
            if short:
                bad(f"ensemble.seeds {ensemble['seeds']}: seeds_by_fold does not train them on every fold "
                    f"(missing per fold: {short}); an ensemble combines one fold's seeds")
        lambda_calibration = _lambda_calibration(data.get("lambda_calibration"), bad)
        if lambda_calibration:
            if raw_run.get("train") is False or raw_run.get("calibrate") is False:
                bad("lambda_calibration: once replaces each cell's calibration pass by one measurement; it needs "
                    "run.train and run.calibrate (both true by default)")
            if search:
                bad("lambda_calibration: a sweep (search:) is not supported; name the configurations as variants")
        if raw_run.get("cap_extension"):
            if raw_run.get("train") is False:
                bad("run.cap_extension: run.train is false, so no cell trains to an epoch cap")
            if search:
                bad("run.cap_extension: a sweep (search:) is not supported; name the configurations as variants")
        return cls(name=name, folds=folds, seeds=seeds, strategy=strategy, schema_version=version,
                   description=description, base_config=base, overrides=overrides, variants=variants,
                   sweep_mode=mode, axes=axes, backtest=backtest, run=RunOptions(**raw_run), search=search,
                   leaderboard=dict(board), ensemble=ensemble, seeds_by_fold=seeds_by_fold,
                   lambda_calibration=lambda_calibration,
                   source=Path(source) if source is not None else None,
                   base_dir=Path(base_dir) if base_dir is not None else None)

    # -------------------------------------------------------------- views
    def where(self) -> str:
        return str(self.source) if self.source is not None else f"scenario {self.name!r}"

    def to_dict(self) -> Dict[str, Any]:
        """The normalised spec (defaults filled in), as YAML would hold it."""
        out = {"schema_version": self.schema_version, "name": self.name, "description": self.description,
               "base_config": self.base_config, "overrides": self.overrides, "variants": self.variants,
               "sweep": {"mode": self.sweep_mode, "axes": self.axes}, "folds": list(self.folds),
               "seeds": list(self.seeds), "strategy": dataclasses.asdict(self.strategy),
               "backtest": dict(self.backtest), "run": dataclasses.asdict(self.run)}
        if self.run.train:           # only when off: the spec hash of every training scenario is unchanged
            out["run"].pop("train")
        if not self.run.cap_extension:   # NT-063 (3): only when on, likewise
            out["run"].pop("cap_extension")
        if self.search:              # only when set: the spec hash of every earlier scenario is unchanged
            out["search"] = self.search
        if self.seeds_by_fold:       # NT-437 (3): only when set, likewise
            out["seeds_by_fold"] = {str(f): list(self.seeds_by_fold[f]) for f in self.folds}
        if self.lambda_calibration:  # NT-063 (1): only when set, likewise
            out["lambda_calibration"] = dict(self.lambda_calibration)
        return out

    @property
    def spec_hash(self) -> str:
        return short_hash(self.to_dict())

    def settings(self) -> Dict[str, Any]:
        """What changes a cell's numbers besides its Config: strategy, costs, the calibration pass."""
        out = {"strategy": dataclasses.asdict(self.strategy), "backtest": dict(sorted(self.backtest.items())),
               "calibrate": bool(self.run.calibrate)}
        if not self.run.train:       # a rule-only cell is another computation; every training cell's hash is unchanged
            out["train"] = False
        if self.lambda_calibration:  # NT-063 (1): frozen loss weights are another computation than each cell's own pass
            out["lambda_calibration"] = dict(self.lambda_calibration)
        if self.run.cap_extension:   # NT-063 (3): a capped cell's result is its extension's
            out["cap_extension"] = True
        return out

    @property
    def settings_hash(self) -> str:
        return short_hash(self.settings())

    def base(self) -> Config:
        """The base Config with the scenario-wide overrides (validated)."""
        if self.base_config is None:
            cfg = Config()
        else:
            path = Path(self.base_config)
            if not path.is_absolute() and self.base_dir is not None:
                path = self.base_dir / path
            if not path.is_file():
                raise ScenarioError(f"{self.where()}: base_config {self.base_config!r} not found (looked at {path})")
            cfg = _config_step(lambda: Config.from_yaml(path), f"base_config {self.base_config}", self.where())
        self._check_fields(self.overrides, "overrides")
        return _config_step(lambda: cfg.override(**self.overrides), "overrides", self.where())

    def configurations(self) -> List[Configuration]:
        """Every variant at every grid point, in spec order (variants, then the grid's product order)."""
        base = self.base()
        axis_names = list(self.axes)
        self._check_fields({a: None for a in axis_names}, "sweep.axes")
        out: List[Configuration] = []
        for vname, vover in self.variants.items():
            self._check_fields(vover, f"variants.{vname}")
            clash = sorted(set(vover) & set(axis_names))
            if clash:
                raise ScenarioError(f"{self.where()}: variants.{vname} sets {clash}, which sweep.axes also sweeps")
            for point in itertools.product(*(self.axes[a] for a in axis_names)) if axis_names else [()]:
                grid = dict(zip(axis_names, point))
                params = {**vover, **grid}
                name = _configuration_name(vname, grid)
                cfg = _config_step(lambda p=params: base.copy(**p), f"variants.{vname}"
                                   + (f" at {grid}" if grid else ""), self.where())
                out.append(Configuration(name, vname, params, cfg))
        names = [c.name for c in out]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ScenarioError(f"{self.where()}: configuration names collide: {dup}")
        return out

    def measurement_config(self) -> Config:
        """NT-063 (1): the Config the loss weights are measured on: the shared configuration (``base_config`` and
        ``overrides``, no variant, no sweep axis) at ``lambda_calibration``'s fold and seed (validated)."""
        if not self.lambda_calibration:
            raise ScenarioError(f"{self.where()}: no lambda_calibration")
        lc = self.lambda_calibration
        return _config_step(lambda: self.base().copy(FOLD_INDEX=int(lc["fold"]), SEED=int(lc["seed"])),
                            f"lambda_calibration (FOLD_INDEX={lc['fold']}, SEED={lc['seed']})", self.where())

    def seeds_of(self, fold: int) -> List[int]:
        """The seeds fold ``fold`` trains: ``seeds_by_fold[fold]`` when the option is set (NT-437 (3)), else
        ``seeds``. Raises ScenarioError for a fold the option does not name."""
        if not self.seeds_by_fold:
            return list(self.seeds)
        if int(fold) not in self.seeds_by_fold:
            raise ScenarioError(f"{self.where()}: seeds_by_fold names no seeds for fold {fold} "
                                f"(it names {sorted(self.seeds_by_fold)})")
        return list(self.seeds_by_fold[int(fold)])

    def cells(self, configurations: Optional[List[Configuration]] = None) -> List[Cell]:
        """Every (configuration, fold, seed): configurations in order, then folds, then each fold's seeds
        (:meth:`seeds_of`)."""
        confs = configurations if configurations is not None else self.configurations()
        return [Cell(c, int(f), int(s)) for c in confs for f in self.folds for s in self.seeds_of(f)]

    def validate(self) -> List[Tuple[Cell, Config]]:
        """Build and validate every cell's Config and the scoring settings; returns (cell, config)
        pairs. Raises ScenarioError naming the offending key. Needs no data and trains nothing."""
        self._check_scoring()
        self._check_ensemble()
        out = []
        for cell in self.cells():
            cfg = _config_step(cell.config, f"cell {cell.key} (FOLD_INDEX={cell.fold}, SEED={cell.seed})",
                               self.where())
            out.append((cell, cfg))
        return out

    # -------------------------------------------------------------- checks
    def _check_fields(self, overrides: Mapping[str, Any], where: str) -> None:
        reserved = {k: RESERVED_FIELDS[k] for k in overrides if k in RESERVED_FIELDS}
        if reserved:
            raise ScenarioError(f"{self.where()}: {where} sets engine-owned Config fields: "
                                + "; ".join(f"{k} ({why})" for k, why in reserved.items()))
        names = set(Config.field_names())
        unknown = [k for k in overrides if k not in names]
        if unknown:
            import difflib

            hints = {k: difflib.get_close_matches(k, names, n=3) for k in unknown}
            raise ScenarioError(f"{self.where()}: {where}: unknown Config field(s): " + "; ".join(
                k + (f" (did you mean {', '.join(v)}?)" if v else "") for k, v in hints.items()))

    def _check_ensemble(self) -> None:
        """NT-315: the ensemble option names seeds of this scenario (at least two) and configurations it has."""
        if not self.ensemble:
            return
        where = self.where()
        seeds = list(self.ensemble.get("seeds") or [])
        if len(seeds) < 2 or not set(seeds) <= set(self.seeds):
            raise ScenarioError(f"{where}: ensemble.seeds {seeds} must be at least two of the scenario's seeds "
                                f"{list(self.seeds)}")
        if not self.run.train:
            raise ScenarioError(f"{where}: ensemble: run.train is false, so no cell stores predictions to combine")
        wanted = self.ensemble.get("configurations")
        if wanted:
            names = [c.name for c in self.configurations()]
            unknown = [n for n in wanted if n not in names]
            if unknown:
                raise ScenarioError(f"{where}: ensemble.configurations {unknown} are not configurations of this "
                                    f"scenario {names}")

    def _check_scoring(self) -> None:
        from neural_trade.strategy.params import build_backtest_config
        from neural_trade.strategy.strategies import Strategies

        where = self.where()
        if self.run.indicator_report and not self.run.save_artifacts:
            raise ScenarioError(f"{where}: run.indicator_report requires run.save_artifacts, "
                                "because the report is read from artifacts/")
        if not Strategies.has(self.strategy.name):
            raise ScenarioError(f"{where}: strategy.name {self.strategy.name!r} is not registered; "
                                f"known: {Strategies.list_names()}")
        cls = Strategies.get(self.strategy.name)
        known = {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set()
        unknown = sorted(set(self.strategy.params) - known)
        if unknown:
            raise ScenarioError(f"{where}: strategy.params: unknown {self.strategy.name!r} parameter(s) {unknown}; "
                                f"known: {sorted(known)}")
        if not self.run.train:
            if not getattr(cls, "price_only", False):
                prices = sorted(n for n in Strategies.list_names() if getattr(Strategies.get(n), "price_only", False))
                raise ScenarioError(f"{where}: run.train is false, so the strategy must read prices only; "
                                    f"{self.strategy.name!r} reads model heads (price-only strategies: {prices})")
            if self.run.save_artifacts or self.run.indicator_report:
                raise ScenarioError(f"{where}: run.train is false: there is no model to save or report on "
                                    "(run.save_artifacts and run.indicator_report must be false)")
        derived = sorted(set(self.strategy.params) & set(DERIVED_STRATEGY_PARAMS)) \
            if hasattr(cls, "from_calibration") else []
        if derived:
            raise ScenarioError(f"{where}: strategy.params {derived}: {self.strategy.name!r} sets these from each "
                                "fold's calibration block (set entry_quantile instead)")
        from neural_trade.strategy.params import check_strategy_params

        try:        # NT-500: every value check of the study loader, before any cell trains (not at scoring)
            check_strategy_params(self.strategy.name, self.strategy.params)
        except InvalidConfigurationError as exc:
            raise ScenarioError(f"{where}: strategy.params: {exc}") from exc
        reserved = {k: RESERVED_BACKTEST[k] for k in self.backtest if k in RESERVED_BACKTEST}
        if reserved:
            raise ScenarioError(f"{where}: backtest sets engine-owned fields: "
                                + "; ".join(f"{k} ({why})" for k, why in reserved.items()))
        try:
            build_backtest_config(self.backtest)
        except (InvalidConfigurationError, ValueError, TypeError) as exc:
            raise ScenarioError(f"{where}: backtest: {exc}") from exc


# ------------------------------------------------------------------ helpers
def _seeds_by_fold(value: Any, folds: List[int], bad) -> Dict[int, List[int]]:
    """NT-437 (3): ``seeds_by_fold:`` as {} (absent) or {fold: [seeds]} naming exactly the spec's folds, each with a
    non-empty list of distinct seeds >= 0. YAML gives the folds as integer keys (``-5: [0]``); quoted keys are read
    as integers too."""
    if value is None:
        return {}
    if not isinstance(value, Mapping) or not value:
        bad(f"seeds_by_fold must be a mapping of every fold to its seeds (e.g. {{-5: [0], -4: [1]}}), got {value!r}")
    out: Dict[int, List[int]] = {}
    for key, seeds in value.items():
        try:
            fold = int(key) if not isinstance(key, bool) else None
        except (TypeError, ValueError):
            fold = None
        if fold is None or str(key).strip() not in (str(fold), f"+{fold}"):
            bad(f"seeds_by_fold: {key!r} is not a fold (an integer)")
        if fold in out:
            bad(f"seeds_by_fold names fold {fold} twice")
        out[fold] = _int_list(seeds, f"seeds_by_fold.{fold}", bad)
        if any(s < 0 for s in out[fold]):
            bad(f"seeds_by_fold.{fold}: seeds must be >= 0, got {out[fold]}")
    if set(out) != set(folds):
        bad(f"seeds_by_fold must name exactly the folds {folds}: it names {sorted(out)} "
            f"(missing {sorted(set(folds) - set(out))}, not in folds {sorted(set(out) - set(folds))})")
    return {int(f): out[int(f)] for f in folds}


def _lambda_calibration(value: Any, bad) -> Dict[str, Any]:
    """``lambda_calibration:`` (NT-063 (1)): None (off), or a mapping with ``mode: once`` (the default and only
    mode), the ``fold`` the weights are measured on and its ``seed``. Whether the fold is a dev fold of the data is
    checked by the runner's plan (it needs the data)."""
    if value is None:
        return {}
    lc = _mapping(value, "lambda_calibration", bad)
    _refuse_unknown(lc, LAMBDA_CALIBRATION_KEYS, "lambda_calibration.", bad)
    mode = lc.get("mode", "once")
    if mode not in LAMBDA_CALIBRATION_MODES:
        bad(f"lambda_calibration.mode must be one of {list(LAMBDA_CALIBRATION_MODES)}, got {mode!r}")
    out: Dict[str, Any] = {"mode": mode}
    for key in ("fold", "seed"):
        v = lc.get(key)
        if isinstance(v, bool) or not isinstance(v, int):
            bad(f"lambda_calibration.{key} must be an integer (the {key} the loss weights are measured on), "
                f"got {v!r}")
        out[key] = int(v)
    if out["seed"] < 0:
        bad(f"lambda_calibration.seed must be >= 0, got {out['seed']}")
    return out


def _ensemble_option(value: Any, seeds: List[int], bad) -> Dict[str, Any]:
    """NT-315: ``ensemble:`` as {} (absent or false) or {"seeds": [...], "configurations": [...] or None}."""
    if value is None or value is False:
        return {}
    if value is True:
        value = {}
    if not isinstance(value, Mapping):
        bad(f"ensemble must be true, false or a mapping of {list(ENSEMBLE_KEYS)}, got {value!r}")
    _refuse_unknown(value, ENSEMBLE_KEYS, "ensemble.", bad)
    chosen = list(seeds) if value.get("seeds") is None else _int_list(value.get("seeds"), "ensemble.seeds", bad)
    extra = sorted(set(chosen) - set(seeds))
    if extra:
        bad(f"ensemble.seeds {extra} are not in seeds {list(seeds)}")
    if len(chosen) < 2:
        bad(f"an ensemble needs at least two seeds; ensemble.seeds is {chosen} (add seeds, or drop ensemble:)")
    confs = value.get("configurations")
    if confs is not None:
        if (not isinstance(confs, list) or not confs or not all(isinstance(c, str) for c in confs)
                or len(set(confs)) != len(confs)):
            bad(f"ensemble.configurations must be a non-empty list of distinct configuration names, got {confs!r}")
        confs = list(confs)
    return {"seeds": [int(s) for s in chosen], "configurations": confs}


def _refuse_unknown(data: Mapping[str, Any], known, prefix: str, bad) -> None:
    unknown = [k for k in data if k not in known]
    if unknown:
        import difflib

        hints = {k: difflib.get_close_matches(str(k), known, n=1) for k in unknown}
        bad("unknown key(s) " + ", ".join(f"{prefix}{k}" + (f" (did you mean {prefix}{h[0]}?)" if h else "")
                                          for k, h in hints.items())
            + f"; known: {', '.join(prefix + k for k in known)}")


def _mapping(value: Any, where: str, bad) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        bad(f"{where} must be a mapping, got {type(value).__name__}")
    return {str(k): v for k, v in value.items()}


def _int_list(value: Any, where: str, bad) -> List[int]:
    if not isinstance(value, list) or not value:
        bad(f"{where} must be a non-empty list of integers, got {value!r}")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in value):
        bad(f"{where} must hold integers only, got {value!r}")
    if len(set(value)) != len(value):
        bad(f"{where} repeats a value: {value!r}")
    return [int(v) for v in value]


def _config_step(fn, what: str, where: str):
    try:
        return fn()
    except InvalidConfigurationError as exc:
        raise ScenarioError(f"{where}: {what}: {exc}") from exc


def _slug(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return "-".join(_slug(v) for v in value)
    if isinstance(value, str):
        return value
    return short_hash(value, 8)


def _configuration_name(variant: str, grid: Mapping[str, Any]) -> str:
    """The variant name, plus ``__<axis>-<value>`` per axis (lower-case), or a hash when too long."""
    if not grid:
        return variant
    parts = [f"{k.lower()}-{_slug(v)}" for k, v in grid.items()]
    name = re.sub(r"[^A-Za-z0-9._-]", "_", "__".join([variant] + parts))
    if len(name) > CONFIGURATION_NAME_MAX:
        name = f"{variant}__g{short_hash(grid, 8)}"
    return name


__all__ = ["Cell", "Configuration", "EARLY_STOPPERS", "LOSS_WEIGHT_FIELDS", "RunOptions", "SCHEMA_VERSION", "Scenario",
           "ScenarioError", "StrategySpec", "canonical_json", "cell_key", "config_hash", "config_hash_of_dir",
           "config_identity", "early_stopping_of", "short_hash"]
