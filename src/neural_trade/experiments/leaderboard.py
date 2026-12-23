"""The leaderboard (NT-031): one row per configuration, ranked by the dev-fold net Sharpe after
costs (D-020), with guard-rails beside it that can disqualify a row from the winner, and the
test-fold numbers shown on every row but never used to rank or choose (D-020, D-044: the cost
profile defaults to 0 per side).

Reads the run store's index (:mod:`neural_trade.experiments.store`): every row is one trained cell
(configuration, fold, seed), scored by :mod:`neural_trade.experiments.scorer` onto its fold's role,
``dev`` (an earlier fold the ranking uses) or ``test`` (the latest fold). This module groups a
scenario's rows by ``configuration`` and aggregates fold x seed with D-046's unit of inference: the
mean of each dev fold's seed-mean is the number ranked on (``RoleAggregate.values``), and its spread
is the sample standard deviation BETWEEN fold means (``RoleAggregate.spread``) -- never pretending
seeds that share one fold's sampling noise are independent draws. The same aggregation is applied to
the test-role rows, shown but excluded from the sort.

Guard-rails (VISION "The yardstick": maximum drawdown, the number of trades, beating buy-and-hold,
beating the random null at the same frequency) are evaluated on the dev aggregate. Their thresholds
come from the scenario's ``leaderboard:`` block (``Scenario.leaderboard``; scoring-side, outside every
run hash), keys missing from it keep ``DEFAULT_GUARD_RAILS`` (minimum trades 1 on the mean and on
every dev fold, so a 0-trade row is disqualified per the NT-076 QA note; must beat buy-and-hold; must
beat the random null's median), and the CLI flags override both (:func:`guard_rails_from_block`).
Two more guard-rails need no threshold:

* **fold coverage**: every dev fold of the scenario has a scored cell of the configuration. The
  scenario's dev folds are those any cell of the scenario was assigned the dev role on (any status),
  plus, when the spec is known, its negative folds other than -1 (-1 is always the latest, test fold;
  a positive fold's role needs the data, so it counts only once a cell ran on it). A configuration
  that lost a fold to a failed, incomplete or missing cell is ranked on fewer folds than its rivals,
  so it cannot win; the guard-rail names each missing fold and why.
* **cost profile**: the stored ``sharpe_net`` of a cell was computed with the trading costs of the
  code that scored it (13 bps per side before NT-094, 0 since D-044). Each cell's profile is read
  from its own stored report (``result.json`` -> ``report`` -> ``backtest.config``: fee, half-spread
  and slippage in bps per side), else from the explicit costs in ``meta.json``'s ``engine.backtest``,
  else it is "unknown" (the run's ``config.yaml`` holds no BacktestConfig; a default at the scoring
  commit is never assumed). The **board's profile** is the scenario's: today's ``BacktestConfig``
  defaults (D-044: 0) with the spec's ``backtest:`` costs on top, or D-044's 0 when no spec is known.
  A row whose cells used another, a mixed or an unknown profile is **marked not comparable**: it keeps
  its place in the dev-Sharpe order (the numbers are shown as stored) but fails the ``cost_profile``
  guard-rail, so it can never be the winner. Rows are never re-ranked by profile.

The dataset fingerprint shown per row is the run's recorded ``dataset_sha256`` (meta.json's
``dataset.sha256``, carried into the index by :mod:`neural_trade.experiments.store`); a run written
before that field existed reports "n/a" (NT-041 is the follow-up that back-fills it everywhere).

A row's ``status`` is "done" when at least one of its cells scored, "failed" when every cell of the
configuration failed, and "incomplete" otherwise (still running, or interrupted, with no failures
yet); the status text counts the failed and the incomplete cells. A failed or data-less row is never
the winner: it sorts to the bottom of the dev ranking, as does a row whose dev net Sharpe is not a
finite number.

**Superseded cells (NT-168).** A scenario's store may hold a tracked ``supersede.json``
(``<store>/scenarios/<scenario>/supersede.json``, :data:`SUPERSEDE_FILE`) that replaces a cell by its re-run, for
example when a decision excludes a suspect cell (D-057)::

    {"schema_version": 1,
     "supersedes": [{"old_run_id": "<run id of the cell this store holds>",
                     "new_run_dir": "runs/<other store>/scenarios/<scenario>/<run id>",
                     "reason": "why", "decision": "D-057"}]}

``new_run_dir`` is relative to the directory that holds the store (the repository for the default store
``runs/``), or absolute; it may lie in another store. The old cell is never deleted or edited: the board leaves it
out of every aggregate and names both cells in its notes and the row's status. A record that cannot be applied
exactly fails loudly (:class:`SupersedeError`): an old run id the scenario does not hold, a new run that is
missing, not scored (not ``done``, or ``done`` with no score), or of another scenario, configuration, fold, seed,
role or config hash, a new run on other data or another setup or judged block (the paired comparator's fingerprint:
dataset fingerprint, bar size, horizons, lookback, ``blocks.test``; a side that recorded none of a field is not held
to it), two records for one cell, a chain of records (a re-run that another record replaces: one record from the
first cell to the last re-run says the same, NT-441). **Duplicate (fold, seed) pairs**: two scored cells of one
configuration on the same fold and seed are never averaged as two seeds; both leave the aggregate and the row fails
the ``duplicate_cells`` guard-rail, naming them (a supersede record chooses one).

**Recorded rescores (NT-171).** A cell whose stored net Sharpe was computed at another cost profile than the
board's may take its numbers from a recorded strategy-study rescore of the same cell
(``<store>/scenarios/<scenario>/rescore/<study>-<stamp>/``, :mod:`neural_trade.experiments.rescore`): a study
configuration of the cell's own strategy and parameters, whose costs (the cell's setup costs, the rescore's scenario
``backtest:``, the configuration's ``backtest:``) give exactly the board's profile, and whose other backtest settings
equal the cell's. The rescore must have read this cell (its ``meta.json`` lists the run id at the same run
directory) after the cell was scored, at the cell's bar size, and, when it recorded a predictions hash (every rescore
since NT-445), from the same predictions; a rescore that fails one of these is refused with its reason, shown in the
header. The row's cost-profile cell says which rule matched each rescore: ``matched by predictions hash``
(:data:`RESCORE_RULE_HASH`), or, for a rescore made before NT-445, ``matched by run id and time order``
(:data:`RESCORE_RULE_STAMPS`). "After the cell was scored" needs both stamps:
a rescore without its own ``created_utc``, or a cell without ``finished_utc`` in its result, cannot show the order and
is refused. Among several usable rescores the newest by their own stamp (``created_utc``, then the directory name)
wins, never a file time. A row fed by a rescore says so in its cost-profile cell and in the header, carries the mark
``[r]`` (:data:`RESCORE_MARK`) beside its ranking value and on its bar, explained in the board's notes, and shows next
to its random-null percentile (and in that guard-rail) how many random entries the rescore's null drew when that
differs from the cells' own (the cost-profile cell uses the same words). A failed row's guard-rails cell shows one
short line per failure (:func:`short_error`); the whole text stays in the row's ``status`` guard-rail, the cells'
``result.json`` and the picture's hover. The board's profile stays the scenario's (D-044: 0 by default).

**Thresholds (NT-364).** The training-alarms column names the monitor thresholds file that watched each cell
(:func:`cell_thresholds`); a board whose cells were watched by different files says so in its notes.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from neural_trade.experiments.store import RESULT_FILE, RunStore

logger = logging.getLogger(__name__)

# the headline metrics every row aggregates, in display order; (store column, label, format)
METRICS: Tuple[Tuple[str, str, str], ...] = (
    ("sharpe_net", "net Sharpe", "{:+.3f}"),
    ("total_return", "net return", "{:+.2%}"),
    ("max_drawdown", "max drawdown", "{:.2%}"),
    ("n_trades", "trades", "{:.1f}"),
    ("buy_and_hold_return", "buy & hold return", "{:+.2%}"),
    ("random_percentile_return", "random-null percentile", "{:.0f}"),
)
RANK_METRIC = "sharpe_net"              # the ranking column: dev-fold net Sharpe after costs (D-020)
ROLES = ("dev", "test")


# ------------------------------------------------------------------ guard-rails
@dataclass(frozen=True)
class GuardRailSpec:
    """Thresholds a row's DEV aggregate must clear to be eligible as the winner (VISION "The
    yardstick"). ``None`` disables a threshold check. Passed explicitly by the caller (a scenario
    does not carry these yet, see the module docstring); ``DEFAULT_GUARD_RAILS`` applies otherwise.
    """
    max_drawdown_max: Optional[float] = None        # e.g. 0.25: dev mean max_drawdown must be <=
    min_trades: Optional[float] = 1.0                # dev mean n_trades must be >= (0-trade rows fail)
    require_beat_buy_and_hold: bool = True           # dev mean total_return > dev mean buy_and_hold_return
    require_beat_random_null: bool = True            # dev mean random-null percentile >= the line below
    random_null_percentile_min: float = 50.0


DEFAULT_GUARD_RAILS = GuardRailSpec()

_BLOCK_FIELDS = {"max_drawdown": "max_drawdown_max", "min_trades": "min_trades",
                 "random_null_percentile": "random_null_percentile_min",
                 "beat_buy_and_hold": "require_beat_buy_and_hold", "beat_random_null": "require_beat_random_null"}


def guard_rails_from_block(block: Optional[Mapping[str, Any]], **overrides: Any) -> Tuple[GuardRailSpec, str]:
    """The thresholds of a scenario's ``leaderboard:`` block (``Scenario.leaderboard``; keys missing
    from it keep today's defaults), then keyword ``overrides`` in the block's own key names (the CLI
    flags; ``None`` means not given). Returns the spec and a one-line description naming where each
    non-default value came from, for the table header."""
    values: Dict[str, Any] = {}
    note: List[str] = []
    for key, value in (block or {}).items():
        values[_BLOCK_FIELDS[key]] = value
        note.append(f"{key}={value} (scenario)")
    for key, value in overrides.items():
        if value is not None:
            values[_BLOCK_FIELDS[key]] = value
            note = [n for n in note if not n.startswith(f"{key}=")] + [f"{key}={value} (command-line override)"]
    return dataclasses.replace(DEFAULT_GUARD_RAILS, **values), ("; ".join(note) or "defaults")


def describe_guard_rails(spec: GuardRailSpec, source: str = "defaults") -> str:
    parts = [f"max drawdown <= {spec.max_drawdown_max:.0%}" if spec.max_drawdown_max is not None
             else "max drawdown not checked",
             f"trades >= {spec.min_trades:g} on the mean and on every dev fold" if spec.min_trades is not None
             else "trades not checked",
             "beat buy-and-hold" if spec.require_beat_buy_and_hold else "buy-and-hold not checked",
             f"random-null percentile >= {spec.random_null_percentile_min:g}" if spec.require_beat_random_null
             else "random null not checked"]
    return "; ".join(parts) + f" [thresholds: {source}]"


@dataclass(frozen=True)
class GuardRail:
    name: str
    description: str
    passed: bool
    detail: str


def _num(v: Optional[float]) -> Tuple[bool, str]:
    """(usable, reason): a missing or non-finite guard-rail value never passes, and says why."""
    if v is None:
        return False, "missing"
    if not math.isfinite(v):
        return False, f"non-finite ({v})"
    return True, ""


def _check_guard_rails(dev_values: Mapping[str, Optional[float]], spec: GuardRailSpec, n_dev_rows: int,
                        fold_trades: Optional[Mapping[int, float]] = None) -> List[GuardRail]:
    rails: List[GuardRail] = []
    if n_dev_rows == 0:
        rails.append(GuardRail("dev_data", "has at least one scored dev-fold cell", False,
                                "no scored dev-fold cell"))
        return rails
    # the ranking number itself must be a finite number, or the row has no rank to defend
    ok, why = _num(dev_values.get(RANK_METRIC))
    rails.append(GuardRail("ranking_value", "dev net Sharpe is a finite number", ok, "ok" if ok else why))

    def rail(name: str, desc: str, keys: Sequence[str], test, show) -> None:
        vals = [dev_values.get(k) for k in keys]
        bad = [f"{k} {why}" for k, (okv, why) in zip(keys, map(_num, vals)) if not okv]
        if bad:
            rails.append(GuardRail(name, desc, False, "; ".join(bad)))
        else:
            rails.append(GuardRail(name, desc, bool(test(*vals)), show(*vals)))

    if spec.max_drawdown_max is not None:
        rail("max_drawdown", f"dev max drawdown <= {spec.max_drawdown_max:.0%}", ["max_drawdown"],
             lambda dd: dd <= spec.max_drawdown_max, lambda dd: f"{dd:.2%}")
    if spec.min_trades is not None:
        rail("min_trades", f"dev trades >= {spec.min_trades:g} on the mean and on every dev fold", ["n_trades"],
             lambda nt: nt >= spec.min_trades, lambda nt: f"{nt:.1f}")
        # an idle fold is not averaged away: every dev fold must clear the activity threshold
        idle = [f"fold {f}: {v:.1f}" if math.isfinite(v) else f"fold {f}: non-finite ({v})"
                for f, v in sorted((fold_trades or {}).items())
                if not (math.isfinite(v) and v >= spec.min_trades)]
        if idle:
            rails[-1] = GuardRail("min_trades", rails[-1].description, False,
                                  f"{rails[-1].detail}; below {spec.min_trades:g} trades on " + ", ".join(idle))
    if spec.require_beat_buy_and_hold:
        rail("beat_buy_and_hold", "dev net return > dev buy-and-hold return",
             ["total_return", "buy_and_hold_return"], lambda tr, bh: tr > bh,
             lambda tr, bh: f"{tr:+.2%} vs {bh:+.2%}")
    if spec.require_beat_random_null:
        rail("beat_random_null", f"dev random-null percentile >= {spec.random_null_percentile_min:g}",
             ["random_percentile_return"], lambda pr: pr >= spec.random_null_percentile_min,
             lambda pr: f"{pr:.0f}")
    return rails


# ------------------------------------------------------------------ cost profile
COST_FIELDS = ("fee_bps", "half_spread_bps", "slippage_bps")


@dataclass(frozen=True)
class CostProfile:
    """The trading costs a stored net Sharpe was computed with, in bps per side (BacktestConfig's
    ``fee_bps``, ``half_spread_bps``, ``slippage_bps``)."""
    fee_bps: float
    half_spread_bps: float
    slippage_bps: float

    @property
    def per_side(self) -> float:
        return self.fee_bps + self.half_spread_bps + self.slippage_bps

    def key(self) -> Tuple[float, float, float]:
        return tuple(round(float(v), 9) for v in (self.fee_bps, self.half_spread_bps, self.slippage_bps))

    def short(self) -> str:
        return f"{self.per_side:g} bps/side"

    def text(self) -> str:
        if self.per_side == 0:
            return "0 bps/side (D-044)"
        return (f"{self.per_side:g} bps/side (fee {self.fee_bps:g} + half-spread {self.half_spread_bps:g} + "
                f"slippage {self.slippage_bps:g})")

    @classmethod
    def from_mapping(cls, m: Optional[Mapping[str, Any]]) -> Optional["CostProfile"]:
        """The profile when ``m`` names all three cost fields as finite numbers, else None."""
        if not isinstance(m, Mapping):
            return None
        try:
            vals = [float(m[k]) for k in COST_FIELDS]
        except (KeyError, TypeError, ValueError):
            return None
        return cls(*vals) if all(math.isfinite(v) for v in vals) else None


def default_cost_profile() -> CostProfile:
    """Today's ``BacktestConfig`` cost defaults (D-044: 0 per side)."""
    from neural_trade.strategy.backtest import BacktestConfig

    d = BacktestConfig()
    return CostProfile(d.fee_bps, d.half_spread_bps, d.slippage_bps)


def scenario_cost_profile(backtest: Optional[Mapping[str, Any]] = None) -> CostProfile:
    """The cost profile a scenario scores at today: the defaults with the spec's ``backtest:`` costs
    on top (the board's profile)."""
    base = default_cost_profile()
    over = {k: float(v) for k, v in (backtest or {}).items() if k in COST_FIELDS and v is not None}
    return dataclasses.replace(base, **over)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def cell_cost_profile(run_dir) -> Tuple[Optional[CostProfile], str]:
    """(profile, source) of one stored cell: its report's ``backtest.config`` (what the scorer used),
    else the explicit costs of ``meta.json``'s ``engine.backtest``, else (None, "unknown")."""
    run_dir = Path(run_dir)
    result = _read_json(run_dir / RESULT_FILE) or {}
    report = result.get("report")
    if report:
        prof = CostProfile.from_mapping(((_read_json(run_dir / report) or {}).get("backtest") or {}).get("config"))
        if prof is not None:
            return prof, "report"
    eng = (_read_json(run_dir / "meta.json") or {}).get("engine") or {}
    prof = CostProfile.from_mapping(eng.get("backtest"))
    return (prof, "meta.json engine.backtest") if prof is not None else (None, "unknown")


def _row_cost(r: Mapping[str, Any], store_root: Optional[Path]) -> Optional[CostProfile]:
    """A row's profile: its own cost columns when it carries them, else its run directory's files."""
    prof = CostProfile.from_mapping(r)
    if prof is not None or store_root is None or not r.get("run_dir"):
        return prof
    return cell_cost_profile(Path(store_root) / str(r["run_dir"]))[0]


def _configuration_cost(profiles: Sequence[Optional[CostProfile]]) -> Tuple[Optional[CostProfile], str]:
    """One configuration's profile over its scored cells: (the profile, its text) when every cell
    agrees, else (None, "mixed: ..." or "unknown")."""
    if not profiles:
        return None, "n/a (no scored cell)"
    counts: Dict[Any, int] = {}
    first: Dict[Any, Optional[CostProfile]] = {}
    for p in profiles:
        k = p.key() if p is not None else None
        counts[k] = counts.get(k, 0) + 1
        first.setdefault(k, p)
    if len(counts) == 1:
        p = first[next(iter(counts))]
        return (p, p.text()) if p is not None else (None, "unknown")
    parts = [f"{first[k].short() if k is not None else 'unknown'} on {n} cell{'s' * (n != 1)}"
             for k, n in counts.items()]
    return None, "mixed: " + ", ".join(parts)


# ------------------------------------------------------------------ superseded cells (NT-168)
SUPERSEDE_FILE = "supersede.json"
SUPERSEDE_SCHEMA_VERSION = 1
_SUPERSEDE_KEYS = ("old_run_id", "new_run_dir", "reason", "decision")
# the identity a re-run must share with the cell it replaces: the cell's, then the paired comparator's fingerprint
# (comparator.FINGERPRINT_FIELDS; the judged block is compared from meta.json, _judged_block), so that a re-run the
# comparator would not pair is no re-run on the board either (NT-441)
_SUPERSEDE_IDENTITY = ("scenario", "configuration", "fold", "seed", "role", "config_hash",
                       "dataset_sha256", "bar_minutes", "horizon_steps", "lookback")
_JUDGED_BLOCK_FIELDS = ("start", "stop", "first_timestamp", "last_timestamp")


RESCORE_MARK = "[r]"   # NT-171: beside the ranking value and on the bar of a row a recorded rescore fed


class SupersedeError(ValueError):
    """A supersede record cannot be applied exactly; the board is not built (never a silent fallback)."""


def read_supersedes(store_root, scenario: str) -> List[Dict[str, Any]]:
    """The records of ``<store_root>/scenarios/<scenario>/supersede.json`` ([] when there is no file), each with
    ``source`` (the file) added. A malformed file raises :class:`SupersedeError`."""
    from neural_trade.experiments.store import ENGINE_SUBTREE

    path = Path(store_root) / ENGINE_SUBTREE / scenario / SUPERSEDE_FILE
    if not path.is_file():
        return []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SupersedeError(f"{path}: not readable JSON: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema_version") != SUPERSEDE_SCHEMA_VERSION \
            or not isinstance(doc.get("supersedes"), list):
        raise SupersedeError(f"{path}: expected {{'schema_version': {SUPERSEDE_SCHEMA_VERSION}, 'supersedes': [...]}}")
    out = []
    for i, rec in enumerate(doc["supersedes"]):
        if not isinstance(rec, dict) or set(rec) != set(_SUPERSEDE_KEYS) \
                or not all(isinstance(rec[k], str) and rec[k].strip() for k in _SUPERSEDE_KEYS):
            raise SupersedeError(f"{path}: supersedes[{i}] must have exactly the non-empty strings "
                                 f"{list(_SUPERSEDE_KEYS)}, got {rec!r}")
        out.append({**rec, "source": path})
    return out


def _resolve_new_run(store_root: Path, text: str) -> Path:
    p = Path(text)
    return p if p.is_absolute() else Path(store_root).resolve().parent / p


def _run_meta(run_dir: Path) -> Dict[str, Any]:
    try:
        meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _judged_block(run_dir: Path) -> Tuple[Any, ...]:
    """(start, stop, first_timestamp, last_timestamp) of the run's judged block (``meta.json`` "blocks"."test"),
    the bounds the paired comparator pairs on (``comparator._block_fingerprint``); None where not recorded."""
    block = (_run_meta(run_dir).get("blocks") or {}).get("test") or {}
    return tuple(block.get(k) for k in _JUDGED_BLOCK_FIELDS)


def _refuse_chains(store_root: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """A record whose old cell is another record's re-run (a chain: X replaced by Y, Y by Z) raises
    :class:`SupersedeError`, with the same message whatever the records' order in the file: one record from X to Z
    says the same, and every reader then names the cell it replaces (NT-441). A re-run's id is its ``meta.json`` run
    id (its directory's name when it has none, or when it is missing; a missing re-run is refused later as missing).
    A record whose re-run is its own old cell is no chain, and two records for one cell are refused as such later."""
    by_new: Dict[str, List[Mapping[str, Any]]] = {}
    for rec in records:
        new_dir = _resolve_new_run(store_root, rec["new_run_dir"])
        by_new.setdefault(str(_run_meta(new_dir).get("run_id") or new_dir.name), []).append(rec)
    links = [(prev, rec) for rec in records for prev in by_new.get(rec["old_run_id"], ())
             if prev["old_run_id"] != rec["old_run_id"]]
    if links:
        prev, rec = min(links, key=lambda pr: (str(pr[1]["old_run_id"]), str(pr[0]["old_run_id"]),
                                               str(pr[1]["new_run_dir"]), str(pr[0]["new_run_dir"])))
        raise SupersedeError(
            f"{rec['source']}: {rec['old_run_id']}: a chain of records: {prev['old_run_id']} is replaced by "
            f"{rec['old_run_id']} ({prev['new_run_dir']}), and this record replaces {rec['old_run_id']} by "
            f"{rec['new_run_dir']}; write one record from {prev['old_run_id']} to {rec['new_run_dir']} and remove "
            f"the other ({len(links)} link{'s' * (len(links) != 1)} of a chain in this file)")


def _scenario_cell(store_root: Path, scenario: str, run_id: str) -> Optional[Dict[str, Any]]:
    """The row of the cell ``run_id`` of ``scenario``, read from its run directory in the store at ``store_root`` (the
    whole scenario, whichever of its rows a reader holds), or None when the scenario holds no such cell. The run
    directory is named by its run id; any other directory of the scenario is read only when that one is not it."""
    from neural_trade.experiments.store import ENGINE_SUBTREE, is_engine_run_dir, read_run

    base = Path(store_root) / ENGINE_SUBTREE / scenario
    if not base.is_dir():
        return None
    named = base / run_id
    for d in [named] + sorted(d for d in base.iterdir() if d != named):
        if d.is_dir() and is_engine_run_dir(d):
            row = read_run(d, store_root)[0]
            if row.get("run_id") == run_id:
                return row
    return None


def apply_supersedes(rows: Sequence[Mapping[str, Any]], store_root) -> Tuple[List[Dict[str, Any]], List[str]]:
    """``rows`` with every recorded supersede of their scenarios applied (see the module docstring), and one note
    per applied record naming both cells. The new cell's row carries ``run_dir`` as an absolute path and
    ``superseded_run_id``; the old cell's row is left out. Raises :class:`SupersedeError`.

    **Every record is checked, whichever cells ``rows`` holds (NT-441).** A record whose old cell is not among
    ``rows`` is checked against the whole scenario in the store, with the same errors (the scenario must hold the
    cell; the new run must be a scored re-run of it), and changes none of the rows. A record already applied to
    ``rows`` (its re-run, carrying ``superseded_run_id``, stands in the old cell's place) is not applied again. So a
    part of a scenario that was chosen by the cells' identity (configuration, fold, seed, role), or after the records
    were applied, gets the same cells as the scenario's whole board. A part chosen by anything else (status, say)
    before the records were applied can leave out a replaced cell, and with it its re-run: take parts through
    :func:`scenario_rows`, which applies the records to the whole scenario first."""
    from neural_trade.experiments.store import read_run

    out = [dict(r) for r in rows]
    notes: List[str] = []
    root = Path(store_root)
    for scenario in dict.fromkeys(str(r.get("scenario")) for r in out):
        records = read_supersedes(root, scenario)
        _refuse_chains(root, records)
        seen: Dict[str, str] = {}
        for rec in records:
            old_id, where = rec["old_run_id"], f"{rec['source']}: {rec['old_run_id']}"
            if old_id in seen:
                raise SupersedeError(f"{where}: superseded twice ({seen[old_id]} and {rec['new_run_dir']})")
            seen[old_id] = rec["new_run_dir"]
            mine = [r for r in out if str(r.get("scenario")) == scenario]
            done = [r for r in mine if r.get("superseded_run_id") == old_id]
            if done:
                # applied already (these rows came from this function): the old cell stays out, the note stays
                out = [r for r in out if str(r.get("scenario")) != scenario or r.get("run_id") != old_id]
                notes += [str(r["supersede_note"]) for r in done[:1] if r.get("supersede_note")]
                continue
            old = [r for r in mine if r.get("run_id") == old_id]
            old_row = old[0] if old else _scenario_cell(root, scenario, old_id)
            if old_row is None:
                raise SupersedeError(f"{where}: the scenario {scenario!r} holds no cell with this run id")
            new_dir = _resolve_new_run(root, rec["new_run_dir"])
            if not (new_dir / "meta.json").is_file():
                raise SupersedeError(f"{where}: the new run {rec['new_run_dir']} is missing ({new_dir} has no "
                                     "meta.json)")
            new, new_scores = read_run(new_dir, new_dir.parent.parent.parent)
            if new.get("status") != "done":
                raise SupersedeError(f"{where}: the new run {rec['new_run_dir']} is not scored "
                                     f"(status {new.get('status')})")
            if not any(v is not None for v in new_scores.values()):
                raise SupersedeError(f"{where}: the new run {rec['new_run_dir']} is not scored (status done, but its "
                                     f"{RESULT_FILE} holds no score)")
            old_dir = Path(str(old_row.get("run_dir") or ""))
            old_dir = old_dir if old_dir.is_absolute() else root / old_dir
            # the old cell's identity from its own files where they are (as the comparator reads them; an index row
            # made before a column existed holds NULL there), else from its row
            files = read_run(old_dir, root)[0] if (old_dir / "meta.json").is_file() else {}
            was = {k: files.get(k) if files.get(k) is not None else old_row.get(k) for k in _SUPERSEDE_IDENTITY}
            differ = [f"{k} {was[k]!r} vs {new.get(k)!r}" for k in _SUPERSEDE_IDENTITY
                      if was[k] is not None and new.get(k) is not None and was[k] != new.get(k)]
            old_block, new_block = _judged_block(old_dir), _judged_block(new_dir)
            if any(a is not None and b is not None and a != b for a, b in zip(old_block, new_block)):
                differ.append(f"judged block {old_block!r} vs {new_block!r} (meta.json blocks.test "
                              f"{', '.join(_JUDGED_BLOCK_FIELDS)})")
            differ += [f"{k} missing on the new run" for k in ("scenario", "configuration", "fold", "seed", "role")
                       if new.get(k) is None]
            if differ:
                raise SupersedeError(f"{where}: the new run {rec['new_run_dir']} is not a re-run of the same cell: "
                                     + "; ".join(differ))
            if not old:
                continue                     # checked; the cell is not among these rows (another configuration's)
            note = (f"`{scenario}` / `{new.get('configuration')}` fold {new.get('fold')} seed {new.get('seed')}: "
                    f"cell {old_id} is superseded by {rec['new_run_dir']} ({rec['decision']}: {rec['reason']}); "
                    "the old cell stays in the store and is left out of every number on this board.")
            new.update(run_dir=new_dir.resolve().as_posix(), superseded_run_id=old_id, supersede_note=note)
            # in the old cell's place (first-seen order decides ties); a copy of the new run in this store goes
            out = [new if r is old[0] else r for r in out if r is old[0] or r.get("run_id") != new["run_id"]]
            notes.append(note)
    return out, notes


def scenario_rows(store: RunStore, scenario: str, *,
                  keep: Optional[Callable[[Mapping[str, Any]], bool]] = None) -> List[Dict[str, Any]]:
    """Every cell of ``scenario`` in ``store``'s index with the scenario's supersede records applied
    (:func:`apply_supersedes`, :class:`SupersedeError` when one cannot be applied), then the rows ``keep`` selects
    (default: all). A reader that takes part of a scenario (one trial of a sweep, one configuration) takes it here, so
    the part holds the same cells as the scenario's whole board: a re-run in the place of the cell it replaces, the
    old cell nowhere, whatever ``keep`` tests (NT-441)."""
    rows, _ = apply_supersedes(store.index.rows(scenario), store.root)
    return [r for r in rows if keep is None or keep(r)]


def _split_duplicates(done: Sequence[Mapping[str, Any]]) -> Tuple[List[Mapping[str, Any]], List[str]]:
    """(the scored cells without a duplicate (fold, seed), a description of each duplicate pair)."""
    groups: Dict[Tuple[Any, Any], List[Mapping[str, Any]]] = {}
    for r in done:
        groups.setdefault((r.get("fold"), r.get("seed")), []).append(r)
    dup = {k: v for k, v in groups.items() if len(v) > 1 and k[0] is not None and k[1] is not None}
    if not dup:
        return list(done), []
    keep = [r for r in done if (r.get("fold"), r.get("seed")) not in dup]
    text = [f"fold {f} seed {s}: {len(v)} scored cells ("
            + ", ".join(str(r.get("run_id") or r.get("run_dir") or "?") for r in v) + ")"
            for (f, s), v in sorted(dup.items(), key=lambda kv: (int(kv[0][0]), int(kv[0][1])))]
    return keep, text


# ------------------------------------------------------------------ recorded rescores (NT-171)
RESCORE_RULE_HASH = "matched by predictions hash"
RESCORE_RULE_STAMPS = "matched by run id and time order: no predictions hash recorded"
_RESCORE_METRICS = {"sharpe_net": "sharpe_net", "total_return": "total_return", "max_drawdown": "max_drawdown",
                    "n_trades": "n_trades", "buy_and_hold_return": "buy_and_hold/total_return",
                    "random_percentile_return": "random_same_freq/percentile_total_return"}


def _stamp(text: Any) -> Optional[str]:
    """A UTC stamp as ``YYYYMMDDTHHMMSS`` (from the store's compact ``20260930T081536Z`` or an ISO time), else None."""
    import re

    m = re.match(r"^(\d{4})-?(\d{2})-?(\d{2})T(\d{2}):?(\d{2}):?(\d{2})", str(text or ""))
    return "".join(m.groups()[:3]) + "T" + "".join(m.groups()[3:]) if m else None


def recorded_rescores(store_root, scenario: str) -> List[Dict[str, Any]]:
    """Every recorded rescore of ``scenario`` (``<store>/scenarios/<scenario>/rescore/*/meta.json``), newest first
    by its own stamp (``created_utc``, then the directory name; never a file time). Unreadable ones are skipped."""
    from neural_trade.experiments.rescore import RESCORE_SUBDIR
    from neural_trade.experiments.store import ENGINE_SUBTREE

    base = Path(store_root) / ENGINE_SUBTREE / scenario / RESCORE_SUBDIR
    out = []
    for d in sorted(base.iterdir()) if base.is_dir() else ():
        meta = _read_json(d / "meta.json")
        if not isinstance(meta, dict) or not isinstance(meta.get("cells"), list) \
                or not isinstance(meta.get("configurations"), list) or not (d / "cells.csv").is_file():
            continue
        out.append({"dir": d, "name": d.name, "meta": meta, "stamp": _stamp(meta.get("created_utc")) or ""})
    return sorted(out, key=lambda r: (r["stamp"], r["name"]), reverse=True)


def _strategy_key(name: str, params: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
    """(strategy, its parameters with the class defaults filled, without the fields a calibration fit sets), or None
    for an unknown strategy."""
    from neural_trade.strategy.strategies import Strategies

    try:
        cls = Strategies.get(name)
    except Exception:  # noqa: BLE001 - an unregistered name matches nothing
        return None
    fitted = {"long_above", "short_below", "median", *getattr(cls, "fitted_fields", ())}
    full: Dict[str, Any] = {}
    if dataclasses.is_dataclass(cls):
        for f in dataclasses.fields(cls):
            if f.default is not dataclasses.MISSING:
                full[f.name] = f.default
    full.update(params or {})
    return name, json.dumps({k: v for k, v in sorted(full.items()) if k not in fitted}, sort_keys=True, default=str)


def _backtest_full(params: Mapping[str, Any]) -> Dict[str, Any]:
    """BacktestConfig's fields with ``params`` on top (an unknown key is kept, so it shows as a difference)."""
    from neural_trade.strategy.backtest import BacktestConfig

    return {**{f.name: f.default for f in dataclasses.fields(BacktestConfig)}, **dict(params or {})}


def _setup_costs(run_dir: Path) -> Dict[str, float]:
    """The run's setup costs from its config.yaml (as the rescore read them; {} for a run before NT-041)."""
    from neural_trade.experiments.rescore import _cost_profile

    return _cost_profile(run_dir)


def _csv_rows(path: Path) -> List[Dict[str, str]]:
    import csv

    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _csv_number(text: Any) -> Optional[float]:
    if text is None or str(text).strip() == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _cell_bar_minutes(run_dir: Path, meta: Mapping[str, Any]) -> float:
    """The bar size the cell was scored at, read as the rescore reads it (``RESAMPLE_MINUTES`` of config.yaml)."""
    from neural_trade.experiments.rescore import _bar_minutes

    return float(_bar_minutes(run_dir, meta))


def _sha256(path: Path) -> Optional[str]:
    import hashlib

    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


class _RescoreReader:
    """Finds, per scored cell, the recorded rescore that gives its numbers at the board's cost profile."""

    def __init__(self, store_root: Path, board: CostProfile):
        self.root = Path(store_root)
        self.board = board
        self._by_scenario: Dict[str, List[Dict[str, Any]]] = {}
        self._csv: Dict[Path, Dict[Tuple[str, str], Dict[str, str]]] = {}
        self._hash: Dict[Path, Optional[str]] = {}

    def _sha256(self, path: Path) -> Optional[str]:
        """A file's sha256, read once per board (several rescores may name the same predictions)."""
        if path not in self._hash:
            self._hash[path] = _sha256(path)
        return self._hash[path]

    def _records(self, scenario: str) -> List[Dict[str, Any]]:
        if scenario not in self._by_scenario:
            self._by_scenario[scenario] = recorded_rescores(self.root, scenario)
        return self._by_scenario[scenario]

    def _row(self, rec: Dict[str, Any], config_id: str, run_id: str) -> Optional[Dict[str, str]]:
        path = rec["dir"] / "cells.csv"
        if path not in self._csv:
            self._csv[path] = {(r.get("config_id", ""), r.get("run_id", "")): r for r in _csv_rows(path)}
        return self._csv[path].get((config_id, run_id))

    def find(self, row: Mapping[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
        """(the row's numbers from the newest usable rescore, or None; the refusals met on the way, each with its
        reason). A rescore that does not cover the cell, has no configuration of its strategy at the board's
        profile, is no refusal: it simply does not apply."""
        refusals: List[str] = []
        run_dir = self.root / str(row["run_dir"])
        run_id = str(row.get("run_id") or "")
        meta = _read_json(run_dir / "meta.json") or {}
        eng = meta.get("engine") or {}
        strat = eng.get("strategy") or {}
        want = _strategy_key(str(strat.get("name") or row.get("strategy") or ""), strat.get("params") or {})
        if want is None:
            return None, refusals
        cell_bt = _backtest_full(eng.get("backtest") or {})
        finished = _stamp((_read_json(run_dir / RESULT_FILE) or {}).get("finished_utc"))
        setup = None
        bar: Optional[float] = None
        for rec in self._records(str(row.get("scenario"))):
            m, name = rec["meta"], rec["name"]
            entries = [c for c in m["cells"] if isinstance(c, dict)
                       and (c.get("run_id") == run_id or c.get("run_dir") == row.get("run_dir"))]
            if not entries:
                continue
            c = entries[0]
            if c.get("run_id") != run_id or c.get("run_dir") != row.get("run_dir"):
                refusals.append(f"{name}: it read run {c.get('run_id')} at {c.get('run_dir')}, not this cell's "
                                f"{run_id} at {row.get('run_dir')} (other predictions)")
                continue
            if not rec["stamp"] or not finished:
                # the order cannot be shown without both stamps, so the rescore is not trusted (NT-171)
                refusals.append(f"{name}: " + ("it records no created_utc" if not rec["stamp"] else
                                               "the cell's result records no finished_utc")
                                + ", so it cannot be shown to come after the cell was scored")
                continue
            if rec["stamp"] < finished:
                refusals.append(f"{name}: made {rec['stamp']}, before the cell was scored ({finished}): not from "
                                "the cell's stored predictions")
                continue
            hashes = c.get("predictions_sha256")
            if isinstance(hashes, dict) and hashes:
                bad = [f for f, h in hashes.items() if self._sha256(run_dir / str(f)) != h]
                if bad:
                    refusals.append(f"{name}: its recorded predictions hash differs from the cell's files ({bad})")
                    continue
                rule = RESCORE_RULE_HASH
            else:   # a rescore made before NT-445 recorded no hash: the run id, directory and stamps decide
                rule = RESCORE_RULE_STAMPS
            if bar is None:
                bar = _cell_bar_minutes(run_dir, meta)
            if _csv_number(c.get("bar_minutes")) != bar:
                # NT-445: the backtest annualises by the bar size, so another bar size is another setting
                refusals.append(f"{name}: " + ("it records no bar size for this cell" if c.get("bar_minutes") is None
                                               else f"it backtested {c.get('bar_minutes')}-minute bars, the cell's "
                                                    f"are {bar:g}-minute"))
                continue
            if setup is None:
                setup = _setup_costs(run_dir)
            scen_bt = dict(m.get("scenario_backtest") or {})
            seeds_override = m.get("random_seeds_override")
            for conf in m["configurations"]:
                if not isinstance(conf, dict) or _strategy_key(str(conf.get("strategy")),
                                                               conf.get("params") or {}) != want:
                    continue
                merged = {**scen_bt, **dict(conf.get("backtest") or {})}
                prof = CostProfile.from_mapping({**_backtest_full({}), **setup, **merged})
                if prof is None or prof.key() != self.board.key():
                    continue
                rb = _backtest_full({**merged, **({"random_seeds": int(seeds_override)}
                                                  if seeds_override is not None else {})})
                other = [k for k in sorted(set(rb) | set(cell_bt))
                         if k not in COST_FIELDS and k not in ("random_seeds", "bar_minutes") and rb.get(k) != cell_bt.get(k)]
                if other:
                    refusals.append(f"{name} ({conf.get('id')}): backtest settings differ from the cell's: "
                                    + ", ".join(f"{k} {rb.get(k)!r} vs {cell_bt.get(k)!r}" for k in other))
                    continue
                csv_row = self._row(rec, str(conf.get("id")), run_id)
                if csv_row is None:
                    refusals.append(f"{name} ({conf.get('id')}): cells.csv has no row for this cell")
                    continue
                values = {col: _csv_number(csv_row.get(src)) for col, src in _RESCORE_METRICS.items()}
                if values["sharpe_net"] is None:
                    refusals.append(f"{name} ({conf.get('id')}): no net Sharpe in cells.csv")
                    continue
                note = f"{name} ({conf.get('id')}; {rule})"
                null = None
                if rb.get("random_seeds") != cell_bt.get("random_seeds"):
                    null = f"{rb.get('random_seeds')} seeds (the cells': {cell_bt.get('random_seeds')})"
                    note += f", random null of {null}"
                return {**values, **{k: getattr(prof, k) for k in COST_FIELDS}, "rescore": note,
                        "rescore_name": name, "rescore_null": null}, refusals
        return None, refusals


def expected_dev_folds(rows: Iterable[Mapping[str, Any]], spec_folds: Optional[Iterable[int]] = None
                       ) -> Tuple[int, ...]:
    """The scenario's dev folds: every fold a cell (any status, any configuration) ran on in the dev
    role, plus the spec's negative folds other than -1 (always the test fold)."""
    folds = {int(r["fold"]) for r in rows if r.get("role") == "dev" and r.get("fold") is not None}
    folds |= {int(f) for f in (spec_folds or ()) if int(f) < -1}
    return tuple(sorted(folds))


def _fold_coverage(rows: Sequence[Mapping[str, Any]], expected: Sequence[int], *, board_wide: bool = False
                   ) -> Optional[GuardRail]:
    """A scored cell on every expected dev fold. ``board_wide``: the expected set is the whole board's (several
    scenarios share one board, NT-179); the detail then names the folds this configuration's scenario ran, and
    a dev fold outside the set fails too (its mean would be taken over other folds than its rivals')."""
    if not expected:
        return None
    scored = {int(r["fold"]) for r in rows if r.get("status") == "done" and r.get("role") == "dev"
              and r.get("fold") is not None}
    missing = [f for f in expected if f not in scored]
    extra = sorted({int(r["fold"]) for r in rows if r.get("role") == "dev" and r.get("fold") is not None}
                   - set(expected)) if board_wide else []
    desc = (f"a scored cell on every dev fold of the board ({len(expected)}), the same folds for every scenario"
            if board_wide else f"a scored cell on every dev fold of the scenario ({len(expected)})")
    if not missing and not extra:
        return GuardRail("fold_coverage", desc, True, f"{len(expected)} of {len(expected)} dev folds")
    why = []
    for f in missing:
        st = sorted({str(r.get("status") or "incomplete") for r in rows if r.get("fold") == f})
        why.append(f"fold {f} ({', '.join(st) if st else 'no cell'})")
    detail = f"{len(expected) - len(missing)} of {len(expected)} dev folds"
    if why:
        detail += "; missing " + ", ".join(why)
    if extra:
        detail += f"; ran dev folds outside the board's set: {extra}"
    if board_wide:
        detail += f" (the board's dev folds are {list(expected)})"
    return GuardRail("fold_coverage", desc, False, detail)


# ------------------------------------------------------------------ aggregation
def _mean(v: Sequence[float]) -> float:
    """Mean that tolerates nan / inf (``statistics.mean`` raises on nan): a non-finite value stays
    visible in the aggregate so a guard-rail can name it."""
    return sum(v) / len(v)


def _stdev(v: Sequence[float]) -> float:
    if not all(math.isfinite(x) for x in v):
        return float("nan")
    m = _mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


@dataclass(frozen=True)
class RoleAggregate:
    """One role's (dev or test) aggregate over a configuration's cells: the mean of each fold's
    seed-mean (``values``), the sample standard deviation across fold means (``spread``, None with
    fewer than two folds with data) -- D-046's unit of inference is the fold -- and, for re-runs,
    the number of seeds per fold (``seeds_per_fold``) and the mean over folds of the standard
    deviation across a fold's seeds (``seed_spread``, None when no fold has two seeds)."""
    n_folds: int
    n_rows: int
    folds: Tuple[int, ...]
    values: Dict[str, Optional[float]] = field(default_factory=dict)
    spread: Dict[str, Optional[float]] = field(default_factory=dict)
    seeds_per_fold: Tuple[int, ...] = ()
    seed_spread: Dict[str, Optional[float]] = field(default_factory=dict)
    fold_values: Dict[str, Dict[int, float]] = field(default_factory=dict)   # column -> fold -> seed-mean

    @property
    def n_seeds(self) -> int:
        """Seeds per fold (the largest count over folds; a re-run with 3 seeds says 3)."""
        return max(self.seeds_per_fold, default=0)


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> RoleAggregate:
    folds = sorted({int(r["fold"]) for r in rows if r.get("fold") is not None})
    values: Dict[str, Optional[float]] = {}
    spread: Dict[str, Optional[float]] = {}
    seed_spread: Dict[str, Optional[float]] = {}
    fold_values: Dict[str, Dict[int, float]] = {}
    for col, _, _ in METRICS:
        fold_means, seed_sds = [], []
        fold_values[col] = {}
        for f in folds:
            seed_vals = [r[col] for r in rows if r.get("fold") == f and r.get(col) is not None]
            if seed_vals:
                fold_means.append(_mean(seed_vals))
                fold_values[col][f] = fold_means[-1]
            if len(seed_vals) >= 2:
                seed_sds.append(_stdev(seed_vals))
        values[col] = _mean(fold_means) if fold_means else None
        spread[col] = _stdev(fold_means) if len(fold_means) >= 2 else None
        seed_spread[col] = _mean(seed_sds) if seed_sds else None
    seeds_per_fold = tuple(len({r.get("seed") for r in rows if r.get("fold") == f}) for f in folds)
    return RoleAggregate(n_folds=len(folds), n_rows=len(rows), folds=tuple(folds), values=values, spread=spread,
                         seeds_per_fold=seeds_per_fold, seed_spread=seed_spread,
                         fold_values=fold_values)


# ------------------------------------------------------------------ rows
@dataclass(frozen=True)
class LeaderboardRow:
    scenario: str
    configuration: str
    status: str                              # "done" | "failed" | "incomplete"
    dev: RoleAggregate
    test: RoleAggregate
    guard_rails: Tuple[GuardRail, ...]
    disqualified: bool
    dataset_fingerprint: Optional[str]       # meta.json dataset.sha256, or None ("n/a"; NT-041)
    bar_minutes: Optional[float]
    horizon_steps: Optional[Tuple[int, ...]]
    strategy: Optional[str]
    n_cells: int
    n_failed: int
    errors: Tuple[str, ...] = ()
    rank: Optional[int] = None               # filled in by build_leaderboard / set_ranks
    n_incomplete: int = 0
    cost_profile: Optional[CostProfile] = None   # None: unknown, mixed or no scored cell (see cost_text)
    cost_text: str = "unknown"
    board_cost: Optional[CostProfile] = None     # the profile the board ranks at (the scenario's)
    cost_comparable: bool = True
    is_winner: bool = False                  # the top row that is not disqualified
    dataset_first: Optional[str] = None      # NT-041: the fingerprint's first / last bar and bar count
    dataset_last: Optional[str] = None
    dataset_n_bars: Optional[int] = None
    symbol: Optional[str] = None             # NT-041: the setup in wall-clock units
    window_minutes: Optional[float] = None
    horizon_minutes: Optional[Tuple[float, ...]] = None
    # NT-327 (D-074): the training monitor's alarms over the configuration's cells, read from each cell's
    # run directory (alarms.jsonl; monitor.json says the monitor ran). A hard alarm stops its cell, which then
    # shows as failed with the detector's name; soft alarms are recorded and shown here, they never disqualify.
    alarms_text: str = "n/a (the monitor did not run)"
    alarm_cells_monitored: int = 0
    alarm_cells_soft: int = 0
    alarm_cells_hard: int = 0
    alarm_thresholds: Tuple[str, ...] = ()       # NT-364: the thresholds files that watched the monitored cells
    superseded: Tuple[str, ...] = ()             # NT-168: one note per cell replaced by its re-run (both ids)
    duplicates: Tuple[str, ...] = ()             # NT-168: each duplicate (fold, seed) pair, left out of the numbers
    n_rescored: int = 0                          # NT-171: scored cells whose numbers come from a recorded rescore
    rescores: Tuple[str, ...] = ()               # the rescores (directory and configuration) that fed them
    rescore_refusals: Tuple[str, ...] = ()       # rescores refused for a cell of this row, with the reason
    rescore_null: str = ""                       # 'random null of 20 seeds (the cells': 100) in k of n rescored cells'


def _first(rows: Sequence[Mapping[str, Any]], key: str):
    for r in rows:
        v = r.get(key)
        if v is not None:
            return v
    return None


def _horizon_steps(rows: Sequence[Mapping[str, Any]]) -> Optional[Tuple[int, ...]]:
    raw = _first(rows, "horizon_steps")
    if raw is None:
        return None
    try:
        return tuple(int(x) for x in json.loads(raw))
    except (ValueError, TypeError):
        return None


def _horizon_minutes(rows: Sequence[Mapping[str, Any]]) -> Optional[Tuple[float, ...]]:
    raw = _first(rows, "horizon_minutes")
    if raw is None:
        return None
    try:
        return tuple(float(x) for x in json.loads(raw))
    except (ValueError, TypeError):
        return None


def cell_alarms(run_dir) -> Optional[Dict[str, Any]]:
    """The monitor's alarm summary of one cell (``telemetry.alarms.alarm_summary``), or None when the monitor
    did not run there (no ``monitor.json`` and no ``alarms.jsonl``)."""
    from neural_trade.telemetry.alarms import ALARMS_FILE, alarm_summary, read_alarms

    d = Path(run_dir)
    if not (d / "monitor.json").is_file() and not (d / ALARMS_FILE).is_file():
        return None
    return alarm_summary(read_alarms(d))


THRESHOLDS_NOT_RECORDED = "not recorded"


def cell_thresholds(run_dir) -> Optional[str]:
    """The monitor thresholds file that watched one cell (NT-364), from its ``monitor.json``: the registered name
    (``v1``, ``v2``, ...), else the recorded file path (a file loaded by path, such as v6), ``"built in memory"`` when
    the monitor recorded no file, :data:`THRESHOLDS_NOT_RECORDED` when the monitor ran but its record names nothing.
    A monitor.json written before NT-333's ``thresholds_file`` (it records only ``thresholds_path`` and the sha256)
    means v1, the file every run used then (``STORED_CONFIG_FILL``; as ``telemetry.run_view`` reads it). None when
    the monitor did not run (no ``monitor.json`` and no ``alarms.jsonl``)."""
    from neural_trade.core.config import MONITOR_THRESHOLDS_FILES, STORED_CONFIG_FILL
    from neural_trade.telemetry.alarms import ALARMS_FILE

    d = Path(run_dir)
    if not (d / "monitor.json").is_file():
        return THRESHOLDS_NOT_RECORDED if (d / ALARMS_FILE).is_file() else None
    mon = _read_json(d / "monitor.json")
    if not isinstance(mon, dict):
        return THRESHOLDS_NOT_RECORDED
    if mon.get("thresholds"):
        return str(mon["thresholds"])
    by_file = {v: k for k, v in MONITOR_THRESHOLDS_FILES.items()}
    if "thresholds_file" in mon:
        f = mon["thresholds_file"]
        return by_file.get(str(f), str(f)) if f else "built in memory"
    if mon.get("thresholds_path") or mon.get("thresholds_sha256"):
        return str(STORED_CONFIG_FILL["MONITOR_THRESHOLDS"])
    return THRESHOLDS_NOT_RECORDED


def _counted(values: Sequence[str]) -> str:
    counts: Dict[str, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    if len(counts) == 1:
        return next(iter(counts))
    return ", ".join(f"{k} ({n})" for k, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def alarm_columns(rows: Sequence[Mapping[str, Any]], store_root: Optional[Path]) -> Dict[str, Any]:
    """The alarm fields of one configuration's row: the cells the monitor ran in, the cells with a soft and a
    hard alarm, the thresholds files that watched them (NT-364), and the text of the table column."""
    dirs = [Path(store_root) / str(r["run_dir"]) for r in rows if store_root is not None and r.get("run_dir")]
    pairs = [(cell_alarms(d), cell_thresholds(d)) for d in dirs]
    pairs = [(s, t) for s, t in pairs if s is not None]
    sums = [s for s, _ in pairs]
    if not sums:
        return {}
    versions = tuple(sorted({t or THRESHOLDS_NOT_RECORDED for _, t in pairs}))
    thresholds = "thresholds " + _counted([t or THRESHOLDS_NOT_RECORDED for _, t in pairs])
    soft = [x for x in sums if x["soft"]]
    hard = [x for x in sums if x["hard"]]
    names: Dict[str, int] = {}
    for x in sums:
        for d in x["detectors"]:
            names[d] = names.get(d, 0) + 1
    if not names:
        text = f"none ({len(sums)} cell{'s' * (len(sums) != 1)} monitored; {thresholds})"
    else:
        parts = []
        if soft:
            parts.append(f"soft in {len(soft)} of {len(sums)} cells")
        if hard:
            parts.append(f"HARD in {len(hard)} of {len(sums)} cells")
        text = (", ".join(parts) + ": " + ", ".join(f"{d} ({n})" for d, n in sorted(names.items(), key=lambda kv: (-kv[1], kv[0])))
                + f"; {thresholds}")
    return {"alarms_text": text, "alarm_cells_monitored": len(sums), "alarm_cells_soft": len(soft),
            "alarm_cells_hard": len(hard), "alarm_thresholds": versions}


def _configuration_row(scenario: str, configuration: str, rows: Sequence[Mapping[str, Any]],
                        guard_rails: GuardRailSpec, *, board_cost: CostProfile, dev_folds: Sequence[int],
                        store_root: Optional[Path], board_wide_folds: bool = False,
                        rescores: Optional[_RescoreReader] = None) -> LeaderboardRow:
    done = [r for r in rows if r.get("status") == "done"]
    failed = [r for r in rows if r.get("status") == "failed"]
    n_incomplete = len(rows) - len(done) - len(failed)
    if rows and len(failed) == len(rows):
        status = "failed"
    elif done:
        status = "done"
    else:
        status = "incomplete"
    # NT-168: a duplicate (fold, seed) is never averaged as a seed; both cells leave the numbers
    scored, duplicates = _split_duplicates(done)
    coverage_rows = [r for r in rows if r.get("status") != "done" or any(r is k for k in scored)]
    # NT-171: a cell scored at another profile than the board's takes its numbers from a recorded rescore
    profiles = [_row_cost(r, store_root) for r in scored]
    fed: List[str] = []
    nulls: List[str] = []
    refusals: List[str] = []
    if rescores is not None:
        for i, (r, p) in enumerate(zip(scored, profiles)):
            if (p is not None and p.key() == board_cost.key()) or not r.get("run_dir"):
                continue
            got, why = rescores.find(r)
            refusals += [f"{r.get('run_id')}: {w}" for w in why]
            if got is not None:
                scored[i] = {**r, **{k: got[k] for k in _RESCORE_METRICS}}
                profiles[i] = CostProfile.from_mapping(got)
                fed.append(got["rescore"])
                if got.get("rescore_null"):
                    nulls.append(got["rescore_null"])
    dev_agg = _aggregate([r for r in scored if r.get("role") == "dev"])
    test_agg = _aggregate([r for r in scored if r.get("role") == "test"])
    rails = _check_guard_rails(dev_agg.values, guard_rails, dev_agg.n_rows,
                          dev_agg.fold_values.get("n_trades"))
    if nulls:   # NT-171: the percentile of a fed row is not on the cells' own random null
        null_text = _null_text(nulls, len(fed))
        rails = [dataclasses.replace(g, detail=f"{g.detail} ({null_text})") if g.name == "beat_random_null" else g
                 for g in rails]
    coverage = _fold_coverage(coverage_rows, dev_folds, board_wide=board_wide_folds)
    if coverage is not None:
        rails.append(coverage)
    if duplicates:
        rails.append(GuardRail("duplicate_cells", "one scored cell per (fold, seed)", False,
                               "left out of the numbers: " + "; ".join(duplicates)
                               + " (record a supersede to choose one)"))
    cost, cost_text = _configuration_cost(profiles)
    if fed:
        cost_text += (f"; {len(fed)} of {len(scored)} scored cells from a recorded rescore: "
                      + _counted(fed))
    comparable = cost is not None and cost.key() == board_cost.key()
    if done:
        rails.append(GuardRail(
            "cost_profile", f"stored net Sharpe computed at the board's cost profile ({board_cost.short()})",
            comparable, cost_text if comparable else
            f"not comparable: {cost_text}; the board ranks at {board_cost.text()}"))
    if status != "done":
        errs = "; ".join(sorted({r["error"] for r in failed if r.get("error")}))
        rails.insert(0, GuardRail("status", "the configuration has a scored cell", False,
                                   status + (f": {errs}" if errs else "")))
    disqualified = status != "done" or any(not g.passed for g in rails)
    errors = tuple(sorted({r["error"] for r in failed if r.get("error")}))
    return LeaderboardRow(
        scenario=scenario, configuration=configuration, status=status, dev=dev_agg, test=test_agg,
        guard_rails=tuple(rails), disqualified=disqualified,
        dataset_fingerprint=_first(rows, "dataset_sha256"), bar_minutes=_first(rows, "bar_minutes"),
        horizon_steps=_horizon_steps(rows), strategy=_first(rows, "strategy"),
        dataset_first=_first(rows, "dataset_first"), dataset_last=_first(rows, "dataset_last"),
        dataset_n_bars=_first(rows, "dataset_n_bars"), symbol=_first(rows, "symbol"),
        window_minutes=_first(rows, "window_minutes"), horizon_minutes=_horizon_minutes(rows),
        **alarm_columns(rows, store_root),
        n_cells=len(rows), n_failed=len(failed), errors=errors, n_incomplete=n_incomplete,
        cost_profile=cost, cost_text=cost_text, board_cost=board_cost, cost_comparable=comparable or not done,
        superseded=tuple(str(r["supersede_note"]) for r in rows if r.get("supersede_note")),
        duplicates=tuple(duplicates), n_rescored=len(fed), rescores=tuple(dict.fromkeys(fed)),
        rescore_refusals=tuple(refusals), rescore_null=_null_text(nulls, len(fed)) if nulls else "")


def _null_text(nulls: Sequence[str], n_fed: int) -> str:
    """``random null of 20 seeds (the cells': 100) in 9 rescored cells`` (NT-171)."""
    return (f"random null of {'; '.join(dict.fromkeys(nulls))} in {len(nulls)} of {n_fed} rescored "
            f"cell{'s' * (n_fed != 1)}")


def rescore_mark(r: "LeaderboardRow") -> str:
    """`` [r]`` when a recorded rescore fed some of the row's numbers (NT-171), else empty."""
    return f" {RESCORE_MARK}" if r.n_rescored else ""


def build_leaderboard(rows: Sequence[Mapping[str, Any]], *,
                      guard_rails: Union[GuardRailSpec, Mapping[str, GuardRailSpec], None] = None,
                      store_root=None, board_cost: Optional[CostProfile] = None,
                      spec_folds: Optional[Iterable[int]] = None) -> List[LeaderboardRow]:
    """One :class:`LeaderboardRow` per (scenario, configuration) in ``rows`` (the run index's rows,
    e.g. ``RunIndex.rows()`` / ``RunStore.index.rows()``), sorted by the dev aggregate's net Sharpe
    only (descending; a configuration with no finite dev value sorts last; ties keep first-seen order).
    ``guard_rails`` defaults to :data:`DEFAULT_GUARD_RAILS`. ``store_root`` (the run store root that
    the rows' ``run_dir`` is relative to) lets each cell's cost profile be read from its stored files
    (rows carrying ``fee_bps`` / ``half_spread_bps`` / ``slippage_bps`` use those instead);
    ``board_cost`` is the profile the board ranks at (default: :func:`default_cost_profile`, D-044);
    ``spec_folds`` are the scenario spec's folds, for the fold-coverage guard-rail.

    **Several scenarios on one board (NT-179).** ``guard_rails`` may be a mapping scenario name -> spec (a
    scenario missing from it gets the defaults): each row is judged by its own scenario's thresholds. The
    expected dev folds are then the board's: the union of every scenario's dev folds (``spec_folds`` the union
    of their specs'), and a configuration whose scenario ran other folds fails ``fold_coverage`` naming them.
    A row whose cells were scored at another cost profile than ``board_cost`` is not comparable (as for one
    scenario). The winner is the top row of the one ranking that is not disqualified.

    With ``store_root``, each scenario's recorded supersedes are applied first (NT-168; :class:`SupersedeError` when
    one cannot be applied) and a cell scored at another profile than ``board_cost`` may take its numbers from a
    recorded rescore (NT-171); see the module docstring.
    """
    per_scenario_rails = guard_rails if isinstance(guard_rails, Mapping) else None
    default_spec = guard_rails if guard_rails is not None and per_scenario_rails is None else DEFAULT_GUARD_RAILS
    board = board_cost if board_cost is not None else default_cost_profile()
    root = Path(store_root) if store_root is not None else None
    reader = None
    if root is not None:
        # NT-168: recorded supersedes replace cells by their re-runs (SupersedeError when one cannot be applied);
        # NT-171: recorded rescores may supply numbers at the board's profile
        rows, _ = apply_supersedes(rows, root)
        reader = _RescoreReader(root, board)
    order: List[Tuple[str, str]] = []
    groups: Dict[Tuple[str, str], List[Mapping[str, Any]]] = {}
    for r in rows:
        key = (str(r.get("scenario")), str(r.get("configuration")))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(r)
    by_scenario: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        by_scenario.setdefault(str(r.get("scenario")), []).append(r)
    multi = len(by_scenario) > 1
    if multi:
        board_folds = expected_dev_folds(rows, spec_folds)
        folds = {s: board_folds for s in by_scenario}
    else:
        folds = {s: expected_dev_folds(rs, spec_folds) for s, rs in by_scenario.items()}
    built = [_configuration_row(scenario, configuration, groups[(scenario, configuration)],
                                per_scenario_rails.get(scenario, DEFAULT_GUARD_RAILS) if per_scenario_rails is not None
                                else default_spec,
                                board_cost=board, dev_folds=folds[scenario], store_root=root,
                                board_wide_folds=multi, rescores=reader)
             for scenario, configuration in order]

    def sort_key(i: int):
        v = built[i].dev.values.get(RANK_METRIC)
        finite = v is not None and math.isfinite(v)
        return (not finite, -(v if finite else 0.0), i)

    ranked = [dataclasses.replace(built[i], rank=rank)
              for rank, i in enumerate(sorted(range(len(built)), key=sort_key), 1)]
    top = winner(ranked)
    return [dataclasses.replace(r, is_winner=True) if r is top else r for r in ranked]


def scenario_guard_rails(scenario: Any = None, **overrides: Any) -> Tuple[GuardRailSpec, str]:
    """Guard-rail thresholds from a :class:`~neural_trade.experiments.scenario.Scenario` (or its
    ``leaderboard`` block as a mapping; None gives the defaults), with keyword overrides (see
    :func:`guard_rails_from_block`)."""
    block = spec_parts(scenario)[0] if _is_spec(scenario) else scenario
    return guard_rails_from_block(block, **overrides)


_SPEC_KEYS = ("schema_version", "name", "folds", "seeds", "backtest", "leaderboard")


def _is_spec(spec: Any) -> bool:
    return spec is not None and (hasattr(spec, "leaderboard") or
                                 (isinstance(spec, Mapping) and any(k in spec for k in _SPEC_KEYS)))


def spec_parts(spec: Any) -> Tuple[Dict[str, Any], Dict[str, Any], Tuple[int, ...]]:
    """(leaderboard block, backtest block, folds) of a scenario spec: a ``Scenario``, or a mapping such
    as the normalised spec the runner stores in ``<store>/scenarios/<name>/specs/<hash>.json`` (which
    carries no leaderboard block). None gives empty parts."""
    if spec is None:
        return {}, {}, ()
    get = (lambda k: spec.get(k)) if isinstance(spec, Mapping) else (lambda k: getattr(spec, k, None))
    folds = tuple(int(f) for f in (get("folds") or ()))
    # the board's cost block is the scenario's EFFECTIVE costs: the base Config's profile (NT-041: FEE_BPS,
    # HALF_SPREAD_BPS, SLIPPAGE_BPS), with the spec's explicit ``backtest:`` entries on top; 0 by default (D-044)
    backtest = {**_spec_config_profile(spec), **dict(get("backtest") or {})}
    return dict(get("leaderboard") or {}), backtest, folds


def _spec_config_profile(spec: Any) -> Dict[str, float]:
    """The cost profile of a scenario spec's base Config (only the non-default entries), whether the spec is a
    ``Scenario`` or its stored mapping; the ``overrides:`` of a mapping whose base_config cannot be resolved."""
    from neural_trade.core.config import Config
    from neural_trade.core.costs import cost_profile_of
    from neural_trade.experiments.scenario import Scenario, ScenarioError

    try:
        sc = spec if isinstance(spec, Scenario) else Scenario.from_dict(spec)
        prof = cost_profile_of(sc.base())
    except (ScenarioError, ValueError, OSError, KeyError, TypeError, AttributeError):
        ov = (spec.get("overrides") if isinstance(spec, Mapping) else getattr(spec, "overrides", None)) or {}
        prof = cost_profile_of(Config().copy(**{k: v for k, v in ov.items()
                                                 if k in ("FEE_BPS", "HALF_SPREAD_BPS", "SLIPPAGE_BPS")}))
    return {k: v for k, v in prof.items() if v}


def _spec_order(stored_dir: Path):
    """The sort key of the stored specs ``<scenario>/specs/<spec hash>.json`` (NT-171): a spec's own stamp is the
    newest ``created_utc`` of the scenario's run directories that recorded its hash (``meta.json`` engine
    ``spec_hash``; a spec no run recorded has none and sorts first), then the hash (the file name). Never a file time,
    which a checkout does not keep."""
    stamps: Dict[str, str] = {}
    scenario_dir = Path(stored_dir).parent
    for d in scenario_dir.iterdir() if scenario_dir.is_dir() else ():
        meta = _read_json(d / "meta.json") if d.is_dir() else None
        h = ((meta or {}).get("engine") or {}).get("spec_hash") if isinstance(meta, dict) else None
        if h:
            stamp = _stamp(meta.get("created_utc")) or _stamp(d.name) or ""
            stamps[str(h)] = max(stamps.get(str(h), ""), stamp)
    return lambda p: (stamps.get(p.stem, ""), p.name)


def find_scenario_spec(name: str, specs_dir="configs/scenarios", stored_dir=None) -> Tuple[Any, str]:
    """(spec, where) of scenario ``name``, found by the spec's ``name:`` key (a file may be named
    otherwise: ``reference.yaml`` is ``reference_default``): the first ``specs_dir/*.yaml`` whose name
    matches (a ``Scenario``), else the newest normalised spec the runner stored in ``stored_dir``
    (``<store>/scenarios/<name>/specs/*.json``; a mapping with no leaderboard block; newest by the spec's own
    stamp, the newest run that recorded its hash, then by hash: :func:`_spec_order`), else (None, "")."""
    import yaml

    from neural_trade.experiments.scenario import Scenario

    specs_dir = Path(specs_dir)
    for path in sorted(specs_dir.glob("*.yaml")) if specs_dir.is_dir() else ():
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(data, dict) and data.get("name") == name:
            return Scenario.from_yaml(path), path.name
    stored = Path(stored_dir) if stored_dir is not None else None
    found = sorted(stored.glob("*.json"), key=_spec_order(stored)) if stored and stored.is_dir() else []
    for path in reversed(found):
        data = _read_json(path)
        if isinstance(data, dict):
            return data, f"stored spec specs/{path.name}"
    return None, ""


def leaderboard_for_scenario(store: RunStore, scenario: str, *, guard_rails: Optional[GuardRailSpec] = None,
                              spec: Any = None, sync: bool = True) -> List[LeaderboardRow]:
    """``build_leaderboard`` of one scenario's rows, read from ``store``'s index. The guard-rail
    thresholds come from ``guard_rails`` if given, else from ``spec`` (the scenario's spec: a
    ``Scenario`` or its stored mapping, see :func:`spec_parts`), else the defaults; the spec's
    ``backtest:`` costs set the board's cost profile and its folds feed the fold-coverage guard-rail.
    Cell cost profiles are read from the store's run directories. ``sync=True`` (default) re-reads the
    scenario's run directories first (``RunStore.sync``); pass ``False`` to use the index as it stands."""
    rows = store.sync(scenario) if sync else store.index.rows(scenario)
    _, backtest, folds = spec_parts(spec)
    if guard_rails is None and spec is not None:
        guard_rails = scenario_guard_rails(spec)[0]
    return build_leaderboard(rows, guard_rails=guard_rails, store_root=store.root,
                             board_cost=scenario_cost_profile(backtest), spec_folds=folds)


def winner(rows: Sequence[LeaderboardRow]) -> Optional[LeaderboardRow]:
    """The top row that is not disqualified (None if every row is disqualified or there are none)."""
    return next((r for r in rows if not r.disqualified), None)


# ------------------------------------------------------------------ text table
def _fmt_metric(agg: RoleAggregate, col: str, fmt: str, *, counts: bool = True) -> str:
    v = agg.values.get(col)
    if v is None:
        return "n/a"
    base = fmt.format(v)
    if not math.isfinite(v):
        return base
    sd, ssd = agg.spread.get(col), agg.seed_spread.get(col)
    parts = []
    if sd is not None:
        parts.append(f"fold sd {fmt.format(sd).lstrip('+')}")
    if ssd is not None:
        parts.append(f"seed sd {fmt.format(ssd).lstrip('+')}")
    if counts:
        parts.append(f"{agg.n_folds} fold{'s' * (agg.n_folds != 1)} x {agg.n_seeds} seed{'s' * (agg.n_seeds != 1)}, "
                     f"{agg.n_rows} cell{'s' * (agg.n_rows != 1)}")
    return base + (f" ({', '.join(parts)})" if parts else "")


ERROR_LINE_CHARS = 100


def short_error(text: str, width: int = ERROR_LINE_CHARS) -> str:
    """One short line of a cell's failure: its first non-empty line, cut to ``width`` characters (NT-445; a
    traceback in the table stretched every row of the picture)."""
    line = next((x.strip() for x in str(text).splitlines() if x.strip()), "")
    return line if len(line) <= width else line[:width - 1].rstrip() + "\u2026"


def _status_short(r: LeaderboardRow, g: GuardRail) -> str:
    """The status guard-rail's detail with each failure cut to one short line; the whole text stays in the rail
    (the record) and in the picture's hover."""
    if not r.errors:
        return g.detail
    shown = [short_error(e) for e in r.errors[:2]]
    more = len(r.errors) - len(shown)
    return (r.status + ": " + " | ".join(shown) + (f" | and {more} more" if more else "")
            + " (shortened: the whole text is in each cell's result.json and in the picture's hover)")


def _guard_text(r: LeaderboardRow) -> str:
    gr = "; ".join(f"{g.name} {'OK' if g.passed else 'FAIL'} "
                   f"({_status_short(r, g) if g.name == 'status' else g.detail})" for g in r.guard_rails
                   if not (g.name == "ranking_value" and g.passed)) or "n/a"
    return ("DISQUALIFIED: " if r.disqualified else "") + gr


def _status_text(r: LeaderboardRow) -> str:
    parts = []
    if r.n_failed and r.status != "failed":
        parts.append(f"{r.n_failed} of {r.n_cells} cells failed")
    if r.n_incomplete and r.status != "incomplete":
        parts.append(f"{r.n_incomplete} of {r.n_cells} cells incomplete")
    if r.superseded:
        parts.append(f"{len(r.superseded)} cell{'s' * (len(r.superseded) != 1)} superseded by a re-run (see notes)")
    if r.duplicates:
        parts.append(f"{len(r.duplicates)} duplicate (fold, seed) pair{'s' * (len(r.duplicates) != 1)} left out")
    return r.status + (f" ({', '.join(parts)})" if parts else "")


def _rank_text(r: LeaderboardRow) -> str:
    return f"{r.rank} (winner)" if r.is_winner else str(r.rank)


def _cost_cell(r: LeaderboardRow) -> str:
    if r.status == "failed" or (r.cost_comparable and r.cost_profile is None):
        return r.cost_text
    return r.cost_text + ("" if r.cost_comparable else " (not comparable)")


def cost_header(rows: Sequence[LeaderboardRow]) -> str:
    """The header line on the board's cost profile: what the board ranks at, whether that is D-044's
    0, and which rows' stored net Sharpe was computed at another (or an unknown or mixed) profile."""
    if not rows:
        return "Cost profile: no rows."
    board = rows[0].board_cost or default_cost_profile()
    text = f"Cost profile: the board ranks at {board.text()}, the scenario's profile"
    if board.key() != CostProfile(0.0, 0.0, 0.0).key():
        text += " (not D-044's 0 bps/side: the scenario's backtest block sets costs)"
    other: Dict[str, int] = {}
    for r in rows:
        if r.status != "failed" and not r.cost_comparable:
            other[r.cost_text] = other.get(r.cost_text, 0) + 1
    fed = [r for r in rows if r.n_rescored]
    if fed:
        # NT-171: say which rows' numbers come from a recorded rescore, and which rescores
        names = list(dict.fromkeys(n for r in fed for n in r.rescores))
        text += (f". {len(fed)} row{'s' * (len(fed) != 1)} take{'s' * (len(fed) == 1)} the numbers of "
                 f"{sum(r.n_rescored for r in fed)} cells at this profile from a recorded rescore of the cells' stored "
                 f"predictions (their stored net Sharpe was computed at another profile): " + "; ".join(names))
    refused = [x for r in rows for x in r.rescore_refusals]
    if refused:
        text += f". Rescores refused for {len(refused)} cell reading{'s' * (len(refused) != 1)}: " + "; ".join(refused)
    if not other:
        return text + ("; every scored row's stored net Sharpe was computed at it." if not fed and not refused
                       else "; every scored row is at this profile.")
    listed = "; ".join(f"{t} ({n} row{'s' * (n != 1)})" for t, n in other.items())
    return (text + f". Rows on this board use a different cost profile: {listed}. They are marked not "
            "comparable (guard-rail cost_profile) and cannot be the winner; they keep their place in the "
            "dev net Sharpe order.")


def board_notes(rows: Sequence[LeaderboardRow]) -> List[str]:
    """The board's notes beside its caption (NT-168, NT-364): every superseded cell with its re-run, the
    duplicate (fold, seed) pairs left out, and a line when the cells were watched by different thresholds files."""
    notes = [n for r in rows for n in r.superseded]
    for r in rows:
        if r.duplicates:
            notes.append(f"`{r.scenario}` / `{r.configuration}`: duplicate (fold, seed) cells left out of the numbers "
                         f"(never averaged as seeds): " + "; ".join(r.duplicates))
    if any(r.n_rescored for r in rows):
        notes.append(f"{RESCORE_MARK} marks a row some of whose scored cells take their numbers from a recorded "
                     "rescore of their stored predictions at the board's cost profile, not from the stored net Sharpe; "
                     "its cost-profile column names the rescore and how many cells it fed.")
    versions = sorted({v for r in rows for v in r.alarm_thresholds})
    if len(versions) > 1:
        notes.append("Training alarms on this board come from different monitor thresholds files: "
                     + ", ".join(versions) + "; each row's alarms column names its cells' files.")
    return notes


TABLE_HEADER = ("rank", "configuration", "status", "ranking: dev net Sharpe (spread, counts)",
                "cost profile of the net Sharpe (stored, or a recorded rescore's [r])", "dev net return",
                "dev max drawdown", "dev trades", "dev buy & hold", "dev random-null percentile", "guard-rails",
                "test net Sharpe (test, not used for ranking)", "test net return (test, not used for ranking)",
                "test max drawdown (test, not used for ranking)", "test trades (test, not used for ranking)",
                "dataset fingerprint (sha256, first 12)", "dataset bars (count, first .. last)", "bar (min)",
                "instrument", "window (min)", "horizons (bars)", "horizons (min)", "strategy",
                "training alarms (soft: shown, hard: stops the cell)")


def row_name(r: LeaderboardRow, with_scenario: bool = False) -> str:
    """``scenario / configuration`` on a board that mixes scenarios (NT-179), else the configuration."""
    return f"{r.scenario} / {r.configuration}" if with_scenario else r.configuration


def _dataset_span_text(r: "LeaderboardRow") -> str:
    """``43,500 bars, 2025-10-11T02:30 .. 2025-11-10T07:29`` (the fingerprint's count and span), or ``n/a``."""
    if r.dataset_n_bars is None or not r.dataset_first or not r.dataset_last:
        return "n/a"
    return f"{int(r.dataset_n_bars):,} bars, {str(r.dataset_first)[:16]} .. {str(r.dataset_last)[:16]}"


def table_cells(r: LeaderboardRow, *, with_scenario: bool = False) -> List[str]:
    """The text of every column of one row, in ``TABLE_HEADER`` order (the Markdown table and the
    figure's table share it, so they cannot drift apart). ``with_scenario``: the configuration column
    reads ``scenario / configuration`` (a board of several scenarios)."""
    fp = r.dataset_fingerprint
    return [_rank_text(r), row_name(r, with_scenario), _status_text(r),
            _fmt_metric(r.dev, "sharpe_net", "{:+.3f}") + rescore_mark(r), _cost_cell(r),
            _fmt_metric(r.dev, "total_return", "{:+.2%}", counts=False),
            _fmt_metric(r.dev, "max_drawdown", "{:.2%}", counts=False),
            _fmt_metric(r.dev, "n_trades", "{:.1f}", counts=False),
            _fmt_metric(r.dev, "buy_and_hold_return", "{:+.2%}", counts=False),
            _fmt_metric(r.dev, "random_percentile_return", "{:.0f}", counts=False)
            + (f" ({r.rescore_null})" if r.rescore_null else ""), _guard_text(r),
            _fmt_metric(r.test, "sharpe_net", "{:+.3f}"),
            _fmt_metric(r.test, "total_return", "{:+.2%}", counts=False),
            _fmt_metric(r.test, "max_drawdown", "{:.2%}", counts=False),
            _fmt_metric(r.test, "n_trades", "{:.1f}", counts=False),
            "n/a" if not fp else fp[:12], _dataset_span_text(r),
            "n/a" if r.bar_minutes is None else f"{r.bar_minutes:g}", r.symbol or "n/a",
            "n/a" if r.window_minutes is None else f"{r.window_minutes:g}",
            "n/a" if r.horizon_steps is None else ", ".join(str(h) for h in r.horizon_steps),
            "n/a" if r.horizon_minutes is None else ", ".join(f"{h:g}" for h in r.horizon_minutes),
            r.strategy or "n/a", r.alarms_text]


def leaderboard_markdown(rows: Sequence[LeaderboardRow], *,
                         guard_rails: Union[GuardRailSpec, Mapping[str, GuardRailSpec], None] = None,
                         guard_rail_source: Union[str, Mapping[str, str]] = "defaults") -> str:
    """A Markdown table: the ranking column labelled as such, the test-fold columns labelled
    'test, not used for ranking' (criterion 5), guard-rails and disqualification, the cost profile of
    every row's stored net Sharpe (and a header line on the board's), the dataset fingerprint, bar
    size, horizons and strategy on every row (criterion 4). A board of several scenarios (NT-179) names each
    row ``scenario / configuration`` and, when ``guard_rails`` / ``guard_rail_source`` are mappings by scenario,
    states each scenario's thresholds and where they came from."""
    scenarios = list(dict.fromkeys(r.scenario for r in rows))
    scenario = "`, `".join(scenarios) if scenarios else "(empty)"
    lines = [f"# Leaderboard: `{scenario}`", "",
             "One row per configuration. **Ranking column: dev-fold net Sharpe after costs** (mean over "
             "the dev folds of each fold's seed mean, D-020, D-046). Guard-rails beside it can disqualify a row "
             "from the winner (VISION \"The yardstick\"). The **test-fold columns are test, not used for ranking** "
             "(D-020): shown for every row, never used to rank or choose.", "",
             cost_header(rows), ""]
    notes = board_notes(rows)
    if notes:
        lines += ["Notes:", ""] + [f"- {n}" for n in notes] + [""]
    multi = len(scenarios) > 1
    if multi or isinstance(guard_rails, Mapping):
        # per scenario: each row is judged by its own scenario's thresholds, and the header says where they came from
        rails = guard_rails if isinstance(guard_rails, Mapping) else {}
        srcs = guard_rail_source if isinstance(guard_rail_source, Mapping) else {}
        lines += ["Guard-rails per scenario (each row uses its own scenario's thresholds; the dev folds and the "
                  "cost profile are the board's):", ""]
        lines += [f"- `{sc}`: " + describe_guard_rails(rails.get(sc, DEFAULT_GUARD_RAILS), srcs.get(sc, "defaults"))
                  for sc in scenarios]
        lines.append("")
        lines += ["A row whose scenario ran other dev folds than the board's, or whose cells were scored at another "
                  "cost profile, fails the guard-rail (fold_coverage, cost_profile) and cannot be the winner.", ""]
    else:
        lines += ["Guard-rails: " + describe_guard_rails(guard_rails or DEFAULT_GUARD_RAILS, str(guard_rail_source))
                  + "; a scored cell on every dev fold of the scenario; the board's cost profile.", ""]
    lines += ["| " + " | ".join(TABLE_HEADER) + " |", "|" + "---|" * len(TABLE_HEADER)]
    for r in rows:
        cells = table_cells(r, with_scenario=multi)
        # a board that mixes scenarios (the learned model, its frozen twin and the TA rules, NT-033) names each row's
        cells[1] = f"`{r.scenario}` / `{r.configuration}`" if multi else f"`{cells[1]}`"
        lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
    w = winner(rows)
    lines += ["", f"**Winner:** `{w.scenario}` / `{w.configuration}` (rank {w.rank})" if w is not None and len(scenarios) > 1
              else f"**Winner:** `{w.configuration}` (rank {w.rank})" if w is not None
              else "**Winner:** none (every row disqualified or not comparable, or no scored dev data)."]
    return "\n".join(lines) + "\n"


__all__ = ["COST_FIELDS", "DEFAULT_GUARD_RAILS", "CostProfile", "GuardRail", "GuardRailSpec", "LeaderboardRow",
           "METRICS", "RANK_METRIC", "RESCORE_MARK", "RESCORE_RULE_HASH", "RESCORE_RULE_STAMPS", "ROLES", "RoleAggregate", "SUPERSEDE_FILE", "SupersedeError", "TABLE_HEADER",
           "apply_supersedes", "board_notes", "build_leaderboard", "cell_thresholds", "read_supersedes", "scenario_rows",
           "recorded_rescores", "rescore_mark", "short_error", "cell_cost_profile", "cost_header", "default_cost_profile", "describe_guard_rails",
           "expected_dev_folds", "find_scenario_spec", "guard_rails_from_block", "leaderboard_for_scenario", "leaderboard_markdown",
           "row_name", "scenario_cost_profile", "scenario_guard_rails", "spec_parts", "table_cells", "winner"]
