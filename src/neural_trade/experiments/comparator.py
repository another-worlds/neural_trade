"""The paired comparator for "A beats B" verdicts (D-025, NT-032; D-046 supersedes D-025's "at
least 5 (seed, fold) pairs" reading with "at least 5 judgement folds").

D-025: a verdict over two scenarios (learned against frozen, a loss term on against off, any two
engine scenarios) rests on a paired test plus a minimum practical effect fixed *before* the compared
runs start, not a point tolerance on one run (the v1 physics ablation withdrew a family on exactly
that: h1 AUC -0.0119 against a 0.01 tolerance, D-003, while identical GPU runs differ by 0.01-0.05
AUC, NT-003).

D-046 (QA repair round 1 on NT-032): the unit of inference is the **judgement fold**, not the
(seed, fold) pair. Seeds trained on the same fold's blocks share that fold's 80-bar block noise (the
same bars, the same realised path), so treating them as independent inflates the false-"beats" rate
well past 5% (measured: 0.069 / 0.146 / 0.314 at min_effect 0.01 / 0.005 / 0 for one fold x 5 seeds).
A verdict therefore averages each fold's paired differences over its seeds first, and runs the paired
test over folds (``min_folds``, at least 5, never lower).

D-090: the test over folds takes them as independent. Training blocks that overlap, or one seed used
on every fold, correlate the per-fold differences, and the interval is then too narrow by
``sqrt((1 + (n - 1) rho) / (1 - rho))`` for a common correlation rho. A SPEC states what its judgement
folds share, and its REPORT gives the break-even correlation of the verdict (RUNBOOK "Paired
comparator"). The result carries both (NT-437): ``break_even_correlation``, one entry per judged
verdict (the primary metric, the non-inferiority read, each guard-rail; :func:`break_even_correlation`
says what the number means and what it does not), and ``folds_share``, the share of training bars two
judgement folds have in common, from the compared runs' recorded training blocks, and the seeds the
folds reuse (:func:`folds_share`).

Superseded cells (NT-441): a scenario's supersede record (``<root>/scenarios/<scenario>/supersede.json``,
NT-168) replaces a recorded cell by its re-run, which may live in another store. The comparator applies
it through the leaderboard's one function,
:func:`~neural_trade.experiments.leaderboard.apply_supersedes`, with the same loud errors: a record that
cannot be applied exactly raises :class:`~neural_trade.experiments.leaderboard.SupersedeError`, and
nothing is compared. The result's ``superseded`` names each replaced cell, its re-run and the decision.

    from neural_trade.experiments.comparator import CompareSpec, compare
    spec = CompareSpec.from_yaml("configs/compares/learned_vs_frozen.yaml")
    result = compare(spec)
    print(result.to_markdown())

A :class:`CompareSpec` is a pre-registered YAML: the metric, its direction, the minimum effect, the
judgement folds (D-025: folds no earlier choice used) and the guard-rails, all fixed before the
runs it will compare start. Registration is two separate, both-enforced things:

1. ``registered_utc`` (required; there is no "now" default: a spec that does not declare it is not
   pre-registered) must predate every compared run's ``created_utc`` (:func:`compare` refuses
   otherwise). When the spec file has a git history, :func:`CompareSpec.from_yaml` prefers the
   file's last commit time over the self-declared string (an objective record beats a string that
   could be edited without updating), recorded as ``registered_utc_source``.
2. **The spec's content** is locked by a sidecar (``<root>/compares/<name>/registration.json``)
   written the first time a name is compared: a later call whose ``spec_hash`` differs (the min
   effect, a guard-rail, anything) is refused, even if ``registered_utc`` is untouched. This is what
   catches "edited the spec, kept the timestamp".

:func:`compare` reads the engine's run store (NT-026, ``experiments.store``) **read-only** (it never
touches ``index.sqlite``: it walks the run directories and reads their light JSON files directly, the
same files the index is built from), pairs the two scenarios' runs by ``(seed, fold)`` restricted to
one named configuration per side, refuses a pair whose dataset, setup or block fingerprint differs
between A and B or whose fold is not a judgement fold, refuses the whole comparison when fewer than
``min_folds`` judgement folds survive or the pre-registration checks above fail, and returns the
per-fold paired difference, its interval, the verdict and the guard-rail verdicts, all by the same
paired test over folds (D-025, D-046).

D-037 (the window-free plan) asks for several refinements beyond D-025's original text; the ones a
general-purpose comparator can offer are implemented as building blocks a spec opts into
(``metric_kind: log_ratio``, ``estimator: hodges_lehmann``, ``non_inferiority_margin``, ``looks``),
plus the standalone helpers :func:`per_fold_retention` and :func:`intersection_union_verdict`. Paired
coverage (a conformal-coverage metric compared like any other) needs no special code: any
``result.json`` score key works, including a coverage metric. What is deferred, and why, is below.

DEFERRED (D-037 amendment; not implemented here):
    - **Contention and re-time metadata.** The plan's A/B-1 wants each run's GPU-contention state
      (how many concurrent training processes were sharing the card, NT-035) recorded and used to
      flag or re-time a pair. No run directory carries that field yet (the runner's per-run meta.json
      does not record concurrency): writing it is a runner/experimenter change, out of this item's
      files (``training/``, ``models/``, the runner's own instrumentation, none of them touched here).
      A follow-up item can add ``meta.json["engine"]["contention"]`` and extend :func:`pair_runs` to
      surface or refuse on it; nothing here requires or simulates it.
    - **The literal A/B-1 primary metric** ``r_f = d_f - E_A,f / 3`` (a CRPS-edge-specific retention
      formula with a baseline term ``E_A,f`` computed from A/B-1's own scoring code). The generic
      ``per_fold_retention(diff_by_fold, baseline_by_fold, denom)`` below is the building block; the
      A/B-1 study's own spec supplies ``baseline_by_fold`` and ``denom=3`` when it is written.
    - **Infinite pairs kept in the rank statistic.** A log-ratio or coverage pair that comes out
      non-finite (a zero denominator, a 0%/100% coverage edge) is excluded with a reason, not folded
      into the Hodges-Lehmann/Wilcoxon ranking as a censored extreme value. Doing that properly needs
      a rank statistic that treats +-inf as "beyond every finite value" rather than undefined, which
      is a distinct estimator, not a flag on this one; excluding is conservative (it only ever
      shrinks the fold count, never manufactures a spurious rank) but is not what D-037 envisions.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.experiments.leaderboard import apply_supersedes, read_supersedes
from neural_trade.experiments.scenario import short_hash
from neural_trade.experiments.store import RunStore, read_run
from neural_trade.metrics.statistics import hodges_lehmann, paired_t_ci, pocock_alpha, wilcoxon_hl_ci

DIRECTIONS = ("higher_better", "lower_better")
METRIC_KINDS = ("diff", "log_ratio")
ESTIMATORS = ("mean", "hodges_lehmann")
DUPLICATE_POLICIES = ("refuse", "latest", "average")
TOP_KEYS = ("name", "description", "scenario_a", "scenario_b", "configuration_a", "configuration_b",
           "duplicate_policy", "metric", "direction", "min_effect", "alpha", "registered_utc", "judgment_folds",
           "min_pairs", "min_folds", "pairs_planned", "looks", "look_index", "metric_kind", "estimator",
           "non_inferiority_margin", "guard_rails", "route_owner_metrics", "noise_sd", "seed_sd", "block_sd",
           "root")
GUARD_RAIL_KEYS = ("metric", "direction", "max_degradation", "metric_kind")
_TS_FORMATS = ("%Y%m%dT%H%M%SZ", "%Y-%m-%dT%H:%M:%SZ")


class CompareError(InvalidConfigurationError):
    """A compare spec is malformed, or the comparator refuses to compare (too few judgement folds, a
    fold that is not a judgement fold, a mismatched fingerprint, an ambiguous configuration, or a
    spec that is not, or is no longer, honestly pre-registered)."""


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(s: str) -> datetime:
    """A UTC timestamp in the run store's compact form (``created_utc``, ``20260930T081536Z``) or
    ISO 8601 (a spec's ``registered_utc``, ``2026-09-30T08:15:36Z`` or with a numeric offset)."""
    s = str(s).strip()
    for fmt in _TS_FORMATS:
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CompareError(f"cannot parse timestamp {s!r}: expected {_TS_FORMATS[0]!r} or ISO 8601") from exc


def _git_commit_time(path) -> Optional[str]:
    """The last git commit time of ``path`` (ISO 8601 with offset), or None (no git, not committed,
    git unavailable). :func:`CompareSpec.from_yaml` prefers this over a spec's self-declared
    ``registered_utc`` when it exists AND the working tree copy matches that commit exactly
    (:func:`_git_file_matches_head`): otherwise the commit time is stale evidence of a file that has
    since changed, and using it would let an uncommitted post-hoc edit borrow an old, honest-looking
    timestamp (QA repair round 2, point 1)."""
    path = Path(path)
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%cI", "--", path.name], cwd=str(path.resolve().parent),
                             capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    ts = (out.stdout or "").strip()
    return ts if out.returncode == 0 and ts else None


def _git_file_matches_head(path) -> Optional[bool]:
    """True: ``path`` is identical to its committed HEAD version (no staged or unstaged edits).
    False: it differs. None: git is unavailable, this is not a git repository, or there is no HEAD
    to compare against (an untracked file already returns None from :func:`_git_commit_time`, so the
    caller never reaches this uncertain case for that one)."""
    path = Path(path)
    try:
        out = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", path.name], cwd=str(path.resolve().parent),
                             capture_output=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode in (0, 1):
        return out.returncode == 0
    return None


# --------------------------------------------------------------------------------------------- spec
@dataclass
class GuardRail:
    metric: str
    direction: str = "higher_better"
    max_degradation: float = 0.0            # A may be worse than B by at most this much (metric units)
    metric_kind: str = "diff"

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise CompareError(f"guard_rails: direction must be one of {DIRECTIONS}, got {self.direction!r}")
        if self.metric_kind not in METRIC_KINDS:
            raise CompareError(f"guard_rails: metric_kind must be one of {METRIC_KINDS}, got {self.metric_kind!r}")
        if self.max_degradation < 0:
            raise CompareError("guard_rails: max_degradation must be >= 0")


@dataclass
class CompareSpec:
    """A pre-registered comparison of two engine scenarios (NT-026 run store), A and B.

    ``registered_utc`` is required (D-046): a spec that does not declare when it was pre-registered
    is not pre-registered. :func:`compare` refuses a comparison where a paired run started
    (``meta.json["created_utc"]``) before the *effective* registration time (:attr:`effective_registered_utc`:
    the git commit time of the spec file when :func:`from_yaml` found one, else ``registered_utc``
    itself), i.e. a spec written or edited after GPU time had already begun (D-025's "fixed before
    the run"). A second, independent check locks the spec's *content*: the first ``compare()`` call
    for a given ``name`` records its ``spec_hash`` in ``<root>/compares/<name>/registration.json``;
    a later call under the same name whose hash differs (anything edited, even with the same
    ``registered_utc``) is refused.
    """
    name: str
    scenario_a: str
    scenario_b: str
    metric: str
    min_effect: float
    judgment_folds: Tuple[int, ...]
    registered_utc: str
    description: str = ""
    configuration_a: Optional[str] = None
    configuration_b: Optional[str] = None
    duplicate_policy: str = "refuse"
    direction: str = "higher_better"
    alpha: float = 0.05
    min_pairs: int = 5
    min_folds: int = 5
    pairs_planned: Optional[Union[int, Sequence[int]]] = None
    looks: int = 1
    look_index: int = 1
    metric_kind: str = "diff"
    estimator: str = "mean"
    non_inferiority_margin: Optional[float] = None
    guard_rails: Tuple[GuardRail, ...] = ()
    route_owner_metrics: Tuple[str, ...] = ()
    noise_sd: Optional[float] = None
    seed_sd: Optional[float] = None
    block_sd: Optional[float] = None
    root: str = "runs"
    # not spec keys: filled in by from_yaml (git commit time) or left as the declared value
    registered_utc_effective: Optional[str] = field(default=None, repr=False)
    registered_utc_source: str = field(default="declared", repr=False)

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise CompareError(f"direction must be one of {DIRECTIONS}, got {self.direction!r}")
        if self.metric_kind not in METRIC_KINDS:
            raise CompareError(f"metric_kind must be one of {METRIC_KINDS}, got {self.metric_kind!r}")
        if self.estimator not in ESTIMATORS:
            raise CompareError(f"estimator must be one of {ESTIMATORS}, got {self.estimator!r}")
        if self.duplicate_policy not in DUPLICATE_POLICIES:
            raise CompareError(f"duplicate_policy must be one of {DUPLICATE_POLICIES}, got "
                              f"{self.duplicate_policy!r}")
        if self.min_pairs < 5:
            raise CompareError("min_pairs must be >= 5")
        if self.min_folds < 5:
            raise CompareError("min_folds must be >= 5 (D-046: at least 5 judgement folds, never fewer)")
        if not self.judgment_folds:
            raise CompareError("judgment_folds must name at least one fold (D-025: folds no earlier choice used)")
        if not self.registered_utc:
            raise CompareError("registered_utc is required: a spec that does not declare when it was "
                              "pre-registered is not pre-registered (D-046)")
        _parse_utc(self.registered_utc)                            # raises CompareError if unparsable
        if self.looks < 1:
            raise CompareError("looks must be >= 1")
        if not (1 <= self.look_index <= self.looks):
            raise CompareError("look_index must be between 1 and looks")
        if isinstance(self.pairs_planned, (list, tuple)):
            if len(self.pairs_planned) != self.looks:
                raise CompareError(f"pairs_planned as a list must have one entry per look ({self.looks}), "
                                  f"got {len(self.pairs_planned)}")
            self.pairs_planned = tuple(int(p) for p in self.pairs_planned)
        elif self.pairs_planned is not None:
            self.pairs_planned = int(self.pairs_planned)
        self.judgment_folds = tuple(int(f) for f in self.judgment_folds)
        self.guard_rails = tuple(
            g if isinstance(g, GuardRail) else GuardRail(**g) for g in self.guard_rails)
        if self.registered_utc_effective is None:
            self.registered_utc_effective = self.registered_utc

    @property
    def effective_registered_utc(self) -> str:
        return self.registered_utc_effective or self.registered_utc

    @property
    def pairs_planned_for_this_look(self) -> Optional[int]:
        if self.pairs_planned is None:
            return None
        if isinstance(self.pairs_planned, tuple):
            return self.pairs_planned[self.look_index - 1]
        return self.pairs_planned

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "CompareSpec":
        unknown = sorted(set(d) - set(TOP_KEYS))
        if unknown:
            raise CompareError(f"compare spec: unknown key(s) {unknown}, expected a subset of {TOP_KEYS}")
        d = dict(d)
        for req in ("name", "scenario_a", "scenario_b", "metric", "min_effect", "judgment_folds", "registered_utc"):
            if req not in d:
                raise CompareError(f"compare spec: missing required key {req!r}")
        guard_rails = d.get("guard_rails") or []
        for g in guard_rails:
            unknown_g = sorted(set(g) - set(GUARD_RAIL_KEYS))
            if unknown_g:
                raise CompareError(f"guard_rails: unknown key(s) {unknown_g}, expected a subset of {GUARD_RAIL_KEYS}")
        d["guard_rails"] = guard_rails
        return CompareSpec(**d)

    @staticmethod
    def from_yaml(path) -> "CompareSpec":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise CompareError(f"{path}: a compare spec must be a YAML mapping")
        spec = CompareSpec.from_dict(data)
        git_time = _git_commit_time(path)
        if git_time and _git_file_matches_head(path) is not False:
            spec.registered_utc_effective = git_time
            spec.registered_utc_source = "git_commit_time"
        elif git_time:
            # a committed history exists, but the working copy no longer matches it: an uncommitted
            # edit can date neither from the old commit nor from its own declared string (an edit keeps
            # that string), so it counts as registered now and every run that already exists is later
            # than nothing: the comparison is refused (QA of repair round 2)
            spec.registered_utc_effective = _utcnow()
            spec.registered_utc_source = "compare time (working tree differs from HEAD)"
        return spec

    def to_dict(self) -> Dict[str, Any]:
        d = {k: getattr(self, k) for k in TOP_KEYS}
        d["judgment_folds"] = list(d["judgment_folds"])
        d["guard_rails"] = [vars(g) for g in d["guard_rails"]]
        if isinstance(d["pairs_planned"], tuple):
            d["pairs_planned"] = list(d["pairs_planned"])
        return d

    @property
    def spec_hash(self) -> str:
        """The pre-registration hash of the spec's declared content (not the derived
        ``registered_utc_effective`` / ``_source``): :func:`compare` locks this in a sidecar the
        first time a ``name`` is compared and refuses any later call under the same name whose
        content hashes differently (D-046)."""
        return short_hash(self.to_dict())

    def registration_info(self) -> Dict[str, Any]:
        return {"declared": self.registered_utc, "effective": self.effective_registered_utc,
               "source": self.registered_utc_source}


def _registration_path(spec: CompareSpec) -> Path:
    return Path(spec.root) / "compares" / spec.name / "registration.json"


def _check_and_record_registration(spec: CompareSpec) -> Optional[str]:
    """None on success; a refusal reason when a prior registration's hash disagrees. The first call
    for ``spec.name`` writes the sidecar (the act of registration)."""
    path = _registration_path(spec)
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}
        if existing.get("spec_hash") != spec.spec_hash:
            return (f"the spec {spec.name!r} changed since it was registered ({path}): recorded hash "
                    f"{existing.get('spec_hash')!r}, current {spec.spec_hash!r}. Write a new name instead of "
                    f"editing a registered comparison")
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": spec.name, "spec_hash": spec.spec_hash,
                                "registration": spec.registration_info(), "recorded_utc": _utcnow()},
                               indent=2), encoding="utf-8")
    return None


# ------------------------------------------------------------------------------------------- pairing
@dataclass
class Pair:
    seed: int
    fold: int
    a_run_id: str
    b_run_id: str
    a_value: float
    b_value: float
    a_created_utc: Optional[str]
    b_created_utc: Optional[str]
    diff: float                     # signed so that positive = A better (direction already applied)


@dataclass
class Excluded:
    seed: Optional[int]
    fold: Optional[int]
    run_id: Optional[str]
    reason: str


# Anchor fingerprint (D-037's "anchor hashes per block"): the run-store columns plus the judged
# out-of-sample block's own bounds (meta.json's "blocks" section, not carried into the store's row).
FINGERPRINT_FIELDS = ("dataset_sha256", "bar_minutes", "horizon_steps", "lookback")


def preflight_refusal(run_dir) -> Optional[str]:
    """Why a verdict must not use the run in ``run_dir`` (NT-325), or None. A run that trained with
    ``PREFLIGHT: warn``, or whose knob census was skipped, ran without the training contract's full block; its
    ``preflight.json`` says so. A run that trained nothing (``ran: false``: it loaded existing weights) is refused
    unless the run that trained those weights passed its preflight (NT-338): ``weights_preflight`` in its record
    (``training.preflight.weights_provenance``) must say ``verdict: passed``; a record that does not say where the
    weights came from (written before NT-338) is refused too. A run without ``preflight.json`` predates the preflight
    and is not refused. So reloading such an old run in place (``train_and_evaluate`` with ``force=False`` in its own
    run directory) turns it from accepted to refused: the load writes a ``preflight.json`` with ``ran: false``, and with
    no preflight record beside its weights their verdict is ``unknown``."""
    try:
        rec = json.loads((Path(run_dir) / "preflight.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if rec.get("mode") != "block":
        return f"the run trained with PREFLIGHT: {rec.get('mode')} (preflight.json); a verdict needs PREFLIGHT: block"
    if (rec.get("census") or {}).get("status") == "skipped":
        return "the run's preflight knob census was skipped (preflight.json); a verdict needs the full preflight"
    if rec.get("ran") is False:
        prov = rec.get("weights_preflight") or {}
        if prov.get("verdict") != "passed":
            why = prov.get("reason") or "its preflight.json does not say where the weights came from"
            return (f"the run trained nothing: it loaded the weights {prov.get('weights') or '(unrecorded)'}, and the "
                    f"run that trained them has no passing preflight ({why}); a verdict needs weights trained under a "
                    f"passing preflight")
    return None


def _cell_row(run_dir, root) -> Dict[str, Any]:
    """One engine run directory's row + scores + block bounds + preflight refusal, read directly from its
    meta.json / result.json / preflight.json."""
    row, scores = read_run(run_dir, root)
    try:
        meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    row = dict(row)
    row["_scores"] = scores
    row["_blocks"] = meta.get("blocks") or {}
    row["_preflight_refusal"] = preflight_refusal(run_dir)
    return row


def _load_scenario_rows(scenario: str, root) -> List[Dict[str, Any]]:
    """Every engine run directory's row + scores + block bounds, read directly from meta.json /
    result.json (never through the sqlite index: :func:`compare` must not write it, F below), with the
    scenario's supersede record applied (NT-441).

    The record is applied to every run directory of the scenario, before any filter, by
    :func:`~neural_trade.experiments.leaderboard.apply_supersedes` (the leaderboard's one function, so its
    checks and its errors are the board's: a missing or unscored re-run, a re-run of another cell, an old
    cell the scenario does not hold, a cell superseded twice, a malformed file all raise
    :class:`~neural_trade.experiments.leaderboard.SupersedeError`). The re-run's own files supply its
    scores, blocks and preflight; its row carries ``superseded_run_id`` and ``_supersede`` (the record)."""
    store = RunStore(root)
    rows = [_cell_row(d, store.root) for d in store.run_dirs(scenario)]
    applied, _notes = apply_supersedes(rows, store.root)
    records = {(name, rec["old_run_id"]): rec for name in dict.fromkeys(str(r.get("scenario")) for r in rows)
               for rec in read_supersedes(store.root, name)}
    out = []
    for r in applied:
        if r.get("superseded_run_id") is not None:
            new_dir = Path(r["run_dir"])
            rec = records[(str(r.get("scenario")), r["superseded_run_id"])]
            r = {**_cell_row(new_dir, new_dir.parent.parent.parent), **r,
                 "_supersede": {"old_run_id": rec["old_run_id"], "new_run_dir": rec["new_run_dir"],
                                "decision": rec["decision"], "reason": rec["reason"],
                                "record": Path(rec["source"]).as_posix()}}
        out.append(r)
    return out


def _side_rows(spec: CompareSpec) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(scenario A's rows, scenario B's rows), each scenario read once (the same list when A and B are one
    scenario, as when two configurations of one spec are compared)."""
    rows_a = _load_scenario_rows(spec.scenario_a, spec.root)
    rows_b = rows_a if spec.scenario_b == spec.scenario_a else _load_scenario_rows(spec.scenario_b, spec.root)
    return rows_a, rows_b


def _superseded_entries(spec: CompareSpec, rows_a: Sequence[Dict[str, Any]], rows_b: Sequence[Dict[str, Any]],
                        used_run_ids: Sequence[str]) -> List[Dict[str, Any]]:
    """One entry per supersede record applied to either scenario: the replaced cell, its re-run, the
    decision and reason, the record file, which side's configuration the cell belongs to ("A", "B", "A and
    B", or "neither": a record of another configuration of the same scenario, applied but outside this
    comparison) and whether the re-run is behind a pair of the comparison (``in_pairs``)."""
    used = set(used_run_ids)
    out: List[Dict[str, Any]] = []
    seen = set()
    for rows in ((rows_a,) if rows_b is rows_a else (rows_a, rows_b)):
        for r in rows:
            sup = r.get("_supersede")
            if not sup or id(r) in seen:
                continue
            seen.add(id(r))
            sides = [name for name, rs, cfg in (("A", rows_a, spec.configuration_a), ("B", rows_b, spec.configuration_b))
                     if any(x is r for x in rs) and (cfg is None or r.get("configuration") == cfg)]
            out.append({"side": " and ".join(sides) if sides else "neither", "scenario": r.get("scenario"),
                        "configuration": r.get("configuration"), "fold": r.get("fold"), "seed": r.get("seed"),
                        "old_run_id": sup["old_run_id"], "new_run_id": r.get("run_id"),
                        "new_run_dir": sup["new_run_dir"], "decision": sup["decision"], "reason": sup["reason"],
                        "record": sup["record"], "in_pairs": r.get("run_id") in used})
    return out


def _block_fingerprint(row: Mapping[str, Any]) -> Tuple[Any, Any, Any, Any]:
    """(start, stop, first_timestamp, last_timestamp) of the judged out-of-sample block, whichever
    of these meta.json's "blocks"."test" section carries (missing ones are None). All four are
    compared, not just start/stop: two blocks can share the same bar indices while being different
    slices of different files (QA repair round 2, point 2)."""
    block = (row.get("_blocks") or {}).get("test") or {}
    return (block.get("start"), block.get("stop"), block.get("first_timestamp"), block.get("last_timestamp"))


def _group_rows(rows: Sequence[Dict[str, Any]], configuration: Optional[str]) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """(seed, fold) -> {"kind": "ok", "row": ...} | {"kind": "duplicate", "rows": [...]} |
    {"kind": "ambiguous", "configurations": [...]}. "ambiguous": more than one configuration shares
    this (seed, fold) and none was named (``configuration`` is None): never silently averaged or
    latest-picked (that would silently mix configurations, D-046 point E)."""
    by_key: Dict[Tuple[int, int], Dict[Optional[str], List[Dict[str, Any]]]] = {}
    for r in rows:
        if r.get("status") != "done" or r.get("seed") is None or r.get("fold") is None:
            continue
        key = (int(r["seed"]), int(r["fold"]))
        by_key.setdefault(key, {}).setdefault(r.get("configuration"), []).append(r)
    resolved: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for key, cfgs in by_key.items():
        if configuration is not None:
            cfgs = {c: v for c, v in cfgs.items() if c == configuration}
            if not cfgs:
                continue
        if len(cfgs) > 1:
            resolved[key] = {"kind": "ambiguous", "configurations": sorted(c for c in cfgs if c is not None)}
            continue
        (_, cfg_rows), = cfgs.items()
        if len(cfg_rows) > 1:
            resolved[key] = {"kind": "duplicate",
                             "rows": sorted(cfg_rows, key=lambda r: r.get("created_utc") or "")}
        else:
            resolved[key] = {"kind": "ok", "row": cfg_rows[0]}
    return resolved


def _resolve_side(entry: Optional[Dict[str, Any]], policy: str) -> Tuple[Any, Optional[str]]:
    """(row-or-average-marker, reason). ``reason`` is None on success. Never drops a duplicate or an
    ambiguous configuration silently (D-046 point E): both are excluded with the names involved
    unless the spec's ``duplicate_policy`` resolves the duplicate case explicitly."""
    if entry is None:
        return None, "no matching (seed, fold) run"
    if entry["kind"] == "ambiguous":
        return None, f"multiple configurations share this (seed, fold) and none was named: " \
                     f"{entry['configurations']} (set configuration_a / configuration_b)"
    if entry["kind"] == "duplicate":
        rows = entry["rows"]
        ids = [r["run_id"] for r in rows]
        if policy == "latest":
            return rows[-1], None
        if policy == "average":
            return {"__average__": rows}, None
        return None, (f"{len(rows)} done runs for the same (seed, fold, configuration): {ids} "
                      f"(set duplicate_policy: latest or average)")
    return entry["row"], None


def _representative(entry: Any) -> Dict[str, Any]:
    return entry["__average__"][-1] if isinstance(entry, dict) and "__average__" in entry else entry


def _entry_preflight_refusal(entry: Any) -> Optional[str]:
    """The preflight refusal (:func:`preflight_refusal`) of any run behind a pair side (an averaged side has several)."""
    rows = entry["__average__"] if isinstance(entry, dict) and "__average__" in entry else [entry]
    return next((r["_preflight_refusal"] for r in rows if r.get("_preflight_refusal")), None)


def _metric_value(entry: Any, metric: str) -> Optional[float]:
    if isinstance(entry, dict) and "__average__" in entry:
        vals = [r["_scores"].get(metric) for r in entry["__average__"]]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None
    return entry["_scores"].get(metric)


def _run_id_label(entry: Any) -> str:
    if isinstance(entry, dict) and "__average__" in entry:
        return "+".join(r["run_id"] for r in entry["__average__"])
    return entry["run_id"]


def _signed_diff(a: float, b: float, direction: str, metric_kind: str) -> Optional[float]:
    if metric_kind == "log_ratio":
        if a <= 0 or b <= 0 or not np.isfinite(a) or not np.isfinite(b):
            return None
        raw = float(np.log(a / b))
    else:
        raw = float(a - b)
    return raw if direction == "higher_better" else -raw


def _entry_rows(entry: Any) -> List[Dict[str, Any]]:
    """The run rows behind a resolved pair side (one, or several when ``duplicate_policy: average``)."""
    return list(entry["__average__"]) if isinstance(entry, dict) and "__average__" in entry else [entry]


def pair_runs(spec: CompareSpec, *, metric: Optional[str] = None, direction: Optional[str] = None,
             metric_kind: Optional[str] = None) -> Tuple[List[Pair], List[Excluded]]:
    """Pair scenario A's and B's done runs by ``(seed, fold)``, restricted to ``spec.judgment_folds``
    and each side's named ``configuration_a`` / ``configuration_b`` (unset: refuses an ambiguous
    (seed, fold) rather than guessing). Refuses (excludes, with a reason) a pair whose dataset,
    setup or judged-block fingerprint differs between A and B, whose metric is missing, or a
    non-finite ``log_ratio``. Read-only: never touches ``index.sqlite`` (F below). Each scenario's
    supersede record is applied first (NT-441, :func:`_load_scenario_rows`).
    ``metric``/``direction``/``metric_kind`` default to the spec's own (a guard-rail passes its own).
    """
    rows_a, rows_b = _side_rows(spec)
    pairs, excluded, _used = _pair_rows(spec, rows_a, rows_b, metric=metric, direction=direction,
                                        metric_kind=metric_kind)
    return pairs, excluded


def _pair_rows(spec: CompareSpec, rows_a: Sequence[Dict[str, Any]], rows_b: Sequence[Dict[str, Any]], *,
               metric: Optional[str] = None, direction: Optional[str] = None, metric_kind: Optional[str] = None
               ) -> Tuple[List[Pair], List[Excluded], Dict[Tuple[int, int], Tuple[List[Dict[str, Any]],
                                                                                  List[Dict[str, Any]]]]]:
    """:func:`pair_runs` on rows already read: (pairs, excluded, the run rows behind each pair's A and B
    side by (seed, fold))."""
    metric = metric if metric is not None else spec.metric
    direction = direction if direction is not None else spec.direction
    metric_kind = metric_kind if metric_kind is not None else spec.metric_kind
    by_a = _group_rows(rows_a, spec.configuration_a)
    by_b = _group_rows(rows_b, spec.configuration_b)
    pairs: List[Pair] = []
    excluded: List[Excluded] = []
    used: Dict[Tuple[int, int], Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    for key in sorted(set(by_a) | set(by_b)):
        seed, fold = key
        entry_a, reason_a = _resolve_side(by_a.get(key), spec.duplicate_policy)
        entry_b, reason_b = _resolve_side(by_b.get(key), spec.duplicate_policy)
        if reason_a or reason_b:
            side, reason = ("A", reason_a) if reason_a else ("B", reason_b)
            excluded.append(Excluded(seed, fold, None, f"side {side}: {reason}"))
            continue
        a, b = _representative(entry_a), _representative(entry_b)
        if fold not in spec.judgment_folds:
            excluded.append(Excluded(seed, fold, a["run_id"], f"fold {fold} is not a judgement fold "
                                     f"{list(spec.judgment_folds)}"))
            continue
        why_a, why_b = _entry_preflight_refusal(entry_a), _entry_preflight_refusal(entry_b)
        if why_a or why_b:
            excluded.append(Excluded(seed, fold, a["run_id"], f"side {'A' if why_a else 'B'}: {why_a or why_b}"))
            continue
        mismatched = [f for f in FINGERPRINT_FIELDS if a.get(f) != b.get(f)]
        block_a, block_b = _block_fingerprint(a), _block_fingerprint(b)
        if block_a != block_b:
            mismatched = mismatched + ["judged_block"]
        if mismatched:
            a_vals = [block_a if f == "judged_block" else a.get(f) for f in mismatched]
            b_vals = [block_b if f == "judged_block" else b.get(f) for f in mismatched]
            excluded.append(Excluded(seed, fold, a["run_id"],
                                     f"fingerprint mismatch on {mismatched}: A={a_vals} B={b_vals} "
                                     f"(judged_block = start, stop, first_timestamp, last_timestamp)"))
            continue
        av, bv = _metric_value(entry_a, metric), _metric_value(entry_b, metric)
        if av is None or bv is None:
            excluded.append(Excluded(seed, fold, a["run_id"], f"metric {metric!r} missing (A={av}, B={bv})"))
            continue
        diff = _signed_diff(av, bv, direction, metric_kind)
        if diff is None or not np.isfinite(diff):
            excluded.append(Excluded(seed, fold, a["run_id"], f"non-finite {metric_kind} of A={av}, B={bv}"))
            continue
        pairs.append(Pair(seed, fold, _run_id_label(entry_a), _run_id_label(entry_b), float(av), float(bv),
                          a.get("created_utc"), b.get("created_utc"), diff))
        used[key] = (_entry_rows(entry_a), _entry_rows(entry_b))
    return pairs, excluded, used


# ------------------------------------------------------------------------------------------ folding
@dataclass
class FoldRow:
    fold: int
    seeds: Tuple[int, ...]
    mean_diff: float


def _fold_rows(pairs: Sequence[Pair]) -> List[FoldRow]:
    """One row per judgement fold present in ``pairs``: the mean of that fold's paired differences
    over its seeds (D-046: seeds on one fold share the fold's block noise, so they are averaged, not
    treated as independent units, before the paired test runs over folds)."""
    by_fold: Dict[int, List[Pair]] = {}
    for p in pairs:
        by_fold.setdefault(p.fold, []).append(p)
    return [FoldRow(f, tuple(sorted(p.seed for p in ps)), float(np.mean([p.diff for p in ps])))
           for f, ps in sorted(by_fold.items())]


# ------------------------------------------------------------------------------------- paired verdict
def _estimate(diffs: np.ndarray, *, estimator: str, alpha: float) -> Dict[str, Any]:
    if estimator == "hodges_lehmann":
        est = hodges_lehmann(diffs)
        lo, hi = wilcoxon_hl_ci(diffs, alpha=alpha)
        if np.isnan(lo) or np.isnan(hi):
            m, tlo, thi, t = paired_t_ci(diffs, alpha=alpha)
            return {"estimate": est, "ci_lo": tlo, "ci_hi": thi, "statistic": t,
                    "note": f"no exact Wilcoxon interval exists at n={len(diffs)}, alpha={alpha:g} "
                            f"(needs n >= ~6): fell back to the t interval around the mean; the "
                            f"Hodges-Lehmann point estimate is kept"}
        return {"estimate": est, "ci_lo": lo, "ci_hi": hi, "statistic": float("nan")}
    m, lo, hi, t = paired_t_ci(diffs, alpha=alpha)
    return {"estimate": m, "ci_lo": lo, "ci_hi": hi, "statistic": t}


def _verdict_from_ci(lo: float, hi: float, min_effect: float, a_name: str, b_name: str) -> str:
    if np.isnan(lo) or np.isnan(hi):
        return "inconclusive"
    if lo >= min_effect:
        return f"{a_name} beats {b_name}"
    if hi <= -min_effect:
        return f"{b_name} beats {a_name}"
    return "inconclusive"


def non_inferiority_verdict(lo: float, hi: float, margin: float) -> str:
    """"pass" (A is not inferior to B by more than ``margin``), "breach", or "undecided", judged by
    the same paired interval (D-025) rather than a point check against the margin."""
    if np.isnan(lo) or np.isnan(hi) or margin < 0:
        return "undecided"
    if lo > -margin:
        return "pass"
    if hi < -margin:
        return "breach"
    return "undecided"


def per_fold_retention(diff_by_fold: Mapping[int, Sequence[float]], baseline_by_fold: Mapping[int, float],
                       *, denom: float = 1.0, alpha: float = 0.05) -> Dict[str, Any]:
    """The D-037 per-fold retention building block: ``r_f = mean(diff_by_fold[f]) - baseline_by_fold[f]
    / denom`` for every fold present in both mappings, then the one-sided (upper-bound) paired
    interval of ``r_f`` across folds (non-inferior iff the upper bound is below 0). Generic: a study's
    own spec supplies ``baseline_by_fold`` (e.g. A/B-1's per-fold CRPS edge ``E_A,f``) and ``denom``
    (A/B-1 uses 3, its number of horizons). ``break_even_correlation`` (D-090, NT-437) is the verdict's
    :func:`break_even_correlation` against 0 on the one-sided bound it was judged on (the upper bound for
    "non_inferior", the lower for "breach"); None when the verdict is "undecided" or there are fewer than 2
    folds."""
    folds = sorted(set(diff_by_fold) & set(baseline_by_fold))
    if not folds:
        return {"folds": [], "r_f": [], "mean_r": float("nan"), "upper_bound": float("nan"), "verdict": "undecided",
                "break_even_correlation": None}
    r_f = [float(np.mean(diff_by_fold[f])) - float(baseline_by_fold[f]) / denom for f in folds]
    if len(r_f) < 2:
        mean_r = r_f[0] if r_f else float("nan")
        lower = upper = mean_r
    else:
        from scipy import stats as _st
        arr = np.asarray(r_f, float)
        mean_r = float(arr.mean())
        se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
        tcrit = float(_st.t.ppf(1.0 - alpha, len(arr) - 1))    # one-sided: only the bound that matters
        lower, upper = mean_r - tcrit * se, mean_r + tcrit * se
    # non-inferior iff the upper bound is below 0 (r_f cannot be positive with any credibility);
    # breach iff the lower bound is above 0 (r_f cannot be zero-or-negative with any credibility).
    verdict = "non_inferior" if upper < 0 else ("breach" if lower > 0 else "undecided")
    bound = {"non_inferior": upper, "breach": lower}.get(verdict)
    rho = break_even_correlation(mean_r, bound, 0.0, len(r_f)) if bound is not None else float("nan")
    return {"folds": folds, "r_f": r_f, "mean_r": mean_r, "lower_bound": lower, "upper_bound": upper,
           "verdict": verdict, "break_even_correlation": float(rho) if np.isfinite(rho) else None}


def intersection_union_verdict(component_verdicts: Mapping[str, str], *,
                               owner_route: Sequence[str] = ()) -> Dict[str, Any]:
    """D-037's intersection-union combination: ADOPT only when every named component is "pass" (or a
    winning "A beats B" / "non_inferior"); a breach on a name in ``owner_route`` (D-018: a speed
    regression the lead cannot accept on its own) routes to the owner instead of rejecting outright."""
    ok = {"pass", "non_inferior"}
    breaches = [k for k, v in component_verdicts.items() if v == "breach"]
    routed = [k for k in breaches if k in owner_route]
    hard_breaches = [k for k in breaches if k not in owner_route]
    if hard_breaches:
        overall = "reject"
    elif routed:
        overall = "needs_owner"
    elif all(v in ok for v in component_verdicts.values()):
        overall = "adopt"
    else:
        overall = "undecided"
    return {"overall": overall, "breaches": breaches, "routed_to_owner": routed,
           "components": dict(component_verdicts)}


# ------------------------------------------------------------------------- what the folds share (D-090)
def break_even_correlation(mean: float, bound: float, threshold: float, n: int) -> float:
    """The break-even correlation of a verdict (D-090 (2), NT-437 (1)): the largest common correlation
    ``rho`` between the ``n`` per-fold paired differences at which the verdict still holds.

    ``q = (mean - threshold) / (mean - bound)`` is the mean's distance from the threshold in half-widths.
    ``bound`` is the interval's bound on the threshold's side: the lower bound for "A beats B" against
    ``min_effect`` and for a non-inferiority or guard-rail "pass" against ``-margin``; the upper bound for
    "B beats A" against ``-min_effect`` and for a "breach" against ``-margin``. The result is
    ``(q**2 - 1) / (q**2 + n - 1)``: NaN when ``q <= 0``, ``n < 2``, the half-width is 0 or an input is not
    finite. With the lower bound it is ``runs/impl_logs/nt-178/fold_correlation.py``
    ``break_even(mean, lower, effect, n)``.

    **What it means.** Write the per-fold differences as ``d_f = delta + sqrt(rho) c + sqrt(1 - rho) e_f``:
    a term ``c`` that every fold shares (training bars the folds have in common, one seed used on every
    fold) plus independent terms, all Gaussian. The t statistic over the folds is then exactly ``k(rho)``
    times Student's t on ``n - 1`` degrees of freedom, ``k(rho) = sqrt((1 + (n - 1) rho) / (1 - rho))``, so
    the interval that keeps its stated level is the plain one widened by ``k(rho)`` about the mean. The
    verdict survives that widening while ``k(rho) <= q``, that is while ``rho`` is at most the break-even.
    This holds for a two-sided and a one-sided bound alike and at any level (a Pocock look, a Holm step),
    as long as ``bound`` is the bound the verdict was judged on, at the level it used. A verdict that holds
    has ``q >= 1``, so its break-even is at least 0; it is 0 at ``q = 1``, where the bound sits on the
    threshold and any positive correlation undoes the verdict. ``q < 1`` gives a negative number: the
    bound does not clear the threshold, and no positive correlation changes that. A verdict that does not
    hold a side (inconclusive, undecided) stays what it is at every positive correlation, so the result
    gives no number for it.

    **What it does not mean.** It is not an estimate of the correlation: 5 to 9 folds cannot measure one
    (D-090), so it is a sensitivity. It is not the probability that the verdict is right. Under unequal
    correlations (nested training blocks correlate near folds more than far ones) the variance of the mean
    depends on the average pairwise correlation: compare the number with an average, such as
    :func:`folds_share`'s mean, and read it as approximate. It covers correlation between folds only; the
    seed noise within a fold, the choice of the minimum effect and anything not pre-registered are other
    questions. Under Holm, a later hypothesis is judged only while every earlier one holds, so a family
    holds up to the smallest break-even among its confirmed hypotheses; the comparator judges one
    hypothesis and does not see the family. It is derived for the t interval only: the exact Wilcoxon
    interval of ``estimator: hodges_lehmann`` is discrete and distribution-free, its needed widening is
    not this formula, and the result says n/a there. A zero half-width (every fold difference equal) is
    what independent and perfectly correlated folds produce alike, so it gives NaN, not 1."""
    try:
        mean, bound, threshold = float(mean), float(bound), float(threshold)
    except (TypeError, ValueError):
        return float("nan")
    if n < 2 or not (np.isfinite(mean) and np.isfinite(bound) and np.isfinite(threshold)) or mean == bound:
        return float("nan")
    q = (mean - threshold) / (mean - bound)
    return (q * q - 1) / (q * q + n - 1) if q > 0 else float("nan")


# the verdicts that hold a side, and the interval bound each was judged on
_HELD_BOUND = {"primary": {"A beats B": "lower", "B beats A": "upper"},
               "non_inferiority": {"pass": "lower", "breach": "upper"},
               "guard_rail": {"pass": "lower", "breach": "upper"}}


def _break_even_entry(verdict_of: str, metric: str, verdict: str, threshold: float, diffs: Sequence[float],
                      est: Mapping[str, Any], *, estimator: str, alpha: float) -> Dict[str, Any]:
    """One ``break_even_correlation`` entry of the result: the verdict, its threshold, the bound it was
    judged on, ``q`` and the break-even ``rho`` (None with a ``note`` where there is no number)."""
    d = np.asarray(diffs, float)
    n = int(np.isfinite(d).sum())
    side = _HELD_BOUND[verdict_of].get(verdict)
    t_interval = estimator == "mean" or "note" in est
    entry: Dict[str, Any] = {"verdict_of": verdict_of, "metric": metric, "verdict": verdict,
                             "threshold": float(threshold), "bound": side, "n_folds": n, "alpha": float(alpha),
                             "interval": "t" if t_interval else "wilcoxon", "mean": None, "half_width": None,
                             "q": None, "rho": None, "fragile": None, "note": None}
    lo, hi = float(est.get("ci_lo", float("nan"))), float(est.get("ci_hi", float("nan")))
    if side is None:
        entry["note"] = (f"{verdict}: no interval (fewer folds than the test needs)" if not (np.isfinite(lo) and
                                                                                             np.isfinite(hi)) else
                         f"the verdict is {verdict}: a positive common correlation only widens the interval, so it "
                         f"stays {verdict} at every correlation; there is no break-even")
        return entry
    if not t_interval:
        entry["note"] = ("the exact Wilcoxon interval (estimator hodges_lehmann) is discrete and distribution-free: "
                         "the break-even formula is derived for the t interval only")
        return entry
    mean = float(paired_t_ci(d, alpha=alpha)[0])            # the t interval's centre (est["estimate"] is HL there)
    bound = lo if side == "lower" else hi
    entry.update(mean=mean, half_width=abs(mean - bound))
    if not np.isfinite(bound) or mean == bound:
        entry["note"] = ("zero half-width: every fold difference is the same, which independent and perfectly "
                         "correlated folds produce alike; the data say nothing about the correlation")
        return entry
    entry["q"] = (mean - float(threshold)) / (mean - bound)
    rho = break_even_correlation(mean, bound, threshold, n)
    if np.isfinite(rho):
        entry["rho"] = rho
    else:
        entry["note"] = f"no break-even at q = {entry['q']:.4g}"
    return entry


SHARE_MEASURE = ("shared training bars / sqrt(bars of one fold x bars of the other): the correlation of two block "
                 "means of independent per-bar noise, 1 for the same block, 0 for disjoint ones. Bars are the "
                 "decision bars of the training windows (meta.json blocks.train), counted by time at the run's bar "
                 "size.")


def _bar_time(text: Any) -> datetime:
    t = datetime.fromisoformat(str(text).strip().replace("Z", "+00:00"))
    return t.astimezone(timezone.utc).replace(tzinfo=None) if t.tzinfo is not None else t


def _train_span(row: Mapping[str, Any]) -> Tuple[Optional[Tuple[datetime, datetime, float]], Optional[str]]:
    """((first, last, bar minutes) of the run's training block, None), or (None, why it is not recorded)."""
    block = (row.get("_blocks") or {}).get("train")
    if not isinstance(block, Mapping) or not block:
        return None, "meta.json records no training block (blocks.train)"
    first, last = block.get("first_timestamp"), block.get("last_timestamp")
    if not first or not last:
        return None, "blocks.train records no first_timestamp / last_timestamp"
    try:
        bar = float(row.get("bar_minutes"))
    except (TypeError, ValueError):
        return None, "meta.json records no bar size (setup.bar_minutes)"
    if not (np.isfinite(bar) and bar > 0):
        return None, f"the bar size {bar} is not positive"
    try:
        t0, t1 = _bar_time(first), _bar_time(last)
    except ValueError:
        return None, f"cannot read the blocks.train timestamps {first!r} / {last!r}"
    if t1 < t0:
        return None, f"blocks.train ends ({last}) before it starts ({first})"
    return (t0, t1, bar), None


def _n_bars(t0: datetime, t1: datetime, bar: float) -> int:
    return int(round((t1 - t0).total_seconds() / 60.0 / bar)) + 1


def folds_share(cells: Mapping[int, Tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]]
                ) -> Dict[str, Any]:
    """What the judgement folds share (D-090 (1), NT-437 (2)), from the runs behind each fold's pairs:
    ``cells`` maps a fold to (A's run rows, B's run rows), each row with ``run_id``, ``seed``, ``bar_minutes``
    and ``_blocks`` (meta.json's "blocks").

    For each side, the share of training bars of every pair of folds (:data:`SHARE_MEASURE`), its mean and
    its maximum over the pairs, with each fold's block; ``same_blocks`` says whether A and B trained on the
    same blocks; and the seeds per fold, with the seeds that more than one fold reuses. A side whose runs do
    not all record their training block gives ``mean`` and ``max`` None with ``not_recorded`` naming the
    runs, never 0; so does a fold whose runs record different blocks, and folds of different bar sizes."""
    folds = sorted(cells)
    out: Dict[str, Any] = {"measure": SHARE_MEASURE, "folds": folds}
    spans_by_side: Dict[str, Optional[Dict[int, Tuple[datetime, datetime, float]]]] = {}
    for name, which in (("A", 0), ("B", 1)):
        spans: Dict[int, Tuple[datetime, datetime, float]] = {}
        why: List[str] = []
        for f in folds:
            rows = cells[f][which]
            got = []
            for r in rows:
                span, reason = _train_span(r)
                if span is None:
                    why.append(f"fold {f}, run {r.get('run_id')}: {reason}")
                else:
                    got.append(span)
            if got and len(set(got)) > 1:
                why.append(f"fold {f}: its runs record {len(set(got))} different training blocks")
            elif got and len(got) == len(rows):
                spans[f] = got[0]
        bars = sorted({s[2] for s in spans.values()})
        if not why and len(bars) > 1:
            why.append(f"the folds' bar sizes differ ({bars} minutes)")
        if why or len(spans) != len(folds):
            spans_by_side[name] = None
            out[name] = {"mean": None, "max": None, "blocks": None,
                         "not_recorded": "; ".join(why[:3]) + (f"; and {len(why) - 3} more" if len(why) > 3 else "")}
            continue
        spans_by_side[name] = spans
        shares = []
        for i, f in enumerate(folds):
            for g in folds[i + 1:]:
                (f0, f1, bar), (g0, g1, _) = spans[f], spans[g]
                lo, hi = max(f0, g0), min(f1, g1)
                shared = _n_bars(lo, hi, bar) if hi >= lo else 0
                shares.append(shared / float(np.sqrt(_n_bars(f0, f1, bar) * _n_bars(g0, g1, bar))))
        out[name] = {"mean": float(np.mean(shares)) if shares else None, "max": float(max(shares)) if shares else None,
                     "blocks": [{"fold": f, "first": spans[f][0].isoformat(), "last": spans[f][1].isoformat(),
                                 "bars": _n_bars(*spans[f])} for f in folds],
                     "not_recorded": None}
    a, b = spans_by_side["A"], spans_by_side["B"]
    out["same_blocks"] = None if a is None or b is None else a == b
    pairs = []
    for i, f in enumerate(folds):
        for g in folds[i + 1:]:
            entry: Dict[str, Any] = {"folds": [f, g]}
            for name in ("A", "B"):
                spans = spans_by_side[name]
                if spans is None:
                    entry[name] = None
                    continue
                (f0, f1, bar), (g0, g1, _) = spans[f], spans[g]
                lo, hi = max(f0, g0), min(f1, g1)
                shared = _n_bars(lo, hi, bar) if hi >= lo else 0
                nf, ng = _n_bars(f0, f1, bar), _n_bars(g0, g1, bar)
                entry[name] = {"shared_bars": shared, "bars": [nf, ng], "share": shared / float(np.sqrt(nf * ng)),
                               "share_of_smaller": shared / float(min(nf, ng))}
            pairs.append(entry)
    out["pairs"] = pairs
    seeds_by_fold = {f: sorted({int(r["seed"]) for side in cells[f] for r in side if r.get("seed") is not None})
                     for f in folds}
    counts: Dict[int, int] = {}
    for seeds in seeds_by_fold.values():
        for s in seeds:
            counts[s] = counts.get(s, 0) + 1
    out["seeds_by_fold"] = [{"fold": f, "seeds": seeds_by_fold[f]} for f in folds]
    out["seeds_reused"] = sorted(s for s, c in counts.items() if c > 1)
    return out


def _training_overlap(share: Optional[Mapping[str, Any]]) -> Optional[float]:
    """The mean training overlap a break-even is held against (D-090 (2)): the larger of the two sides'
    mean shares, None when either side is not recorded."""
    if not share:
        return None
    means = [(share.get(name) or {}).get("mean") for name in ("A", "B")]
    return None if any(m is None for m in means) else float(max(means))


def superseded_markdown(superseded: Sequence[Mapping[str, Any]]) -> List[str]:
    """The lines report.md gives the superseded cells (NT-441), from a result's ``superseded`` entries (as
    ``result.json`` stores them); [] when there are none. The control panel shows the same words."""
    if not superseded:
        return []
    lines = ["**Superseded cells** (NT-168, the scenario's supersede record: the old cell stays in its store "
             "and is left out of this comparison):", ""]
    for x in superseded:
        where = f"side {x['side']}" if x["side"] != "neither" else "another configuration, not compared"
        lines.append(f"- {where}: `{x['scenario']}` / `{x['configuration']}` fold {x['fold']} seed {x['seed']}: "
                     f"cell {x['old_run_id']} is replaced by {x['new_run_id']} (`{x['new_run_dir']}`); "
                     f"{x['decision']}: {x['reason']}" + ("" if x["in_pairs"] else " (behind no pair)"))
    lines.append("")
    return lines


def fold_dependence_markdown(break_even: Optional[Sequence[Mapping[str, Any]]],
                             share: Optional[Mapping[str, Any]]) -> List[str]:
    """The section "What the folds share (D-090)" of report.md, after everything else (NT-437), from a result's
    ``break_even_correlation`` entries and its ``folds_share`` (as ``result.json`` stores them); [] when both are
    absent. The control panel shows the same words."""
    if not break_even and share is None:
        return []
    out = ["", "## What the folds share (D-090)", "",
           "Break-even correlation: the largest common correlation between the folds' paired differences at "
           "which the verdict still holds (its interval widened by sqrt((1 + (n - 1) rho) / (1 - rho))). A "
           "sensitivity, not an estimate of the correlation; fragile when it is below the folds' mean share of "
           "training bars. That share is a proxy for the correlation of the differences, not a measurement of it, "
           "and seeds that more than one fold reuses correlate the folds too, which it does not count. Bars are "
           "counted by time, from a block's first to its last timestamp at the run's bar size, so a gap in the data "
           "counts as bars.", ""]
    if break_even:
        out += ["| verdict of | metric | verdict | threshold | bound | q | break-even | fragile |",
                "|---|---|---|---|---|---|---|---|"]
        notes = []
        for b in break_even:
            q = f"{b['q']:.4g}" if b["q"] is not None else "n/a"
            rho = f"{b['rho']:.3f}" if b["rho"] is not None else "n/a"
            fragile = "n/a" if b["fragile"] is None else ("yes" if b["fragile"] else "no")
            out.append(f"| {b['verdict_of']} | {b['metric']} | {b['verdict']} | {b['threshold']:.4g} | "
                       f"{b['bound'] or 'n/a'} | {q} | {rho} | {fragile} |")
            if b["note"]:
                notes.append(f"- {b['verdict_of']} `{b['metric']}`: {b['note']}")
        if notes:
            out += [""] + notes
    sh = share
    if sh is not None:
        def side(name: str) -> str:
            x = sh[name]
            if x["mean"] is not None:
                return f"{name} mean {x['mean']:.3f}, max {x['max']:.3f}"
            return f"{name} not recorded ({x['not_recorded']})" if x["not_recorded"] else f"{name} n/a"

        reused = sh["seeds_reused"]
        out += ["", "Training bars two judgement folds share (shared bars / sqrt(bars x bars), from meta.json "
                    "blocks.train): " + side("A") + ("; B the same blocks" if sh["same_blocks"] else "; " + side("B"))
                + ". Seeds on more than one judgement fold: " + (f"{reused}." if reused else "none.")]
    return out


# -------------------------------------------------------------------------------------- the result
@dataclass
class CompareResult:
    spec: CompareSpec
    pairs: List[Pair]
    excluded: List[Excluded]
    fold_rows: List[FoldRow]
    estimate: Dict[str, Any]
    verdict: str
    refusal_reason: Optional[str]
    guard_rail_results: List[Dict[str, Any]]
    non_inferiority: Optional[Dict[str, Any]]
    alpha_used: float
    generated_utc: str = field(default_factory=_utcnow)
    # NT-441 and NT-437: written after the fields above, so a result without them is the result of before
    superseded: List[Dict[str, Any]] = field(default_factory=list)
    break_even: List[Dict[str, Any]] = field(default_factory=list)
    share: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spec": self.spec.to_dict(), "spec_hash": self.spec.spec_hash,
            "registration": self.spec.registration_info(),
            "n_pairs": len(self.pairs), "n_folds": len(self.fold_rows),
            "pairs": [vars(p) for p in self.pairs],
            "fold_rows": [vars(f) for f in self.fold_rows],
            "excluded_pairs": [vars(e) for e in self.excluded],
            "estimator": self.spec.estimator, "alpha_used": self.alpha_used,
            "estimate": self.estimate, "verdict": self.verdict, "refusal_reason": self.refusal_reason,
            "guard_rails": self.guard_rail_results, "non_inferiority": self.non_inferiority,
            "generated_utc": self.generated_utc,
            "superseded": self.superseded, "break_even_correlation": self.break_even, "folds_share": self.share,
        }

    def to_markdown(self) -> str:
        s = self.spec
        lines = [f"# {s.name}", "", s.description, "",
                f"**A** = `{s.scenario_a}`, **B** = `{s.scenario_b}` · metric `{s.metric}` "
                f"({s.direction}, {s.metric_kind}) · minimum effect {s.min_effect:g} · "
                f"judgement folds {list(s.judgment_folds)} (min_folds {s.min_folds}) · alpha {s.alpha:g}", "",
                f"spec hash `{s.spec_hash}` · registered {s.registered_utc} "
                f"(effective {s.effective_registered_utc}, source {s.registered_utc_source})", ""]
        lines += superseded_markdown(self.superseded)
        if self.refusal_reason:
            lines += [f"**Refused: {self.refusal_reason}**", ""]
            if self.excluded:
                lines += [f"{len(self.excluded)} pair(s) excluded:", ""]
                for e in self.excluded:
                    lines.append(f"- seed {e.seed}, fold {e.fold}: {e.reason}")
            return "\n".join(lines)
        est = self.estimate
        lines += [f"**Verdict: {self.verdict}** ({s.estimator}: {est['estimate']:.4g}, "
                 f"95% CI [{est['ci_lo']:.4g}, {est['ci_hi']:.4g}], n = {len(self.fold_rows)} folds, "
                 f"{len(self.pairs)} pairs)", ""]
        if "note" in est:
            lines += [f"_{est['note']}_", ""]
        lines += ["| fold | seeds | mean diff |", "|---|---|---|"]
        for fr in self.fold_rows:
            lines.append(f"| {fr.fold} | {list(fr.seeds)} | {fr.mean_diff:.4g} |")
        lines += ["", "| seed | fold | A | B | diff |", "|---|---|---|---|---|"]
        for p in self.pairs:
            lines.append(f"| {p.seed} | {p.fold} | {p.a_value:.4g} | {p.b_value:.4g} | {p.diff:.4g} |")
        if self.excluded:
            lines += ["", f"{len(self.excluded)} pair(s) excluded:", ""]
            for e in self.excluded:
                lines.append(f"- seed {e.seed}, fold {e.fold}: {e.reason}")
        if self.guard_rail_results:
            lines += ["", "## Guard-rails", "", "| metric | verdict | estimate | CI |", "|---|---|---|---|"]
            for g in self.guard_rail_results:
                lines.append(f"| {g['metric']} | {g['verdict']} | {g['estimate']['estimate']:.4g} | "
                             f"[{g['estimate']['ci_lo']:.4g}, {g['estimate']['ci_hi']:.4g}] |")
        if self.non_inferiority is not None:
            lines += ["", f"Non-inferiority (margin {s.non_inferiority_margin:g}): "
                          f"**{self.non_inferiority['verdict']}**"]
        lines += fold_dependence_markdown(self.break_even, self.share)
        return "\n".join(lines)


def observed_design(spec: CompareSpec) -> Tuple[int, int]:
    """(n_folds, seeds_per_fold): the design ``--simulate`` should be calibrated to, read from the
    spec's ACTUAL paired runs rather than assumed (QA repair round 2, point 3: a null/power check
    run against a made-up default design says nothing about the comparison that was actually made).
    ``n_folds`` is the number of judgement folds with at least one usable pair; ``seeds_per_fold`` is
    the total pair count divided by that (rounded, since real designs are seldom perfectly uniform
    across folds), at least 1. Falls back to ``(spec.min_folds, 1)`` when no pair survives yet (a
    spec compared before its runs exist), so ``simulate_error_rates`` still has a usable design."""
    pairs, _ = pair_runs(spec)
    fold_rows = _fold_rows(pairs)
    if not fold_rows:
        return spec.min_folds, 1
    return len(fold_rows), max(1, round(len(pairs) / len(fold_rows)))


def _refuse(spec: CompareSpec, reason: str, *, pairs=(), excluded=(), superseded=()) -> CompareResult:
    return CompareResult(spec, list(pairs), list(excluded), [], {"estimate": float("nan"), "ci_lo": float("nan"),
                                                                  "ci_hi": float("nan"), "statistic": float("nan")},
                        "refused", reason, [], None, spec.alpha, superseded=list(superseded))


def compare(spec: CompareSpec) -> CompareResult:
    """Run the comparison a pre-registered :class:`CompareSpec` describes: lock/verify its
    registration, read both scenarios once with their supersede records applied (NT-441; a record that
    cannot be applied raises :class:`~neural_trade.experiments.leaderboard.SupersedeError`), pair,
    aggregate to one row per judgement fold, compute the paired estimate and verdict over folds, judge
    every guard-rail by the same paired test (D-025, D-046), and give each judged verdict's break-even
    correlation and what the folds share (D-090, NT-437)."""
    reg_reason = _check_and_record_registration(spec)
    if reg_reason:
        return _refuse(spec, reg_reason)

    rows_a, rows_b = _side_rows(spec)
    pairs, excluded, used = _pair_rows(spec, rows_a, rows_b)
    superseded = _superseded_entries(spec, rows_a, rows_b,
                                     [r["run_id"] for ra, rb in used.values() for r in list(ra) + list(rb)])
    fold_rows = _fold_rows(pairs)
    # the fold count is checked first (D-046: the unit of inference is the fold): a design with too
    # few judgement folds is refused by naming the fold count, even when it also has too few pairs.
    if len(fold_rows) < spec.min_folds:
        return _refuse(spec, f"only {len(fold_rows)} judgement fold(s) had a usable pair "
                             f"({sorted(fr.fold for fr in fold_rows)}), need >= {spec.min_folds} (D-046)",
                        pairs=pairs, excluded=excluded, superseded=superseded)
    if len(pairs) < spec.min_pairs:
        return _refuse(spec, f"only {len(pairs)} pair(s) survived (need >= {spec.min_pairs}); "
                             f"{len(excluded)} excluded, see excluded_pairs", pairs=pairs, excluded=excluded,
                        superseded=superseded)

    effective = _parse_utc(spec.effective_registered_utc)
    starts = [p.a_created_utc for p in pairs if p.a_created_utc] + [p.b_created_utc for p in pairs if p.b_created_utc]
    if starts:
        earliest = min(starts, key=_parse_utc)
        if _parse_utc(earliest) < effective:
            return _refuse(spec, f"a compared run started at {earliest}, before the spec's effective "
                                 f"registration {spec.effective_registered_utc} ({spec.registered_utc_source}): "
                                 f"the spec was written or changed after GPU time began", pairs=pairs,
                            excluded=excluded, superseded=superseded)
    planned = spec.pairs_planned_for_this_look
    if planned is not None and len(pairs) != planned:
        return _refuse(spec, f"{len(pairs)} pairs found but the spec pre-registered exactly {planned} for "
                             f"look {spec.look_index}/{spec.looks} (no peeking): re-register before adding runs",
                        pairs=pairs, excluded=excluded, superseded=superseded)

    alpha_used = pocock_alpha(spec.alpha, spec.looks, one_sided=False) if spec.looks > 1 else spec.alpha
    fold_diffs = np.array([fr.mean_diff for fr in fold_rows], float)
    est = _estimate(fold_diffs, estimator=spec.estimator, alpha=alpha_used)
    verdict = _verdict_from_ci(est["ci_lo"], est["ci_hi"], spec.min_effect, "A", "B")
    break_even = [_break_even_entry("primary", spec.metric, verdict,
                                    -spec.min_effect if verdict == "B beats A" else spec.min_effect, fold_diffs, est,
                                    estimator=spec.estimator, alpha=alpha_used)]

    guard_results = []
    guard_break_even = []
    for g in spec.guard_rails:
        gp, _gexcluded, _gused = _pair_rows(spec, rows_a, rows_b, metric=g.metric, direction=g.direction,
                                            metric_kind=g.metric_kind)
        gp = [p for p in gp if any(pp.seed == p.seed and pp.fold == p.fold for pp in pairs)]
        gfold_rows = _fold_rows(gp)
        if len(gfold_rows) < spec.min_folds:
            guard_results.append({"metric": g.metric, "verdict": "undecided", "n_folds": len(gfold_rows),
                                  "estimate": {"estimate": float("nan"), "ci_lo": float("nan"),
                                              "ci_hi": float("nan"), "statistic": float("nan")}})
            guard_break_even.append(_break_even_entry("guard_rail", g.metric, "undecided", -g.max_degradation, [],
                                                      guard_results[-1]["estimate"], estimator=spec.estimator,
                                                      alpha=alpha_used))
            continue
        gdiffs = np.array([fr.mean_diff for fr in gfold_rows], float)
        gest = _estimate(gdiffs, estimator=spec.estimator, alpha=alpha_used)
        gv = ("pass" if gest["ci_lo"] > -g.max_degradation else
             "breach" if gest["ci_hi"] < -g.max_degradation else "undecided")
        guard_results.append({"metric": g.metric, "verdict": gv, "n_folds": len(gfold_rows), "estimate": gest})
        guard_break_even.append(_break_even_entry("guard_rail", g.metric, gv, -g.max_degradation, gdiffs, gest,
                                                  estimator=spec.estimator, alpha=alpha_used))

    ni = None
    if spec.non_inferiority_margin is not None:
        ni = {"margin": spec.non_inferiority_margin,
             "verdict": non_inferiority_verdict(est["ci_lo"], est["ci_hi"], spec.non_inferiority_margin)}
        break_even.append(_break_even_entry("non_inferiority", spec.metric, ni["verdict"],
                                            -spec.non_inferiority_margin, fold_diffs, est, estimator=spec.estimator,
                                            alpha=alpha_used))
    break_even += guard_break_even

    cells: Dict[int, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    for (_seed, fold), (ra, rb) in sorted(used.items()):
        cells.setdefault(fold, ([], []))
        cells[fold][0].extend(ra)
        cells[fold][1].extend(rb)
    share = folds_share(cells)
    overlap = _training_overlap(share)
    for b in break_even:
        if b["rho"] is not None:
            b["fragile"] = None if overlap is None else bool(b["rho"] < overlap)

    return CompareResult(spec, pairs, excluded, fold_rows, est, verdict, None, guard_results, ni, alpha_used,
                         superseded=superseded, break_even=break_even, share=share)


# ----------------------------------------------------------------------------------- error simulation
def simulate_error_rates(spec: CompareSpec, *, n_folds: Optional[int] = None, seeds_per_fold: int = 1,
                         n_sim: int = 1000, seed: int = 0) -> Dict[str, Any]:
    """Calibrated null/power simulation matching the fold x seed structure :func:`compare` actually
    uses (D-046): each simulated judgement fold gets one shared ``block_sd`` (or ``noise_sd``, treated
    as the fold's own noise when it is the only component given) draw, and each of its
    ``seeds_per_fold`` seeds adds independent ``seed_sd`` noise on top; the fold's mean over its
    seeds is what the paired test runs over (:func:`_estimate`, ``spec.estimator`` included), exactly
    as :func:`compare` computes it -- not a per-pair statistic, which understates the truly-null false
    "beats" rate whenever more than one seed shares a fold's block noise (D-025's acceptance
    criterion; D-037's "calibrated to the measured variance components").

    ``n_folds`` defaults to ``spec.min_folds``; refuses fewer than that (a design with too few
    judgement folds is invalid regardless of how many seeds it has, D-046). Needs ``spec.noise_sd``
    (then treated as the fold-level component, ``seed_sd`` implicitly 0), or both ``spec.seed_sd``
    and ``spec.block_sd``.
    """
    if spec.block_sd is not None:
        block_sd = spec.block_sd
        seed_sd = spec.seed_sd if spec.seed_sd is not None else 0.0
    elif spec.noise_sd is not None:
        block_sd, seed_sd = spec.noise_sd, 0.0
    else:
        raise CompareError("simulate_error_rates needs spec.noise_sd, or spec.block_sd (with an optional "
                          "spec.seed_sd)")
    n_folds = n_folds if n_folds is not None else spec.min_folds
    if n_folds < spec.min_folds:
        raise CompareError(f"n_folds={n_folds} is below spec.min_folds={spec.min_folds}: not a valid design")
    n_sim = max(1000, int(n_sim))
    rng = np.random.default_rng(seed)
    alpha_used = pocock_alpha(spec.alpha, spec.looks, one_sided=False) if spec.looks > 1 else spec.alpha
    # the noise_sd this call is "calibrated to" for reporting: the resulting per-fold-mean sd
    effective_noise_sd = float(np.sqrt(block_sd ** 2 + (seed_sd ** 2) / max(1, seeds_per_fold)))

    def _fold_means(effect: float) -> np.ndarray:
        block = rng.normal(0.0, block_sd, size=(n_sim, n_folds, 1)) if block_sd > 0 else \
            np.zeros((n_sim, n_folds, 1))
        seeds = rng.normal(effect, seed_sd, size=(n_sim, n_folds, seeds_per_fold)) if seed_sd > 0 else \
            np.full((n_sim, n_folds, seeds_per_fold), effect)
        return (block + seeds).mean(axis=2)                        # [n_sim, n_folds]: the fold means compare() uses

    def _verdicts(fold_means: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        beats_a = np.zeros(n_sim, dtype=bool)
        beats_b = np.zeros(n_sim, dtype=bool)
        for i in range(n_sim):
            est = _estimate(fold_means[i], estimator=spec.estimator, alpha=alpha_used)
            v = _verdict_from_ci(est["ci_lo"], est["ci_hi"], spec.min_effect, "A", "B")
            beats_a[i] = v == "A beats B"
            beats_b[i] = v == "B beats A"
        return beats_a, beats_b

    beats_a0, beats_b0 = _verdicts(_fold_means(0.0))
    false_beats = beats_a0 | beats_b0
    false_rate = float(false_beats.mean())
    mc_error = float(np.sqrt(false_rate * (1 - false_rate) / n_sim))

    beats_a2, _ = _verdicts(_fold_means(2.0 * spec.min_effect))
    power = float(beats_a2.mean())
    power_mc_error = float(np.sqrt(power * (1 - power) / n_sim))

    return {"n_sim": n_sim, "n_folds": n_folds, "seeds_per_fold": seeds_per_fold, "block_sd": block_sd,
           "seed_sd": seed_sd, "noise_sd": effective_noise_sd, "alpha_used": alpha_used, "seed": seed,
           "estimator": spec.estimator, "false_beats_rate": false_rate, "false_beats_mc_error": mc_error,
           "power_at_2x_min_effect": power, "power_mc_error": power_mc_error}


__all__ = ["CompareError", "CompareResult", "CompareSpec", "Excluded", "FoldRow", "GuardRail", "Pair", "SHARE_MEASURE",
          "break_even_correlation", "compare", "fold_dependence_markdown", "folds_share", "intersection_union_verdict",
          "non_inferiority_verdict", "observed_design", "pair_runs", "per_fold_retention", "simulate_error_rates",
          "superseded_markdown"]
