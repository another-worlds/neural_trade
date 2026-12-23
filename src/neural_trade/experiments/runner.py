"""The experiment engine's resumable runner (NT-026).

    from neural_trade.experiments.runner import Runner
    report = Runner.from_spec("configs/scenarios/reference.yaml", store="runs").run()
    # or: neural-trade scenario run configs/scenarios/reference.yaml [--max-cells N]

**Plan first.** Before anything trains, :meth:`Runner.plan` checks the whole scenario: the spec
(unknown keys, every cell's Config, the strategy and cost settings), the components each Config
names (registries), and the data (the file exists and is fingerprinted; every fold is a usable
fold of the purged split; WINDOW_STEP = 1 for next-open fills). Any error stops it with nothing
written.

**One cell, one run directory.** Each pending (configuration, fold, seed) cell trains into a new
directory ``<store>/scenarios/<scenario>/<run id>-<cell key>/`` (experiments.run_context), is
scored by experiments.scorer on its fold's out-of-sample block, stores that block's and the
calibration block's predictions with their bars (``predictions_oos.npz``, ``predictions_cal.npz``:
heavy, machine-local, git-ignored; ``neural-trade scenario rescore`` backtests other strategies on
them without retraining, experiments.rescore), and ends with ``result.json`` (status, error,
scores); the index is updated from those files after every cell. The runner never
writes into an existing directory, never overwrites a file and deletes nothing: a name that is
taken gets a ``-2``, ``-3`` ... suffix.

**Resume.** Re-running the same scenario skips every cell that already has a finished run
(``done``; ``failed`` too unless ``retry_failed``) with the same config identity (NT-083: the
fields that are not at their Config default, recomputed from that run's config.yaml) and settings
hash, and that trained on the fold blocks today's plan cuts (NT-442: the recorded purge gap and block ranges equal
the plan's). An earlier run of the cell that differs in its configuration (NT-172: a default changed since, or the spec
was edited), its settings or its blocks is never this cell's result and is never reused: the plan names it with the
reason (``PlannedCell.stale``, ``plan_table``'s ``not_reused``), and before the cell trains anew the runner logs a
warning naming the cell, what differs and what to do. Nothing is retrained silently.
A cell whose directory has no result.json (interrupted) is kept as it is, indexed as
``incomplete``, and trained again into a new directory. Cells run one at a time in this process;
each starts from a cleared Keras session and a seeded state, so a resumed scenario reproduces
the scores of an uninterrupted one. Run one runner per scenario at a time.

**Order (NT-324).** Cells train fold-major: fold by fold in the spec's order, inside a fold seed by seed, and for
each (fold, seed) every configuration (an "arm") once, in the spec's order on the first (fold, seed) and reversed
on the next one, and so on (ABBA: A B, B A, A B, ...; :func:`run_order`). Two arms of one fold and seed therefore
train next to each other, so machine load drifts through both alike, and a resume trains the pending cells in the
same order. The order changes no cell, hash or run id. :func:`neural_trade.experiments.speed.paired_speed` gives the
paired per-fold ratio of sec_per_step between two arms from such adjacent cells.

**Options for pre-registered studies (NT-063).** Each is off by default and leaves every cell, hash and run id of a
spec without it as it is.

* ``lambda_calibration: {mode: once, fold: F, seed: S}``: the loss weights are measured ONCE, by the trainer's own
  calibration pass (:func:`measure_loss_weights`), on the scenario's shared configuration (``base_config`` and
  ``overrides``, no variant) at dev fold F (never the test fold) and seed S, before any cell trains, and stored in
  ``scenarios/<scenario>/lambda_calibration.json`` with the fold, seed, configuration hash, commit and what the pass
  measured. Exactly one runner on a store measures (a claim); the others wait for its file. Every cell then trains
  with these weights in its Config and no calibration pass of its own; a ``LAMBDA_*`` that a configuration sets
  itself stays its own (an ablation arm), and ``ABLATE_LAMBDAS`` still applies last. A file of another configuration,
  fold, seed or commit, or a cell that finds no file, stops the run before training. meta.json ``engine``
  ``lambda_calibration`` names the frozen fields and the variant's.
* ``run: {cap_extension: true}``: a cell whose training ran all ``EPOCHS`` epochs without early stopping ending it
  (result.json ``cap``) is trained once more with the same configuration, fold and seed at ``2 x EPOCHS``
  (:meth:`Runner.extend_cell`; an extension is never extended). Both runs stay; the extension records
  ``extends``, and ``scenarios/<scenario>/supersede.json`` (NT-441's record, which the leaderboard, the comparator and
  the rescore apply) says that it replaces the short run. Configurations with early stopping off are refused.
* Every cell records how its training ends and which epoch it serves (``engine.early_stopping``,
  :func:`~neural_trade.experiments.scenario.early_stopping_of`) and the GPU-free reading at its start
  (``engine.gpu_at_start``).

An option that trains a cell with fields away from its spec values (the frozen weights, the doubled ``EPOCHS``)
records those fields' spec values in meta.json (``engine.spec_values``); the cell's identity is computed with them
(scenario.config_hash_of_dir), so a resume, the rescore and the ensembles find it as the spec's cell.

**Seed ensembles (NT-315).** A scenario with ``ensemble:`` also scores, after its cells, each configuration x
fold whose chosen seeds are all done as one ensemble, from the stored predictions (experiments.ensemble; CPU,
nothing is trained). They are recorded under ``scenarios/<scenario>/ensembles/``, apart from the cells and the
index, and listed in the report's ``ensembles``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from neural_trade.core.config import Config
from neural_trade.core.costs import COST_FIELDS
from neural_trade.evaluation.frame import legacy_purge_gap
from neural_trade.experiments.dataset import LayoutCache, setup_of
from neural_trade.experiments.scenario import (LOSS_WEIGHT_FIELDS, Cell, Scenario, ScenarioError, _config_step,
                                               config_hash, config_identity,
                                               config_identity_of_dir, describe_identity_difference,
                                               early_stopping_of, identity_difference, short_hash)
from neural_trade.experiments.store import RESULT_FILE, RunStore
from neural_trade.utils.atomic import atomic_write_json

logger = logging.getLogger(__name__)

ENGINE_SCHEMA_VERSION = 1
FINISHED = ("done", "failed")
#: NT-063 (1): the frozen loss weights of ``lambda_calibration: once``, in the scenario's directory, and the claim
#: under which exactly one runner measures them
LOSS_WEIGHTS_FILE = "lambda_calibration.json"
LOSS_WEIGHTS_CLAIM = "lambda_calibration"
LOSS_WEIGHTS_WAIT_S = 7200.0     # how long a runner waits for another runner's measurement before it refuses
LOSS_WEIGHTS_POLL_S = 2.0
#: NT-063 (3): the ``decision`` of a cap extension's supersede record (its run directory is named like any run of
#: its cell; meta.json ``engine.cap_extension`` and result.json ``extends`` name the run it extends)
CAP_EXTENSION_DECISION = "NT-063 cap_extension"
#: NT-441's record of superseded cells (experiments.leaderboard.SUPERSEDE_FILE), which every reader applies
SUPERSEDE_FILE = "supersede.json"
SUPERSEDE_CLAIM = "supersede"
#: NT-063 (4): the GPU-free reading at each cell's start (experiments.sweep.nvidia_smi_gpu_check), in one-second
#: dmon samples; a record, never a gate (the launch gate is the sweep's, NT-422)
GPU_CHECK_SAMPLES = 3


def train_cell(ctx, *, calibrate: bool = True, save_artifacts: bool = False):
    """The default trainer: ``train_and_evaluate`` on the cell's run context, from a cleared Keras
    session (unseeded op seeds come from per-process counters, see tests/test_reproducibility.py).
    It fits the calibration block (the scorer fits the strategy there) and never warm-starts. In strict mode
    (``STRICT_LOSS_MASKS``, NT-036) the run fails loudly, naming the loss term, at the end of the first epoch
    with a non-finite term or step (training.stability_guard, NT-038); with the default config nothing is added."""
    import tensorflow as tf

    from neural_trade.training.stability_guard import StabilityGuard
    from neural_trade.training.trainer import train_and_evaluate

    tf.keras.backend.clear_session()
    guard = [StabilityGuard()] if bool(ctx.config.STRICT_LOSS_MASKS) else None
    return train_and_evaluate(config=ctx.config, run_context=ctx, force=True, calibrate=calibrate,
                              fit_calibration=True, save_artifacts=save_artifacts, extra_callbacks=guard)


def cell_run_name(scenario: str, cell_key: str) -> str:
    """The name part of a new run id: ``<cell key>-<6 hex of the scenario name's sha256>`` (NT-182). The cell
    key is unique only inside a scenario, the run id is the index's key across scenarios; older ids
    (no suffix) stay as they are."""
    return f"{cell_key}-{hashlib.sha256(scenario.encode('utf-8')).hexdigest()[:6]}"


BLOCK_NAMES = ("train", "val", "cal", "test")


def _recorded_blocks(run_dir) -> Dict[str, Any]:
    """The fold blocks a run recorded (meta.json ``blocks``: the purge ``gap`` and each block's ``start`` and ``stop``);
    {} when it records none."""
    try:
        meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    blocks = meta.get("blocks") if isinstance(meta, dict) else None
    return blocks if isinstance(blocks, dict) else {}


def blocks_moved(recorded: Mapping[str, Any], fold: Mapping[str, Any], config: Config) -> Optional[str]:
    """NT-442: why a run's fold blocks are not the ones today's plan cuts for its cell, or None when they are.

    A run that records its blocks (meta.json ``blocks``, every engine run) is compared on the purge gap and on each
    block's sequence range. A run that records neither its gap nor its blocks is judged by the rule of NT-442 (2): it
    trained with the only gap there was, LOOKBACK + max(HORIZON_STEPS), so it is this cell's run when the plan's gap
    is that one, and not otherwise."""
    plan_gap = int(fold["gap"])
    plan_blocks = fold.get("blocks") or {}
    run_gap = recorded.get("gap")
    has_blocks = any(isinstance(recorded.get(b), dict) for b in BLOCK_NAMES)
    if run_gap is None and not has_blocks:
        old = legacy_purge_gap(config)
        if plan_gap == old:
            return None
        return (f"it records no fold blocks, so it trained with the purge gap of every run before NT-193, {old} bars "
                f"(LOOKBACK + max(HORIZON_STEPS)); the plan cuts this fold with a gap of {plan_gap} bars")
    parts = []
    if run_gap is not None and int(run_gap) != plan_gap:
        parts.append(f"purge gap {int(run_gap)} bars in the run, {plan_gap} in the plan")
    for b in BLOCK_NAMES:
        rb, pb = recorded.get(b), plan_blocks.get(b)
        if not isinstance(rb, dict) or not isinstance(pb, dict):
            continue
        r_rng, p_rng = (rb.get("start"), rb.get("stop")), (pb.get("start"), pb.get("stop"))
        if None not in r_rng and None not in p_rng and tuple(map(int, r_rng)) != tuple(map(int, p_rng)):
            parts.append(f"{b} block [{r_rng[0]}, {r_rng[1]}) in the run, [{p_rng[0]}, {p_rng[1]}) in the plan")
    if not parts:
        return None
    why = ("NT-193 widened the purge gap of configurations whose longest past-delta lag reaches beyond LOOKBACK"
           if run_gap is not None and int(run_gap) != plan_gap else "the fold layout changed since the run")
    return "its fold blocks moved: " + "; ".join(parts) + f" ({why})"


def _recorded_gap_policy(run_dir) -> bool:
    """True when the run's meta.json carries the hole record (``dataset.gaps``) the gap policy writes."""
    try:
        meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(((meta.get("dataset") or {}).get("gaps")))


@dataclass
class PlannedCell:
    cell: Cell
    config: Config
    config_hash: str
    fold: Dict[str, Any]                 # DataLayout.fold(): fold, fold_id, n_usable_folds, role, gap, blocks
    dataset: Dict[str, Any]
    setup: Dict[str, Any]
    state: str = "pending"               # pending | done | failed | extend (from the index; extend: NT-063 (3))
    runs: List[str] = field(default_factory=list)   # run ids of this cell's earlier attempts
    # NT-063: the fields an engine option sets away from the cell's spec values, with those spec values (meta.json
    # engine.spec_values; scenario.config_hash_of_dir computes the cell's identity with them)
    spec_values: Dict[str, Any] = field(default_factory=dict)
    lambda_calibration: Dict[str, Any] = field(default_factory=dict)   # NT-063 (1): the cell's frozen-weights record
    extends: Optional[str] = None        # NT-063 (3): state "extend": the done run at the cap that is to be extended
    # NT-063 (3): (short run id, extension run directory, the cell's EPOCHS) of each done extension of this cell
    done_extensions: List[tuple] = field(default_factory=list)
    # NT-172, NT-442: earlier runs of this cell key that are not this cell's result: {"run_id", "status", "reason"}
    stale: List[Dict[str, str]] = field(default_factory=list)

    @property
    def key(self) -> str:
        return self.cell.key

    @property
    def role(self) -> str:
        return self.fold["role"]


@dataclass
class RunReport:
    scenario: str
    store: str
    index: str
    n_cells: int
    skipped: List[str] = field(default_factory=list)          # finished before this call
    ran: List[Dict[str, str]] = field(default_factory=list)   # {"cell", "status", "run_dir"}
    pending: List[str] = field(default_factory=list)          # not run (max_cells reached)
    ensembles: Optional[Dict[str, Any]] = None                # NT-315: the scenario's seed ensembles, when it asks
    # NT-172, NT-442: per cell that this call trains, its earlier runs that are not its result, with the reason
    not_reused: Dict[str, List[Dict[str, str]]] = field(default_factory=dict)

    @property
    def failed(self) -> List[str]:
        return [r["cell"] for r in self.ran if r["status"] != "done"]

    def to_dict(self) -> Dict[str, Any]:
        out = {"scenario": self.scenario, "store": self.store, "index": self.index, "n_cells": self.n_cells,
               "skipped": self.skipped, "ran": self.ran, "failed": self.failed, "pending": self.pending}
        if self.ensembles is not None:
            out["ensembles"] = self.ensembles
        if self.not_reused:
            out["not_reused"] = self.not_reused
        return out


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_new(path: Path, obj: Any) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=2, default=str))


class Runner:
    """Runs a :class:`~neural_trade.experiments.scenario.Scenario` into a :class:`RunStore`.

    ``trainer(ctx, *, calibrate, save_artifacts)`` returns a TrainResult for the run context's
    config (default :func:`train_cell`); tests inject a fast one.
    """

    def __init__(self, scenario: Scenario, store="runs", *, index_path=None,
                 trainer: Optional[Callable[..., Any]] = None, check_components: bool = True,
                 claim_cells: bool = False, measure: Optional[Callable[[Config], Any]] = None,
                 gpu_check: Optional[Callable[[], Any]] = None, loss_weights_wait_s: float = LOSS_WEIGHTS_WAIT_S):
        self.scenario = scenario
        self.store = store if isinstance(store, RunStore) else RunStore(store, index_path)
        self.trainer = trainer if trainer is not None else train_cell
        self.check_components = check_components
        self.claim_cells = claim_cells       # NT-030: a lock file per cell (experiments.claims), for parallel runners
        self._layouts = LayoutCache()
        # NT-063 (1): measure(config) -> the calibration pass's result (default: measure_loss_weights, the trainer's
        # own pass); tests inject a fast one
        self.measure = measure if measure is not None else measure_loss_weights
        self.loss_weights_wait_s = float(loss_weights_wait_s)
        self._frozen: Optional[Dict[str, Any]] = None        # the frozen loss weights' file, once read
        self._measurement: Dict[str, Any] = {}               # what they are measured on (fold, seed, config hash)
        self.gpu_check = gpu_check if gpu_check is not None else _default_gpu_check     # NT-063 (4)

    @classmethod
    def from_spec(cls, path, store="runs", **kwargs) -> "Runner":
        return cls(Scenario.from_yaml(path), store, **kwargs)

    # -------------------------------------------------------------- plan
    def plan(self) -> List[PlannedCell]:
        """Validate everything and return the cells with their state; writes nothing but the index
        (re-read from the scenario's run directories when that directory exists)."""
        sc = self.scenario
        pairs = sc.validate()
        if self.check_components:
            self._check_components([cfg for _, cfg in pairs])
        planned: List[PlannedCell] = []
        seen: Dict[tuple, str] = {}
        for cell, cfg in pairs:
            try:
                layout = self._layouts.get(cfg)
                fold = layout.fold(cell.fold)
            except ScenarioError:
                raise
            except (ValueError, OSError) as exc:
                raise ScenarioError(f"{sc.where()}: cell {cell.key}: {exc}") from exc
            same = (cell.configuration.name, fold["position"], cell.seed)
            if same in seen:
                raise ScenarioError(f"{sc.where()}: folds {seen[same]} and {cell.fold} are the same fold of the data")
            seen[same] = str(cell.fold)
            setup = setup_of(cfg)
            # the costs the cell is scored at: the config's profile with the spec's backtest: entries on top
            setup["cost_profile"] = {**setup["cost_profile"], **{k: float(sc.backtest[k]) for k in COST_FIELDS
                                                                 if sc.backtest.get(k) is not None}}
            planned.append(PlannedCell(cell, cfg, config_hash(cfg), fold, dict(layout.fingerprint), setup))
        if sc.lambda_calibration:
            self._plan_loss_weights(planned)
        if sc.run.cap_extension:
            self._check_cap_extension(planned)
        self._mark_states(planned)
        return planned

    # -------------------------------------------------------------- NT-063 (1): lambda_calibration: once
    def loss_weights_path(self) -> Path:
        return self.store.scenario_dir(self.scenario.name) / LOSS_WEIGHTS_FILE

    def _plan_loss_weights(self, planned: List[PlannedCell]) -> None:
        """Check the measurement's fold (a usable dev fold, never the test fold), read the frozen file when it
        exists (refusing one of another configuration or commit), and give every cell its training config: its own
        Config with the frozen weights in every loss-weight field its configuration does not set itself."""
        sc = self.scenario
        lc = sc.lambda_calibration
        mcfg = sc.measurement_config()
        try:
            layout = self._layouts.get(mcfg)
            mfold = layout.fold(int(lc["fold"]))
        except ScenarioError:
            raise
        except (ValueError, OSError) as exc:
            raise ScenarioError(f"{sc.where()}: lambda_calibration.fold {lc['fold']}: {exc}") from exc
        if mfold["role"] == "test":
            raise ScenarioError(f"{sc.where()}: lambda_calibration.fold {lc['fold']} is the test fold (the latest "
                                f"usable fold, fold_id {mfold['fold_id']}); the loss weights are measured on a dev fold")
        self._measurement = {"fold": int(lc["fold"]), "fold_id": mfold["fold_id"], "seed": int(lc["seed"]),
                             "config_hash": config_hash(mcfg),
                             "dataset_sha256": (layout.fingerprint or {}).get("sha256")}
        doc = self._read_loss_weights()
        self._frozen = doc
        if doc is None:
            return          # nothing measured yet: the cells are planned on their spec values (all pending)
        rel = self.loss_weights_path().relative_to(self.store.root).as_posix()
        for pc in planned:
            params = pc.cell.configuration.params
            frozen = {f: v for f, v in doc["weights"].items() if f not in params}
            spec_values = {f: getattr(pc.config, f) for f in frozen}
            pc.config = _config_step(lambda c=pc.config, fr=frozen: c.copy(**fr),
                                     f"cell {pc.key} with the frozen loss weights of {rel}", sc.where())
            pc.spec_values = {**pc.spec_values, **spec_values}
            pc.lambda_calibration = {
                "file": rel, "mode": doc["mode"], "fold": doc["fold"], "fold_id": doc["fold_id"], "seed": doc["seed"],
                "config_hash": doc["config_hash"], "commit": doc["commit"], "weights_hash": doc["weights_hash"],
                "frozen": frozen, "variant": {f: params[f] for f in doc["weights"] if f in params}}

    def _read_loss_weights(self) -> Optional[Dict[str, Any]]:
        """The frozen file, checked against this scenario (None when it does not exist); ScenarioError when it is
        unreadable or was measured on another configuration, fold, seed or commit."""
        from neural_trade.utils.env import git_sha

        sc, path = self.scenario, self.loss_weights_path()
        if not path.is_file():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ScenarioError(f"{sc.where()}: the frozen loss weights {path} cannot be read: {exc}") from exc
        m = self._measurement
        weights = doc.get("weights") if isinstance(doc, dict) else None
        problems = []
        if not isinstance(weights, dict) or not weights or set(weights) - set(LOSS_WEIGHT_FIELDS.values()):
            problems.append("its weights are not a mapping of loss-weight fields")
        elif any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
                 for v in weights.values()):
            problems.append("a weight is not a finite number >= 0")
        elif doc.get("weights_hash") != short_hash(weights):
            problems.append("its weights do not match their recorded hash (the file was edited)")
        for key in ("scenario", "fold", "seed", "config_hash"):
            want = sc.name if key == "scenario" else m[key]
            if doc.get(key) != want:
                problems.append(f"it was measured with {key} {doc.get(key)!r}, this scenario names {want!r}"
                                + (" (another configuration)" if key == "config_hash" else ""))
        if doc.get("commit") != git_sha():
            problems.append(f"it was measured by commit {doc.get('commit')!r} and this is {git_sha()!r}: another "
                            "commit's weights for the same study")
        if problems:
            raise ScenarioError(f"{sc.where()}: refusing the frozen loss weights {path}: " + "; ".join(problems)
                                + ". Nothing was trained; the file is never overwritten (move it away to measure "
                                "again, which makes every cell trained with it a different result)")
        return doc

    def ensure_loss_weights(self) -> Dict[str, Any]:
        """Measure the loss weights unless the file exists: one runner measures under a claim, every other runner
        on the store waits for its file (and refuses after ``loss_weights_wait_s``). Returns the checked file."""
        from neural_trade.experiments.claims import CLAIMS_DIR, CellClaims

        sc, path = self.scenario, self.loss_weights_path()
        claims = CellClaims(self.store.scenario_dir(sc.name) / CLAIMS_DIR)
        deadline = time.monotonic() + self.loss_weights_wait_s
        while not path.is_file():
            if claims.claim(LOSS_WEIGHTS_CLAIM):
                try:
                    if not path.is_file():
                        self._write_loss_weights(self._measure_loss_weights())
                finally:
                    claims.release(LOSS_WEIGHTS_CLAIM)
                break
            if time.monotonic() >= deadline:
                raise ScenarioError(f"{sc.where()}: another runner (pid {claims.holder(LOSS_WEIGHTS_CLAIM)}) holds the "
                                    f"claim on the loss-weight measurement and wrote no {path} in "
                                    f"{self.loss_weights_wait_s:.0f} s; nothing was trained")
            logger.info("[scenario %s] waiting for another runner's loss-weight measurement (%s)", sc.name, path)
            time.sleep(min(LOSS_WEIGHTS_POLL_S, max(0.05, deadline - time.monotonic())))
        doc = self._read_loss_weights()
        if doc is None:
            raise ScenarioError(f"{sc.where()}: {path} disappeared right after it was measured")
        return doc

    def _measure_loss_weights(self) -> Dict[str, Any]:
        from neural_trade.utils.env import git_sha

        sc = self.scenario
        mcfg = sc.measurement_config()
        m = self._measurement
        logger.info("[scenario %s] measuring the loss weights once (lambda_calibration: fold %s, seed %s, config %s)",
                    sc.name, m["fold"], m["seed"], m["config_hash"])
        t0 = time.perf_counter()
        measured = self.measure(mcfg)
        if not isinstance(measured, dict) or measured.get("calib_failed"):
            err = measured.get("calib_error") if isinstance(measured, dict) else None
            why = err or f"the calibration pass returned {measured!r}; its log says why"
            raise ScenarioError(f"{sc.where()}: the loss-weight measurement failed ({why}); nothing was trained")
        outer = bool(mcfg.CALIB_OUTER)
        wanted = [k for k in LOSS_WEIGHT_FIELDS if outer or not k.endswith("_outer")]
        missing = [k for k in wanted if k not in measured]
        if missing:
            raise ScenarioError(f"{sc.where()}: the calibration pass returned no {missing}; nothing was trained")
        weights = {LOSS_WEIGHT_FIELDS[k]: float(measured[k]) for k in wanted}
        bad = {f: v for f, v in weights.items() if not math.isfinite(v) or v < 0}
        if bad:
            raise ScenarioError(f"{sc.where()}: the calibration pass returned weights that are not finite and >= 0: "
                                f"{bad}; nothing was trained")
        return {"schema_version": 1, "scenario": sc.name, "mode": sc.lambda_calibration["mode"], **m,
                "commit": git_sha(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "measure_s": round(time.perf_counter() - t0, 3), "calib_mode": str(mcfg.CALIB_MODE),
                "calib_outer": outer, "weights": weights, "weights_hash": short_hash(weights),
                "measured": json.loads(json.dumps(measured, default=float))}

    def _write_loss_weights(self, doc: Dict[str, Any]) -> None:
        """Write the file whole (a temporary file renamed into place), never over an existing one."""
        path = self.loss_weights_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        _write_new(tmp, doc)
        try:
            if path.exists():
                raise FileExistsError(path)
            os.rename(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        logger.info("[scenario %s] the frozen loss weights are in %s: %s", self.scenario.name, path, doc["weights"])

    def _check_cell_loss_weights(self, pc: PlannedCell) -> None:
        """Right before a frozen-weights cell trains: its file is still there, with the weights the cell got."""
        sc, path = self.scenario, self.loss_weights_path()
        if not pc.lambda_calibration:
            raise ScenarioError(f"{sc.where()}: cell {pc.key} found no frozen loss weights ({path} does not exist); "
                                "lambda_calibration: once never lets a cell calibrate itself")
        doc = self._read_loss_weights()
        if doc is None or doc["weights_hash"] != pc.lambda_calibration["weights_hash"]:
            raise ScenarioError(f"{sc.where()}: cell {pc.key}: the frozen loss weights {path} "
                                + ("disappeared" if doc is None else "changed") + " after the plan; nothing trained")

    # -------------------------------------------------------------- NT-063 (3): cap extension
    def _check_cap_extension(self, planned: List[PlannedCell]) -> None:
        """An arm that trains every epoch by design (early stopping off or absent) ends at its cap every time; the
        extension is for arms whose early stopping may end them sooner."""
        sc = self.scenario
        bad = sorted({pc.cell.configuration.name: early_stopping_of(pc.config)["state"] for pc in planned
                      if early_stopping_of(pc.config)["state"] != "on"}.items())
        if bad:
            raise ScenarioError(f"{sc.where()}: run.cap_extension: configuration(s) {bad} train every epoch by design "
                                "(early stopping off or absent), so every cell would end at its cap; the extension "
                                "is for arms with early stopping on (EARLY < EPOCHS)")

    def _check_components(self, configs: List[Config]) -> None:
        from neural_trade.registries import load_all, validate_config_components

        load_all(None, strict=False)
        for plugins in sorted({c.PLUGINS_DIR for c in configs if c.PLUGINS_DIR}):
            load_all(None, plugins_dir=plugins, strict=False)
        missing = sorted({m for c in configs for m in validate_config_components(c)})
        if missing:
            raise ScenarioError(f"{self.scenario.where()}: the configuration names components that are not "
                                f"registered: {missing}")

    def _mark_states(self, planned: List[PlannedCell]) -> None:
        """A cell's earlier attempts: same cell key and settings hash, AND the same config identity
        (NT-083: recomputed from that run directory's config.yaml, never trusted from the index's
        cached config_hash column, which mirrors whatever the writing engine version recorded), AND the fold blocks
        the plan cuts today (NT-442, :func:`blocks_moved`). A run of the cell key that fails one of these is recorded
        in ``pc.stale`` with the reason (NT-172) and never counted."""
        rows = self.store.sync(self.scenario.name) if self.store.scenario_dir(self.scenario.name).is_dir() else []
        settings = self.scenario.settings_hash
        by_cell: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            by_cell.setdefault(r["cell_key"], []).append(r)
        for pc in planned:
            attempts, pc.stale = [], []
            for r in by_cell.get(pc.key, []):
                run_dir = self.store.root / r["run_dir"]
                reason = self._not_this_cell(pc, r, run_dir, settings)
                if reason is None:
                    attempts.append(r)
                else:
                    pc.stale.append({"run_id": r["run_id"], "status": str(r["status"]), "reason": reason})
            if sum((pc.fold.get("windows_dropped") or {}).values()):
                # NT-041: a hole lies inside this fold's blocks. A run made before the gap policy recorded no
                # dataset.gaps and trained on windows that span the hole: it is not this cell's result.
                kept = []
                for r in attempts:
                    if _recorded_gap_policy(self.store.root / r["run_dir"]):
                        kept.append(r)
                    else:
                        logger.info("[scenario %s] %s: run %s predates the gap policy and its fold's blocks span a "
                                    "hole (%s windows now dropped): not counted as this cell's result",
                                    self.scenario.name, pc.key, r["run_id"], pc.fold["windows_dropped"])
                attempts = kept
            if self.scenario.lambda_calibration:
                attempts = self._same_loss_weights(pc, attempts)
            pc.runs = [r["run_id"] for r in attempts]
            if self.scenario.run.cap_extension:
                self._cap_state(pc, attempts)
            else:
                states = {r["status"] for r in attempts}
                pc.state = "done" if "done" in states else ("failed" if "failed" in states else "pending")
            if pc.stale:
                self._log_stale(pc)

    def _not_this_cell(self, pc: PlannedCell, row: Mapping[str, Any], run_dir: Path, settings: str) -> Optional[str]:
        """Why an earlier run of ``pc``'s cell key is not this cell's result (None: it is)."""
        if row["settings_hash"] != settings:
            return ("its settings differ (strategy, backtest, calibration pass or an engine option: settings hash "
                    f"{row['settings_hash']}, the spec's {settings})")
        stored = config_identity_of_dir(run_dir)
        if stored is None:
            return "its config.yaml is missing or does not read as a Config"
        moved = blocks_moved(_recorded_blocks(run_dir), pc.fold, pc.config)
        if short_hash(stored) != pc.config_hash:
            diff = identity_difference(stored, config_identity(pc.config))
            return "its configuration differs: " + describe_identity_difference(diff) + (f"; and {moved}" if moved else "")
        return moved

    def _log_stale(self, pc: PlannedCell) -> None:
        """NT-172, NT-442: say which earlier runs of the cell are not reused and why; a warning when the cell is not
        done (it trains anew), information when another run is its result."""
        level = logging.INFO if pc.state in ("done", "extend") else logging.WARNING
        what = ("" if level == logging.INFO else
                " The cell trains anew under the spec; it is not resumed from these runs. To use such a run instead, "
                "pin its values in the spec (a variant or the overrides) or read it under its own scenario name; "
                "nothing is deleted.")
        for s in pc.stale:
            logger.log(level, "[scenario %s] cell %s: run %s (%s) is not this cell's result: %s.%s",
                       self.scenario.name, pc.key, s["run_id"], s["status"], s["reason"], what)

    def _same_loss_weights(self, pc: PlannedCell, attempts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """NT-063 (1): only the attempts that trained with the weights of today's frozen file count; an attempt with
        frozen weights while no file exists stops the plan (the file was moved away: say so, do not mix)."""
        want = (pc.lambda_calibration or {}).get("weights_hash")
        kept = []
        for r in attempts:
            got = (_engine_of(self.store.root / r["run_dir"]).get("lambda_calibration") or {}).get("weights_hash")
            if want is None and got is not None:
                raise ScenarioError(f"{self.scenario.where()}: cell {pc.key} has run {r['run_id']} trained with frozen "
                                    f"loss weights ({got}), but {self.loss_weights_path()} does not exist; put it back "
                                    "(or start a new scenario name) so no cell mixes two measurements")
            if got == want:
                kept.append(r)
        return kept

    def _cap_state(self, pc: PlannedCell, attempts: List[Dict[str, Any]]) -> None:
        """NT-063 (3): done when an extension is done or a done run did not end at its cap; ``extend`` when the
        newest done run ended at its cap and has no done extension (a failed extension makes the cell failed)."""
        pc.extends = None
        ext = [(r, _engine_of(self.store.root / r["run_dir"]).get("cap_extension")) for r in attempts]
        extensions = [(r, e) for r, e in ext if e]
        shorts = [r for r, e in ext if not e]
        pc.done_extensions = [(e.get("extends"), self.store.root / r["run_dir"], int(e.get("cell_epochs") or 0))
                              for r, e in extensions if r["status"] == "done"]
        if pc.done_extensions:
            pc.state = "done"
            return
        done = [r for r in shorts if r["status"] == "done"]
        if not done:
            states = {r["status"] for r in shorts}
            pc.state = "failed" if "failed" in states else "pending"
            return
        capped = [r for r in done if (_result_of(self.store.root / r["run_dir"]).get("cap") or {}).get("hit")]
        if len(capped) < len(done):
            pc.state = "done"           # a run that early stopping ended is the cell's result
            return
        newest = sorted(capped, key=lambda r: r["run_id"])[-1]
        failed = [r for r, e in extensions if e.get("extends") == newest["run_id"] and r["status"] == "failed"]
        pc.state = "failed" if failed else "extend"
        pc.extends = newest["run_id"]

    # -------------------------------------------------------------- run
    def run(self, *, max_cells: Optional[int] = None, retry_failed: bool = False) -> RunReport:
        """Run every pending cell (at most ``max_cells`` in this call); see the module docstring."""
        planned = self.plan()
        sc = self.scenario
        if (sc.lambda_calibration and self._frozen is None
                and any(not _finished(pc, retry_failed) for pc in planned) and max_cells != 0):
            self.ensure_loss_weights()       # NT-063 (1): once, before any cell trains; then plan with the weights
            planned = self.plan()
        report = RunReport(sc.name, str(self.store.root), str(self.store.index_path), len(planned))
        todo = []
        for pc in run_order(planned):        # NT-324: fold-major, the arms in ABBA order inside a fold
            if _finished(pc, retry_failed):
                report.skipped.append(pc.key)
            else:
                todo.append(pc)
                if pc.stale:
                    report.not_reused[pc.key] = [dict(x) for x in pc.stale]
        if sc.run.cap_extension:
            self._supersede_missing(planned)
        if sc.run.cap_extension and todo:
            logger.info("[scenario %s] run.cap_extension: each of the %d cells to train may train once more at "
                        "2 x EPOCHS if it ends at its cap (%d of them are already at their cap)", sc.name, len(todo),
                        sum(pc.extends is not None for pc in todo))
        if todo:
            self.store.scenario_dir(sc.name).mkdir(parents=True, exist_ok=True)
            self._save_spec()
        for i, pc in enumerate(todo):
            if max_cells is not None and i >= max_cells:
                report.pending += [p.key for p in todo[i:]]
                logger.info("[scenario %s] stopped after %d cells (max_cells); %d pending: run the same command "
                            "again to resume", sc.name, i, len(todo) - i)
                break
            logger.info("[scenario %s] cell %d/%d %s (%s fold %s, seed %s)", sc.name, i + 1, len(todo), pc.key,
                        pc.role, pc.cell.fold, pc.cell.seed)
            if self.claim_cells:
                claimed = self._claims().claim(pc.key)
                if not claimed or self._finished_elsewhere(pc):
                    if claimed:
                        self._claims().release(pc.key)
                    logger.info("[scenario %s] %s is claimed or finished by another process: skipped", sc.name, pc.key)
                    report.skipped.append(pc.key)
                    continue
            try:
                if pc.extends is not None:   # NT-063 (3): done at its cap earlier; only the extension is left
                    run_dir, status = self.extend_cell(pc, pc.extends)
                else:
                    run_dir, status = self.run_cell(pc)
                    if status == "done" and sc.run.cap_extension and (_result_of(run_dir).get("cap") or {}).get("hit"):
                        run_dir, status = self.extend_cell(pc, _result_of(run_dir)["run_id"])
            finally:
                if self.claim_cells:
                    self._claims().release(pc.key)
            report.ran.append({"cell": pc.key, "status": status, "run_dir": str(run_dir)})
        if sc.ensemble:     # NT-315: score each configuration x fold whose chosen seeds are all done (CPU, no training)
            from neural_trade.experiments.ensemble import score_ensembles

            report.ensembles = score_ensembles(sc, self.store, retry_failed=retry_failed).to_dict()
        return report

    def _claims(self):
        from neural_trade.experiments.claims import CLAIMS_DIR, CellClaims

        return CellClaims(self.store.scenario_dir(self.scenario.name) / CLAIMS_DIR)

    def _finished_elsewhere(self, pc: PlannedCell) -> bool:
        """After claiming: another process may have finished this cell since the plan was made."""
        self._mark_states([pc])
        return pc.state == "done"

    # -------------------------------------------------------------- NT-063 (3): the extension run
    def extend_cell(self, pc: PlannedCell, short_run_id: str):
        """Train the cell once more at 2 x its EPOCHS (same configuration, fold and seed), record which run it
        extends, and, when it is done, record in the scenario's supersede.json (NT-441's record, which every reader
        applies) that it replaces the short run. Never extends an extension. Returns (run directory, status)."""
        sc = self.scenario
        cell_epochs = int(pc.config.EPOCHS)
        ext = PlannedCell(pc.cell, _config_step(lambda: pc.config.copy(EPOCHS=2 * cell_epochs),
                                                f"cell {pc.key} at 2 x EPOCHS", sc.where()),
                          pc.config_hash, pc.fold, pc.dataset, pc.setup, state=pc.state, runs=list(pc.runs),
                          spec_values={"EPOCHS": cell_epochs, **pc.spec_values},
                          lambda_calibration=pc.lambda_calibration)
        logger.info("[scenario %s] %s ended at its cap of %d epochs (run %s): training it once more at %d epochs "
                    "(run.cap_extension)", sc.name, pc.key, cell_epochs, short_run_id, 2 * cell_epochs)
        record = {"extends": short_run_id, "cell_epochs": cell_epochs, "epochs": 2 * cell_epochs}
        run_dir, status = self.run_cell(ext, cap_extension=record)
        if status == "done":
            self._record_supersede(short_run_id, Path(run_dir), cell_epochs)
        return run_dir, status

    def _record_supersede(self, old_run_id: str, new_run_dir: Path, cell_epochs: int) -> None:
        """Append {old_run_id, new_run_dir, reason, decision} to ``scenarios/<scenario>/supersede.json`` in NT-441's
        format (``new_run_dir`` relative to the store's parent), under a claim, written whole."""
        from neural_trade.experiments.claims import CLAIMS_DIR, CellClaims

        sc_dir = self.store.scenario_dir(self.scenario.name)
        claims = CellClaims(sc_dir / CLAIMS_DIR)
        deadline = time.monotonic() + 60.0
        while not claims.claim(SUPERSEDE_CLAIM):
            if time.monotonic() >= deadline:
                raise RuntimeError(f"could not claim {sc_dir / SUPERSEDE_FILE} in 60 s to record that "
                                   f"{new_run_dir.name} supersedes {old_run_id}")
            time.sleep(0.2)
        try:
            path = sc_dir / SUPERSEDE_FILE
            doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"schema_version": 1,
                                                                                       "supersedes": []}
            base = self.store.root.resolve().parent
            try:
                rel = new_run_dir.resolve().relative_to(base).as_posix()
            except ValueError:
                rel = new_run_dir.resolve().as_posix()
            entry = {"old_run_id": old_run_id, "new_run_dir": rel,
                     "reason": f"the cell ended at its cap of {cell_epochs} epochs without early stopping; this run "
                               f"trained it once more at {2 * cell_epochs} epochs with the same configuration, fold "
                               "and seed (run.cap_extension)",
                     "decision": CAP_EXTENSION_DECISION}
            if not any(e.get("old_run_id") == old_run_id and e.get("new_run_dir") == rel
                       for e in doc["supersedes"]):
                doc["supersedes"].append(entry)
                atomic_write_json(path, doc)       # D-065: a reader that holds the file open is waited for
        finally:
            claims.release(SUPERSEDE_CLAIM)

    def _supersede_missing(self, planned: List[PlannedCell]) -> None:
        """A done extension whose supersede record is missing (the process stopped between the two) gets it now."""
        path = self.store.scenario_dir(self.scenario.name) / SUPERSEDE_FILE
        try:
            recorded = {e.get("old_run_id") for e in json.loads(path.read_text(encoding="utf-8"))["supersedes"]}
        except (OSError, ValueError, KeyError, TypeError):
            recorded = set()
        for pc in planned:
            for short_id, ext_dir, cell_epochs in pc.done_extensions:
                if short_id not in recorded:
                    self._record_supersede(short_id, ext_dir, cell_epochs)

    def _save_spec(self) -> None:
        """The normalised spec as the runs used it: specs/<spec hash>.json in the scenario directory."""
        d = self.store.scenario_dir(self.scenario.name) / "specs"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{self.scenario.spec_hash}.json"
        if not path.exists():
            _write_new(path, self.scenario.to_dict())

    def _fold_meta(self, pc: PlannedCell) -> Dict[str, Any]:
        return {"fold": pc.cell.fold, "fold_id": pc.fold["fold_id"], "n_usable_folds": pc.fold["n_usable_folds"]}

    def _meta(self, pc: PlannedCell, *, cap_extension: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """meta.json's engine entries: the cell's identity and provenance, the dataset fingerprint, the
        setup, and the fold's blocks (sequence ranges and anchor timestamps)."""
        from neural_trade.utils.env import git_sha

        sc = self.scenario
        engine = {"schema_version": ENGINE_SCHEMA_VERSION, "scenario": sc.name, "cell_key": pc.key,
                  "configuration": pc.cell.configuration.name, "variant": pc.cell.configuration.variant,
                  "params": pc.cell.configuration.params, **self._fold_meta(pc), "role": pc.role,
                  "seed": pc.cell.seed, "config_hash": pc.config_hash, "settings_hash": sc.settings_hash,
                  "spec_hash": sc.spec_hash, "commit": git_sha(),
                  "strategy": {"name": sc.strategy.name, "params": sc.strategy.params}, "backtest": sc.backtest,
                  "run": {"calibrate": sc.run.calibrate, "save_artifacts": sc.run.save_artifacts,
                          "indicator_report": sc.run.indicator_report,
                          **({} if sc.run.train else {"train": False})},
                  "spec": str(sc.source) if sc.source is not None else None,
                  # NT-063 (2): how this arm's training ends and which epoch it serves (scenario.early_stopping_of)
                  "early_stopping": early_stopping_of(pc.config),
                  # NT-324: when the cell started, to the microsecond (created_utc has whole seconds), so the paired
                  # speed report (experiments.speed) can tell which runs trained next to each other
                  "started_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                  # NT-063 (4): the GPU-free reading at the cell's start (a record, not a gate); a cell that trains no
                  # network (run.train false) reads nothing
                  "gpu_at_start": (self._gpu_reading() if sc.run.train else
                                   {"free": None, "detail": {"note": "run.train is false: no network, no GPU reading"}})}
        if pc.spec_values:          # NT-063: the fields an engine option set away from the spec (config_hash_of_dir)
            engine["spec_values"] = dict(pc.spec_values)
        if pc.lambda_calibration:   # NT-063 (1): which weights were frozen, which are the variant's, and from where
            engine["lambda_calibration"] = dict(pc.lambda_calibration)
        if cap_extension:           # NT-063 (3): this run trains the cell again at 2 x EPOCHS
            engine["cap_extension"] = dict(cap_extension)
        return {"engine": engine, "dataset": pc.dataset, "setup": pc.setup,
                "blocks": {**self._fold_meta(pc), "gap": pc.fold["gap"], **pc.fold["blocks"],
                   # NT-041: the bars the fold reads (first training window to last test target) and, for the
                   # timed layout, where it was planned to start
                   **{k: pc.fold[k] for k in ("read_range", "planned_start", "windows_dropped") if k in pc.fold}}}

    def _create_context(self, pc: PlannedCell, meta: Dict[str, Any]):
        from neural_trade.experiments.run_context import RunContext

        root = self.store.scenario_dir(self.scenario.name)
        tags = ["scenario", self.scenario.name, pc.role]
        # NT-182: the run id is global in the index, the cell key only per scenario: a short hash of the
        # scenario name keeps two scenarios' same-second cells with one config hash apart
        base = cell_run_name(self.scenario.name, pc.key)
        for attempt in range(1, 1000):
            name = base if attempt == 1 else f"{base}-{attempt}"
            try:
                return RunContext.create(pc.config, root=root, seed=pc.cell.seed, tags=tags, name=name, meta=meta,
                                         on_collision="raise")
            except FileExistsError:
                continue       # the name is taken (same second, same cell): never write into that directory
        raise RuntimeError(f"no free run directory name for {pc.key} under {root}")

    def _gpu_reading(self) -> Dict[str, Any]:
        try:
            status = self.gpu_check()
            return {"free": bool(status.free), "detail": dict(status.detail)}
        except Exception as exc:          # a record: never stops a cell
            return {"free": None, "detail": {"error": f"{type(exc).__name__}: {exc}"}}

    def run_cell(self, pc: PlannedCell, *, cap_extension: Optional[Dict[str, Any]] = None):
        """Train, score and record one cell; returns (run directory, status). KeyboardInterrupt leaves
        the directory without result.json (``incomplete``) and propagates."""
        from neural_trade.experiments.scorer import score_result, score_strategy_only

        sc = self.scenario
        calibrate = sc.run.calibrate
        if sc.lambda_calibration:          # NT-063 (1): the frozen weights, never the cell's own pass
            self._check_cell_loss_weights(pc)
            calibrate = False
        ctx = self._create_context(pc, self._meta(pc, cap_extension=cap_extension))
        self.store.index.add_run(ctx.run_dir, self.store.root)
        t0 = time.perf_counter()
        doc: Dict[str, Any] = {"schema_version": ENGINE_SCHEMA_VERSION, "run_id": ctx.run_id, "scenario": sc.name,
                               "cell_key": pc.key, "role": pc.role}
        try:
            score_meta = {"scenario": sc.name, "cell_key": pc.key, **self._fold_meta(pc),
                          "blocks": pc.fold["blocks"], "dataset_sha256": pc.dataset["sha256"]}
            if sc.run.train:
                result = self.trainer(ctx, calibrate=calibrate, save_artifacts=sc.run.save_artifacts)
                t_train = time.perf_counter() - t0
                cap = _cap_of(result, pc.config) if sc.run.cap_extension else None
                scored = score_result(result, role=pc.role, strategy=sc.strategy.name,
                                      strategy_params=sc.strategy.params, backtest_params=sc.backtest,
                                      run_id=ctx.run_id, out_dir=ctx.run_dir, meta=score_meta)
            else:       # NT-033: a price-only rule on the same fold; no network, no GPU
                result, t_train = None, 0.0
                scored = score_strategy_only(ctx.config, role=pc.role, strategy=sc.strategy.name,
                                             strategy_params=sc.strategy.params, backtest_params=sc.backtest,
                                             out_dir=ctx.run_dir, meta=score_meta)
            if sc.run.indicator_report:
                from neural_trade.serving.indicator_report import write_indicator_report

                write_indicator_report(ctx.run_dir)
            doc.update(status="done", report=scored.paths["json"].name, train_s=t_train,
                       score_s=time.perf_counter() - t0 - t_train, scores=scored.scores,
                       predictions={k: scored.paths[f"predictions_{k}"].name for k in ("oos", "cal")
                                    if f"predictions_{k}" in scored.paths})
            if sc.run.train and sc.run.cap_extension:
                # NT-063 (3): whether this run ended at its cap; an extension never counts as one (never extended)
                doc["cap"] = {**cap, "hit": bool(cap["hit"]) and not cap_extension}
            if cap_extension:
                doc["extends"] = cap_extension["extends"]
            del result, scored
        except (KeyboardInterrupt, SystemExit):
            logger.warning("[scenario %s] %s interrupted: %s stays without %s; the next run trains the cell again",
                           sc.name, pc.key, ctx.run_dir, RESULT_FILE)
            raise
        except Exception as exc:
            logger.exception("[scenario %s] %s failed", sc.name, pc.key)
            doc.update(status="failed", scores={},
                       error={"type": type(exc).__name__, "message": str(exc),
                              "winerror": getattr(exc, "winerror", None),     # NT-199: the Windows code, when there is one
                              "traceback": traceback.format_exc(limit=20)})
        doc.update(finished_utc=_utc(), wall_s=time.perf_counter() - t0, sec_per_step=_sec_per_step(ctx.run_dir))
        _write_new(ctx.run_dir / RESULT_FILE, doc)
        row = self.store.index.add_run(ctx.run_dir, self.store.root)
        logger.info("[scenario %s] %s %s in %.1f s -> %s (net Sharpe %s, trades %s)", sc.name, pc.key, doc["status"],
                    doc["wall_s"], ctx.run_dir, row.get("sharpe_net"), row.get("n_trades"))
        return ctx.run_dir, doc["status"]


def _finished(pc: PlannedCell, retry_failed: bool) -> bool:
    return pc.state == "done" or (pc.state == "failed" and not retry_failed)


def _engine_of(run_dir) -> Dict[str, Any]:
    """meta.json's ``engine`` entry ({} when missing or unreadable)."""
    try:
        meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    eng = meta.get("engine") if isinstance(meta, dict) else None
    return eng if isinstance(eng, dict) else {}


def _result_of(run_dir) -> Dict[str, Any]:
    """result.json ({} when missing or unreadable)."""
    try:
        doc = json.loads((Path(run_dir) / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _cap_of(result, config: Config) -> Dict[str, Any]:
    """NT-063 (3): did this training end at its EPOCHS cap? It did when it ran all EPOCHS epochs and early stopping
    did not stop it (the served epoch's source, trainer._serve_best_weights, says "stopped at epoch" when the
    stopper ended the run). The epochs that ran come from the training history (validation loss per epoch)."""
    history = getattr(getattr(result, "history", None), "history", None) or {}
    epochs_run = len(history.get("val_loss") or history.get("loss") or [])
    source = str(getattr(result, "weights_source", "") or "")
    stopped = "stopped at epoch" in source
    epochs = int(config.EPOCHS)
    return {"epochs": epochs, "epochs_run": epochs_run, "stopped_early": stopped,
            "hit": epochs_run >= epochs and not stopped}


def _default_gpu_check():
    """NT-063 (4): the GPU-free reading of RUNBOOK "GPU rules" at a cell's start: ``GPU_CHECK_SAMPLES`` one-second
    ``nvidia-smi dmon`` samples, judged by the sweep's parser (sweep.gpu_status_from_dmon). The runner makes its own
    call rather than calling sweep.nvidia_smi_gpu_check, the sweep's launch check, so that a reading recorded in a
    cell's meta.json never counts as one of the sweep's launch checks (a test that replaces that check counts them)."""
    import subprocess

    from neural_trade.experiments.sweep import GpuStatus, gpu_status_from_dmon

    if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        return GpuStatus(True, {"note": "CUDA_VISIBLE_DEVICES=-1: a CPU run, no GPU check"})
    try:
        text = subprocess.run(["nvidia-smi", "dmon", "-s", "um", "-c", str(GPU_CHECK_SAMPLES)], capture_output=True,
                              text=True, timeout=GPU_CHECK_SAMPLES + 30).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return GpuStatus(False, {"error": f"nvidia-smi failed: {exc}"})
    return gpu_status_from_dmon(text)


def measure_loss_weights(config: Config) -> Optional[Dict[str, Any]]:
    """NT-063 (1): the loss weights of ``config`` by the trainer's own calibration pass: ``train_and_evaluate`` with
    ``loss_weights_only`` builds the data, the model and the datasets exactly as a cell's training does, runs the
    pass (training.lambda_calibration.calibrate_loss_weights) and returns its result before any training step.
    None or a ``calib_failed`` result means the pass failed (the runner refuses the scenario)."""
    import tensorflow as tf

    from neural_trade.training.trainer import train_and_evaluate

    tf.keras.backend.clear_session()
    return train_and_evaluate(config=config.copy(), force=True, calibrate=True, loss_weights_only=True)


def _sec_per_step(run_dir: Path) -> Optional[float]:
    try:
        status = json.loads((Path(run_dir) / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    v = status.get("sec_per_step")
    return float(v) if isinstance(v, (int, float)) else None


def run_order(planned: List[PlannedCell]) -> List[PlannedCell]:
    """The order the cells of ``planned`` train in (NT-324): fold-major, then seed, and inside each (fold, seed)
    block the configurations in their spec order on even blocks and reversed on odd ones (counting every block of
    the scenario: A B | B A | A B ..., the ABBA order of the window-free plan's designs). Folds, seeds and
    configurations keep the order in which ``planned`` first names them (the spec's order). Every cell appears once;
    nothing about a cell changes."""
    folds: List[int] = []
    confs: List[str] = []
    seeds_of: Dict[int, List[int]] = {}
    by_key: Dict[tuple, PlannedCell] = {}
    for pc in planned:
        c = pc.cell
        if c.fold not in seeds_of:
            folds.append(c.fold)
            seeds_of[c.fold] = []
        if c.seed not in seeds_of[c.fold]:
            seeds_of[c.fold].append(c.seed)
        if c.configuration.name not in confs:
            confs.append(c.configuration.name)
        by_key[(c.configuration.name, c.fold, c.seed)] = pc
    out: List[PlannedCell] = []
    block = 0
    for fold in folds:
        for seed in seeds_of[fold]:
            arms = confs if block % 2 == 0 else confs[::-1]
            out += [by_key[(a, fold, seed)] for a in arms if (a, fold, seed) in by_key]
            block += 1
    return out


def plan_table(planned: List[PlannedCell]) -> List[Dict[str, Any]]:
    """One row per cell for printing: key, configuration, fold, role, seed, state, earlier run ids; with
    run.cap_extension (NT-063 (3)) the run a pending extension extends (``extends``) and, for a cell whose extension
    is done, which short run it replaces (``replaced``: short run id -> the extension's run id)."""
    return [{"cell": pc.key, "configuration": pc.cell.configuration.name, "fold": pc.cell.fold,
             "fold_id": pc.fold["fold_id"], "role": pc.role, "seed": pc.cell.seed, "state": pc.state,
             "runs": pc.runs, **({"extends": pc.extends} if pc.extends else {}),
             **({"replaced": {short: Path(ext).name for short, ext, _ in pc.done_extensions}}
                if pc.done_extensions else {}),
             # NT-172, NT-442: earlier runs of the cell key that are not its result, with the reason
             **({"not_reused": [dict(x) for x in pc.stale]} if pc.stale else {})} for pc in planned]


__all__ = ["BLOCK_NAMES", "ENGINE_SCHEMA_VERSION", "LOSS_WEIGHTS_FILE", "PlannedCell", "RunReport", "Runner",
           "blocks_moved", "measure_loss_weights", "plan_table", "run_order", "train_cell"]
