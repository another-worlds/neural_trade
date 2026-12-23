"""Seed ensembles in the experiment engine (NT-315): the k single-seed cells of one configuration and fold, scored
as one forecaster from their stored predictions. No training, CPU only, so a finished scenario can add them.

    ensemble: true                                     # scenario option: Runner.run scores them after the cells
    neural-trade scenario ensemble configs/scenarios/<s>.yaml [--store runs] [--out-store DIR]

    score_ensembles(scenario, store)                   # each configuration x fold whose chosen seeds are all done
    score_members([run_dir, ...], out_store=...)       # explicit members, for example from two stores

**What is scored.** Per horizon and anchor the members' raw heads are combined by serving.ensemble.combine_heads
(the mean of the raw P(up) logits, the mean of the raw deltas, the mixture variance; the maths is written there).
The ensemble's OWN CalibrationPipeline is then fitted on its calibration block as the trainer fits a cell's
(temperature, delta shrinkage, conformal scale; the members' stored calibration-block targets and last closes, the
rebuilt raw windows), and the out-of-sample block is scored by the scorer's own code (experiments.scorer
.score_frames): the same report, scores, backtest (knobs fitted on the calibration block) and stored predictions as a
cell. A single-seed cell is scored as before: score_result is score_frames plus its training sections.

**Members.** Each refusal names the member. A member is a done engine cell with both stored prediction files. The
members are at least two, of distinct seeds, of one fold (FOLD_INDEX and fold id) and one role, of one configuration
(``config_identity`` equal but for SEED, and for CSV_PATH once their recorded datasets agree), trained with one
``run.calibrate``, and either all calibrated or none. Their recorded dataset (sha256, bar count, first and last
timestamp) is one, and it is the data file read here (experiments.dataset.verify_run_dataset). Each stored block is
tied to the block rebuilt from that data (anchor timestamps, last closes, realised targets) and passed through the
future-information guard (experiments.scorer.load_checked_block). Its raw and served deltas, P(up) and variance
must be finite, P in [0, 1] and the variance positive. The members' blocks must agree with each other: horizons,
horizon steps, target scale and mean, anchors, last closes and targets.

**The record** ``<store>/scenarios/<scenario>/ensembles/<ensemble id>/``, written in this order:

* ``ensemble.json``: the members (run ids, seeds, run directories), k, the identity and the provenance;
* the scorer's files: ``eval_report_<role>.json`` and ``.md``, ``predictions_oos.npz``, ``predictions_cal.npz``;
* ``calibration/``: the ensemble's pipeline, which serving.ensemble.EnsembleBundle serves;
* ``result.json`` last: the status and the scores.

A retried failure gets a new directory (``-r2``, ...). The id ``ens-<configuration>__f<fold>__k<k>-<8 hex of the
member run ids>-<6 hex of the scenario name>`` never equals a run id, which starts with a UTC stamp (D-065).
Ensemble directories are not engine run directories, so RunStore.run_dirs and the index never list them, and the
leaderboard, the comparator, the rescore and the sweeps never mix them with single-seed cells.
RunStore.ensemble_rows reads them by name, with the configuration ``<configuration>@ens<k>`` and seed None.

**Cost.** Scoring an ensemble costs about one cell's scoring on the CPU. Serving one costs k trained networks and k
forward passes per prediction (serving.ensemble.EnsemblePredictor).
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neural_trade.core.config import Config
from neural_trade.experiments.scenario import Scenario, cell_key, config_identity, short_hash
from neural_trade.experiments.scorer import (PREDICTION_FILES, ROLES, ScoringError, check_oos_block,
                                             load_checked_block, score_frames)
from neural_trade.experiments.store import (ENGINE_SUBTREE, ENSEMBLE_FILE, ENSEMBLE_SUBDIR, RESULT_FILE, RunStore,
                                            distinct_commits, ensemble_configuration)
from neural_trade.serving.ensemble import MIN_MEMBERS, PROB_CLIP, EnsembleError, combine_heads

logger = logging.getLogger(__name__)

ENSEMBLE_SCHEMA_VERSION = 1
ENSEMBLE_KIND = "seed_ensemble"
ID_PREFIX = "ens-"
#: The Config fields the members of one ensemble may differ in: the seed, and the data file's path (only once their
#: recorded datasets are one: sha256, bar count, first and last timestamp).
MEMBER_FREE_FIELDS = ("SEED", "CSV_PATH")
FINGERPRINT_KEYS = ("sha256", "n_bars", "first_timestamp", "last_timestamp")
#: The members' blocks must have one target scale and mean (one training block); a relative tolerance for float noise.
SCALE_RTOL = 1e-9
#: Last closes and realised targets: the alignment check's own tolerance (evaluation.frame.check_block_alignment).
PRICE_RTOL = 1e-6
MATHS = {
    "direction": "P = expit(mean_i logit(clip(p_i, prob_clip, 1 - prob_clip))) of the members' raw P(up); "
                 "the ensemble's own temperature is fitted on its calibration block",
    "price": "the mean of the members' raw deltas; the ensemble's own shrinkage beta is fitted on its calibration block",
    "variance": "mean_i v_i + (1/k) sum_i (d_i - mean d)^2 / pred_scale^2 (variance_scaled units), d_i the members' "
                "served deltas",
    "prob_clip": PROB_CLIP,
}


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_new(path: Path, obj: Any) -> None:
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=2, default=str))


def ensemble_id(scenario: str, configuration: str, fold: int, run_ids: Sequence[str]) -> str:
    """``ens-<configuration>__f<fold>__k<k>-<8 hex of the sorted member run ids>-<6 hex of the scenario name>``: the
    same members give the same id in any order. A run id starts with its UTC stamp, so the two never coincide (D-065)."""
    ids = sorted(str(r) for r in run_ids)
    members = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:8]
    scen = hashlib.sha256(str(scenario).encode("utf-8")).hexdigest()[:6]
    return f"{ID_PREFIX}{configuration}__f{int(fold)}__k{len(ids)}-{members}-{scen}"


def ensemble_cell_key(configuration: str, fold: int, k: int) -> str:
    """``<configuration>__f<fold>__ens<k>``: an ensemble's place in a scenario (a cell key ends in ``__s<seed>``)."""
    return f"{configuration}__f{int(fold)}__ens{int(k)}"


# ---------------------------------------------------------------------------------------------- the members
@dataclass
class Member:
    """One single-seed cell of an ensemble, from its run directory: meta.json, result.json and config.yaml."""

    run_dir: Path
    run_id: str
    meta: Dict[str, Any]
    result: Dict[str, Any]
    config: Config

    @property
    def engine(self) -> Dict[str, Any]:
        return self.meta.get("engine") or {}

    @property
    def seed(self) -> int:
        return int(self.engine["seed"])

    @property
    def fold(self) -> int:
        return int(self.engine["fold"])

    @property
    def fold_id(self) -> Any:
        return self.engine.get("fold_id")

    @property
    def role(self) -> str:
        return str(self.engine.get("role"))

    @property
    def configuration(self) -> str:
        return str(self.engine.get("configuration"))

    @property
    def calibrate(self) -> bool:
        return bool((self.engine.get("run") or {}).get("calibrate", True))

    @classmethod
    def from_run_dir(cls, run_dir) -> "Member":
        """Read a member; refuses (EnsembleError, naming it) a directory that is not a done engine cell with both
        stored prediction files and a loadable config.yaml."""
        d = Path(run_dir)
        if not d.is_dir():
            raise EnsembleError(f"member {d}: no such run directory")
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EnsembleError(f"member {d.name}: no readable meta.json ({type(exc).__name__}), so not an engine "
                                "cell") from exc
        if not isinstance(meta, dict) or not meta.get("engine"):
            raise EnsembleError(f"member {d.name}: its meta.json has no engine section, so not an engine cell")
        run_id = str(meta.get("run_id") or d.name)
        try:
            result = json.loads((d / RESULT_FILE).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise EnsembleError(f"member {run_id}: no {RESULT_FILE}: the cell is incomplete (still training, or "
                                "interrupted)") from None
        except (OSError, ValueError) as exc:
            raise EnsembleError(f"member {run_id}: {RESULT_FILE} does not read ({type(exc).__name__}: {exc})") from exc
        status = (result or {}).get("status")
        if status != "done":
            raise EnsembleError(f"member {run_id}: status {status!r}, not done")
        missing = [f for f in PREDICTION_FILES.values() if not (d / f).is_file()]
        if missing:
            raise EnsembleError(f"member {run_id}: no stored predictions ({', '.join(missing)} missing: scored before "
                                "NT-076, or the files were not kept on this machine)")
        for key in ("seed", "fold"):
            if meta["engine"].get(key) is None:
                raise EnsembleError(f"member {run_id}: its engine meta records no {key}")
        try:
            cfg = Config.from_stored_yaml(d / "config.yaml")
        except Exception as exc:   # noqa: BLE001 - any reason a stored config does not load refuses the member
            raise EnsembleError(f"member {run_id}: config.yaml does not load as a Config "
                                f"({type(exc).__name__}: {exc})") from exc
        return cls(d, run_id, meta, result, cfg)


def _fingerprint(member: Member) -> Dict[str, Any]:
    ds = member.meta.get("dataset") or {}
    if not ds.get("sha256"):
        raise EnsembleError(f"member {member.run_id}: it records no dataset fingerprint (sha256), so its data cannot "
                            "be tied to the other members'")
    return {k: ds.get(k) for k in FINGERPRINT_KEYS}


def _data_file(config: Config) -> Optional[Path]:
    from neural_trade.data.loaders import resolve_data_path

    try:
        path = resolve_data_path(str(config.CSV_PATH))
        return path if path.is_file() else None
    except (OSError, ValueError, TypeError):
        return None


def check_members(members: Sequence[Member]) -> Tuple[List[Member], Member]:
    """(the members sorted by seed, the reference member). Refuses, naming the member, anything that would make them
    other than one configuration's seeds on one fold and one dataset (the module docstring lists the checks). The
    reference is the first member, by seed, whose data file exists here; its Config rebuilds the fold's blocks."""
    from neural_trade.experiments.dataset import DatasetMismatch, verify_run_dataset

    if len(members) < MIN_MEMBERS:
        raise EnsembleError(f"an ensemble needs at least {MIN_MEMBERS} members, got {len(members)}")
    ordered = sorted(members, key=lambda m: (m.seed, m.run_id))
    ids: Dict[str, Member] = {}
    seeds: Dict[int, Member] = {}
    for m in ordered:
        if m.run_id in ids:
            raise EnsembleError(f"member {m.run_id} is named twice")
        if m.seed in seeds:
            raise EnsembleError(f"members {seeds[m.seed].run_id} and {m.run_id} have the same seed {m.seed}: an "
                                "ensemble's members are distinct seeds")
        ids[m.run_id], seeds[m.seed] = m, m
    first = ordered[0]
    fp0 = _fingerprint(first)
    missing = object()
    ident0 = {k: v for k, v in config_identity(first.config).items() if k not in MEMBER_FREE_FIELDS}
    for m in ordered[1:]:
        if (m.fold, m.fold_id) != (first.fold, first.fold_id):
            raise EnsembleError(f"member {m.run_id}: fold {m.fold} (fold id {m.fold_id}), but member {first.run_id} "
                                f"is fold {first.fold} (fold id {first.fold_id}): an ensemble's members share one fold")
        if m.role != first.role:
            raise EnsembleError(f"member {m.run_id}: role {m.role}, but member {first.run_id} is {first.role}")
        fp = _fingerprint(m)
        if fp != fp0:
            diff = [f"{k} {fp.get(k)!r} against {fp0.get(k)!r}" for k in FINGERPRINT_KEYS if fp.get(k) != fp0.get(k)]
            raise EnsembleError(f"member {m.run_id}: another dataset than member {first.run_id}'s ({'; '.join(diff)})")
        ident = {k: v for k, v in config_identity(m.config).items() if k not in MEMBER_FREE_FIELDS}
        diff = sorted(k for k in set(ident0) | set(ident) if ident0.get(k, missing) != ident.get(k, missing))
        if diff:
            shown = "; ".join(f"{k}: {ident.get(k, '(default)')!r} against {ident0.get(k, '(default)')!r}"
                              for k in diff[:6])
            raise EnsembleError(f"member {m.run_id}: its configuration differs from member {first.run_id}'s in "
                                f"{diff} ({shown}): not seeds of one configuration")
        if m.calibrate != first.calibrate:
            raise EnsembleError(f"member {m.run_id}: trained with run.calibrate {m.calibrate}, member "
                                f"{first.run_id} with {first.calibrate}")
    reference = next((m for m in ordered if _data_file(m.config) is not None), None)
    if reference is None:
        paths = sorted({str(m.config.CSV_PATH) for m in ordered})
        raise EnsembleError(f"no member's data file exists on this machine ({paths}): the fold's blocks cannot be "
                            "rebuilt to check the stored predictions")
    for m in ordered:
        try:
            verify_run_dataset(m.run_dir, reference.config)
        except DatasetMismatch as exc:
            raise EnsembleError(f"member {m.run_id}: {exc}") from exc
    return ordered, reference


# ---------------------------------------------------------------------------------------------- the blocks
def _anchor_label(frame, i: int) -> str:
    stamps = (frame.meta.get("extra") or {}).get("anchor_timestamp")
    if stamps is not None:
        stamps = np.asarray(stamps).astype(str).reshape(-1)
        if stamps.size == len(frame):
            return f"anchor {stamps[i]}"
    return f"row {i}"


def _check_heads(frame, run_id: str, key: str) -> None:
    """A member's stored heads, as the ensemble reads them: the raw deltas present, every head finite, P(up) in
    [0, 1], the variance positive; refusals name the member, the block, the horizon and the first anchor."""
    raw = frame.meta.get("delta_raw") or {}
    n = len(frame)
    for h in frame.horizons:
        if h not in raw:
            raise EnsembleError(f"member {run_id}: its stored {key} block has no raw price head for {h} (delta_raw, "
                                "stored since NT-076): an ensemble averages the raw heads")
        heads = (("raw delta", raw[h]), ("served delta", frame.delta[h]), ("P(up)", frame.direction_prob[h]),
                 ("variance", frame.variance_scaled[h]))
        for name, values in heads:
            v = np.asarray(values, dtype=float).reshape(-1)
            bad = np.flatnonzero(~np.isfinite(v))
            if bad.size:
                raise EnsembleError(f"member {run_id}: a non-finite {name} in its stored {key} block ({h}: {bad.size} "
                                    f"of {n} anchors; the first at {_anchor_label(frame, int(bad[0]))})")
        p = np.asarray(frame.direction_prob[h], dtype=float).reshape(-1)
        bad = np.flatnonzero((p < 0.0) | (p > 1.0))
        if bad.size:
            raise EnsembleError(f"member {run_id}: a P(up) outside [0, 1] in its stored {key} block ({h}, first at "
                                f"{_anchor_label(frame, int(bad[0]))}: {p[bad[0]]!r})")
        v = np.asarray(frame.variance_scaled[h], dtype=float).reshape(-1)
        bad = np.flatnonzero(v <= 0.0)
        if bad.size:
            raise EnsembleError(f"member {run_id}: a variance <= 0 in its stored {key} block ({h}, first at "
                                f"{_anchor_label(frame, int(bad[0]))}: {v[bad[0]]!r})")


def _load_block(member: Member, key: str, arrays) -> Any:
    """A member's stored block (``key`` "cal" or "oos"), tied to the rebuilt block and through the
    future-information guard (load_checked_block), then its heads checked (:func:`_check_heads`)."""
    path = member.run_dir / PREDICTION_FILES[key]
    try:
        frame, _bars, _extra = load_checked_block(path, arrays, run=member.run_id)
    except (ScoringError, ValueError, OSError, KeyError) as exc:
        raise EnsembleError(f"member {member.run_id}: its stored {key} block ({path.name}) is refused: {exc}") from exc
    _check_heads(frame, member.run_id, key)
    return frame


def _check_same_block(ref, frame, ref_id: str, run_id: str, key: str) -> None:
    """Two members' blocks are one block: horizons, steps, target scale and mean, calibration, anchors, last closes
    and realised targets."""
    def refuse(what: str):
        raise EnsembleError(f"member {run_id}: its stored {key} block differs from member {ref_id}'s in {what}")

    if list(frame.horizons) != list(ref.horizons):
        refuse(f"its horizons ({list(frame.horizons)} against {list(ref.horizons)})")
    if tuple(frame.horizon_steps) != tuple(ref.horizon_steps):
        refuse(f"its horizon steps ({tuple(frame.horizon_steps)} against {tuple(ref.horizon_steps)})")
    for name in ("pred_scale", "pred_mean"):
        a, b = float(getattr(ref, name)), float(getattr(frame, name))
        if not np.isclose(b, a, rtol=SCALE_RTOL, atol=0.0):
            refuse(f"its target {name} ({b!r} against {a!r}): not trained on the same training block")
    if (frame.direction_prob_calibrated is None) != (ref.direction_prob_calibrated is None):
        refuse("calibration: one was scored with a fitted calibration pipeline, the other without")
    n = len(ref)
    if len(frame) != n:
        refuse(f"its length ({len(frame)} anchors against {n})")
    ea, eb = ref.meta.get("extra") or {}, frame.meta.get("extra") or {}
    for name in ("anchor_timestamp", "anchor_bar", "sequence_index"):
        a, b = ea.get(name), eb.get(name)
        if a is None or b is None or np.asarray(a).size == 0 or np.asarray(b).size == 0:
            continue
        a, b = np.asarray(a).reshape(-1), np.asarray(b).reshape(-1)
        if a.shape != b.shape:
            refuse(f"{name} ({b.size} values against {a.size})")
        bad = np.flatnonzero(a != b)
        if bad.size:
            refuse(f"{name} at {bad.size} of {n} anchors (the first at row {int(bad[0])}: {b[bad[0]]!r} against "
                   f"{a[bad[0]]!r})")
    if "bar_minutes" in ea and "bar_minutes" in eb and float(ea["bar_minutes"]) != float(eb["bar_minutes"]):
        refuse(f"its bar size ({float(eb['bar_minutes'])} against {float(ea['bar_minutes'])} minutes)")
    tol = PRICE_RTOL * np.abs(ref.last_close) + 1e-8
    ok_lc = (np.abs(frame.last_close - ref.last_close) <= tol) | (np.isnan(frame.last_close) & np.isnan(ref.last_close))
    ok_y = ((np.abs(frame.y - ref.y).reshape(n, -1) <= tol[:, None])
            | (np.isnan(frame.y) & np.isnan(ref.y)).reshape(n, -1))
    bad = np.flatnonzero(~ok_lc | ~ok_y.all(axis=1))
    if bad.size:
        refuse(f"last closes or realised targets at {bad.size} of {n} anchors (the first at "
               f"{_anchor_label(ref, int(bad[0]))})")


def _heads(frame) -> Dict[str, Dict[str, np.ndarray]]:
    return {"delta_raw": dict(frame.meta["delta_raw"]), "delta": dict(frame.delta),
            "direction_prob": dict(frame.direction_prob), "variance": dict(frame.variance_scaled)}


@dataclass
class Prepared:
    """An ensemble ready to score: its members, the reference member's Config, the fold's arrays, the ensemble's
    two PredictionFrames (out-of-sample and calibration) and its CalibrationPipeline (None when the members had
    none)."""

    members: List[Member]
    reference: Member
    config: Config
    arrays: Dict[str, Any]
    frame: Any
    cal: Any
    pipeline: Any = None

    @property
    def k(self) -> int:
        return len(self.members)


def prepare(members: Sequence[Member], *, arrays=None) -> Prepared:
    """Check the members (:func:`check_members`), load and check their stored blocks, combine their heads
    (serving.ensemble.combine_heads), fit the ensemble's own CalibrationPipeline on its calibration block as the
    trainer fits a cell's, and build its two PredictionFrames as a cell's (PredictionFrame.from_result). Nothing is
    written; any refusal raises EnsembleError naming the member. ``arrays``: ``split_arrays`` of the reference
    member's Config, when the caller has it."""
    from neural_trade.data.processor import split_arrays
    from neural_trade.evaluation.frame import AlignmentError, FutureInformationError, PredictionFrame

    ordered, reference = check_members(members)
    cfg = reference.config
    arrays = arrays if arrays is not None else split_arrays(cfg)
    blocks = {key: [_load_block(m, key, arrays) for m in ordered] for key in ("cal", "oos")}
    r = ordered.index(reference)
    for key, frames in blocks.items():
        for m, f in zip(ordered, frames):
            if m is not reference:
                _check_same_block(frames[r], f, reference.run_id, m.run_id, key)
    ref_cal, ref_oos = blocks["cal"][r], blocks["oos"][r]
    pred_scale, pred_mean = float(ref_oos.pred_scale), float(ref_oos.pred_mean)
    heads_cal = combine_heads([_heads(f) for f in blocks["cal"]], pred_scale=pred_scale)
    heads_oos = combine_heads([_heads(f) for f in blocks["oos"]], pred_scale=pred_scale)
    pipe, served = None, None
    if ref_oos.direction_prob_calibrated is not None:
        from neural_trade.calibration import CalibrationPipeline

        # as training.trainer fits a cell's pipeline: the same settings, the block's targets and raw close windows
        pipe = CalibrationPipeline(conformal_scale=getattr(cfg, "CONFORMAL_SCALE", "none"),
                                   shrink_delta=bool(getattr(cfg, "DELTA_SHRINKAGE", False)))
        pipe.fit_from_arrays(predictions_dict=heads_cal, y_true_delta_raw=np.asarray(ref_cal.y, dtype=float),
                             last_close=np.asarray(ref_cal.last_close, dtype=float),
                             deadband_bps=float(getattr(cfg, "DIR_DEADBAND_BPS", 0.0)), windows=arrays["cal"]["X"],
                             pred_scale=pred_scale, horizon_steps=tuple(cfg.HORIZON_STEPS))
        served = pipe.apply(heads_oos, alpha=0.1, windows=arrays["test"]["X"])
    stand_in = SimpleNamespace(
        config=cfg, target_scaler=SimpleNamespace(scale_=np.asarray([pred_scale]), mean_=np.asarray([pred_mean])),
        predictions=heads_oos, y_test=ref_oos.y, last_close_test=ref_oos.last_close, predictions_calibrated=served,
        windows_test=arrays["test"]["X"], predictions_cal=heads_cal, y_cal=ref_cal.y, last_close_cal=ref_cal.last_close,
        windows_cal=arrays["cal"]["X"], calibration_pipeline=pipe)
    frame = PredictionFrame.from_result(stand_in, "test", X_raw=arrays["test"]["X"])
    cal = PredictionFrame.from_result(stand_in, "cal")
    try:
        check_oos_block(frame, arrays, run_id=f"ensemble of {[m.run_id for m in ordered]}", fold_index=cfg.FOLD_INDEX)
    except (AlignmentError, FutureInformationError) as exc:
        raise EnsembleError(f"the ensemble's out-of-sample block is refused: {exc}") from exc
    return Prepared(ordered, reference, cfg, arrays, frame, cal, pipe)


# ---------------------------------------------------------------------------------------------- the record
@dataclass
class ScoringSettings:
    """What scores an ensemble besides its forecasts: the strategy, the backtest and the members' run.calibrate.
    ``as_dict`` has a training scenario's ``settings()`` layout, so its hash is the scenario's settings_hash."""

    strategy: str
    strategy_params: Dict[str, Any] = field(default_factory=dict)
    backtest: Dict[str, Any] = field(default_factory=dict)
    calibrate: bool = True

    def as_dict(self) -> Dict[str, Any]:
        return {"strategy": {"name": self.strategy, "params": dict(self.strategy_params)},
                "backtest": dict(sorted(self.backtest.items())), "calibrate": bool(self.calibrate)}

    @property
    def hash(self) -> str:
        return short_hash(self.as_dict())

    @classmethod
    def of_scenario(cls, scenario: Scenario) -> "ScoringSettings":
        return cls(scenario.strategy.name, dict(scenario.strategy.params), dict(scenario.backtest),
                   bool(scenario.run.calibrate))

    @classmethod
    def of_member(cls, member: Member) -> "ScoringSettings":
        eng = member.engine
        strategy = eng.get("strategy") or {}
        return cls(str(strategy.get("name")), dict(strategy.get("params") or {}), dict(eng.get("backtest") or {}),
                   member.calibrate)


def _rel_or_abs(path: Path, root: Optional[Path]) -> str:
    if root is not None:
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            pass
    return path.resolve().as_posix()


def _new_record_dir(out_root: Path, scenario: str, eid: str) -> Path:
    base = Path(out_root) / ENGINE_SUBTREE / scenario / ENSEMBLE_SUBDIR
    base.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 1000):
        d = base / (eid if attempt == 1 else f"{eid}-r{attempt}")
        try:
            d.mkdir(exist_ok=False)
            return d
        except FileExistsError:
            continue           # an earlier attempt's directory: never written into again
    raise RuntimeError(f"no free directory name for ensemble {eid} under {base}")


def _member_entry(m: Member, member_store: Optional[Path]) -> Dict[str, Any]:
    eng = m.engine
    return {"run_id": m.run_id, "run_dir": _rel_or_abs(m.run_dir, member_store), "seed": m.seed,
            "cell_key": eng.get("cell_key"), "scenario": eng.get("scenario"), "configuration": m.configuration,
            "commit": eng.get("commit"), "config_hash": eng.get("config_hash"),
            "settings_hash": eng.get("settings_hash"), "spec_hash": eng.get("spec_hash")}


@dataclass
class EnsembleResult:
    ensemble_id: str
    cell_key: str
    directory: Path
    status: str
    scores: Dict[str, Optional[float]] = field(default_factory=dict)
    error: Optional[Dict[str, Any]] = None
    members: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        out = {"ensemble_id": self.ensemble_id, "cell_key": self.cell_key, "status": self.status,
               "dir": str(self.directory), "members": list(self.members)}
        if self.error:
            out["error"] = f"{self.error.get('type')}: {self.error.get('message')}"
        return out


def _record_doc(*, eid: str, ckey: str, scenario: str, configuration: str, variant: Any, params: Any, fold: int,
                fold_id: Any, role: Any, entries: List[Dict[str, Any]], member_store: Optional[Path],
                settings: ScoringSettings, spec_hash: Optional[str], config_hash: Optional[str],
                reference: Optional[Member]) -> Dict[str, Any]:
    from neural_trade.utils.env import git_sha

    ref_meta = reference.meta if reference is not None else {}
    return {"schema_version": ENSEMBLE_SCHEMA_VERSION, "kind": ENSEMBLE_KIND, "ensemble_id": eid, "cell_key": ckey,
            "scenario": scenario, "configuration": configuration, "variant": variant, "params": params or {},
            "fold": int(fold), "fold_id": fold_id, "role": role, "k": len(entries),
            "seeds": [e["seed"] for e in entries], "members": entries,
            "member_store": str(member_store.resolve()) if member_store is not None else None,
            "reference_member": reference.run_id if reference is not None else None,
            "config_hash": config_hash, "settings_hash": settings.hash, "spec_hash": spec_hash,
            "strategy": {"name": settings.strategy, "params": dict(settings.strategy_params)},
            "backtest": dict(settings.backtest), "calibrate": bool(settings.calibrate),
            "dataset": ref_meta.get("dataset"), "setup": ref_meta.get("setup"), "blocks": ref_meta.get("blocks"),
            "commit": git_sha(), "created_utc": _utc(), "maths": MATHS}


def write_ensemble(prepared: Prepared, *, out_root, scenario: str, settings: ScoringSettings,
                   configuration: Optional[str] = None, variant: Any = None, params: Any = None,
                   spec_hash: Optional[str] = None, member_store=None) -> EnsembleResult:
    """Score a :class:`Prepared` ensemble and record it under ``out_root`` (the module docstring has the layout and
    the order of the files). A failure while scoring is recorded (``result.json`` status "failed" with the error),
    not raised."""
    members, ref = prepared.members, prepared.reference
    configuration = configuration or ref.configuration
    fold = ref.fold
    eid = ensemble_id(scenario, configuration, fold, [m.run_id for m in members])
    ckey = ensemble_cell_key(configuration, fold, len(members))
    member_store = Path(member_store) if member_store is not None else None
    identity = {k: v for k, v in config_identity(prepared.config).items() if k not in MEMBER_FREE_FIELDS}
    doc = _record_doc(eid=eid, ckey=ckey, scenario=scenario, configuration=configuration,
                      variant=variant if variant is not None else ref.engine.get("variant"),
                      params=params if params is not None else ref.engine.get("params"), fold=fold,
                      fold_id=ref.fold_id, role=ref.role, entries=[_member_entry(m, member_store) for m in members],
                      member_store=member_store, settings=settings, spec_hash=spec_hash,
                      config_hash=short_hash(identity), reference=ref)
    commits = distinct_commits(e.get("commit") for e in doc["members"])
    if len(commits) > 1:        # NT-478: recorded per member; the row's mixed_commits says it too
        logger.warning("ensemble %s: its members come from %d commits %s: a code change between them that the "
                       "Config does not show (a model fix, say) would mix in unnoticed", eid, len(commits), commits)
    d = _new_record_dir(Path(out_root), scenario, eid)
    _write_new(d / ENSEMBLE_FILE, doc)
    t0 = time.perf_counter()
    res: Dict[str, Any] = {"schema_version": ENSEMBLE_SCHEMA_VERSION, "ensemble_id": eid, "cell_key": ckey,
                           "scenario": scenario, "role": ref.role}
    blocks = ref.meta.get("blocks") or {}
    score_meta = {"scenario": scenario, "cell_key": ckey, "fold": fold, "fold_id": ref.fold_id,
                  "n_usable_folds": ref.engine.get("n_usable_folds"), "blocks": blocks,
                  "dataset_sha256": (ref.meta.get("dataset") or {}).get("sha256"),
                  "ensemble": {"ensemble_id": eid, "k": len(members), "members": [m.run_id for m in members],
                               "seeds": [m.seed for m in members], "prob_clip": PROB_CLIP}}
    try:
        if ref.role not in ROLES:
            raise EnsembleError(f"the members' role {ref.role!r} is not one of {ROLES}")
        scored = score_frames(prepared.frame, prepared.cal, prepared.config, prepared.arrays, role=ref.role,
                              strategy=settings.strategy, strategy_params=settings.strategy_params,
                              backtest_params=settings.backtest, run_id=eid, out_dir=d, meta=score_meta)
        if prepared.pipeline is not None:
            prepared.pipeline.save(str(d / "calibration"))
        res.update(status="done", report=scored.paths["json"].name, scores=scored.scores,
                   predictions={k: scored.paths[f"predictions_{k}"].name for k in ("oos", "cal")
                                if f"predictions_{k}" in scored.paths})
    except (KeyboardInterrupt, SystemExit):
        logger.warning("ensemble %s interrupted: %s stays without %s", eid, d, RESULT_FILE)
        raise
    except Exception as exc:   # noqa: BLE001 - recorded, as the runner records a cell's failure
        logger.exception("ensemble %s failed", eid)
        res.update(status="failed", scores={}, error={"type": type(exc).__name__, "message": str(exc),
                                                      "traceback": traceback.format_exc(limit=20)})
    res.update(finished_utc=_utc(), wall_s=time.perf_counter() - t0)
    _write_new(d / RESULT_FILE, res)
    return EnsembleResult(eid, ckey, d, res["status"], dict(res.get("scores") or {}), res.get("error"),
                          [m.run_id for m in members])


def _write_refused(*, out_root, scenario: str, configuration: str, fold: int, cells: Sequence[Any],
                   settings: ScoringSettings, spec_hash: Optional[str], member_store, error: BaseException
                   ) -> EnsembleResult:
    """Record an ensemble whose members were refused before scoring: ensemble.json (its members' run ids) and a
    failed result.json naming the member at fault."""
    member_store = Path(member_store) if member_store is not None else None
    eid = ensemble_id(scenario, configuration, fold, [c.run_id for c in cells])
    ckey = ensemble_cell_key(configuration, fold, len(cells))
    entries = [{"run_id": c.run_id, "run_dir": _rel_or_abs(Path(c.run_dir), member_store), "seed": int(c.seed),
                "cell_key": c.cell_key} for c in sorted(cells, key=lambda c: (int(c.seed), c.run_id))]
    doc = _record_doc(eid=eid, ckey=ckey, scenario=scenario, configuration=configuration, variant=None, params=None,
                      fold=fold, fold_id=None, role=cells[0].role if cells else None, entries=entries,
                      member_store=member_store, settings=settings, spec_hash=spec_hash, config_hash=None,
                      reference=None)
    d = _new_record_dir(Path(out_root), scenario, eid)
    _write_new(d / ENSEMBLE_FILE, doc)
    _write_new(d / RESULT_FILE, {"schema_version": ENSEMBLE_SCHEMA_VERSION, "ensemble_id": eid, "cell_key": ckey,
                                 "scenario": scenario, "status": "failed", "scores": {},
                                 "error": {"type": type(error).__name__, "message": str(error)},
                                 "finished_utc": _utc(), "wall_s": 0.0})
    return EnsembleResult(eid, ckey, d, "failed", {}, {"type": type(error).__name__, "message": str(error)},
                          [e["run_id"] for e in entries])


# ---------------------------------------------------------------------------------------------- entry points
def score_members(run_dirs: Sequence[Any], *, out_store, scenario: Optional[str] = None,
                  configuration: Optional[str] = None, settings: Optional[ScoringSettings] = None,
                  spec_hash: Optional[str] = None, member_store=None) -> EnsembleResult:
    """Score the ensemble of explicit member run directories (from one store or several) and record it in
    ``<out_store>/scenarios/<scenario>/ensembles/``. ``scenario`` and ``configuration`` default to the reference
    member's; ``settings`` (strategy, backtest) to the members' own, which must then agree. A member that cannot
    join raises EnsembleError naming it; nothing is written then."""
    members = [Member.from_run_dir(d) for d in run_dirs]
    if settings is None:
        own = {m.run_id: ScoringSettings.of_member(m) for m in members}
        hashes = {s.hash for s in own.values()}
        if len(hashes) > 1:
            raise EnsembleError("the members were scored with different strategy or backtest settings "
                                f"({ {k: v.as_dict() for k, v in own.items()} }): pass the ensemble's settings")
        settings = next(iter(own.values()))
    prepared = prepare(members)
    ref = prepared.reference
    return write_ensemble(prepared, out_root=out_store, scenario=scenario or str(ref.engine.get("scenario")),
                          settings=settings, configuration=configuration,
                          spec_hash=spec_hash if spec_hash is not None else ref.engine.get("spec_hash"),
                          member_store=member_store)


@dataclass
class EnsembleReport:
    scenario: str
    store: str
    out_store: str
    n_ensembles: int
    scored: List[Dict[str, Any]] = field(default_factory=list)    # EnsembleResult.to_dict() of this call's
    skipped: List[str] = field(default_factory=list)              # ensemble ids recorded before this call
    pending: List[Dict[str, Any]] = field(default_factory=list)   # {"cell_key", "missing", "reasons"}
    error: Optional[str] = None       # NT-478: the out-store could not be written; the call stopped there
    unscored: List[str] = field(default_factory=list)             # the ensembles' cell keys it then left

    @property
    def failed(self) -> List[str]:
        return [s["ensemble_id"] for s in self.scored if s["status"] != "done"]

    def to_dict(self) -> Dict[str, Any]:
        out = {"scenario": self.scenario, "store": self.store, "out_store": self.out_store,
               "n_ensembles": self.n_ensembles, "scored": self.scored, "failed": self.failed,
               "skipped": self.skipped, "pending": self.pending}
        if self.error is not None:
            out.update(error=self.error, unscored=list(self.unscored))
        return out


def score_ensembles(scenario: Scenario, store, *, out_store=None, retry_failed: bool = False,
                    option: Optional[Mapping[str, Any]] = None) -> EnsembleReport:
    """Score the scenario's seed ensembles (its ``ensemble:`` option, or ``option`` in the same form) from its
    stored cells: for each chosen configuration and fold whose chosen seeds all have a usable cell (rescore
    .select_cells: done, the spec's config identity and run.calibrate, both stored prediction files; the newest when
    a cell ran twice), one ensemble. An ensemble recorded done before is skipped, a failed one too unless
    ``retry_failed``; a group with a missing cell is listed as pending with the reasons. Records go to ``out_store``
    (default: the scenario's store); the member cells are only read.

    An out-store that cannot be written (NT-478) stops the call at the first record: one error line in the log, and
    the report's ``error`` (with the ensembles left in ``unscored``) instead of a traceback, so ``scenario run``
    still prints its report of the trained cells."""
    from neural_trade.experiments.rescore import select_cells
    from neural_trade.experiments.scenario import ScenarioError, _ensemble_option

    def bad(msg: str):
        raise ScenarioError(f"{scenario.where()}: {msg}")

    opt = _ensemble_option(option, list(scenario.seeds), bad) if option is not None else dict(scenario.ensemble)
    if not opt:
        bad("the scenario has no ensemble: option (ensemble: true, or {seeds: [...], configurations: [...]})")
    scenario = scenario if option is None else _with_option(scenario, opt)
    store = store if isinstance(store, RunStore) else RunStore(store)
    out = RunStore(out_store) if out_store is not None else store
    used, skipped, _missing = select_cells(scenario, store)      # validates the spec and the option first
    by_key = {c.cell_key: c for c in used}
    reasons: Dict[str, List[str]] = {}
    for s in skipped:
        reasons.setdefault(str(s["cell_key"]), []).append(f"{s['run_dir']}: {s['reason']}")
    settings = ScoringSettings.of_scenario(scenario)
    seeds = [int(s) for s in opt["seeds"]]
    wanted = opt.get("configurations")
    confs = [c for c in scenario.configurations() if not wanted or c.name in wanted]
    report = EnsembleReport(scenario.name, str(store.root), str(out.root), len(confs) * len(scenario.folds))
    recorded = {r["run_id"]: r for r in out.ensemble_rows(scenario.name)}
    for conf, fold in [(conf, fold) for conf in confs for fold in scenario.folds]:
        keys = [cell_key(conf.name, fold, s) for s in seeds]
        ckey = ensemble_cell_key(conf.name, fold, len(keys))
        absent = [k for k in keys if k not in by_key]
        if absent:
            report.pending.append({"cell_key": ckey, "missing": absent,
                                   "reasons": {k: reasons.get(k, ["no run of this cell"]) for k in absent}})
            continue
        cells = [by_key[k] for k in keys]
        eid = ensemble_id(scenario.name, conf.name, fold, [c.run_id for c in cells])
        prev = recorded.get(eid)
        if prev is not None and (prev["status"] == "done" or (prev["status"] == "failed" and not retry_failed)):
            report.skipped.append(eid)
            continue
        if report.error is not None:        # the out-store cannot be written: nothing more is scored
            report.unscored.append(ckey)
            continue
        logger.info("[scenario %s] ensemble %s of %s", scenario.name, ckey, [c.run_id for c in cells])
        refusal: Optional[BaseException] = None
        try:
            prepared = prepare([Member.from_run_dir(c.run_dir) for c in cells])
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:   # noqa: BLE001 - recorded with the member at fault, the others go on
            logger.error("[scenario %s] ensemble %s refused: %s", scenario.name, ckey, exc)
            refusal = exc
        try:
            if refusal is not None:
                result = _write_refused(out_root=out.root, scenario=scenario.name, configuration=conf.name, fold=fold,
                                        cells=cells, settings=settings, spec_hash=scenario.spec_hash,
                                        member_store=store.root, error=refusal)
            else:
                result = write_ensemble(prepared, out_root=out.root, scenario=scenario.name, settings=settings,
                                        configuration=conf.name, variant=conf.variant, params=conf.params,
                                        spec_hash=scenario.spec_hash, member_store=store.root)
        except OSError as exc:      # the out-store cannot be written: the next records could not be either
            report.error = f"the ensemble records cannot be written under {out.root}: {type(exc).__name__}: {exc}"
            report.unscored.append(ckey)
            continue
        report.scored.append(result.to_dict())
    if report.error is not None:
        logger.error("[scenario %s] %s; not scored: %s", scenario.name, report.error, report.unscored)
    return report


def _with_option(scenario: Scenario, opt: Mapping[str, Any]) -> Scenario:
    import dataclasses

    sc = dataclasses.replace(scenario, ensemble=dict(opt))
    sc.validate()
    return sc


__all__ = ["ENSEMBLE_KIND", "ENSEMBLE_SCHEMA_VERSION", "EnsembleError", "EnsembleReport", "EnsembleResult",
           "MEMBER_FREE_FIELDS", "Member", "Prepared", "ScoringSettings", "check_members", "ensemble_cell_key",
           "ensemble_configuration", "ensemble_id", "prepare", "score_ensembles", "score_members", "write_ensemble"]
