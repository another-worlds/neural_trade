"""Seed ensembles (NT-315): the maths that combines k members' heads, and serving an ensemble.

    b = EnsembleBundle.from_record("runs/scenarios/<s>/ensembles/<ensemble id>")   # an ensemble the engine scored
    b.save("bundles/btc_ens3")              # a standalone bundle: ensemble.json (its k member bundles) + calibration/
    p = EnsemblePredictor.from_artifacts("bundles/btc_ens3")
    p.predict(windows)                      # a PredictionBatch, as Predictor.predict returns

The engine scores an ensemble from its members' stored predictions (experiments.ensemble); a bundle serves the same
forecaster from the members' artifact bundles. Both combine the members' heads with :func:`combine_heads`, so the
served numbers are the scored ones (tests/test_seed_ensemble.py). The cost: k trained networks (k trainings), and
k forward passes and k models in memory for every prediction.

**The maths** (per horizon and anchor; k members of one fold and one configuration):

* **Direction.** The mean of the members' raw P(up) logits,
  ``P = expit(mean_i logit(clip(p_i, PROB_CLIP, 1 - PROB_CLIP)))``, ``PROB_CLIP = 1e-7``: the clip of the temperature
  fit itself (calibration.temperature_scaling._logit), so a probability beyond it weighs no more in the mean than in
  the fit (16.1 in logit units). Where every member gives the same probability (exactly 0 or 1 included) P is that
  probability; a 0 and a 1 meet at 0.5 within 1e-10 (1 - PROB_CLIP is not exact in float64, in the fit as here). The
  ensemble's own temperature is then fitted on its calibration block.
* **Price.** The mean of the members' raw deltas ($), then the ensemble's own shrinkage beta, fitted on its
  calibration block (D-007): each member's beta was fitted to that member's noise, and the mean of k heads has less.
* **Variance**, in ``variance_scaled`` units (sigma_$ = sqrt(var) * pred_scale): the variance of the members'
  equal-weight mixture, ``mean_i v_i + (1/k) sum_i (d_i - mean_j d_j)^2 / pred_scale^2``, with d_i the members'
  SERVED deltas ($). Each member's forecast as the project serves and scores it is N(d_i, v_i) (the report scores the
  served delta with sigma; the conformal interval is around it). The raw heads do not enter the second term: across
  seeds they differ mostly by their own noise (D-007: they overfit), and each v_i was fitted (NLL) around its own raw
  head, so it holds that noise already; the raw heads' spread would count it twice (about s^2 + t^2 + t^2 (k-1)/k
  against s^2 + t^2/k for heads with independent errors of variance t^2). No cap is applied: every v_i is in
  [VAR_FLOOR, VAR_CAP] already (core.postprocess.sanitize_var), the mixture's variance is at least their mean, and it
  passes VAR_CAP only if the served deltas spread by more than sqrt(VAR_CAP) target sds.
* **What is scored and served** is not the mixture itself but a Gaussian with the mixture's variance, centred on the
  ensemble's own served delta: beta_ens times the mean of the raw deltas, beta_ens fitted on the ensemble's
  calibration block (Price, above; the raw mean itself when no shrinkage is fitted). The mixture is centred on
  the mean of the members' served deltas, ``mean_i beta_i raw_i``, so the Gaussian takes the mixture's variance
  around another centre; the two centres differ where the members' betas differ from beta_ens. The report's CRPS,
  NLL and PIT read that Gaussian, as they read a single cell's, and the conformal interval is centred on the same
  served delta.
* **Exactness.** Every mean is taken over the members' values sorted per anchor, ``s_0 + sum_i (s_i - s_0) / k``, so
  the result does not depend on the members' order, and k identical members give that member bit for bit.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

#: The logit clip of the direction mean: the temperature fit's own (calibration.temperature_scaling._logit).
PROB_CLIP = 1e-7
#: The fewest members an ensemble has.
MIN_MEMBERS = 2
BUNDLE_FILE = "ensemble.json"
BUNDLE_FORMAT_VERSION = 1
BUNDLE_KIND = "seed_ensemble_bundle"
HEAD_KEYS = ("delta_raw", "delta", "direction_prob", "variance")


class EnsembleError(ValueError):
    """An ensemble cannot be formed or scored honestly; the message names the member at fault."""


# ---------------------------------------------------------------------------------------------- the maths
def _stacked(values: Sequence[Any], what: str) -> np.ndarray:
    """``[k, N]`` float64, sorted per anchor (column): the members' values in an order that does not depend on
    the order they were given in."""
    if len(values) < MIN_MEMBERS:
        raise EnsembleError(f"{what}: an ensemble needs at least {MIN_MEMBERS} members, got {len(values)}")
    rows = [np.asarray(v, dtype=float).reshape(-1) for v in values]
    n = {len(r) for r in rows}
    if len(n) != 1:
        raise EnsembleError(f"{what}: the members have different lengths {sorted(n)}")
    a = np.stack(rows)
    if not np.all(np.isfinite(a)):
        k, i = np.argwhere(~np.isfinite(a))[0]
        raise EnsembleError(f"{what}: a non-finite value (member position {int(k)}, anchor {int(i)})")
    return np.sort(a, axis=0)


def _sorted_mean(s: np.ndarray) -> np.ndarray:
    """The per-column mean of a column-sorted ``[k, N]`` array: ``s_0 + sum_i (s_i - s_0) / k`` (exact when every
    row is the same)."""
    return s[0] + (s[1:] - s[0]).sum(axis=0) / s.shape[0]


def member_mean(values: Sequence[Any], what: str = "mean") -> np.ndarray:
    """The members' mean per anchor, independent of their order and exact for identical members."""
    return _sorted_mean(_stacked(values, what))


def member_spread(values: Sequence[Any], what: str = "spread") -> np.ndarray:
    """The members' population variance per anchor, ``(1/k) sum_i (x_i - mean)^2``: 0 exactly for identical
    members, independent of their order."""
    s = _stacked(values, what)
    return ((s - _sorted_mean(s)) ** 2).sum(axis=0) / s.shape[0]


def mean_logit_prob(probs: Sequence[Any], what: str = "direction_prob") -> np.ndarray:
    """``expit(mean_i logit(clip(p_i, PROB_CLIP, 1 - PROB_CLIP)))`` per anchor; where every member gives the same
    probability (exactly 0 or 1 included) that probability itself."""
    from scipy.special import expit, logit

    p = _stacked(probs, what)
    if np.any((p < 0.0) | (p > 1.0)):
        raise EnsembleError(f"{what}: a probability outside [0, 1]")
    z = logit(np.clip(p, PROB_CLIP, 1.0 - PROB_CLIP))          # sorted p gives sorted logits (logit is monotone)
    out = expit(_sorted_mean(z))
    same = p[0] == p[-1]
    out[same] = p[0][same]
    return out


def combine_heads(members: Sequence[Mapping[str, Mapping[str, Any]]], *, pred_scale: float) -> Dict[str, Dict[str, np.ndarray]]:
    """The ensemble's raw heads in the ``TrainResult.predictions`` layout (``delta``: $, ``direction_prob``: P(up),
    ``variance``: scaled units), which a CalibrationPipeline fits on and applies to, from k members' heads.

    Each member is ``{"delta_raw": {h: raw $ delta}, "delta": {h: served $ delta}, "direction_prob": {h: raw P(up)},
    "variance": {h: variance_scaled}}`` (the module docstring has the maths). ``pred_scale`` is the members' common
    target scale (sigma_$ = sqrt(var) * pred_scale)."""
    if len(members) < MIN_MEMBERS:
        raise EnsembleError(f"an ensemble needs at least {MIN_MEMBERS} members, got {len(members)}")
    scale = float(pred_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise EnsembleError(f"pred_scale must be finite and positive, got {pred_scale!r}")
    keys = list(members[0]["direction_prob"])
    for i, m in enumerate(members):
        missing = [k for k in HEAD_KEYS if k not in m]
        if missing:
            raise EnsembleError(f"member position {i}: no {missing} heads")
        for k in HEAD_KEYS:
            if list(m[k]) != keys:
                raise EnsembleError(f"member position {i}: {k} horizons {list(m[k])}, the first member's {keys}")
    out: Dict[str, Dict[str, np.ndarray]] = {"delta": {}, "direction_prob": {}, "variance": {}}
    for h in keys:
        out["delta"][h] = member_mean([m["delta_raw"][h] for m in members], f"raw delta[{h}]")
        out["direction_prob"][h] = mean_logit_prob([m["direction_prob"][h] for m in members], f"P(up)[{h}]")
        spread = member_spread([m["delta"][h] for m in members], f"served delta[{h}]")
        out["variance"][h] = member_mean([m["variance"][h] for m in members], f"variance[{h}]") + spread / scale ** 2
    return out


def heads_of_batch(batch) -> Dict[str, Dict[str, np.ndarray]]:
    """A member's heads for :func:`combine_heads` from its ``Predictor.predict(..., calibrated=True)`` batch: the
    raw delta, the served (shrunk) delta, the raw P(up) and the variance."""
    if batch.delta_raw is None:
        raise EnsembleError("the member's batch carries no raw price heads (delta_raw)")
    keys = list(batch.delta)
    return {"delta_raw": {h: batch.delta_raw[h] for h in keys}, "delta": {h: batch.delta[h] for h in keys},
            "direction_prob": {h: batch.direction_prob[h] for h in keys},
            "variance": {h: batch.variance_scaled[h] for h in keys}}


# ---------------------------------------------------------------------------------------------- serving
#: Config fields members may differ in: the seed, the run's own paths, the data path (the members' equal target
#: scale and mean tie them to one training block) and the monitor's thresholds file (it changes no number).
MEMBER_FREE_FIELDS = frozenset({"SEED", "MODEL_PATH", "SCALER_PATH", "ARTIFACTS_DIR", "CSV_PATH", "MONITOR_THRESHOLDS"})


def _close_windows(config, windows) -> np.ndarray:
    """The raw close windows of ``windows`` as Predictor.predict reads them (float32; the close channel of an
    OHLCV window): the conformal realized-vol scale of the ensemble's pipeline reads the same."""
    series = tuple(getattr(config, "INPUT_SERIES", None) or ["close"])
    X = np.asarray(windows, dtype="float32")
    if X.ndim == (2 if len(series) == 1 else 3) - 1:
        X = X[None, ...]
    return X if X.ndim == 2 else np.ascontiguousarray(X[..., series.index("close")])


#: An engine record's result file (experiments.store.RESULT_FILE). The engine writes a record's files in this order:
#: ensemble.json, the scorer's files, calibration/, and this one last, with the status.
RECORD_RESULT_FILE = "result.json"


def check_record_done(record_dir, rec: Mapping[str, Any]) -> None:
    """Refuse an ensemble record (``rec`` is its ensemble.json) unless its result.json says done: EnsembleError naming
    the record and its state.

    * **no result.json**: never scored, when the directory holds nothing else; **interrupted**, when it holds part
      of the scoring's output (calibration/ included). Either may also be a scoring that still runs.
    * **refused**: result.json says failed, and the record names no reference member: its members were refused before
      scoring (experiments.ensemble records the refusal that way, with the member at fault in the error).
    * **failed**: result.json says failed while scoring.
    * a result.json that does not read, or any other status.

    Whether a done record needs its calibration/ is not decided here but by its members' bundles
    (:meth:`EnsembleBundle.from_record`): ``run.calibrate`` is the pre-training loss-weight calibration, and every
    engine cell fits its post-hoc pipeline whatever its value."""
    d = Path(record_dir)
    where, tail = f"ensemble record {d}", "; only a done ensemble is served"
    if rec.get("kind") == BUNDLE_KIND:
        raise EnsembleError(f"{d}: a saved ensemble bundle, not an engine record: load it with EnsembleBundle.load")
    path = d / RECORD_RESULT_FILE
    if not path.is_file():
        held = sorted(p.name for p in d.iterdir() if p.name != BUNDLE_FILE)
        if held:
            raise EnsembleError(f"{where}: interrupted: it holds {held} but no {RECORD_RESULT_FILE}, which the engine "
                                f"writes last (its scoring stopped, or still runs){tail}")
        raise EnsembleError(f"{where}: no {RECORD_RESULT_FILE}: never scored (stopped before its scoring, or still "
                            f"runs){tail}")
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EnsembleError(f"{where}: its {RECORD_RESULT_FILE} does not read ({type(exc).__name__}: {exc}){tail}"
                            ) from exc
    result = result if isinstance(result, dict) else {}
    status = result.get("status")
    if status == "done":
        return
    error = result.get("error")
    why = f" ({error.get('type', 'Error')}: {error.get('message', '')})" if isinstance(error, dict) and error else ""
    if status == "failed" and rec.get("reference_member") is None:
        state = f"refused: its members were refused before scoring{why}"
    elif status == "failed":
        state = f"failed while scoring{why}"
    else:
        state = f"status {status!r}, not done"
    raise EnsembleError(f"{where}: {state}{tail}")


#: A member bundle's files (training.artifacts.ArtifactBundle): its meta.json says whether it holds a pipeline.
MEMBER_META_FILE = "meta.json"
MEMBER_CALIBRATION_DIR = "calibration"


def member_calibrated(bundle_dir, name: Optional[str] = None) -> bool:
    """Whether a member bundle holds a calibration pipeline (its meta.json ``has_calibration``). Refuses
    (EnsembleError, naming the member) a bundle whose meta.json does not read, or that says it has one while its
    ``calibration/`` is gone: ArtifactBundle.load would then serve that member without it, its raw delta as the served
    one, and the ensemble's spread of served deltas would change without a word."""
    d = Path(bundle_dir)
    who = f"member {name}" if name else f"member bundle {d}"
    try:
        meta = json.loads((d / MEMBER_META_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EnsembleError(f"{who}: its bundle's {MEMBER_META_FILE} does not read ({type(exc).__name__}: {exc})"
                            ) from exc
    has = bool(isinstance(meta, dict) and meta.get("has_calibration"))
    if has and not (d / MEMBER_CALIBRATION_DIR).is_dir():
        raise EnsembleError(f"{who}: its bundle {d} says it has a calibration pipeline, but its "
                            f"{MEMBER_CALIBRATION_DIR}/ is gone: it would serve its raw delta as the served one")
    return has


@dataclass
class EnsembleBundle:
    """k member bundle directories (training.artifacts.ArtifactBundle) and the ensemble's own CalibrationPipeline
    (None when the members were scored without one)."""

    members: List[Path]
    calibration_pipeline: Any = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_record(cls, record_dir, *, members_root=None) -> "EnsembleBundle":
        """The bundle of an ensemble the engine scored (experiments.ensemble): its record names the member run
        directories, whose ``artifacts/`` are the member bundles (trained with ``run: {save_artifacts: true}``), and
        its ``calibration/`` is the ensemble's pipeline. Only a done record is served: :func:`check_record_done`
        refuses any other, naming it and its state.

        The engine fits the ensemble's pipeline exactly when its members have theirs, and every engine cell fits one
        (``run.calibrate`` is the pre-training loss-weight calibration, not this): so a record of calibrated members
        (their bundles' ``has_calibration``) without its ``calibration/`` is refused, naming the record, and so is a
        calibrated member whose own ``calibration/`` is gone (:func:`member_calibrated`). Only members without a
        pipeline give a record without one, which serves without one. ``members_root``: where the members' store is
        now, when it moved (default: the store the record names)."""
        d = Path(record_dir)
        rec = json.loads((d / "ensemble.json").read_text(encoding="utf-8"))
        check_record_done(d, rec)
        root = Path(members_root) if members_root is not None else Path(rec.get("member_store") or ".")
        members, calibrated = [], []
        for m in rec.get("members") or []:
            art = root / m["run_dir"] / "artifacts"
            if not (art / MEMBER_META_FILE).is_file():
                raise EnsembleError(f"member {m.get('run_id')}: no artifact bundle at {art} (train the members with "
                                    "run: {save_artifacts: true})")
            members.append(art)
            if member_calibrated(art, m.get("run_id")):
                calibrated.append(m.get("run_id"))
        calib = None
        if (d / "calibration").is_dir():
            from neural_trade.calibration import CalibrationPipeline

            calib = CalibrationPipeline.load(str(d / "calibration"))
        elif calibrated:
            raise EnsembleError(f"ensemble record {d}: its members {calibrated} serve through their own calibration "
                                "pipelines, so the engine fitted and scored the ensemble's own, but the record's "
                                "calibration/ is gone: it would serve without the ensemble's temperature, delta "
                                "shrinkage and conformal intervals; score the ensemble again (score_members, or "
                                "scenario ensemble with another --out-store)")
        meta = {k: rec.get(k) for k in ("ensemble_id", "scenario", "configuration", "fold", "k", "seeds")}
        meta["member_run_ids"] = [m.get("run_id") for m in rec.get("members") or []]
        return cls(members, calib, meta)

    def save(self, directory) -> Path:
        """``directory/ensemble.json`` (the member bundles' absolute paths, k, provenance) and
        ``directory/calibration/`` (the pipeline). The member bundles are not copied."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        doc = {"format_version": BUNDLE_FORMAT_VERSION, "kind": BUNDLE_KIND, "k": len(self.members),
               "members": [str(Path(m).resolve()) for m in self.members],
               "has_calibration": self.calibration_pipeline is not None, "meta": self.meta,
               "prob_clip": PROB_CLIP}
        (d / BUNDLE_FILE).write_text(json.dumps(doc, indent=2, default=str), encoding="utf-8")
        if self.calibration_pipeline is not None:
            self.calibration_pipeline.save(str(d / "calibration"))
        return d

    @classmethod
    def load(cls, directory) -> "EnsembleBundle":
        d = Path(directory)
        doc = json.loads((d / BUNDLE_FILE).read_text(encoding="utf-8"))
        if doc.get("kind") != BUNDLE_KIND:
            raise EnsembleError(f"{d / BUNDLE_FILE} is not an ensemble bundle (kind {doc.get('kind')!r})")
        if int(doc.get("format_version", 0)) > BUNDLE_FORMAT_VERSION:
            raise EnsembleError(f"ensemble bundle format {doc['format_version']} is newer than this code "
                                f"({BUNDLE_FORMAT_VERSION})")
        calib = None
        if doc.get("has_calibration"):
            from neural_trade.calibration import CalibrationPipeline

            calib = CalibrationPipeline.load(str(d / "calibration"))
        return cls([Path(m) for m in doc["members"]], calib, dict(doc.get("meta") or {}))


class EnsemblePredictor:
    """Serve an :class:`EnsembleBundle`: ``predict`` runs the k members' forward passes and returns the ensemble's
    PredictionBatch. The members must be one forecaster's seeds: the same configuration but for
    :data:`MEMBER_FREE_FIELDS`, and the same target scale and mean (fitted on their training block)."""

    def __init__(self, bundle: EnsembleBundle, predictors: Optional[Sequence[Any]] = None):
        self.bundle = bundle
        if predictors is None:
            for m in bundle.members:        # a member bundle whose pipeline is gone would serve its raw delta
                member_calibrated(m)
            from neural_trade.serving.predictor import Predictor

            predictors = [Predictor.from_artifacts(m) for m in bundle.members]
        self.members = list(predictors)
        if len(self.members) < MIN_MEMBERS:
            raise EnsembleError(f"an ensemble needs at least {MIN_MEMBERS} member bundles, got {len(self.members)}")
        first = self.members[0]
        names = [str(m) for m in bundle.members] or [f"member {i}" for i in range(len(self.members))]
        for name, p in zip(names[1:], self.members[1:]):
            if (p.bundle.pred_scale, p.bundle.pred_mean) != (first.bundle.pred_scale, first.bundle.pred_mean):
                raise EnsembleError(f"member bundle {name}: target scale and mean ({p.bundle.pred_scale!r}, "
                                    f"{p.bundle.pred_mean!r}) differ from the first member's ({first.bundle.pred_scale!r}, "
                                    f"{first.bundle.pred_mean!r}): not trained on the same block")
            a, b = first.config.to_dict(), p.config.to_dict()
            diff = sorted(k for k in set(a) | set(b) if k not in MEMBER_FREE_FIELDS and a.get(k) != b.get(k))
            if diff:
                raise EnsembleError(f"member bundle {name}: its configuration differs from the first member's in {diff}")
        self.config = first.config
        self.pred_scale = float(first.bundle.pred_scale)
        self.pred_mean = float(first.bundle.pred_mean)

    @classmethod
    def from_artifacts(cls, directory) -> "EnsemblePredictor":
        return cls(EnsembleBundle.load(directory))

    @property
    def k(self) -> int:
        return len(self.members)

    def predict(self, windows, last_close: Optional[np.ndarray] = None, alpha: float = 0.1,
                batch_size: Optional[int] = None, calibrated: bool = True):
        """The ensemble's forecast for raw input windows (as ``Predictor.predict`` takes them): the k members'
        heads (each member's served delta through its own pipeline), :func:`combine_heads`, then the ensemble's own
        pipeline (temperature, delta shrinkage, conformal intervals). ``calibrated=False`` returns the combined
        raw heads. Costs k forward passes."""
        from neural_trade.metrics.direction_labels import gaussian_up_prob_given_move_np
        from neural_trade.serving.predictor import PredictionBatch

        batches = [p.predict(windows, last_close, alpha=alpha, batch_size=batch_size, calibrated=True)
                   for p in self.members]
        lc = batches[0].last_close
        preds = combine_heads([heads_of_batch(b) for b in batches], pred_scale=self.pred_scale)
        keys = list(preds["delta"])
        raw_delta = dict(preds["delta"])
        prob_cal = dict(preds["direction_prob"])
        intervals = {h: (np.full(len(lc), np.nan), np.full(len(lc), np.nan)) for h in keys}
        signal = None
        pipe = self.bundle.calibration_pipeline
        if calibrated and pipe is not None:
            cal = pipe.apply(preds, alpha=alpha, windows=_close_windows(self.config, windows))
            prob_cal, intervals = cal["direction_prob"], cal["intervals"]
            signal = pipe.direction_signal()
            preds = dict(preds, delta=cal["delta"])
        sigma = {h: np.sqrt(preds["variance"][h]) * self.pred_scale for h in keys}
        gauss = {h: gaussian_up_prob_given_move_np(preds["delta"][h], preds["variance"][h], lc,
                                                   self.config.DIR_DEADBAND_BPS, self.pred_scale) for h in keys}
        # by keyword: PredictionBatch is kw_only (NT-438), so an appended field can never land under another's name
        return PredictionBatch(delta=preds["delta"], direction_prob=preds["direction_prob"],
                               direction_prob_calibrated=prob_cal, sigma=sigma, variance_scaled=preds["variance"],
                               gauss_up_prob=gauss, interval=intervals, last_close=lc,
                               horizon_steps=tuple(self.config.HORIZON_STEPS), delta_raw=raw_delta,
                               direction_signal=signal)


__all__ = ["BUNDLE_FILE", "EnsembleBundle", "EnsembleError", "EnsemblePredictor", "MEMBER_FREE_FIELDS", "MIN_MEMBERS",
           "PROB_CLIP", "RECORD_RESULT_FILE", "check_record_done", "combine_heads", "heads_of_batch",
           "mean_logit_prob", "member_calibrated", "member_mean", "member_spread"]
