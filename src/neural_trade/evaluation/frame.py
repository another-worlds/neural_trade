"""PredictionFrame: one split's aligned predictions and outcomes, the input to every evaluation."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from neural_trade.core.horizons import REFERENCE_HORIZONS, keys_of
from neural_trade.evaluation.unsigned import BLOCK_ARRAYS as UNSIGNED_BLOCK_ARRAYS

#: The reference three keys (old importers). A frame's own keys are ``frame.horizons`` (NT-042):
#: h0 .. h{H-1}, read from its prediction dicts, so a stored three-horizon frame reads back as h0-h2.
HORIZONS = REFERENCE_HORIZONS
NPZ_FORMAT_VERSION = 1          # PredictionFrame.save_npz / load_npz
NPZ_EXTRA_PREFIX = "extra__"

#: NT-310, the future-information guard (:func:`check_future_information`). An honest direction forecast
#: a horizon of several bars ahead ranks up and down moves barely better than a coin: every stored run's
#: direction AUC lies within 0.5 +- 0.071 (runs/impl_logs/nt-310/stored_auc_scan.txt: 424 stored prediction
#: files and 1,323 eval-report AUCs, 2026-12-04).
#: An AUC outside 0.5 +- 0.25 (that is, above 0.75 or below 0.25) means the scores rank three pairs of moves
#: in four the right way, which only information about the realised move gives (a P(up) built from the
#: target scores 1.0). On a short block the bound widens to FUTURE_INFO_Z null standard errors on the
#: effective samples, n_eff = N // horizon bars (D-012), so a few dozen overlapping labels cannot trip it.
FUTURE_INFO_AUC_MARGIN = 0.25
FUTURE_INFO_Z = 5.0


class AlignmentError(ValueError):
    """Predictions and the outcomes or anchors they are scored against do not line up (NT-310)."""


class FutureInformationError(ValueError):
    """A forecast scores better than any honest forecast can: it has seen the realised outcome (NT-310)."""


def _same_length(values: np.ndarray, n: int, name: str, split: str) -> np.ndarray:
    if len(values) != n:
        raise AlignmentError(f"PredictionFrame ({split}): {name} has {len(values)} rows, last_close {n}")
    return values


def _variance_mode(pipeline) -> str:
    """The calibration pipeline's served-variance mode (NT-438); 'none' without a pipeline or for an older one."""
    return str(getattr(pipeline, "variance_calibration", "none") or "none")


def _uses_har(pipeline) -> bool:
    return bool(getattr(pipeline, "uses_har", False))


@dataclass
class PredictionFrame:
    """Per-sample arrays for one split, time-ordered.

    ``y``: realised raw deltas [N, H]; ``delta``/``direction_prob``/``variance_scaled``: model
    heads per horizon (keys h0 .. h{H-1}, ``horizons``) (variance in SCALED units, sigma_$ = sqrt(var) * pred_scale);
    ``direction_prob_calibrated`` and ``intervals`` come from the CalibrationPipeline when fitted.
    ``variance_scaled`` is the SERVED variance: the pipeline's ``variance_calibration`` (NT-438) when it is not
    'none', with the raw head kept in ``meta["variance_raw"]``; the raw head itself otherwise.
    ``X_raw``: the raw input windows (baselines and backtests use them).
    """

    y: np.ndarray
    last_close: np.ndarray
    delta: Dict[str, np.ndarray]
    direction_prob: Dict[str, np.ndarray]
    variance_scaled: Dict[str, np.ndarray]
    pred_scale: float
    pred_mean: float = 0.0
    horizon_steps: Tuple[int, ...] = (10, 15, 20)
    split: str = "test"
    direction_prob_calibrated: Optional[Dict[str, np.ndarray]] = None
    intervals: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None
    X_raw: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        # NT-310: every per-sample array must have one row per anchor. A longer or shorter array used to be
        # cut to len(last_close) silently, which hides a misaligned block; now it raises.
        self.y = np.asarray(self.y, dtype=float)
        self.last_close = np.asarray(self.last_close, dtype=float).reshape(-1)
        n = len(self.last_close)
        if self.y.shape[0] != n:
            raise AlignmentError(f"PredictionFrame ({self.split}): y has {self.y.shape[0]} rows, last_close {n}")
        keys = keys_of(self.delta)
        for name in ("delta", "direction_prob", "variance_scaled"):
            d = getattr(self, name)
            setattr(self, name, {h: _same_length(np.asarray(d[h], dtype=float).reshape(-1), n,
                                                 f"{name}[{h}]", self.split) for h in keys})
        if self.direction_prob_calibrated is not None:
            self.direction_prob_calibrated = {
                h: _same_length(np.asarray(v, float).reshape(-1), n, f"direction_prob_calibrated[{h}]", self.split)
                for h, v in self.direction_prob_calibrated.items()}
        if self.intervals is not None:
            for h, (lo, hi) in self.intervals.items():
                _same_length(np.asarray(lo).reshape(-1), n, f"intervals[{h}] lower", self.split)
                _same_length(np.asarray(hi).reshape(-1), n, f"intervals[{h}] upper", self.split)
        if self.X_raw is not None and len(self.X_raw) != n:
            raise AlignmentError(f"PredictionFrame ({self.split}): X_raw has {len(self.X_raw)} windows, "
                                 f"last_close {n}")

    def __len__(self):
        return len(self.last_close)

    @property
    def horizons(self) -> Tuple[str, ...]:
        """This frame's horizon keys, h0 .. h{H-1} (NT-042)."""
        return tuple(self.delta)

    def sigma(self, h: str) -> np.ndarray:
        """Predicted standard deviation of the delta, in dollars."""
        return np.sqrt(np.maximum(self.variance_scaled[h], 0.0)) * float(self.pred_scale)

    def gauss_prob(self, h: str, deadband_bps: float) -> np.ndarray:
        from neural_trade.metrics.direction_labels import gaussian_up_prob_given_move_np

        return gaussian_up_prob_given_move_np(self.delta[h], self.variance_scaled[h], self.last_close,
                                              deadband_bps, self.pred_scale)

    def prob(self, h: str, calibrated: bool = True) -> np.ndarray:
        if calibrated and self.direction_prob_calibrated is not None:
            return self.direction_prob_calibrated[h]
        return self.direction_prob[h]

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_result(cls, result, split: str = "test", X_raw: Optional[np.ndarray] = None) -> "PredictionFrame":
        """From a TrainResult: the test split (default) or the calibration split."""
        scale = float(result.target_scaler.scale_[0])
        mean = float(result.target_scaler.mean_[0])
        if split == "test":
            preds, y, lc = result.predictions, result.y_test, result.last_close_test
            cal = result.predictions_calibrated or {}
            if X_raw is None:
                X_raw = getattr(result, "windows_test", None)
        elif split == "cal":
            if result.predictions_cal is None:
                raise ValueError("this TrainResult has no calibration-split predictions")
            preds, y, lc = result.predictions_cal, result.y_cal, result.last_close_cal
            pipe = result.calibration_pipeline
            if pipe is None:
                cal = {}
            elif _uses_har(pipe) or _variance_mode(pipe) != "none":
                # NT-438: the served variance and a HAR interval scale need the block's HAR context
                cal = pipe.apply(preds, windows=getattr(result, "windows_cal", None),
                                 har_context=getattr(result, "har_context_cal", None),
                                 last_close=np.asarray(lc, dtype=float).reshape(-1))
            else:
                cal = pipe.apply(preds, windows=getattr(result, "windows_cal", None))
            if X_raw is None:
                X_raw = getattr(result, "windows_cal", None)
        else:
            raise ValueError(f"split must be 'test' or 'cal', got {split!r}")
        # The served delta: shrunk by the calibration pipeline when it fitted a delta scale.
        delta = cal.get("delta") or preds["delta"]
        # The served variance (NT-438): the pipeline's, which is the raw head with variance_calibration 'none'.
        mode = _variance_mode(result.calibration_pipeline)
        variance = cal.get("variance") if (mode != "none" and cal.get("variance")) else preds["variance"]
        frame = cls(y, lc, delta, preds["direction_prob"], variance, scale, mean,
                    tuple(result.config.HORIZON_STEPS), split, cal.get("direction_prob"), cal.get("intervals"),
                    X_raw)
        # evaluate() scores the raw price heads and records the betas from these (report.delta_raw group)
        frame.meta["delta_raw"] = {h: _same_length(np.asarray(preds["delta"][h], float).reshape(-1), len(frame),
                                                   f"raw delta[{h}]", split) for h in frame.horizons}
        if mode != "none" and cal.get("variance"):
            frame.meta["variance_calibration"] = mode
            frame.meta["variance_raw"] = {h: _same_length(np.asarray(preds["variance"][h], float).reshape(-1),
                                                          len(frame), f"raw variance[{h}]", split)
                                          for h in frame.horizons}
        sig = getattr(result.calibration_pipeline, "direction_signal", None)
        if callable(sig):
            frame.meta["direction_signal"] = {h: str(v) for h, v in sig().items()}
        betas = getattr(result.calibration_pipeline, "delta_scale", None)
        if cal.get("delta") is not None and betas:
            frame.meta["delta_scale"] = {h: float(betas[h]) for h in frame.horizons if h in betas}
        unsigned = getattr(result, "unsigned", None) or {}
        if unsigned.get(split) is not None:   # NT-320: the unsigned head's block (training.unsigned.block_outputs)
            frame.meta["unsigned"] = _unsigned_meta(unsigned["events"], unsigned[split], len(frame), split)
        return frame

    @classmethod
    def from_npz(cls, path, pred_scale: float, pred_mean: float = 0.0, horizon_steps=(10, 15, 20),
                 split: str = "test", X_raw=None) -> "PredictionFrame":
        """From the predictions_*.npz that scripts/gate_run.py writes."""
        z = np.load(Path(path))
        keys = keys_of({f[len("delta_"):]: None for f in z.files if f.startswith("delta_")})
        get = lambda kind: {h: z[f"{kind}_{h}"] for h in keys}  # noqa: E731
        cal = {h: z[f"calibrated_direction_prob_{h}"] for h in keys
               if f"calibrated_direction_prob_{h}" in z.files} or None
        iv = {h: (z[f"interval90_lo_{h}"], z[f"interval90_hi_{h}"]) for h in keys
              if f"interval90_lo_{h}" in z.files} or None
        return cls(z["y"], z["last_close"], get("delta"), get("direction_prob"), get("variance"),
                   pred_scale, pred_mean, tuple(horizon_steps), split, cal, iv, X_raw)

    # ------------------------------------------------------------------ stored frames (NT-076)
    def save_npz(self, path, *, extra: Optional[Mapping[str, Any]] = None, overwrite: bool = False) -> Path:
        """Store this frame in a compressed ``.npz`` that :meth:`load_npz` rebuilds exactly.

        Stored: ``y``, ``last_close``, ``pred_scale``, ``pred_mean``, ``horizon_steps``, ``split``
        and, per horizon, the served ``delta``, ``direction_prob``, ``variance_scaled``, the calibrated
        probability and the interval bounds when present, the RAW head delta (``meta["delta_raw"]``,
        before the delta shrinkage) and the shrinkage beta (``meta["delta_scale"]``) when present. With a variance
        calibration (NT-438) ``variance_scaled`` is the served variance, and the raw head (``meta["variance_raw"]``,
        as ``variance_raw__<h>``) and the mode (``variance_calibration``) are stored beside it.
        ``X_raw`` (the input windows) is not stored. ``extra``: further named arrays (for example the
        block's bars), returned by ``load_npz`` in ``meta["extra"]``. The file must not exist yet unless
        ``overwrite`` (the experiment engine never overwrites a run's files).
        """
        horizons = list(self.delta)
        arrays: Dict[str, np.ndarray] = {
            "format_version": np.asarray(NPZ_FORMAT_VERSION), "horizons": np.asarray(horizons, dtype=str),
            "y": self.y, "last_close": self.last_close, "pred_scale": np.asarray(float(self.pred_scale)),
            "pred_mean": np.asarray(float(self.pred_mean)),
            "horizon_steps": np.asarray([int(s) for s in self.horizon_steps], dtype=np.int64),
            "split": np.asarray(str(self.split))}
        raw = self.meta.get("delta_raw") or {}
        betas = self.meta.get("delta_scale") or {}
        var_raw = self.meta.get("variance_raw") or {}
        if self.meta.get("variance_calibration"):
            arrays["variance_calibration"] = np.asarray(str(self.meta["variance_calibration"]))
        for h in horizons:
            arrays[f"delta__{h}"] = self.delta[h]
            arrays[f"direction_prob__{h}"] = self.direction_prob[h]
            arrays[f"variance_scaled__{h}"] = self.variance_scaled[h]
            if self.direction_prob_calibrated is not None and h in self.direction_prob_calibrated:
                arrays[f"direction_prob_calibrated__{h}"] = self.direction_prob_calibrated[h]
            if self.intervals is not None and h in self.intervals:
                lo, hi = self.intervals[h]
                arrays[f"interval_lo__{h}"], arrays[f"interval_hi__{h}"] = np.asarray(lo), np.asarray(hi)
            if h in raw:
                arrays[f"delta_raw__{h}"] = np.asarray(raw[h])
            if h in betas:
                arrays[f"delta_scale__{h}"] = np.asarray(float(betas[h]))
            if h in var_raw:
                arrays[f"variance_raw__{h}"] = np.asarray(var_raw[h])
            if h in (self.meta.get("direction_signal") or {}):
                arrays[f"direction_signal__{h}"] = np.asarray(str(self.meta["direction_signal"][h]))
        unsigned = self.meta.get("unsigned")
        if unsigned:   # NT-320: the unsigned head's events and [n, N, E] arrays
            arrays["unsigned_events"] = np.asarray(list(unsigned["events"]), dtype=str)
            for name in UNSIGNED_BLOCK_ARRAYS:
                if unsigned.get(name) is not None:
                    arrays[f"unsigned_{name}"] = np.asarray(unsigned[name], dtype=np.float64)
        for name, value in dict(extra or {}).items():
            arrays[f"{NPZ_EXTRA_PREFIX}{name}"] = np.asarray(value)
        path = Path(path)
        with open(path, "wb" if overwrite else "xb") as fh:
            np.savez_compressed(fh, **arrays)
        return path

    @classmethod
    def load_npz(cls, path) -> "PredictionFrame":
        """The frame :meth:`save_npz` stored (``X_raw`` is None; the ``extra`` arrays are in
        ``meta["extra"]``). Not for the ``predictions_*.npz`` of scripts/gate_run.py: see from_npz."""
        with np.load(Path(path), allow_pickle=False) as z:
            files = set(z.files)
            if "format_version" not in files:
                raise ValueError(f"{path}: not a PredictionFrame.save_npz file (no format_version)")
            version = int(z["format_version"])
            if version != NPZ_FORMAT_VERSION:
                raise ValueError(f"{path}: format_version {version}, this code reads {NPZ_FORMAT_VERSION}")
            horizons = [str(h) for h in z["horizons"]]
            per = lambda kind: {h: z[f"{kind}__{h}"] for h in horizons if f"{kind}__{h}" in files}  # noqa: E731
            cal = per("direction_prob_calibrated") or None
            lo, hi = per("interval_lo"), per("interval_hi")
            intervals = {h: (lo[h], hi[h]) for h in lo} or None
            frame = cls(z["y"], z["last_close"], per("delta"), per("direction_prob"), per("variance_scaled"),
                        float(z["pred_scale"]), float(z["pred_mean"]), tuple(int(s) for s in z["horizon_steps"]),
                        str(z["split"]), cal, intervals)
            raw = per("delta_raw")
            if raw:
                frame.meta["delta_raw"] = {h: np.asarray(v, float) for h, v in raw.items()}
            betas = per("delta_scale")
            if betas:
                frame.meta["delta_scale"] = {h: float(v) for h, v in betas.items()}
            dsig = per("direction_signal")
            if dsig:
                frame.meta["direction_signal"] = {h: str(v) for h, v in dsig.items()}
            if "unsigned_events" in files:   # NT-320
                frame.meta["unsigned"] = {"events": [str(e) for e in z["unsigned_events"]],
                                          **{name: np.asarray(z[f"unsigned_{name}"], dtype=np.float64)
                                             for name in UNSIGNED_BLOCK_ARRAYS if f"unsigned_{name}" in files}}
            var_raw = per("variance_raw")   # NT-438
            if var_raw:
                frame.meta["variance_raw"] = {h: np.asarray(v, float) for h, v in var_raw.items()}
            if "variance_calibration" in files:
                frame.meta["variance_calibration"] = str(z["variance_calibration"])
            frame.meta["extra"] = {k[len(NPZ_EXTRA_PREFIX):]: z[k] for k in z.files if k.startswith(NPZ_EXTRA_PREFIX)}
        return frame


def _unsigned_meta(events, block: Mapping[str, Any], n: int, split: str) -> Dict[str, Any]:
    """A frame's ``meta["unsigned"]`` (NT-320): ``events`` and the block's ``[n, N, E]`` arrays, which must have one row
    per window of the frame."""
    out: Dict[str, Any] = {"events": [str(e) for e in events]}
    for name in UNSIGNED_BLOCK_ARRAYS:
        if block.get(name) is None:
            continue
        arr = np.asarray(block[name], dtype=np.float64)
        if arr.ndim != 3 or len(arr) != n or arr.shape[2] != len(out["events"]):
            raise ValueError(f"unsigned {name} of the {split} block has shape {arr.shape}, expected [{n}, N, "
                             f"{len(out['events'])}]")
        out[name] = arr
    return out


# ---------------------------------------------------------------------- alignment and leak guards (NT-310)
def anchor_timestamps(df, anchor_bars) -> np.ndarray:
    """The ISO timestamps of ``df`` at the bar positions ``anchor_bars`` (the ``timestamp`` or ``Date``
    column; an empty array when ``df`` has neither): the strings ``experiments.scorer.save_predictions``
    stores as ``anchor_timestamp``."""
    col = "timestamp" if "timestamp" in df.columns else ("Date" if "Date" in df.columns else None)
    if col is None:
        return np.asarray([], dtype=str)
    times = df[col]

    def iso(ts) -> str:
        try:
            return ts.isoformat()
        except AttributeError:
            return str(ts)

    return np.asarray([iso(times.iloc[int(i)]) for i in np.asarray(anchor_bars).reshape(-1)], dtype=str)


def check_block_alignment(frame: "PredictionFrame", block: Mapping[str, Any], *, run: Optional[str] = None,
                          what: str = "out-of-sample block", df=None, stored_timestamps=None,
                          rtol: float = 1e-6) -> None:
    """Raise :class:`AlignmentError` unless ``frame`` lines up anchor by anchor with the rebuilt ``block``
    (a ``data.processor.split_arrays`` block: ``y``, ``last_close``, ``anchor_bar``).

    * The lengths are equal (nothing is truncated).
    * ``stored_timestamps`` (the anchor timestamps stored with the predictions, ``predictions_*.npz``
      ``anchor_timestamp``), when given, equal the rebuilt block's anchor timestamps (from ``df``) exactly.
    * Every row's last close and realised targets equal the block's (relative tolerance ``rtol`` of the
      price, which a float32 round-off stays within and a one-bar shift does not). A TrainResult carries no
      anchor timestamps; this content check is how its anchors are tied to the rebuilt block's.

    The message names the run and the first mismatching anchor (its timestamp when ``df`` has one).
    """
    who = f"run {run}" if run else "the run"
    n, nb = len(frame), len(np.asarray(block["last_close"]).reshape(-1))
    if n != nb:
        raise AlignmentError(f"{who}: {n} predictions against {nb} anchors in the rebuilt {what}: the lengths differ")
    bars = np.asarray(block.get("anchor_bar", np.arange(n))).reshape(-1)
    rebuilt = anchor_timestamps(df, bars) if df is not None else None
    if rebuilt is not None and len(rebuilt) == 0:
        rebuilt = None

    def label(k: int) -> str:
        return f"row {k}, anchor {rebuilt[k]}" if rebuilt is not None else f"row {k}, anchor bar {int(bars[k])}"

    if stored_timestamps is not None:
        stored = np.asarray(stored_timestamps).astype(str).reshape(-1)
        if rebuilt is None:
            raise AlignmentError(f"{who}: the predictions carry anchor timestamps but the rebuilt {what} has none "
                                 "to compare them with")
        if len(stored) != n:
            raise AlignmentError(f"{who}: {len(stored)} stored anchor timestamps against {n} predictions")
        bad = np.flatnonzero(stored != rebuilt)
        if bad.size:
            k = int(bad[0])
            raise AlignmentError(f"{who}: the predictions' anchor timestamps differ from the rebuilt {what}'s at "
                                 f"{bad.size} of {n} anchors; the first mismatching anchor is row {k}: stored "
                                 f"{stored[k]}, rebuilt {rebuilt[k]}")
    lc_b = np.asarray(block["last_close"], dtype=float).reshape(-1)
    y_b = np.asarray(block["y"], dtype=float)
    if y_b.shape != frame.y.shape:
        raise AlignmentError(f"{who}: realised targets of shape {frame.y.shape} against {y_b.shape} in the rebuilt "
                             f"{what}")
    tol = rtol * np.abs(lc_b) + 1e-8
    bad_lc = ~(np.abs(frame.last_close - lc_b) <= tol) & ~(np.isnan(frame.last_close) & np.isnan(lc_b))
    dy = np.abs(frame.y - y_b).reshape(n, -1)
    bad_y = ~(dy <= tol[:, None]) & ~(np.isnan(frame.y) & np.isnan(y_b)).reshape(n, -1)
    bad = np.flatnonzero(bad_lc | bad_y.any(axis=1))
    if bad.size:
        k = int(bad[0])
        raise AlignmentError(f"{who}: the predictions do not line up with the rebuilt {what}: {bad.size} of {n} "
                             f"anchors differ in last close or realised target; the first mismatching anchor is "
                             f"{label(k)}: last close {frame.last_close[k]:.6g} against {lc_b[k]:.6g}")


def legacy_purge_gap(config) -> int:
    """The only purge gap there was before NT-193 (``data.splits.purge_gap`` since then): LOOKBACK + max(HORIZON_STEPS)
    bars. A run that records no gap trained with it (NT-442 (2))."""
    return int(config.LOOKBACK) + max(int(h) for h in config.HORIZON_STEPS)


def recorded_purge_gap(run_dir) -> Tuple[Optional[int], str]:
    """``(gap, source)`` of the purge gap a run trained with: meta.json ``blocks.gap`` (every engine run) or
    ``purge_gap`` (every run since NT-442, experiments.run_context), ``"recorded"``; else ``(None, "none")``."""
    import json

    try:
        meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
        gap = None
        if isinstance(meta, dict):
            gap = (meta.get("blocks") or {}).get("gap")
            gap = meta.get("purge_gap") if gap is None else gap
    except (OSError, ValueError, AttributeError):
        gap = None
    return (int(gap), "recorded") if gap is not None else (None, "none")


def purge_gap_note(run_dir, config) -> str:
    """NT-442: '' when the run in ``run_dir`` trained with the purge gap that today's split cuts ``config``'s folds
    with (``data.splits.purge_gap``); otherwise a sentence naming both gaps. A run that records no gap is taken to have
    trained with :func:`legacy_purge_gap`. Then the run's calibration block (and, in the ``timed`` layout, every block)
    is not the one rebuilt today, even where its out-of-sample block still lines up."""
    from neural_trade.data.splits import purge_gap

    gap, source = recorded_purge_gap(run_dir)
    if gap is None:
        gap, source = legacy_purge_gap(config), "not recorded: the gap of every run before NT-193"
    now = int(purge_gap(config))
    if gap == now:
        return ""
    return (f"the run trained with a purge gap of {gap} bars ({source}); today's split cuts its fold with {now} bars "
            "(NT-193 widened the gap of configurations whose longest past-delta lag reaches beyond LOOKBACK), so its "
            "blocks are not the ones rebuilt today")


def direction_auc(score, y) -> Tuple[float, int, int]:
    """(AUC of ``score`` for ``y > 0`` against ``y < 0``, n up, n down); zero moves and non-finite values are
    left out; NaN when one side is empty. Ties get the mid rank."""
    from scipy.stats import rankdata

    score, y = np.asarray(score, float).reshape(-1), np.asarray(y, float).reshape(-1)
    keep = np.isfinite(score) & np.isfinite(y) & (y != 0)
    up = y[keep] > 0
    n1, n2 = int(up.sum()), int((~up).sum())
    if not n1 or not n2:
        return float("nan"), n1, n2
    ranks = rankdata(score[keep])
    return float((ranks[up].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n2)), n1, n2


def check_future_information(frame: "PredictionFrame", *, run: Optional[str] = None,
                             margin: float = FUTURE_INFO_AUC_MARGIN, z: float = FUTURE_INFO_Z) -> Dict[str, Any]:
    """Raise :class:`FutureInformationError` when a head ranks the realised moves better than an honest
    forecast can (see FUTURE_INFO_AUC_MARGIN): per horizon, the direction AUC of the raw P(up), the calibrated
    P(up) and the served delta must lie within 0.5 +- max(``margin``, ``z`` null standard errors on the
    effective samples, n_eff = N // horizon bars, D-012). Returns ``{horizon: {head: (auc, bound)}}``."""
    out: Dict[str, Any] = {}
    hits = []
    steps = tuple(int(s) for s in frame.horizon_steps)
    for i, h in enumerate(frame.horizons):
        step = max(1, steps[i] if i < len(steps) else 1)
        heads = {"P(up)": frame.direction_prob[h], "delta": frame.delta[h]}
        if frame.direction_prob_calibrated is not None and h in frame.direction_prob_calibrated:
            heads["calibrated P(up)"] = frame.direction_prob_calibrated[h]
        out[h] = {}
        for name, score in heads.items():
            auc, n1, n2 = direction_auc(score, frame.y[:, i])
            if not np.isfinite(auc):
                continue
            n_eff = max(2, (n1 + n2) // step)
            e1 = max(1.0, n_eff * n1 / (n1 + n2))
            e2 = max(1.0, n_eff - e1)
            se0 = float(np.sqrt((e1 + e2 + 1.0) / (12.0 * e1 * e2)))      # Hanley-McNeil's null SE at AUC 0.5
            bound = max(float(margin), float(z) * se0)
            out[h][name] = (auc, bound)
            if abs(auc - 0.5) > bound:
                hits.append(f"{h} {name} AUC {auc:.4f} (n_eff {n_eff}, allowed 0.5 +- {bound:.3f})")
    if hits:
        who = f"run {run}" if run else "the run"
        raise FutureInformationError(
            f"{who}: a forecast ranks the realised moves better than any honest forecast can, so it has seen the "
            f"outcome (a misaligned or leaked target): " + "; ".join(hits))
    return out
