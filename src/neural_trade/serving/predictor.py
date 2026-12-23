"""Predictor: raw bars in, per-horizon forecasts out (plan section B5).

    p = Predictor.from_artifacts("runs/<id>/artifacts")
    p.predict_last(close_series_or_df)   # the newest window -> one Prediction
    p.predict(windows)                   # raw input windows -> PredictionBatch:
                                         #   [N, LOOKBACK] close windows (INPUT_SERIES=['close'])
                                         #   [N, LOOKBACK, C] OHLCV windows otherwise (NT-047)
    p.predict_frame(ohlcv_dataframe)     # every complete window of a raw frame -> DataFrame

For each horizon: the forecast price change in dollars, P(up) from the direction head (raw and
temperature-calibrated), the predicted sigma in dollars, the Gaussian readout P(up | move
leaves the deadband), and the conformal interval for the price change. A bundle trained with the
unsigned head (NT-320, ``Config.UNSIGNED_TARGETS``) also gives, per horizon and event, the head's
probability that the move is big in either direction (``unsigned_prob``; columns
``<h>_unsigned_<event>``), uncalibrated.

The sigma, the variance and the Gaussian readout are the SERVED variance's: the calibration pipeline's
``variance_calibration`` (Config.VARIANCE_CALIBRATION, NT-438) when it is not 'none' (the raw head stays in
``PredictionBatch.variance_raw``). A bundle whose pipeline uses the HAR reference (``VARIANCE_CALIBRATION`` or
``CONFORMAL_SCALE`` 'har') reads the 1,440 bars before each decision bar and the bar's hour, which a window does not
carry: the frame paths (``predict_frame``, ``predict_windows_frame``, ``predict_last`` on a DataFrame) build that
context from the frame and serve only the windows that have the history; ``predict`` takes it as ``har_context=``
and refuses by name without it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from neural_trade.core.horizons import REFERENCE_HORIZONS, keys_of
from neural_trade.core.unsigned import events_of
from neural_trade.metrics.direction_labels import gaussian_up_prob_given_move_np
from neural_trade.serving.postprocess import heads_to_predictions
from neural_trade.training.artifacts import ArtifactBundle
from neural_trade.training.unsigned import split_model_outputs

logger = logging.getLogger(__name__)

#: The reference three keys (old importers); a batch carries its own keys (NT-042).
HORIZONS = REFERENCE_HORIZONS


@dataclass(kw_only=True)
class PredictionBatch:
    """Arrays per horizon (h0 .. h{H-1}, the bundle's horizons), each of length N (one entry per
    input window).

    Built by keyword only: branches that each append a field (NT-320's ``unsigned_prob``, NT-438's
    ``variance_raw``) can then never put one array under the other's name after a merge."""

    delta: Dict[str, np.ndarray]
    direction_prob: Dict[str, np.ndarray]
    direction_prob_calibrated: Dict[str, np.ndarray]
    sigma: Dict[str, np.ndarray]
    variance_scaled: Dict[str, np.ndarray]
    gauss_up_prob: Dict[str, np.ndarray]
    interval: Dict[str, tuple]
    last_close: np.ndarray
    horizon_steps: tuple
    # the raw price heads before the calibration's delta shrink (D-051, NT-119); None on legacy batches
    delta_raw: Optional[Dict[str, np.ndarray]] = None
    # {h: "ok" | "none"} from the calibration pipeline (D-066: "none" = the temperature fit ended at a bound);
    # None when no calibration was applied
    direction_signal: Optional[Dict[str, str]] = None
    # NT-320: {h: {event: P(the event)}} from the unsigned head (sigmoid of its logits, uncalibrated); None without it
    unsigned_prob: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    # NT-438: the variance head before the served variance replaced it, and the mode that replaced it
    # ("scale" | "har"); None when the served variance is the head's own
    variance_raw: Optional[Dict[str, np.ndarray]] = None
    variance_calibration: Optional[str] = None

    def as_predictions_dict(self) -> dict:
        """The TrainResult.predictions layout, for evaluation and calibration code: the served delta and variance
        of a calibrated batch, the raw heads of ``predict(..., calibrated=False)`` (to refit a pipeline)."""
        return {"delta": self.delta, "direction_prob": self.direction_prob, "variance": self.variance_scaled}

    def to_prediction_frame(self, pred_scale: float, pred_mean: float = 0.0, y=None, split: str = "live"):
        """An evaluation.PredictionFrame (``y`` = realised deltas, NaN when unknown) for strategies."""
        from neural_trade.evaluation.frame import PredictionFrame

        n = len(self.last_close)
        y = np.full((n, len(self.horizons)), np.nan) if y is None else np.asarray(y, float)
        frame = PredictionFrame(y, self.last_close, self.delta, self.direction_prob, self.variance_scaled,
                                pred_scale, pred_mean, tuple(self.horizon_steps), split,
                                self.direction_prob_calibrated, self.interval)
        # D-051: strategies read the coherence flags from the raw heads, the same meta key
        # PredictionFrame.from_result sets on the training/evaluation path
        if self.delta_raw is not None:
            frame.meta["delta_raw"] = {h: np.asarray(self.delta_raw[h], float).reshape(-1)[:n] for h in self.delta_raw}
        if self.direction_signal:
            frame.meta["direction_signal"] = dict(self.direction_signal)
        if self.variance_raw is not None:
            # NT-438: the same meta keys PredictionFrame.from_result sets for a served variance
            frame.meta["variance_raw"] = {h: np.asarray(self.variance_raw[h], float).reshape(-1)
                                          for h in self.variance_raw}
            frame.meta["variance_calibration"] = str(self.variance_calibration)
        return frame

    @property
    def horizons(self) -> tuple:
        """This batch's horizon keys (h0 .. h{H-1})."""
        return keys_of(self.delta)

    def to_frame(self, index=None) -> pd.DataFrame:
        cols = {"last_close": self.last_close}
        for h, _steps in zip(self.horizons, self.horizon_steps):
            cols[f"{h}_delta"] = self.delta[h]
            cols[f"{h}_price"] = self.last_close + self.delta[h]
            cols[f"{h}_p_up"] = self.direction_prob[h]
            cols[f"{h}_p_up_calibrated"] = self.direction_prob_calibrated[h]
            cols[f"{h}_gauss_p_up"] = self.gauss_up_prob[h]
            cols[f"{h}_sigma"] = self.sigma[h]
            lo, hi = self.interval[h]
            cols[f"{h}_lo90"] = self.last_close + lo
            cols[f"{h}_hi90"] = self.last_close + hi
            if self.direction_signal:
                # D-066 / NT-204: "none" = no usable direction signal; the calibrated P(up) above is flat
                cols[f"{h}_direction_signal"] = self.direction_signal.get(h, "ok")
            for event, prob in ((self.unsigned_prob or {}).get(h) or {}).items():   # NT-320
                cols[f"{h}_unsigned_{event}"] = prob
        return pd.DataFrame(cols, index=index)


def _unsigned_prob(logits, keys, events) -> Optional[Dict[str, Dict[str, np.ndarray]]]:
    """``{h: {event: sigmoid(logit)}}`` of the unsigned head's ``[N, H, E]`` logits (NT-320); None without them."""
    if logits is None:
        return None
    z = np.asarray(logits, dtype=np.float64)
    with np.errstate(over="ignore"):
        p = 1.0 / (1.0 + np.exp(-z))
    return {h: {e: p[:, i, j] for j, e in enumerate(events)} for i, h in enumerate(keys)}


def _tail_batch(b: PredictionBatch) -> PredictionBatch:
    """The last window's PredictionBatch (predict_last on a DataFrame)."""
    def take(d):
        return {h: v[-1:] for h, v in d.items()}

    iv = {h: (lo[-1:], hi[-1:]) for h, (lo, hi) in b.interval.items()}
    return PredictionBatch(delta=take(b.delta), direction_prob=take(b.direction_prob),
                           direction_prob_calibrated=take(b.direction_prob_calibrated), sigma=take(b.sigma),
                           variance_scaled=take(b.variance_scaled), gauss_up_prob=take(b.gauss_up_prob),
                           interval=iv, last_close=b.last_close[-1:], horizon_steps=b.horizon_steps,
                           delta_raw=None if b.delta_raw is None else take(b.delta_raw),
                           direction_signal=b.direction_signal,
                           unsigned_prob=(None if b.unsigned_prob is None
                                          else {h: take(d) for h, d in b.unsigned_prob.items()}),
                           variance_raw=None if b.variance_raw is None else take(b.variance_raw),
                           variance_calibration=b.variance_calibration)


class Predictor:
    def __init__(self, bundle: ArtifactBundle, model=None):
        self.bundle = bundle
        self.config = bundle.config
        self.model = model if model is not None else bundle.build_model()

    @classmethod
    def from_artifacts(cls, directory) -> "Predictor":
        return cls(ArtifactBundle.load(directory))

    # ------------------------------------------------------------------ the HAR reference (NT-438)
    @property
    def needs_history(self) -> bool:
        """True when the bundle's calibration serves the HAR reference (``VARIANCE_CALIBRATION`` or
        ``CONFORMAL_SCALE`` 'har'): a forecast then reads the 1,440 bars before its decision bar and the bar's hour,
        so it is served from a frame (or ``predict(..., har_context=)``), never from bare windows."""
        pipe = self.bundle.calibration_pipeline
        return pipe is not None and bool(getattr(pipe, "uses_har", False))

    def _har_rows(self, df: pd.DataFrame, rows: np.ndarray):
        """``(keep mask, HAR context of the kept rows)`` for the decision bars ``rows`` of the preprocessed frame:
        only bars with the HAR's full history are served (the rest are dropped and counted in the log, as the
        first bars without a full window are); none left is refused by name."""
        from neural_trade.calibration.har import HISTORY_BARS, HarError, har_context

        pipe = self.bundle.calibration_pipeline
        setting = pipe._har_setting()
        keep = np.asarray(rows) >= HISTORY_BARS
        if not keep.any():
            raise HarError(f"{setting}: the HAR forecast reads the {HISTORY_BARS} bars before each decision bar, and "
                           f"this frame of {len(df)} bars has no window with that history (the newest decision bar "
                           f"is bar {int(rows[-1]) if len(rows) else -1}); pass at least {HISTORY_BARS + 1} bars")
        if not keep.all():
            logger.warning("%s: %d of %d windows have fewer than %d bars before their decision bar and are not "
                           "served (the HAR reads them); the first served decision bar is %d", setting,
                           int((~keep).sum()), len(keep), HISTORY_BARS, int(np.asarray(rows)[keep][0]))
        return keep, har_context(df, np.asarray(rows)[keep])

    # ------------------------------------------------------------------ core
    def predict(self, windows, last_close: Optional[np.ndarray] = None, alpha: float = 0.1,
                batch_size: Optional[int] = None, calibrated: bool = True, *,
                har_context: Optional[Dict[str, np.ndarray]] = None) -> PredictionBatch:
        """Forecast from raw input windows: ``[N, LOOKBACK]`` close windows when the bundle's
        ``Config.INPUT_SERIES`` is close-only, otherwise ``[N, LOOKBACK, len(INPUT_SERIES)]``
        raw OHLCV windows (NT-047; one window may drop its leading batch axis). Each window
        ends at the decision bar; the default ``last_close`` is the close channel's last bar.

        ``calibrated=False`` returns the raw heads (no temperature, delta shrinkage, variance calibration or
        intervals), e.g. to refit the calibration pipeline.

        ``har_context`` (NT-438): ``calibration.har.har_context(df, decision_bars)`` of the same windows' decision
        bars, required when the bundle serves the HAR reference (:attr:`needs_history`); the calibration refuses
        by name without it or with fewer than 1,440 bars before a decision bar."""
        import tensorflow as tf

        series = tuple(getattr(self.config, "INPUT_SERIES", None) or ["close"])
        X = np.asarray(windows, dtype="float32")
        want_rank = 2 if len(series) == 1 else 3
        if X.ndim == want_rank - 1:
            X = X[None, ...]
        # NT-306: a VARIANCE_CONTEXT bundle reads its 7 raw context channels after the series channels
        # (data.windowing.make_inference_input_windows builds them; predict_frame does it for you)
        n_ctx = int(getattr(self.config, "variance_context_size", lambda: 0)())
        expect = (self.config.LOOKBACK,) if len(series) == 1 else (self.config.LOOKBACK, len(series) + n_ctx)
        if X.ndim != want_rank or X.shape[1:] != expect:
            raise ValueError(f"windows must be [N, {', '.join(str(d) for d in expect)}] for "
                             f"INPUT_SERIES {list(series)}"
                             + (f" + {n_ctx} variance-context channels (VARIANCE_CONTEXT: build the windows "
                                "with data.windowing.make_inference_input_windows, or call predict_frame)"
                                if n_ctx else "") + f", got {X.shape}")
        X_close = X if X.ndim == 2 else np.ascontiguousarray(X[..., series.index("close")])
        lc = np.asarray(X_close[:, -1] if last_close is None else last_close,
                        dtype="float32").reshape(-1)
        Xn = self.bundle.normalizer.transform(X, lc)
        # the Grappler arithmetic rewrite the bundle was trained and evaluated with (NT-047)
        from neural_trade.utils.seeding import set_arithmetic_rewrite

        set_arithmetic_rewrite(self.config)
        # Same batch size as training by default: GEMM tiling differs by batch shape, and matching it
        # makes served predictions bit-identical to the ones training reported.
        bs = int(batch_size or self.config.BATCH_SIZE)
        heads = self.model.predict(tf.data.Dataset.from_tensor_slices(Xn).batch(bs), verbose=0)
        heads, unsigned_logits = split_model_outputs(self.model, heads)   # NT-320: the head found by its name
        preds = heads_to_predictions(heads, len(Xn), self.bundle.pred_scale, self.bundle.pred_mean, self.config)

        keys = keys_of(preds["delta"])
        raw_delta = {h: preds["delta"][h] for h in keys}
        prob_cal = {h: preds["direction_prob"][h] for h in keys}
        intervals = {h: (np.full(len(Xn), np.nan), np.full(len(Xn), np.nan)) for h in keys}
        signal = None
        variance_raw, variance_mode = None, None
        pipe = self.bundle.calibration_pipeline
        if calibrated and pipe is not None:
            # conformal realized vol reads raw CLOSE windows in every input mode; the HAR its context (NT-438)
            har_kw = {"har_context": har_context, "last_close": lc} if self.needs_history else {}
            cal = pipe.apply(preds, alpha=alpha, windows=X_close, **har_kw)
            prob_cal, intervals = cal["direction_prob"], cal["intervals"]
            signal = pipe.direction_signal()
            preds = dict(preds, delta=cal["delta"])  # delta shrinkage (identity when not fitted)
            mode = str(getattr(pipe, "variance_calibration", "none") or "none")
            if mode != "none":
                # NT-438: the served variance replaces the head in sigma, the readout and the batch
                variance_raw, variance_mode = preds["variance"], mode
                preds = dict(preds, variance=cal["variance"])
        sigma = {h: np.sqrt(preds["variance"][h]) * self.bundle.pred_scale for h in keys}
        gauss = {h: gaussian_up_prob_given_move_np(preds["delta"][h], preds["variance"][h], lc,
                                                   self.config.DIR_DEADBAND_BPS, self.bundle.pred_scale)
                 for h in keys}
        return PredictionBatch(delta=preds["delta"], direction_prob=preds["direction_prob"],
                               direction_prob_calibrated=prob_cal, sigma=sigma, variance_scaled=preds["variance"],
                               gauss_up_prob=gauss, interval=intervals, last_close=lc,
                               horizon_steps=tuple(self.config.HORIZON_STEPS), delta_raw=raw_delta,
                               direction_signal=signal,
                               unsigned_prob=_unsigned_prob(unsigned_logits, keys, events_of(self.config)),
                               variance_raw=variance_raw, variance_calibration=variance_mode)

    def predict_last(self, close, alpha: float = 0.1) -> Dict[str, dict]:
        """Forecast from the newest complete window; one dict per horizon.

        ``close`` is the raw close series (close-only bundles), or - with a multi-series
        ``Config.INPUT_SERIES`` (NT-047) - a raw OHLCV DataFrame, from which the newest
        window over every configured series is taken (a bare close series cannot fill an
        OHLCV window)."""
        if isinstance(close, pd.DataFrame):
            batch, _df, _anchors = self.predict_windows_frame(close, alpha=alpha)
            batch = _tail_batch(batch)
        else:
            if len(self.config.input_series()) > 1:
                raise ValueError("this bundle's INPUT_SERIES needs OHLCV input: pass the raw "
                                 "OHLCV DataFrame to predict_last (or use predict_frame)")
            if self.needs_history:
                from neural_trade.calibration.har import HISTORY_BARS, HarError

                raise HarError(f"{self.bundle.calibration_pipeline._har_setting()}: the HAR forecast reads the "
                               f"{HISTORY_BARS} bars before the decision bar and the bar's hour, which a bare close "
                               f"series does not carry: pass the raw bar DataFrame (with its timestamp) to "
                               f"predict_last")
            close = np.asarray(close, dtype="float32").reshape(-1)
            batch = self.predict(close[-self.config.LOOKBACK:][None, :], alpha=alpha)
        row = batch.to_frame().iloc[0]
        # "direction_signal" (D-066, NT-204): "ok" | "none" (no usable direction signal: the calibrated P(up)
        # is flat) | "n/a" when no calibration pipeline was applied
        sig = batch.direction_signal
        return {h: {k.split("_", 1)[1]: float(v) for k, v in row.items()
                    if k.startswith(h + "_") and not k.endswith("_direction_signal")} | {
            "horizon_bars": int(steps), "last_close": float(batch.last_close[0]),
            "direction_signal": str(sig.get(h, "ok")) if sig else "n/a"}
            for h, steps in zip(batch.horizons, batch.horizon_steps)}

    def predict_windows_frame(self, frame: pd.DataFrame, alpha: float = 0.1, batch_size: Optional[int] = None):
        """``(PredictionBatch, preprocessed df, anchor rows)`` for every complete window of a raw frame;
        anchor row i of the df is the last bar of window i (for Bars.from_frame). A bundle that serves the HAR
        reference (:attr:`needs_history`) serves only the windows with 1,440 bars before their decision bar, and the
        rows returned are those windows' (NT-438)."""
        from neural_trade.data.loaders import validate_ohlcv_frame
        from neural_trade.data.windowing import first_anchor, make_inference_input_windows
        from neural_trade.registries.preprocessors import run_preprocessors

        df = validate_ohlcv_frame(run_preprocessors(frame.copy(), self.config),
                                  bar_minutes=self.config.RESAMPLE_MINUTES)
        X, lc, _ = make_inference_input_windows(self.config, df)
        start = first_anchor(self.config.LOOKBACK, self.config.EXTENDED_TREND_PERIODS)
        rows = np.arange(start - 1, len(df))
        if not self.needs_history:
            return self.predict(X, lc, alpha=alpha, batch_size=batch_size), df, rows
        if len(X) != len(rows):
            raise RuntimeError(f"NT-438: {len(X)} windows for {len(rows)} decision bars (a windowing change?)")
        keep, ctx = self._har_rows(df, rows)
        return (self.predict(X[keep], np.asarray(lc)[keep], alpha=alpha, batch_size=batch_size, har_context=ctx),
                df, rows[keep])

    def predict_frame(self, frame: pd.DataFrame, alpha: float = 0.1, batch_size: Optional[int] = None) -> pd.DataFrame:
        """Preprocess a raw OHLCV frame (Config.PREPROCESSORS) and forecast every complete window (with the HAR's
        history, for a bundle that serves it: :meth:`predict_windows_frame`).

        ``batch_size``: None = the training batch (bit-identical to training); larger (e.g. 4096)
        is much faster on a GPU for bulk scoring and differs only at float32 round-off."""
        batch, df, rows = self.predict_windows_frame(frame, alpha=alpha, batch_size=batch_size)
        index = pd.DatetimeIndex(df["timestamp"].iloc[rows].to_numpy(), name="timestamp")
        return batch.to_frame(index=index)
