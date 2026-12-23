"""Unified CalibrationPipeline — one-stop calibration interface.

Quick start (notebook)
-----------------------
::

    from neural_trade.calibration import CalibrationPipeline

    # After training:
    pipeline = CalibrationPipeline()
    pipeline.fit(result)               # result = TrainResult from train_and_evaluate()
    pipeline.summary()

    # Apply to any predictions dict:
    cal = pipeline.apply(result.predictions)
    # cal['direction_prob']['h1']  — temperature-scaled P(UP)
    # cal['delta']['h1']           — the served delta (beta x raw with DELTA_SHRINKAGE, else unchanged)
    # cal['variance']['h1']        — the served variance (VARIANCE_CALIBRATION: unchanged with 'none')
    # cal['intervals']['h1']       — (lo, hi) conformal price-delta bounds (90% coverage)

The served variance (``variance_calibration``, Config.VARIANCE_CALIBRATION, NT-438), fit on the calibration block:

* ``"none"`` (default): the network's variance head, unchanged;
* ``"scale"``: k_h^2 x the head, one k_h per horizon minimising the mean Gaussian CRPS of N(served delta,
  (k_h sigma_h)^2) at the realised change on the calibration block: the CRPS the evaluation report scores the
  network's variance by (around the served delta);
* ``"har"``: the HAR reference of :mod:`neural_trade.calibration.har`, fitted on the calibration block exactly as
  the report's ``har`` baseline (OLS, then k by CRPS at mean 0), so on the same bars the served variance IS the
  report's ``har`` forecast. It reads 1,440 bars before each decision bar and the bar's hour, which a window does
  not carry: ``fit_from_arrays`` and ``apply`` take ``har_context=`` (``calibration.har.har_context``) and
  ``last_close=``, and refuse by name without them or with too little history.

``conformal_scale="har"`` (Config.CONFORMAL_SCALE, NT-319 (1)) scales the intervals by the same HAR sigma.
Everything downstream reads ``cal['variance']``: the evaluation frame, the stored predictions, the strategies,
the ``sigma`` interval scale, the bundle's ``var_scale`` and ``Predictor``.

    # Save / reload:
    pipeline.save("calibration/")
    pipeline = CalibrationPipeline.load("calibration/")

    # Live trading — after each closed trade:
    pipeline.update_online(raw_prob_at_entry, realized_label, horizon='h1')
    p_cal = pipeline.calibrate_online(current_raw_prob, horizon='h1')
"""

from __future__ import annotations

import logging

import json
import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from neural_trade.core.horizons import REFERENCE_HORIZONS, keys_of
from neural_trade.calibration.temperature_scaling import TemperatureScaler
from neural_trade.calibration.conformal import SCALE_MODES, ConformalRegressor, interval_scale
from neural_trade.calibration.har import (HarError, HarReference, at_scale_bound, fit_crps_scale, require_fit_block,
                                          require_full_history)
from neural_trade.calibration.online_calibrator import OnlineTemperatureCalibrator

try:
    from neural_trade.metrics.direction_labels import direction_labels_np as _compute_direction_labels_np
except Exception:  # fallback if metrics_utils not on path in some test contexts
    _compute_direction_labels_np = None

logger = logging.getLogger(__name__)

#: The reference three keys (old importers). A pipeline keeps its own ``horizons`` (NT-042).
HORIZONS = REFERENCE_HORIZONS
_DEFAULT_DIR = "calibration"
#: The served-variance modes (Config.VARIANCE_CALIBRATION, NT-438).
VARIANCE_MODES = ("none", "scale", "har")
#: The keys a served HAR's context must carry (calibration.har.har_context).
_HAR_CONTEXT_KEYS = ("rv15", "rv60", "rv240", "rv1440", "hour", "decision_bar")


# ---------------------------------------------------------------------------
# Internal helper — mirrors exact label construction used during training
# ---------------------------------------------------------------------------

def _direction_labels(
    y_true_delta_raw: np.ndarray,
    last_close: np.ndarray,
    deadband_bps: float = 0.0,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Convert raw price-delta matrix to per-horizon (labels, mask) pairs.

    Delegates to the single shared rule (neural_trade.metrics.direction_labels); the
    inline fallback copy was removed.
    """
    if _compute_direction_labels_np is None:  # pragma: no cover - package always importable
        raise ImportError("neural_trade.metrics.direction_labels is required")
    return _compute_direction_labels_np(y_true_delta_raw, last_close, deadband_bps)


# ---------------------------------------------------------------------------
# CalibrationPipeline
# ---------------------------------------------------------------------------

class CalibrationPipeline:
    """Unified post-hoc calibration for the neural_trade direction and price heads.

    Wraps three independent calibrators:

    * **TemperatureScaler** — per-horizon temperature scaling for direction sigmoid heads
    * **ConformalRegressor** (one per horizon) — distribution-free price-delta prediction intervals
    * **OnlineTemperatureCalibrator** — adaptive online temperature for live trading

    All methods accept / return the ``predictions_dict`` format produced by
    ``train_and_evaluate``:
    ``{'delta': {'h0':…,'h1':…,'h2':…}, 'direction_prob': {…}, 'variance': {…}}``

    The horizons (``self.horizons``) are the reference three until a fit or a load reads the
    run's own keys (h0 .. h{N-1}; NT-042).
    """

    def __init__(self, conformal_scale: str = "none", shrink_delta: bool = False, *,
                 variance_calibration: str = "none") -> None:
        if conformal_scale not in SCALE_MODES:
            raise ValueError(f"conformal_scale must be one of {SCALE_MODES}, got {conformal_scale!r}")
        if variance_calibration not in VARIANCE_MODES:
            raise ValueError(f"variance_calibration (Config.VARIANCE_CALIBRATION) must be one of {VARIANCE_MODES}, "
                             f"got {variance_calibration!r}")
        # Per-sample interval scale (see calibration.conformal.interval_scale); "realized_vol"
        # needs the raw input windows at fit and apply time, "har" the HAR context and the last closes.
        self.conformal_scale = conformal_scale
        # The served variance (NT-438, the module docstring): "none" serves the head; "scale" k_h^2 x the head
        # (``variance_scale``); "har" the HAR reference (``har``, also the "har" interval scale's).
        self.variance_calibration = variance_calibration
        self.variance_scale: Dict[str, float] = {}
        self.har: Optional[HarReference] = None
        # Delta shrinkage (Config.DELTA_SHRINKAGE): served delta = beta_h * raw delta with
        # beta_h = clip(E[y d] / E[d^2], 0, 1) fit on the calibration block - the least-squares
        # scale of the price head. A head that is noise gets beta ~ 0 (served delta ~ 0) instead
        # of extrapolating an overfit function; a head with signal keeps it.
        self.shrink_delta = bool(shrink_delta)
        self.horizons: Tuple[str, ...] = tuple(HORIZONS)
        self.delta_scale: Dict[str, float] = {h: 1.0 for h in self.horizons}
        self.pred_scale: Optional[float] = None
        self.horizon_steps: Tuple[int, ...] = (10, 15, 20)
        self.temperature_scaler = TemperatureScaler()
        self.conformal: Dict[str, ConformalRegressor] = {
            h: ConformalRegressor() for h in self.horizons
        }
        self.online: Optional[OnlineTemperatureCalibrator] = None
        self._fitted = False

    def _set_horizons(self, keys) -> None:
        """Size the per-horizon state for ``keys`` (h0 .. h{N-1}); a no-op for the same keys."""
        keys = tuple(keys)
        if keys == self.horizons:
            return
        self.horizons = keys
        self.delta_scale = {h: float(self.delta_scale.get(h, 1.0)) for h in keys}
        self.conformal = {h: self.conformal.get(h) or ConformalRegressor() for h in keys}

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(
        self,
        result,
        *,
        split: str = "cal",
        deadband_bps: Optional[float] = None,
        conformal_alpha: float = 0.1,
    ) -> "CalibrationPipeline":
        """Fit all calibrators from a ``TrainResult`` object.

        ``split`` must be ``"cal"``: the dedicated calibration block that ``train_and_evaluate``
        carves out between train and test (``result.predictions_cal`` / ``y_cal`` /
        ``last_close_cal``). Fitting on ``"test"`` is refused - split conformal's finite-sample
        guarantee needs calibration and evaluation samples to be disjoint, and the temperatures
        would otherwise be tuned on the very data used to report performance.
        """
        if split == "test":
            raise ValueError(
                "CalibrationPipeline.fit(split='test') is refused: calibration must be fit on the "
                "calibration block (split='cal'), never on the data used to report metrics."
            )
        if split != "cal":
            raise ValueError(f"unknown split {split!r}; expected 'cal'")
        preds = getattr(result, "predictions_cal", None)
        y_cal = getattr(result, "y_cal", None)
        lc_cal = getattr(result, "last_close_cal", None)
        if preds is None or y_cal is None or lc_cal is None:
            raise ValueError(
                "TrainResult carries no calibration split (predictions_cal / y_cal / last_close_cal). "
                "Re-run train_and_evaluate(fit_calibration=True)."
            )
        if deadband_bps is None:
            deadband_bps = float(getattr(result.config, "DIR_DEADBAND_BPS", 0.0))

        return self.fit_from_arrays(
            predictions_dict=preds,
            y_true_delta_raw=np.asarray(y_cal, dtype=float),
            last_close=np.asarray(lc_cal, dtype=float),
            deadband_bps=deadband_bps,
            conformal_alpha=conformal_alpha,
            windows=getattr(result, "windows_cal", None),
            pred_scale=float(result.target_scaler.scale_[0]),
            horizon_steps=tuple(getattr(result.config, "HORIZON_STEPS", self.horizon_steps)),
            har_context=getattr(result, "har_context_cal", None),
        )

    def fit_from_arrays(
        self,
        predictions_dict: Dict,
        y_true_delta_raw: np.ndarray,
        last_close: np.ndarray,
        deadband_bps: float = 0.0,
        conformal_alpha: float = 0.1,
        windows: Optional[np.ndarray] = None,
        pred_scale: Optional[float] = None,
        horizon_steps: Optional[Sequence[int]] = None,
        *,
        har_context: Optional[Dict[str, np.ndarray]] = None,
    ) -> "CalibrationPipeline":
        """Fit from raw arrays when a TrainResult is not available.

        Parameters
        ----------
        predictions_dict  : ``result.predictions`` format
        y_true_delta_raw  : array [N, H] of realized price deltas (raw / inverse-scaled units), one
                            column per horizon of ``predictions_dict``
        last_close        : array [N] of last close prices
        deadband_bps      : deadband used during training (match Config.DIR_DEADBAND_BPS)
        conformal_alpha   : miscoverage level for coverage reporting
        windows           : RAW input windows [N, LOOKBACK] (conformal_scale="realized_vol")
        pred_scale        : target-scaler scale (conformal_scale="sigma"; variance_calibration "scale" and "har")
        horizon_steps     : bars per horizon (conformal_scale="realized_vol"; the HAR's targets)
        har_context       : the HAR context of the same bars, with the targets
                            (``calibration.har.har_context(df, decision_bars, horizon_steps)``): required when
                            variance_calibration or conformal_scale is "har"
        """
        if pred_scale is not None:
            self.pred_scale = float(pred_scale)
        if horizon_steps is not None:
            self.horizon_steps = tuple(int(k) for k in horizon_steps)
        y = np.asarray(y_true_delta_raw, dtype=float)
        N = len(y)
        logger.info(f"CalibrationPipeline: fitting on {N} samples")

        self._set_horizons(keys_of(predictions_dict.get("direction_prob")))
        if self.uses_har:
            # before anything is fitted: a block the HAR cannot be served on is refused, not half-calibrated
            self._fit_har(har_context, y, last_close, N)
        labels_map = _direction_labels(y, last_close, deadband_bps)

        # ------------------------------------------------------------------
        # 1. Temperature scaling — fit on deadband-filtered samples
        # ------------------------------------------------------------------
        logger.info("\n[1/2] Temperature scaling (direction heads)...")
        pairs = []
        for h in self.horizons:
            lab, mask = labels_map[h]
            p = np.asarray(predictions_dict["direction_prob"][h], dtype=float)
            # Apply mask — fit only where |return| > deadband
            pairs += [p[mask], lab[mask]]
        self.temperature_scaler.fit(*pairs)

        # ------------------------------------------------------------------
        # 2. Conformal regressors — fit on all samples (no deadband filter)
        # ------------------------------------------------------------------
        if self.shrink_delta:
            for i, h in enumerate(self.horizons[:y.shape[1]]):
                d = np.asarray(predictions_dict["delta"][h], dtype=float)
                dd = float(np.dot(d, d))
                self.delta_scale[h] = float(np.clip(np.dot(y[:, i], d) / dd, 0.0, 1.0)) if dd > 0 else 0.0
            logger.info("Delta shrinkage (least-squares scale of the price heads on this block): "
                        + ", ".join(f"{h} {b:.3f}" for h, b in self.delta_scale.items()))

        # The served variance (VARIANCE_CALIBRATION, NT-438), before the intervals: the "sigma" scale reads it.
        if self.variance_calibration == "scale":
            self._fit_variance_scale(predictions_dict, y)
        har_sigma = self.har.sigma(har_context, last_close) if self.uses_har else None
        variance = (predictions_dict.get("variance") if self.variance_calibration == "none"
                    else self._served_variance(predictions_dict, har_sigma))

        logger.info(f"\n[2/2] Conformal regressors (price delta intervals, scale={self.conformal_scale})...")
        scales = self._scales(variance, windows, N, har_sigma=har_sigma)
        for i, h in enumerate(self.horizons):
            if i >= y.shape[1]:
                break
            y_true_h = y[:, i]
            y_pred_h = self.delta_scale[h] * np.asarray(predictions_dict["delta"][h], dtype=float)
            u = scales[h] if scales is not None else None
            self.conformal[h].fit(y_true_h, y_pred_h, scale=u)
            lo, hi = self.conformal[h].predict_interval(y_pred_h, alpha=conformal_alpha, scale=u)
            cov = float(np.mean((y_true_h >= lo) & (y_true_h <= hi)))
            logger.info(f"  [{h}] coverage @ alpha={conformal_alpha:.2f}: {cov:.3f} "
                  f"(target >= {1 - conformal_alpha:.2f}),  mean half-width {np.mean(hi - lo) / 2:.2f} raw units")

        # ------------------------------------------------------------------
        # 3. Online calibrator — warm-start from offline temperatures
        # ------------------------------------------------------------------
        self.online = OnlineTemperatureCalibrator(
            temperatures=self.temperature_scaler.temperatures,
        )

        self._fitted = True
        logger.info("\nCalibrationPipeline: fitting complete.")
        return self

    # ------------------------------------------------------------------
    # Applying
    # ------------------------------------------------------------------

    def _scales(self, variance, windows, n, *, har_sigma=None):
        """Per-horizon conformal scales, or None for plain (unnormalised) conformal. ``variance``: the served
        variance (the head's own with ``variance_calibration='none'``)."""
        if self.conformal_scale == "none":
            return None
        return interval_scale(self.conformal_scale, windows=windows,
                              variance_scaled=variance, pred_scale=self.pred_scale,
                              horizon_steps=self.horizon_steps, n=n, har_sigma=har_sigma)

    # ------------------------------------------------------------------
    # The served variance (NT-438)
    # ------------------------------------------------------------------

    @property
    def uses_har(self) -> bool:
        """True when the served variance or the interval scale is the HAR reference."""
        return self.variance_calibration == "har" or self.conformal_scale == "har"

    def _har_setting(self) -> str:
        """The settings that ask for the HAR, as the refusals name them."""
        names = []
        if self.variance_calibration == "har":
            names.append("VARIANCE_CALIBRATION='har'")
        if self.conformal_scale == "har":
            names.append("CONFORMAL_SCALE='har'")
        return " and ".join(names) or "the HAR reference"

    def _checked_har_context(self, ctx, n: int, *, what: str, fit: bool = False) -> Dict[str, np.ndarray]:
        """``ctx`` when it is the HAR context of ``n`` bars with their full history (and, for a fit, the targets);
        otherwise a :class:`calibration.har.HarError` naming the setting."""
        setting = self._har_setting()
        how = ("calibration.har.har_context(df, decision_bars, horizon_steps)" if fit
               else "calibration.har.har_context(df, decision_bars)")
        if ctx is None:
            raise HarError(f"{setting}: the HAR forecast reads the 1440 bars before each decision bar and the bar's "
                           f"hour, which the input windows do not carry; pass har_context={how} for {what}")
        need = list(_HAR_CONTEXT_KEYS) + ([f"frv{int(s)}" for s in self.horizon_steps] if fit else [])
        missing = [k for k in need if k not in ctx]
        if missing:
            raise HarError(f"{setting}: the HAR context of {what} lacks {missing}; build it with {how}")
        rows = {k: len(np.asarray(ctx[k]).reshape(-1)) for k in need}
        wrong = {k: v for k, v in rows.items() if v != n}
        if wrong:
            raise HarError(f"{setting}: the HAR context of {what} has {wrong} rows for {n} predictions")
        require_full_history(ctx["decision_bar"], what=what, setting=setting)
        return ctx

    def _fit_har(self, ctx, y, last_close, n: int) -> None:
        """Fit the HAR reference on the calibration block (the report's fit, :class:`calibration.har.HarReference`),
        after the checks a served HAR makes."""
        setting = self._har_setting()
        what = "the calibration block"
        ctx = self._checked_har_context(ctx, n, what=what, fit=True)
        require_fit_block(ctx, what=what, setting=setting)
        if self.variance_calibration == "har" and self.pred_scale is None:
            raise HarError(f"{setting}: the served variance needs pred_scale (the target scale of the network's "
                           f"variance units)")
        if not (y.ndim == 2 and y.shape[1] == len(self.horizons) == len(self.horizon_steps)):
            raise HarError(f"{setting}: {len(self.horizons)} horizons, {len(self.horizon_steps)} horizon steps and "
                           f"realised targets of shape {y.shape} must agree")
        self.har = HarReference().fit(ctx, y, last_close, self.horizon_steps, self.horizons)
        for h, k in self.har.k.items():
            if at_scale_bound(k):
                logger.warning("HAR reference: the CRPS scale of %s ended at a bound of its search (k = %.4g)", h, k)
        logger.info("HAR reference (%s) fitted on %d calibration bars: k %s", setting, n,
                    ", ".join(f"{h} {k:.4f}" for h, k in self.har.k.items()))

    def _fit_variance_scale(self, predictions_dict, y) -> None:
        """``variance_calibration='scale'``: per horizon, the k minimising the mean Gaussian CRPS of
        N(served delta, (k sigma)^2) at the realised change on this block (sigma = sqrt(head variance) x pred_scale):
        the CRPS the evaluation report scores the network's variance by."""
        if self.pred_scale is None:
            raise ValueError("VARIANCE_CALIBRATION='scale' needs pred_scale (the network's variance is in scaled units)")
        if not (y.ndim == 2 and y.shape[1] == len(self.horizons)):
            raise ValueError(f"VARIANCE_CALIBRATION='scale': {len(self.horizons)} horizons but realised targets of "
                             f"shape {y.shape}")
        self.variance_scale = {}
        for i, h in enumerate(self.horizons):
            mu = self.delta_scale[h] * np.asarray(predictions_dict["delta"][h], dtype=float)
            sigma = np.sqrt(np.maximum(np.asarray(predictions_dict["variance"][h], dtype=float), 0.0)) * self.pred_scale
            k = fit_crps_scale(y[:, i], mu, sigma)
            self.variance_scale[h] = float(k)
            if at_scale_bound(k):
                logger.warning("Variance scale: the CRPS scale of %s ended at a bound of its search (k = %.4g)", h, k)
        logger.info("Variance scale (VARIANCE_CALIBRATION='scale', served sigma = k x head sigma): "
                    + ", ".join(f"{h} {k:.4f}" for h, k in self.variance_scale.items()))

    def _served_variance(self, predictions_dict, har_sigma) -> Dict[str, np.ndarray]:
        """The served variance (scaled units) per horizon, given the HAR sigma of the same bars in the "har" mode."""
        if self.variance_calibration == "none":
            return {h: np.asarray(predictions_dict["variance"][h]) for h in self.horizons}
        if self.variance_calibration == "scale":
            if not self.variance_scale:
                raise RuntimeError("VARIANCE_CALIBRATION='scale': the variance scale is not fitted")
            return {h: self.variance_scale[h] ** 2 * np.asarray(predictions_dict["variance"][h], dtype=float)
                    for h in self.horizons}
        return HarReference.scaled({h: har_sigma[h] for h in self.horizons}, self.pred_scale)

    def _har_sigma(self, ctx, last_close, n: int, *, what: str = "the predicted bars") -> Dict[str, np.ndarray]:
        """The fitted HAR reference's sigma (price units) at the context's bars."""
        setting = self._har_setting()
        if self.har is None:
            raise HarError(f"{setting}: this pipeline has no fitted HAR reference (it is fitted by fit_from_arrays "
                           f"with har_context=, and a bundle stores it in calibration/pipeline_meta.json)")
        ctx = self._checked_har_context(ctx, n, what=what)
        if last_close is None:
            raise HarError(f"{setting}: the HAR sigma is in price units; pass last_close= (the decision bars' "
                           f"closes) with har_context=")
        lc = np.asarray(last_close, dtype=float).reshape(-1)
        if len(lc) != n:
            raise HarError(f"{setting}: {len(lc)} last closes for {n} predictions")
        return self.har.sigma(ctx, lc)

    def served_variance(self, predictions_dict: Dict, *, har_context=None, last_close=None) -> Dict[str, np.ndarray]:
        """The variance ``apply`` serves for ``predictions_dict`` (scaled units, per horizon), without the rest of the
        calibration: the head's own (``none``), k_h^2 x the head (``scale``) or the HAR reference (``har``, which
        needs ``har_context`` and ``last_close`` of the same bars)."""
        self._require_fitted()
        n = len(np.asarray(predictions_dict["delta"][self.horizons[0]]).reshape(-1))
        har_sigma = self._har_sigma(har_context, last_close, n) if self.variance_calibration == "har" else None
        return self._served_variance(predictions_dict, har_sigma)

    def apply(
        self,
        predictions_dict: Dict,
        alpha: float = 0.1,
        windows: Optional[np.ndarray] = None,
        *,
        har_context: Optional[Dict[str, np.ndarray]] = None,
        last_close: Optional[np.ndarray] = None,
    ) -> Dict:
        """Apply all calibrators and return a drop-in replacement predictions dict.

        The returned dict has the same structure as the input plus an
        ``'intervals'`` key:

        * ``direction_prob[h]`` — temperature-scaled P(UP), replaces raw values
        * ``delta[h]``          — the served delta (beta x raw with delta shrinkage, else unchanged)
        * ``variance[h]``       — the served variance (unchanged with ``variance_calibration='none'``)
        * ``intervals[h]``      — ``(lo, hi)`` conformal price-delta bounds

        Parameters
        ----------
        predictions_dict : raw ``result.predictions``-format dict
        alpha            : conformal miscoverage level (default 0.1 → 90% coverage)
        windows          : RAW input windows, required when conformal_scale="realized_vol"
        har_context      : the HAR context of the same bars (``calibration.har.har_context(df, decision_bars)``),
                           required when variance_calibration or conformal_scale is "har"
        last_close       : the same bars' last closes, required with ``har_context``
        """
        self._require_fitted()
        n = len(np.asarray(predictions_dict["delta"][self.horizons[0]]).reshape(-1))
        har_sigma = self._har_sigma(har_context, last_close, n) if self.uses_har else None
        variance = self._served_variance(predictions_dict, har_sigma)
        scales = self._scales(predictions_dict.get("variance") if self.variance_calibration == "none" else variance,
                              windows, n, har_sigma=har_sigma)

        cal: Dict = {
            "delta": {h: self.delta_scale[h] * np.asarray(predictions_dict["delta"][h], dtype=float)
                      for h in self.horizons},
            "variance": variance,
            "direction_prob": {},
            "intervals": {},
        }

        for h in self.horizons:
            raw_probs = np.asarray(predictions_dict["direction_prob"][h], dtype=float)
            cal["direction_prob"][h] = self.temperature_scaler.calibrate(raw_probs, horizon=h)

            y_pred = cal["delta"][h]
            cal["intervals"][h] = self.conformal[h].predict_interval(
                y_pred, alpha=alpha, scale=scales[h] if scales is not None else None)

        return cal

    def predict_intervals(
        self,
        predictions_dict: Dict,
        alpha: float = 0.1,
        windows: Optional[np.ndarray] = None,
        *,
        har_context: Optional[Dict[str, np.ndarray]] = None,
        last_close: Optional[np.ndarray] = None,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Return only conformal intervals without scaling direction probs (``har_context`` and ``last_close`` as
        in :meth:`apply`).

        Returns
        -------
        dict mapping each horizon key to ``(lo, hi)`` arrays in raw price-delta units
        """
        self._require_fitted()
        n = len(np.asarray(predictions_dict["delta"][self.horizons[0]]).reshape(-1))
        har_sigma = self._har_sigma(har_context, last_close, n) if self.uses_har else None
        variance = (predictions_dict.get("variance") if self.variance_calibration == "none"
                    else self._served_variance(predictions_dict, har_sigma))
        scales = self._scales(variance, windows, n, har_sigma=har_sigma)
        return {
            h: self.conformal[h].predict_interval(
                self.delta_scale[h] * np.asarray(predictions_dict["delta"][h], dtype=float),
                alpha=alpha, scale=scales[h] if scales is not None else None,
            )
            for h in self.horizons
        }

    # ------------------------------------------------------------------
    # Online update
    # ------------------------------------------------------------------

    def update_online(self, prob: float, label: float, horizon: str = "h1") -> None:
        """Update the online temperature after a realized trade outcome.

        Call after each closed trade with the direction probability predicted
        at entry and the realized outcome.

        Parameters
        ----------
        prob    : raw direction probability at trade entry, in (0, 1)
        label   : realized binary outcome — 1 for UP, 0 for DOWN
        horizon : 'h0', 'h1', or 'h2'
        """
        self._require_fitted()
        self.online.update(prob, label, horizon)

    def calibrate_online(self, prob: float, horizon: str = "h1") -> float:
        """Apply current online temperature to a single raw probability.

        Lightweight scalar operation — use this in the live trading loop.

        Parameters
        ----------
        prob    : raw direction probability in (0, 1)
        horizon : 'h0', 'h1', or 'h2'

        Returns
        -------
        Calibrated probability in (0, 1)
        """
        self._require_fitted()
        return self.online.calibrate(prob, horizon)

    def calibrate_online_array(self, probs: np.ndarray, horizon: str = "h1") -> np.ndarray:
        """Vectorised version of ``calibrate_online`` for a batch."""
        self._require_fitted()
        return self.online.calibrate_array(probs, horizon)

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def save(self, directory: str = _DEFAULT_DIR) -> None:
        """Save the full pipeline to *directory*.

        Files written:
        - ``temperature_params.json``  — offline temperature scalers
        - ``conformal_h0.joblib`` ... ``conformal_h{N-1}.joblib`` (one per horizon)
        - ``online_calibrator.json``   — online temperatures + state
        - ``pipeline_meta.json``       — fitted flag, the interval scale, the delta shrinkage and, when a variance
                                         calibration or the HAR is used (NT-438), ``variance_calibration``,
                                         ``variance_scale`` and the HAR reference's coefficients
        """
        os.makedirs(directory, exist_ok=True)
        self.temperature_scaler.save(os.path.join(directory, "temperature_params.json"))
        for h in self.horizons:
            self.conformal[h].save(os.path.join(directory, f"conformal_{h}.joblib"))
        if self.online is not None:
            self.online.save(os.path.join(directory, "online_calibrator.json"))
        meta = {"fitted": self._fitted, "conformal_scale": self.conformal_scale,
                "pred_scale": self.pred_scale, "horizon_steps": list(self.horizon_steps),
                "shrink_delta": self.shrink_delta, "delta_scale": self.delta_scale,
                "temperature_at_bound": self.temperature_scaler.at_bound(),
                "direction_signal": self.direction_signal()}
        if self.variance_calibration != "none" or self.har is not None:
            # NT-438: written only when used, so a 'none' bundle's file is byte-for-byte what it was
            meta.update({"variance_calibration": self.variance_calibration,
                         "variance_scale": dict(self.variance_scale),
                         "har": self.har.to_dict() if self.har is not None else None})
        with open(os.path.join(directory, "pipeline_meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
        logger.info(f"CalibrationPipeline saved to '{directory}/'")

    def direction_signal(self) -> Dict[str, str]:
        """``{h: "ok" | "none"}``: "none" when the temperature fit of h ended at a bound (D-066)."""
        return self.temperature_scaler.direction_signal()

    @classmethod
    def load(cls, directory: str = _DEFAULT_DIR) -> "CalibrationPipeline":
        """Load a previously saved pipeline.

        Parameters
        ----------
        directory : path written by ``save()``

        Returns
        -------
        A fully fitted CalibrationPipeline ready for ``apply()``
        """
        obj = cls()
        obj.temperature_scaler = TemperatureScaler.load(
            os.path.join(directory, "temperature_params.json")
        )
        # The horizons are the saved temperatures' keys (a pipeline saved before NT-042 has h0-h2).
        obj._set_horizons(keys_of(obj.temperature_scaler.temperatures))
        for h in obj.horizons:
            obj.conformal[h] = ConformalRegressor.load(
                os.path.join(directory, f"conformal_{h}.joblib")
            )
        online_path = os.path.join(directory, "online_calibrator.json")
        if os.path.exists(online_path):
            obj.online = OnlineTemperatureCalibrator.from_file(online_path)
        else:
            obj.online = OnlineTemperatureCalibrator(
                temperatures=obj.temperature_scaler.temperatures
            )
        meta_path = os.path.join(directory, "pipeline_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as fh:
                meta = json.load(fh)
            obj._fitted = bool(meta.get("fitted", True))
            obj.conformal_scale = meta.get("conformal_scale", "none")
            obj.pred_scale = meta.get("pred_scale")
            obj.horizon_steps = tuple(meta.get("horizon_steps", obj.horizon_steps))
            obj.shrink_delta = bool(meta.get("shrink_delta", False))
            obj.delta_scale = {h: float(v) for h, v in meta.get("delta_scale", obj.delta_scale).items()}
            # NT-438: a pipeline saved before VARIANCE_CALIBRATION existed serves the head's variance ('none')
            obj.variance_calibration = str(meta.get("variance_calibration", "none"))
            if obj.variance_calibration not in VARIANCE_MODES:
                raise ValueError(f"{meta_path}: variance_calibration {obj.variance_calibration!r} is not one of "
                                 f"{VARIANCE_MODES}")
            obj.variance_scale = {h: float(v) for h, v in (meta.get("variance_scale") or {}).items()}
            obj.har = HarReference.from_dict(meta["har"]) if meta.get("har") else None
        else:
            obj._fitted = True
        logger.info(f"CalibrationPipeline loaded from '{directory}/'")
        return obj

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def summary(self) -> None:
        """Print a concise summary of all fitted calibration parameters."""
        if not self._fitted:
            logger.info("Pipeline is not fitted. Call fit(result) first.")
            return

        logger.info('%s', "=" * 55)
        logger.info("CalibrationPipeline Summary")
        logger.info('%s', "=" * 55)

        logger.info("\nTemperature scaling (direction heads):")
        for h in self.horizons:
            T = self.temperature_scaler.temperatures.get(h, 1.0)
            bound = self.temperature_scaler.fit_status.get(h, "ok")
            if bound != "ok":
                note = (f"fit at the {bound.replace('_', ' ')}: no interior NLL minimum, "
                        f"no usable direction signal (strategies reading P(up) stay flat on {h})")
            elif T > 1.05:
                note = "overconfident — softened"
            elif T < 0.95:
                note = "underconfident — sharpened"
            else:
                note = "well-calibrated (T ≈ 1)"
            logger.info(f"  {h}: T = {T:.4f}  ({note})")

        if self.variance_calibration == "scale":
            logger.info("\nServed variance (VARIANCE_CALIBRATION='scale'): sigma = k x head sigma, k "
                        + ", ".join(f"{h} {k:.4f}" for h, k in self.variance_scale.items()))
        elif self.variance_calibration == "har" and self.har is not None:
            logger.info("\nServed variance (VARIANCE_CALIBRATION='har'): the HAR reference, k "
                        + ", ".join(f"{h} {k:.4f}" for h, k in self.har.k.items()))

        logger.info("\nConformal regressors (price delta intervals):")
        for h in self.horizons:
            n = self.conformal[h].n_calibration
            if n > 0:
                q90 = self.conformal[h].empirical_quantile(0.1)
                unit = "raw price units" if self.conformal_scale == "none" else f"x {self.conformal_scale} scale"
                logger.info(f"  {h}: N = {n},  90%-quantile = +/-{q90:.4f} {unit}")
            else:
                logger.info(f"  {h}: not fitted")

        if self.online is not None:
            logger.info("\nOnline calibrator (adaptive temperatures):")
            for h, st in self.online.state.items():
                logger.info(f"  {h}: T_ema = {st['T_ema']:.4f},  updates = {st['n_updates']}")

        logger.info('%s', "=" * 55)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                "Pipeline is not fitted. "
                "Call pipeline.fit(result) or CalibrationPipeline.load(directory) first."
            )
