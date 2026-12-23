"""Baselines every evaluation report compares against (fit on the TRAINING block only).

    zero_delta    persistence: the price does not move (delta = 0)
    mean_delta    the training mean delta per horizon
    class_prior   P(up) = the training up-rate among non-neutral moves
    logreg_lags   logistic regression on trailing log returns over {1,5,10,15,20,30,59} bars and
                  the window's 1-bar volatility - the simplest model that can find the same signal
    const_var     Gaussian with the training mean and a constant training variance (for CRPS,
                  NLL, PIT and interval coverage)
    contrarian    one feature: the trailing return over the horizon's own number of bars, with the sign
                  (reversal or momentum) fitted on the training block by a 1-feature logistic regression
                  (acc_recheck_v1 ``cpu_recheck/cpu-skip-split/split.py``: ``-r15``, sign by train AUC;
                  for the 15-bar horizon it is the same score; NT-309)
    rv_gauss      mean 0, sigma = k * sqrt(h * mean squared return over the trailing 60 one-bar log returns)
                  * price, k fitted on the CALIBRATION block by CRPS (acc_recheck_v1
                  ``cpu_recheck/verify-var-vs-rv/analyze.py``)
    har           HAR-RV: OLS of log future realised variance over the horizon on the log mean squared
                  return over 15 / 60 / 240 / 1440 bars plus hour-of-day dummies, fitted on the CALIBRATION
                  block (acc_recheck_v1 ``cpu_recheck/verify-var-vs-rv/har.py``, primary variant: cal fit,
                  hour dummies, target log future RV), its level scaled by a CRPS-fitted k as rv_gauss's,
                  mean 0 (NT-309)

rv_gauss and har read bars before the window (240 / 1440 bars, the hour), so they exist only after
:meth:`BaselineSet.fit_references` and only for frames that carry a ``reference_context``
(:func:`attach_reference_context`). Both are fitted on the calibration block, which the network's own
calibration may use, never on the out-of-sample block. The windows are bar counts of the reference setup
(1-minute bars); a bar's position is its row in the standardised frame, so a data hole counts as no bar.

The HAR itself (the context, the design, the fit, the forecast and the CRPS scale fit) is
:mod:`neural_trade.calibration.har`, the one implementation that also serves the variance
(``Config.VARIANCE_CALIBRATION: har``) and the interval scale (``Config.CONFORMAL_SCALE: har``) (NT-438); the
names below are re-exported from it.

A model earns a claim only where it beats these. zero_delta in particular exposes the
"price-space EV" trap: predicting no change scores an EV near 0.999 on price LEVELS, so price
EV is never reported - only EV on the deltas the model actually predicts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

# NT-438: the one HAR implementation (re-exported under the names this module had: tests and callers use them)
from neural_trade.calibration.har import RV_GAUSS_WINDOW, RV_WINDOWS, HarReference, reference_context  # noqa: F401
from neural_trade.calibration.har import _EPS  # noqa: F401
from neural_trade.calibration.har import fit_crps_scale as _fit_scale
from neural_trade.calibration.har import har_design as _har_design  # noqa: F401
from neural_trade.core.horizons import horizon_keys
from neural_trade.evaluation.frame import PredictionFrame
from neural_trade.metrics.direction_labels import direction_labels_np

LAGS = (1, 5, 10, 15, 20, 30, 59)
RELEVANT = {
    "zero_delta": ("delta",),
    "mean_delta": ("delta",),
    "class_prior": ("direction",),
    "logreg_lags": ("direction",),
    "const_var": ("variance",),
    "contrarian": ("direction",),
    "rv_gauss": ("variance",),
    "har": ("variance",),
}
#: The contrarian's default lag (the HAR's windows and rv_gauss's are calibration.har.RV_WINDOWS / RV_GAUSS_WINDOW).
CONTRARIAN_DEFAULT_LAG = 15


def lag_features(X_raw: np.ndarray, lags=LAGS) -> np.ndarray:
    """Trailing log returns to the last close over each lag, plus 1-bar log-return volatility."""
    X = np.asarray(X_raw, dtype=float)
    logx = np.log(np.maximum(X, 1e-12))
    last = logx[:, -1]
    feats = [last - logx[:, -1 - min(k, X.shape[1] - 1)] for k in lags]
    feats.append(np.std(np.diff(logx, axis=1), axis=1))
    return np.stack(feats, axis=1)


def attach_reference_context(frame: PredictionFrame, arrays, block: str) -> PredictionFrame:
    """Give ``frame`` (the ``block`` of ``arrays``, ``data.processor.split_arrays``) the bars rv_gauss and har
    read. Returns the frame."""
    # trailing bars only: no future realised variance is computed for a scored block (fit_references reads it on cal)
    frame.meta["reference_context"] = reference_context(arrays["df"], arrays[block]["anchor_bar"])
    return frame


@dataclass
class BaselineSet:
    """Fitted baselines; ``predict(frame)`` returns a PredictionFrame per baseline."""

    mean_delta: np.ndarray
    rms_delta: np.ndarray
    std_delta: np.ndarray
    up_prior: np.ndarray
    logreg: Dict[str, object] = field(default_factory=dict)
    scaler: object = None
    contrarian: Dict[str, object] = field(default_factory=dict)    # h -> (lag, logistic regression, scaler)
    rv_k: Dict[str, float] = field(default_factory=dict)           # h -> CRPS-fitted scale of rv_gauss (cal block)
    har_beta: Dict[str, np.ndarray] = field(default_factory=dict)  # h -> OLS coefficients (cal block)
    har_k: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, X_train_raw, y_train, last_close_train, deadband_bps: float, *,
            horizon_steps=None) -> "BaselineSet":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        y = np.asarray(y_train, dtype=float)
        labels = direction_labels_np(y, last_close_train, deadband_bps)
        keys = horizon_keys(y.shape[1])   # one baseline column per horizon of y (NT-042)
        prior = np.array([labels[h][0][labels[h][1]].mean() if labels[h][1].any() else 0.5 for h in keys])
        out = cls(y.mean(0), np.sqrt((y ** 2).mean(0)), y.std(0), prior)
        if X_train_raw is not None:
            F = lag_features(X_train_raw)
            out.scaler = StandardScaler().fit(F)
            Fs = out.scaler.transform(F)
            for h in keys:
                lab, mask = labels[h]
                if mask.sum() > 50 and 0 < lab[mask].mean() < 1:
                    out.logreg[h] = LogisticRegression(C=1.0, max_iter=1000).fit(Fs[mask], lab[mask])
            # contrarian: the trailing return over the horizon's own bars (15 without ``horizon_steps``)
            steps = tuple(horizon_steps) if horizon_steps is not None else (CONTRARIAN_DEFAULT_LAG,) * len(keys)
            for i, h in enumerate(keys):
                lab, mask = labels[h]
                lag = lag_features(X_train_raw, (int(steps[i]),))[:, :1]
                if mask.sum() > 50 and 0 < lab[mask].mean() < 1:
                    sc = StandardScaler().fit(lag)
                    out.contrarian[h] = (int(steps[i]), LogisticRegression(C=1.0, max_iter=1000).fit(
                        sc.transform(lag)[mask], lab[mask]), sc)
        return out

    def fit_references(self, arrays, horizon_steps) -> "BaselineSet":
        """Fit rv_gauss and har on the calibration block of ``arrays`` (``split_arrays``), per horizon.

        Only the calibration block is read (the network's calibration may use it; never the out-of-sample
        block). rv_gauss: k by CRPS with sigma0 = sqrt(h * rv60) * price and mean 0. har:
        :meth:`calibration.har.HarReference.fit` (OLS on ``har_design`` against log future realised variance over
        the horizon, then k by CRPS), the fit a served HAR makes on the same block (NT-438)."""
        cal = arrays["cal"]
        ctx = reference_context(arrays["df"], cal["anchor_bar"], horizon_steps=horizon_steps)
        y, lc = np.asarray(cal["y"], float), np.asarray(cal["last_close"], float)
        keys = horizon_keys(y.shape[1])
        steps = [int(s) for s in horizon_steps][:len(keys)]
        for i, h in enumerate(keys):
            self.rv_k[h] = _fit_scale(y[:, i], 0.0, np.sqrt(steps[i] * ctx[f"rv{RV_GAUSS_WINDOW}"]) * lc)
        har = HarReference().fit(ctx, y, lc, steps, keys)
        self.har_beta.update(har.beta)
        self.har_k.update(har.k)
        return self

    def har_reference(self) -> HarReference:
        """The fitted har baseline as a :class:`calibration.har.HarReference` (the object a served HAR uses)."""
        return HarReference((), dict(self.har_beta), dict(self.har_k))

    def predict(self, frame: PredictionFrame) -> Dict[str, PredictionFrame]:
        n = len(frame)
        scale = float(frame.pred_scale)
        ones = np.ones(n)
        keys = horizon_keys(len(self.up_prior))

        def pf(delta, prob, sigma, name):
            var = {h: (sigma[i] / scale) ** 2 * ones for i, h in enumerate(keys)}
            return PredictionFrame(frame.y, frame.last_close, delta, prob, var, scale, frame.pred_mean,
                                   frame.horizon_steps, frame.split, None, None, frame.X_raw,
                                   {"baseline": name})

        half = {h: 0.5 * ones for h in keys}
        prior = {h: self.up_prior[i] * ones for i, h in enumerate(keys)}
        zeros = {h: 0.0 * ones for h in keys}
        means = {h: self.mean_delta[i] * ones for i, h in enumerate(keys)}
        out = {
            "zero_delta": pf(zeros, half, self.rms_delta, "zero_delta"),
            "mean_delta": pf(means, prior, self.std_delta, "mean_delta"),
            "class_prior": pf(zeros, prior, self.rms_delta, "class_prior"),
            "const_var": pf(means, prior, self.std_delta, "const_var"),
        }
        if self.logreg and frame.X_raw is not None:
            Fs = self.scaler.transform(lag_features(frame.X_raw))
            probs = {h: (self.logreg[h].predict_proba(Fs)[:, 1] if h in self.logreg else prior[h]) for h in keys}
            out["logreg_lags"] = pf(zeros, probs, self.rms_delta, "logreg_lags")
        if self.contrarian and frame.X_raw is not None:
            cprobs = {}
            for h in keys:
                if h in self.contrarian:
                    lag, lr, sc = self.contrarian[h]
                    cprobs[h] = lr.predict_proba(sc.transform(lag_features(frame.X_raw, (lag,))[:, :1]))[:, 1]
                else:
                    cprobs[h] = prior[h]
            out["contrarian"] = pf(zeros, cprobs, self.rms_delta, "contrarian")
        ctx = (frame.meta or {}).get("reference_context")
        if ctx is not None and self.rv_k:
            lc = np.asarray(frame.last_close, float)
            steps = [int(s) for s in frame.horizon_steps]
            har = HarReference((), {h: self.har_beta[h] for h in keys}, {h: self.har_k[h] for h in keys})
            var = {"rv_gauss": {}, "har": har.variance_scaled(ctx, lc, scale)}
            for i, h in enumerate(keys):
                var["rv_gauss"][h] = (self.rv_k[h] * np.sqrt(steps[i] * ctx[f"rv{RV_GAUSS_WINDOW}"]) * lc / scale) ** 2
            for name, v in var.items():
                out[name] = PredictionFrame(frame.y, frame.last_close, zeros, half, v, scale, frame.pred_mean,
                                            frame.horizon_steps, frame.split, None, None, frame.X_raw,
                                            {"baseline": name})
        return out
