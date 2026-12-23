"""The one HAR-RV variance reference: the report's ``har`` baseline, the served variance and the interval scale.

NT-309 added it as the evaluation report's ``har`` variance baseline (``evaluation.baselines``; acc_recheck_v1
``cpu_recheck/verify-var-vs-rv/har.py``, the primary variant: calibration-block fit, hour dummies, target the log
future realised variance). NT-438 serves it: ``Config.VARIANCE_CALIBRATION: har`` replaces the network's variance
by it, and ``Config.CONFORMAL_SCALE: har`` scales the conformal intervals by it (NT-319 (1), the tactical findings
H85 / H87). One implementation serves all three, so on the same bars the report's ``har`` forecast, the served
variance and the interval scale are one number.

Per horizon of h bars, at a decision bar a (a window's last bar, the anchor's bar - 1, a row of the standardised
OHLCV frame, so a data hole counts as no bar):

* features (:func:`reference_context`, :func:`har_design`): 1, ``log(rv_W + 1e-12)`` for W = 15, 60, 240 and 1,440
  bars, ``rv_W`` the mean squared one-bar log return over the W returns ending at a, and 23 hour-of-day dummies
  (hours 1-23 of the frame's ``timestamp`` or ``Date`` column; hour 0 is the intercept's);
* target: ``log(frv_h + 1e-12)``, frv_h the SUM of squared one-bar log returns over the h bars after a;
* fit (:meth:`HarReference.fit`, on the calibration block): OLS, then the scale k that minimises the mean Gaussian
  CRPS of N(0, (k s)^2) at the realised price change, s = sqrt(exp(X beta)) x last close (:func:`fit_crps_scale`,
  log k in [-4, 4]);
* forecast (:meth:`HarReference.sigma`): sigma = k x sqrt(exp(X beta)) x last close, in price units; in the network's
  scaled units the variance is (sigma / pred_scale)^2 (:meth:`HarReference.variance_scaled`).

The windows are bar counts of the reference setup (one-minute bars). The report's reference keeps its NT-309
behaviour everywhere: a window without its full history averages the returns it has, and a short calibration block
is fitted as it is. A SERVED HAR (the calibration pipeline) refuses instead, by name and with no fallback:

* a decision bar with fewer than :data:`HISTORY_BARS` (1,440) bars before it (:func:`require_full_history`);
* a fit block whose decision bars span fewer than :data:`MIN_FIT_SPAN_BARS` (2 x 1,440 bars, the tactical branch's
  rule: the long window and the hour of day must vary inside the fit), that misses an hour of the day, or whose
  design matrix is rank-deficient (:func:`require_fit_block`).

A served HAR reads the context :func:`har_context` builds: :func:`reference_context` plus the decision bars
themselves, which the history check needs. Pure numpy and scipy: no TensorFlow (``import neural_trade.calibration``
stays light).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neural_trade.core.horizons import horizon_keys, keys_of
from neural_trade.metrics.numpy_metrics import gaussian_crps

#: The trailing windows (bars) of the HAR regressors, and the one the report's rv_gauss reads.
RV_WINDOWS = (15, 60, 240, 1440)
RV_GAUSS_WINDOW = 60
#: The bars a served forecast needs before its decision bar: every window full (the longest window's returns all
#: exist; the data's first bar has no return).
HISTORY_BARS = max(RV_WINDOWS)
#: The span (bars) the decision bars of a served fit must cover: two longest windows (the tactical branch's
#: ``MIN_SPAN_WINDOWS = 2``, kept by NT-319 (1)).
MIN_FIT_SPAN_BARS = 2 * HISTORY_BARS
#: The design's columns: the intercept, one log-RV per window and 23 hour dummies.
N_DESIGN_COLUMNS = 1 + len(RV_WINDOWS) + 23
_EPS = 1e-12
#: The bounds of log k in the CRPS scale fit.
LOG_SCALE_BOUNDS = (-4.0, 4.0)


class HarError(ValueError):
    """A served HAR cannot be built honestly here (too little history, a short or degenerate fit block, no
    context); the message names the setting that asked for it."""


def reference_context(df, anchor_bar, windows=RV_WINDOWS, horizon_steps=()) -> Dict[str, np.ndarray]:
    """Trailing and future realised variance at ``anchor_bar`` (rows of the standardised OHLCV frame ``df``).

    ``rv<W>``: mean squared one-bar log return over the W returns ending at the anchor (fewer at the start of
    the data; the mean is over those available). ``frv<h>``: the SUM of squared one-bar log returns over the h
    bars after the anchor (the HAR target; a calibration block has its future bars). ``hour``: hour of day of
    the anchor bar (0 when the frame has no timestamp column)."""
    import pandas as pd

    cols = {c.lower(): c for c in df.columns}
    close = df[cols["close"]].to_numpy(float)
    a = np.asarray(anchor_bar, dtype=np.int64)
    r = np.zeros(len(close))
    r[1:] = np.diff(np.log(np.maximum(close, _EPS)))
    S = np.concatenate([[0.0], np.cumsum(r ** 2)])       # S[i] = sum of r[0..i-1]^2
    out: Dict[str, np.ndarray] = {}
    for W in windows:
        lo = np.maximum(a + 1 - W, 0)
        out[f"rv{W}"] = (S[a + 1] - S[lo]) / np.maximum(np.minimum(W, a), 1)
    for hs in horizon_steps:
        out[f"frv{int(hs)}"] = S[np.minimum(a + int(hs), len(close) - 1) + 1] - S[a + 1]
    tcol = next((cols[c] for c in ("timestamp", "date") if c in cols), None)
    out["hour"] = (pd.to_datetime(df[tcol]).dt.hour.to_numpy()[a] if tcol is not None
                   else np.zeros(len(a), dtype=int)).astype(int)
    return out


def har_context(df, decision_bar, horizon_steps=()) -> Dict[str, np.ndarray]:
    """The context a served HAR reads at ``decision_bar`` (rows of the standardised OHLCV frame ``df``):
    :func:`reference_context` plus ``decision_bar`` (int64), from which the history is checked. ``horizon_steps``
    adds the fit targets ``frv<h>`` (the calibration block only: they read the bars after each decision bar)."""
    if not {"timestamp", "date"} & {str(c).lower() for c in df.columns}:
        # the report's reference reads hour 0 then; a served forecast would put every bar in hour 0 silently
        raise HarError("a served HAR (VARIANCE_CALIBRATION or CONFORMAL_SCALE 'har') reads the hour of each decision "
                       "bar from the frame's 'timestamp' or 'Date' column, and this frame has neither")
    ctx = reference_context(df, decision_bar, horizon_steps=horizon_steps)
    ctx["decision_bar"] = np.asarray(decision_bar, dtype=np.int64).reshape(-1)
    return ctx


def har_design(ctx: Mapping[str, np.ndarray]) -> np.ndarray:
    """[1, log mean squared return over each RV window, 23 hour dummies]: HAR with hour of day."""
    X = np.stack([np.log(ctx[f"rv{W}"] + _EPS) for W in RV_WINDOWS], axis=1)
    hours = np.asarray(ctx["hour"])
    H = np.stack([(hours == k).astype(float) for k in range(1, 24)], axis=1)
    return np.column_stack([np.ones(len(X)), X, H])


def fit_crps_scale(y, mu, sigma0) -> float:
    """k minimising the mean Gaussian CRPS of N(mu, (k sigma0)^2) at y (log k in [-4, 4])."""
    from scipy.optimize import minimize_scalar

    f = lambda lk: float(np.mean(gaussian_crps(y, mu, math.exp(lk) * sigma0)))  # noqa: E731
    return math.exp(minimize_scalar(f, bounds=LOG_SCALE_BOUNDS, method="bounded", options={"xatol": 1e-6}).x)


def at_scale_bound(k: float, tol: float = 1e-3) -> bool:
    """True when a :func:`fit_crps_scale` result sits at an end of its search interval (no interior minimum)."""
    lk = math.log(k) if k > 0 else float("-inf")
    return lk <= LOG_SCALE_BOUNDS[0] + tol or lk >= LOG_SCALE_BOUNDS[1] - tol


# ---------------------------------------------------------------------- the checks a served HAR makes
def require_full_history(decision_bar, *, what: str, setting: str) -> None:
    """Refuse (:class:`HarError`) unless every decision bar has :data:`HISTORY_BARS` bars before it.

    ``what`` names the bars (for example "the calibration block"), ``setting`` the configuration that asked for the
    HAR (for example ``VARIANCE_CALIBRATION='har'``)."""
    a = np.asarray(decision_bar, dtype=np.int64).reshape(-1)
    short = a < HISTORY_BARS
    if short.any():
        raise HarError(
            f"{setting}: the HAR forecast reads the {HISTORY_BARS} bars before each decision bar (its "
            f"{HISTORY_BARS}-bar realised variance), and {int(short.sum())} of the {len(a)} decision bars of {what} "
            f"have fewer (the first is bar {int(a[short][0])} of the data). Load more history before the first "
            f"block, or use another setting; a shorter window is not substituted.")


def require_fit_block(ctx: Mapping[str, np.ndarray], *, what: str, setting: str) -> None:
    """Refuse (:class:`HarError`) a fit block the regression cannot be fitted on honestly: its decision bars must
    span at least :data:`MIN_FIT_SPAN_BARS` bars, cover every hour of the day, and give a full-rank design."""
    a = np.asarray(ctx["decision_bar"], dtype=np.int64).reshape(-1)
    span = int(a.max() - a.min()) if len(a) else 0
    if span < MIN_FIT_SPAN_BARS:
        raise HarError(
            f"{setting}: the HAR regression is fitted on {what}, whose decision bars span {span} bars; it needs at "
            f"least {MIN_FIT_SPAN_BARS} ({MIN_FIT_SPAN_BARS // HISTORY_BARS} x the {HISTORY_BARS}-bar window), so that "
            f"the long realised variance and the hour of day vary inside the fit. Use a longer block "
            f"(CAL_MINUTES, or CAL_FRACTION with the tscv layout) or another setting.")
    hours = set(int(h) for h in np.unique(np.asarray(ctx["hour"])))
    missing = sorted(set(range(24)) - hours)
    if missing:
        raise HarError(
            f"{setting}: {what} has no decision bar at hour(s) {missing} of the day (or the frame has no timestamp "
            f"column), so the regression's hour-of-day terms cannot be fitted.")
    X = har_design(ctx)
    rank = int(np.linalg.matrix_rank(X))
    if rank < X.shape[1]:
        raise HarError(
            f"{setting}: the HAR design on {what} has rank {rank} of {X.shape[1]} columns ({len(X)} rows): a "
            f"coefficient would not be identified (a flat price stretch, or too few rows).")


# ---------------------------------------------------------------------- the fitted reference
@dataclass
class HarReference:
    """The fitted HAR reference: per horizon key, the OLS coefficients ``beta`` (:func:`har_design`'s columns) and
    the CRPS scale ``k``; ``horizon_steps`` are the bars of each horizon (the ``frv<h>`` targets of the fit)."""

    horizon_steps: Tuple[int, ...] = ()
    beta: Dict[str, np.ndarray] = field(default_factory=dict)
    k: Dict[str, float] = field(default_factory=dict)

    @property
    def horizons(self) -> Tuple[str, ...]:
        return keys_of(self.beta)

    def fit(self, ctx: Mapping[str, np.ndarray], y, last_close, horizon_steps: Sequence[int],
            keys: Optional[Iterable[str]] = None) -> "HarReference":
        """OLS of ``log(frv<h> + 1e-12)`` on :func:`har_design`, then k by CRPS at mean 0, per horizon (column i of
        ``y`` is horizon ``keys[i]``, ``horizon_steps[i]`` bars; the keys default to h0 .. h{N-1})."""
        y = np.asarray(y, float)
        lc = np.asarray(last_close, float)
        if y.ndim != 2:
            raise ValueError(f"HAR fit: y must be [N, horizons], got shape {y.shape}")
        keys = tuple(keys) if keys is not None else horizon_keys(y.shape[1])
        steps = tuple(int(s) for s in horizon_steps)
        if not (len(keys) == y.shape[1] == len(steps)):
            raise ValueError(f"HAR fit: {len(keys)} horizon keys, {y.shape[1]} target columns and {len(steps)} "
                             f"horizon steps must agree")
        X = har_design(ctx)
        self.horizon_steps = steps
        self.beta, self.k = {}, {}
        for i, h in enumerate(keys):
            beta, *_ = np.linalg.lstsq(X, np.log(ctx[f"frv{steps[i]}"] + _EPS), rcond=None)
            self.beta[h] = beta
            self.k[h] = fit_crps_scale(y[:, i], 0.0, np.sqrt(np.exp(X @ beta)) * lc)
        return self

    def sigma(self, ctx: Mapping[str, np.ndarray], last_close) -> Dict[str, np.ndarray]:
        """``{h: k sqrt(exp(X beta)) x last close}``: the forecast standard deviation of the price change (price
        units) at the context's bars."""
        if not self.beta:
            raise HarError("this HAR reference is not fitted")
        X = har_design(ctx)
        lc = np.asarray(last_close, float)
        return {h: self.k[h] * np.sqrt(np.exp(X @ self.beta[h])) * lc for h in self.beta}

    def variance_scaled(self, ctx: Mapping[str, np.ndarray], last_close, pred_scale: float) -> Dict[str, np.ndarray]:
        """``{h: (sigma / pred_scale)^2}``: the forecast variance in the network's scaled units."""
        return self.scaled(self.sigma(ctx, last_close), pred_scale)

    @staticmethod
    def scaled(sigma: Mapping[str, np.ndarray], pred_scale: float) -> Dict[str, np.ndarray]:
        """``{h: (sigma_h / pred_scale)^2}``: a sigma in price units as a variance in the network's scaled units."""
        scale = float(pred_scale)
        return {h: (s / scale) ** 2 for h, s in sigma.items()}

    # ------------------------------------------------------------------ persistence (calibration/pipeline_meta.json)
    def to_dict(self) -> dict:
        """JSON-ready; :meth:`from_dict` restores the same floats (Python's float repr round-trips)."""
        return {"horizon_steps": [int(s) for s in self.horizon_steps],
                "beta": {h: [float(v) for v in np.asarray(b, float)] for h, b in self.beta.items()},
                "k": {h: float(v) for h, v in self.k.items()},
                "rv_windows": list(RV_WINDOWS)}

    @classmethod
    def from_dict(cls, d: Mapping) -> "HarReference":
        windows = tuple(int(w) for w in d.get("rv_windows", RV_WINDOWS))
        if windows != RV_WINDOWS:
            raise HarError(f"a stored HAR reference was fitted on the windows {windows}; this code reads {RV_WINDOWS}")
        return cls(tuple(int(s) for s in d.get("horizon_steps", ())),
                   {h: np.asarray(b, dtype=float) for h, b in d["beta"].items()},
                   {h: float(v) for h, v in d["k"].items()})


def har_settings(config) -> List[str]:
    """The settings of ``config`` that need a served HAR (``VARIANCE_CALIBRATION='har'``, ``CONFORMAL_SCALE='har'``);
    empty when none does."""
    out = []
    if str(getattr(config, "VARIANCE_CALIBRATION", "none")) == "har":
        out.append("VARIANCE_CALIBRATION='har'")
    if str(getattr(config, "CONFORMAL_SCALE", "none")) == "har":
        out.append("CONFORMAL_SCALE='har'")
    return out


__all__ = ["HISTORY_BARS", "HarError", "HarReference", "LOG_SCALE_BOUNDS", "MIN_FIT_SPAN_BARS", "N_DESIGN_COLUMNS",
           "RV_GAUSS_WINDOW", "RV_WINDOWS", "at_scale_bound", "fit_crps_scale", "har_context", "har_design",
           "har_settings", "reference_context", "require_fit_block", "require_full_history"]
