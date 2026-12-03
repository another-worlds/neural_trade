"""Target scaling and window normalisation (fit on TRAIN only).

* :func:`fit_target_scaler` - one StandardScaler over all horizons' raw deltas.
* :class:`WindowNormalizer` - how input windows are put on a common scale:
    ``window_relative`` (default, S18): ``(x - last_close) / target_scale``. Parameter-free
      apart from the target scale; puts window, last close, trends, price heads and sigma in
      one unit system and is invariant to the price level.
    ``per_lag_standard`` (legacy, pre-S18): a StandardScaler per lag position fit on the
      training windows' absolute price LEVEL; kept only to reproduce old runs (close-only).

Multi-series windows (NT-047, ``Config.INPUT_SERIES``): the open / high / low / close
channels are window-relative like the close-only input ((x - last_close) / target_scale,
so price differences across channels stay in target-scaler units); the VOLUME channel is
divided by the train-set mean volume (``vol_scale``, fit on the TRAIN windows only). A
pure positive scale keeps volume non-negative and keeps volume RATIOS exact - the
volume-weighted indicator families (OBV, VWAP, MFI) read the volume only through signs and
ratios, which a shifted z-score (negative "volumes") would corrupt; heavy-tailed spikes
reach the model only through those bounded ratios and the meta pooling.

``window_sigma`` (NT-107, B_model_indicators.md 5.2 and 7 item 14; acc_recheck_v1 REPORT C1): scale-free inputs.
The channels are exactly ``window_relative``'s (the losses read the close channel in target-scaler units, so it
stays), plus ONE constant channel at the end: the window's sigma feature, ``log(u / last_close)`` standardised
with the training windows' mean and std, where

    u = max(rms(one-bar close changes of the window) * sqrt(mean(HORIZON_STEPS)), floor * target_scale)

is the window's own realised scale in dollars: its realised one-bar volatility (root mean square of the
LOOKBACK - 1 close-to-close changes, not demeaned: the realised-variance convention) taken to the horizons the
target scaler pools by the random-walk factor sqrt(mean horizon), so a window at the training block's average
volatility has ``u`` close to the target scale. The ratio to the last close makes the feature level-free (it
moves with the volatility in basis points, not with the price level). The model (``models/gru_attention.py``)
computes the same ``u`` in target-scaler units from the close channel it receives, divides the price channels
by it and multiplies its price heads by ``u`` and its variance heads by ``u**2``: the per-window normalisation
and the output rescale live in the graph, so the targets, the losses, the calibration and the served dollar
predictions keep their units. A window whose ``u`` falls below the floor (``Config.WINDOW_SIGMA_FLOOR``, in
target-scaler units) is counted per block (``sigma_floored``, the run's record).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

WINDOW_NORMALIZERS = ("window_relative", "per_lag_standard", "window_sigma")
#: NT-107: the name of the window_sigma feature channel (the last channel of the model input)
WINDOW_SIGMA_FEATURE = "log_window_sigma_over_last_close"
_CHUNK = 65536   # windows per float64 block in window_sigma_dollars


def window_sigma_dollars(close_windows: np.ndarray, horizon_bars: float, floor: float):
    """``(u, floored)`` for ``[N, L]`` raw close windows: ``u`` [N] float64 is the window's realised one-bar
    volatility (root mean square of its ``L - 1`` close-to-close changes, not demeaned) times
    ``sqrt(horizon_bars)``, floored at ``floor`` (the same units as the closes); ``floored`` [N] marks the windows
    whose raw value was below the floor. A non-finite raw value gives ``u = nan`` (not floored): the caller treats
    it as missing. This is the numpy twin of the model's in-graph scale (``models/gru_attention.py``)."""
    c = np.asarray(close_windows)
    if c.ndim != 2 or c.shape[1] < 2:
        raise ValueError(f"window_sigma needs [N, L >= 2] close windows, got {c.shape}")
    raw = np.empty(c.shape[0], dtype=np.float64)
    for lo in range(0, c.shape[0], _CHUNK):            # bounded float64 temporaries on long blocks
        d = np.diff(c[lo:lo + _CHUNK].astype(np.float64), axis=1)
        raw[lo:lo + _CHUNK] = np.sqrt(np.mean(d * d, axis=1))
    raw *= np.sqrt(float(horizon_bars))
    finite = np.isfinite(raw)
    floored = finite & (raw < float(floor))
    u = np.where(finite, np.maximum(raw, float(floor)), np.nan)
    return u, floored


def window_sigma_feature(close_windows: np.ndarray, last_close: np.ndarray, horizon_bars: float,
                         floor: float) -> np.ndarray:
    """The raw window_sigma feature ``log(u / last_close)`` [N] float64 (NaN where ``u`` is not finite or the
    last close is not a positive finite number)."""
    u, _ = window_sigma_dollars(close_windows, horizon_bars, floor)
    lc = np.asarray(last_close, dtype=np.float64).reshape(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.log(u / lc)
    return np.where(np.isfinite(f) & (lc > 0), f, np.nan)


def fit_target_scaler(y_train: np.ndarray) -> StandardScaler:
    """StandardScaler fit on the pooled training deltas of every horizon."""
    y = np.asarray(y_train)
    return StandardScaler().fit(y.reshape(-1, 1))


def transform_targets(scaler: StandardScaler, y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    return scaler.transform(y.reshape(-1, 1)).reshape(y.shape)


@dataclass
class WindowNormalizer:
    kind: str = "window_relative"
    scale: float = 1.0
    per_lag: Optional[StandardScaler] = None
    # multi-series windows (NT-047): the channel names, and the train-mean volume scale
    input_series: Optional[tuple] = None
    vol_scale: float = 1.0
    # NT-306 (Config.VARIANCE_CONTEXT): the training-anchor mean / std of the variance-context channels
    # that follow the input_series channels (data/variance_context.py); None = no context channels
    context_mean: Optional[tuple] = None
    context_std: Optional[tuple] = None
    context_missing: Optional[dict] = None    # per block: sequences with missing history (the run's record)
    # NT-107 (kind 'window_sigma'): the sigma feature's training mean and std, the mean horizon in bars and the floor
    # (target-scaler units) of the window scale u; None for the other kinds
    sigma_mean: Optional[float] = None
    sigma_std: Optional[float] = None
    sigma_horizon_bars: Optional[float] = None
    sigma_floor: Optional[float] = None
    sigma_floored: Optional[dict] = None      # per block: windows whose scale u is at the floor (the run's record)

    @classmethod
    def fit(cls, kind: str, X_train: np.ndarray, target_scaler: StandardScaler,
            *, input_series=None, n_context: int = 0, horizon_steps=None, sigma_floor: Optional[float] = None,
            last_close: Optional[np.ndarray] = None) -> "WindowNormalizer":
        """``X_train`` is ``[N, L]`` (close-only) or ``[N, L, C]`` with ``input_series``
        naming the C channels; the volume scale is its train-mean (1.0 when degenerate).
        ``n_context`` (NT-306): that many raw variance-context channels follow the C channels; their
        mean and std are fit on these training windows (missing history excluded).

        ``window_sigma`` (NT-107) also needs ``horizon_steps`` (``Config.HORIZON_STEPS``) and ``sigma_floor``
        (``Config.WINDOW_SIGMA_FLOOR``); the sigma feature's mean and std are fit on these training windows
        (``last_close``: their last closes, by default the close channel's last bar)."""
        if kind not in WINDOW_NORMALIZERS:
            raise ValueError(f"unknown window normaliser {kind!r}; choose from {WINDOW_NORMALIZERS}")
        if kind == "window_sigma":
            return cls._fit_window_sigma(X_train, target_scaler, input_series=input_series, n_context=n_context,
                                         horizon_steps=horizon_steps, sigma_floor=sigma_floor, last_close=last_close)
        scale = float(target_scaler.scale_[0]) if float(target_scaler.scale_[0]) > 0 else 1.0
        X_train = np.asarray(X_train)
        if X_train.ndim == 3:
            if kind == "per_lag_standard":
                raise ValueError("per_lag_standard is the legacy close-only normaliser; "
                                 "it does not support multi-series windows (INPUT_SERIES)")
            series = tuple(input_series or ())
            n_context = int(n_context)
            if len(series) + n_context != X_train.shape[-1] or "close" not in series:
                raise ValueError(f"input_series {series!r} (+ {n_context} context channels) does not match "
                                 f"the window's {X_train.shape[-1]} channels (or lacks 'close')")
            vol_scale = 1.0
            if "volume" in series:
                mean_vol = float(np.mean(X_train[..., series.index("volume")]))
                vol_scale = mean_vol if np.isfinite(mean_vol) and mean_vol > 0 else 1.0
            if n_context:
                from neural_trade.data.variance_context import fit_stats

                c_mean, c_std = fit_stats(X_train[:, -1, len(series):])
                return cls(kind, scale, None, series, vol_scale, c_mean, c_std)
            return cls(kind, scale, None, series, vol_scale)
        if kind == "per_lag_standard":
            return cls(kind, scale, StandardScaler().fit(X_train))
        return cls(kind, scale)

    @classmethod
    def _fit_window_sigma(cls, X_train, target_scaler, *, input_series, n_context, horizon_steps, sigma_floor,
                          last_close) -> "WindowNormalizer":
        """``window_relative``'s fit on the same windows, plus the sigma feature's training statistics (NT-107)."""
        X = np.asarray(X_train)
        if X.ndim != 3:
            raise ValueError("window_sigma needs multi-series [N, L, C] windows (a multi-series INPUT_SERIES): its "
                             "sigma feature rides as an extra channel")
        steps = [float(h) for h in (horizon_steps or ())]
        if not steps or min(steps) <= 0:
            raise ValueError(f"window_sigma needs the horizons in bars (Config.HORIZON_STEPS), got {horizon_steps!r}")
        floor = float(sigma_floor) if sigma_floor is not None else float("nan")
        if not (np.isfinite(floor) and floor > 0):
            raise ValueError(f"window_sigma needs a positive floor (Config.WINDOW_SIGMA_FLOOR), got {sigma_floor!r}")
        base = cls.fit("window_relative", X, target_scaler, input_series=input_series,
                       **({"n_context": n_context} if n_context else {}))
        horizon_bars = float(np.mean(steps))
        close = X[..., base.input_series.index("close")]
        lc = close[:, -1] if last_close is None else last_close
        f = window_sigma_feature(close, lc, horizon_bars, floor * base.scale)
        finite = f[np.isfinite(f)]
        mean = float(finite.mean()) if finite.size else 0.0
        std = float(finite.std()) if finite.size else 1.0
        std = std if np.isfinite(std) and std > 0 else 1.0      # a constant feature (or none finite): divide by 1
        return replace(base, kind="window_sigma", sigma_mean=mean, sigma_std=std, sigma_horizon_bars=horizon_bars,
                       sigma_floor=floor)

    def _window_sigma_close(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 3 or not self.input_series:
            raise ValueError(f"window_sigma transforms multi-series [N, L, C] windows, got shape {X.shape}")
        return X[..., self.input_series.index("close")]

    def sigma_feature(self, X: np.ndarray, last_close: np.ndarray) -> np.ndarray:
        """``[N]`` float32: the standardised window_sigma feature of the raw windows ``X`` (NT-107); a missing value
        (a non-finite window or last close) is 0, the training mean."""
        f = window_sigma_feature(self._window_sigma_close(X), last_close, self.sigma_horizon_bars,
                                 self.sigma_floor * self.scale)
        z = (f - self.sigma_mean) / self.sigma_std
        return np.where(np.isfinite(z), z, 0.0).astype(np.float32)

    def sigma_floored_count(self, X: np.ndarray) -> int:
        """How many of the raw windows ``X`` have their scale u at the floor (NT-107)."""
        _, floored = window_sigma_dollars(self._window_sigma_close(X), self.sigma_horizon_bars,
                                          self.sigma_floor * self.scale)
        return int(floored.sum())

    def transform(self, X: np.ndarray, last_close: np.ndarray) -> np.ndarray:
        if self.kind == "window_sigma":
            # NT-107: window_relative's channels unchanged (the losses read the close channel in target-scaler
            # units), then the standardised sigma feature as one constant channel at the end
            z = self.sigma_feature(X, last_close)       # also refuses anything but [N, L, C] windows
            base = replace(self, kind="window_relative").transform(X, last_close)
            return np.concatenate([base, np.broadcast_to(z[:, None, None], base.shape[:2] + (1,))], axis=-1)
        X = np.asarray(X)
        if X.ndim == 3:
            if not self.input_series:
                raise ValueError("this normaliser was fit on close-only windows; it cannot "
                                 "transform multi-series windows")
            lc = np.asarray(last_close)[:, None]  # float32, like the close-only path
            n_series = len(self.input_series)
            n_ctx = len(self.context_mean) if self.context_mean is not None else 0
            if X.shape[-1] != n_series + n_ctx:
                raise ValueError(f"windows have {X.shape[-1]} channels; this normaliser expects "
                                 f"{n_series} input series" + (f" + {n_ctx} variance-context channels "
                                                               "(Config.VARIANCE_CONTEXT)" if n_ctx else ""))
            out = np.empty(X.shape, dtype="float32")
            for j, name in enumerate(self.input_series):
                if name == "volume":
                    out[..., j] = X[..., j] / self.vol_scale
                else:
                    out[..., j] = (X[..., j] - lc) / self.scale
            if n_ctx:
                from neural_trade.data.variance_context import standardise

                n, length = X.shape[0], X.shape[1]
                z = standardise(X[..., n_series:].reshape(-1, n_ctx), self.context_mean, self.context_std)
                out[..., n_series:] = z.reshape(n, length, n_ctx)
            return out
        if self.kind == "per_lag_standard":
            return self.per_lag.transform(X).astype("float32")
        return ((X - np.asarray(last_close)[:, None]) / self.scale).astype("float32")

    def to_dict(self) -> dict:
        d = {"kind": self.kind, "scale": self.scale}
        if self.per_lag is not None:
            d["per_lag_mean"] = self.per_lag.mean_.tolist()
            d["per_lag_scale"] = self.per_lag.scale_.tolist()
        if self.input_series is not None:
            d["input_series"] = list(self.input_series)
            d["vol_scale"] = self.vol_scale
        if self.context_mean is not None:
            from neural_trade.data.variance_context import describe

            d["variance_context"] = describe(self.context_mean, self.context_std, self.context_missing)
        if self.kind == "window_sigma":
            ws = {"feature": WINDOW_SIGMA_FEATURE, "train_mean": self.sigma_mean, "train_std": self.sigma_std,
                  "horizon_bars": self.sigma_horizon_bars, "floor": self.sigma_floor}
            if self.sigma_floored is not None:
                ws["n_floored"] = {k: int(v) for k, v in self.sigma_floored.items()}
            d["window_sigma"] = ws
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "WindowNormalizer":
        per_lag = None
        if d.get("per_lag_mean") is not None:
            per_lag = StandardScaler()
            per_lag.mean_ = np.asarray(d["per_lag_mean"])
            per_lag.scale_ = np.asarray(d["per_lag_scale"])
            per_lag.var_ = per_lag.scale_ ** 2
            per_lag.n_features_in_ = len(per_lag.mean_)
        series = tuple(d["input_series"]) if d.get("input_series") else None
        ctx = d.get("variance_context") or None
        ws = d.get("window_sigma") or None
        if d["kind"] == "window_sigma" and ws is None:
            raise ValueError("a 'window_sigma' normaliser record lacks its 'window_sigma' statistics")
        return cls(d["kind"], float(d["scale"]), per_lag, series, float(d.get("vol_scale", 1.0)),
                   tuple(ctx["train_mean"]) if ctx else None, tuple(ctx["train_std"]) if ctx else None,
                   dict(ctx.get("n_missing_history") or {}) if ctx else None,
                   *((float(ws["train_mean"]), float(ws["train_std"]), float(ws["horizon_bars"]), float(ws["floor"]),
                      dict(ws["n_floored"]) if ws.get("n_floored") is not None else None) if ws else ()))
