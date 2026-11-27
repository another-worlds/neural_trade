"""The variance-context features of ``Config.VARIANCE_CONTEXT`` (NT-306, acc_recheck_v1 H2).

Per decision bar t (a window's last bar, ``anchor - 1``), from bars up to t only:

* ``log_rv_w`` for w in 15, 60, 240, 1,440: ``log(mean(r_j^2 for j in t-w+1 .. t) + 1e-12)``, with
  ``r_j = log(close_j / close_{j-1})``, the log return of bar j. "Bars" are the bars of the prepared
  series: one-minute bars on the reference setup, the resampled bars at ``RESAMPLE_MINUTES > 1``
  (the windows stay 15 / 60 / 240 / 1,440 bars, the return is the bar's). A window that needs a
  return before the data's first bar (t < w) is missing (NaN). A return across a hole in the
  timestamps (GAP_POLICY) is read as an ordinary bar return. The 1e-12 keeps a flat stretch finite.
* ``tod_sin``, ``tod_cos``: sine and cosine of ``2 pi (hour + minute / 60) / 24`` of bar t's UTC
  timestamp (the loader's ``timestamp`` column; a naive timestamp is read as UTC).
* ``weekend``: 1 when bar t's UTC day is a Saturday or a Sunday, else 0.

The raw features ride as constant extra channels after the ``INPUT_SERIES`` channels of each input
window (:func:`append_context`), so every path that slices, batches or predicts a window carries them.
:class:`neural_trade.data.scaling.WindowNormalizer` standardises them with the training block's anchor
statistics (missing history excluded) and fills a missing value with the training mean, 0 after
standardisation. The model's variance heads read only these channels (``models/gru_attention.py``).
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd

from neural_trade.core.config import VARIANCE_CONTEXT_FEATURES

#: the trailing windows (bars) of the log realised-variance features, in channel order
RV_WINDOWS = (15, 60, 240, 1440)
RV_EPS = 1e-12


def context_size(config) -> int:
    """7 when ``Config.VARIANCE_CONTEXT`` is on, else 0."""
    return len(VARIANCE_CONTEXT_FEATURES) if bool(getattr(config, "VARIANCE_CONTEXT", False)) else 0


def _utc_times(timestamps) -> pd.DatetimeIndex:
    ts = pd.DatetimeIndex(pd.to_datetime(pd.Series(timestamps).to_numpy()))
    if ts.tz is not None:
        ts = ts.tz_convert("UTC")
    return ts


def bar_context(df) -> np.ndarray:
    """``[n_bars, 7]`` float64: the raw variance-context features of every bar of a standardised OHLCV
    frame (``Close`` and ``timestamp`` columns), NaN where a trailing window lacks history. Row t reads
    bars 0 .. t only (cumulative sums over the past)."""
    close = np.asarray(df["Close"], dtype=np.float64).reshape(-1)
    n = close.shape[0]
    r2 = np.zeros(n, dtype=np.float64)
    if n > 1:
        r2[1:] = np.diff(np.log(close)) ** 2
    csum = np.concatenate([[0.0], np.cumsum(r2)])         # csum[k] = sum of r2[0 .. k-1]
    t = np.arange(n)
    out = np.full((n, len(VARIANCE_CONTEXT_FEATURES)), np.nan, dtype=np.float64)
    for k, w in enumerate(RV_WINDOWS):
        ok = t >= w                                        # returns t-w+1 .. t all exist (r_0 does not)
        tt = t[ok]
        mean_r2 = (csum[tt + 1] - csum[tt + 1 - w]) / w
        out[ok, k] = np.log(np.maximum(mean_r2, 0.0) + RV_EPS)
    times = _utc_times(df["timestamp"])
    angle = 2.0 * np.pi * (times.hour.to_numpy() + times.minute.to_numpy() / 60.0) / 24.0
    j = len(RV_WINDOWS)
    out[:, j] = np.sin(angle)
    out[:, j + 1] = np.cos(angle)
    out[:, j + 2] = (times.dayofweek.to_numpy() >= 5).astype(np.float64)
    return out


def context_at(df, anchors) -> np.ndarray:
    """``[N, 7]`` float32: the raw features of each sequence's decision bar (``anchor - 1``)."""
    rows = np.asarray(anchors, dtype=np.int64) - 1
    return bar_context(df)[rows].astype(np.float32)


def append_context(X: np.ndarray, context: np.ndarray) -> np.ndarray:
    """``X`` ``[N, L, C]`` with the ``[N, K]`` context appended as K constant channels: ``[N, L, C + K]``."""
    X = np.asarray(X, dtype=np.float32)
    ctx = np.asarray(context, dtype=np.float32)
    if X.ndim != 3:
        raise ValueError(f"VARIANCE_CONTEXT needs 3-D [N, L, C] windows (a multi-series INPUT_SERIES), got {X.shape}")
    if ctx.shape[0] != X.shape[0]:
        raise ValueError(f"{ctx.shape[0]} context rows for {X.shape[0]} windows")
    tiled = np.broadcast_to(ctx[:, None, :], (X.shape[0], X.shape[1], ctx.shape[1]))
    return np.concatenate([X, tiled], axis=-1)


def missing_counts(context: np.ndarray, blocks: Mapping[str, np.ndarray]) -> Dict[str, int]:
    """Per block, how many sequences have at least one feature without enough history (NaN)."""
    miss = np.isnan(np.asarray(context, dtype=np.float64)).any(axis=1)
    return {name: int(miss[np.asarray(idx, dtype=np.int64)].sum()) for name, idx in blocks.items()}


def fit_stats(context_train: np.ndarray):
    """``(mean, std)`` tuples over the training anchors, missing values excluded. A feature with no
    finite value gets mean 0; a constant feature (or one with no finite value) gets std 1."""
    c = np.asarray(context_train, dtype=np.float64)
    means, stds = [], []
    for k in range(c.shape[1]):
        col = c[:, k][np.isfinite(c[:, k])]
        m = float(col.mean()) if col.size else 0.0
        s = float(col.std()) if col.size else 1.0
        means.append(m)
        stds.append(s if np.isfinite(s) and s > 0 else 1.0)
    return tuple(means), tuple(stds)


def standardise(context: np.ndarray, mean, std) -> np.ndarray:
    """``(x - mean) / std``, a missing value (NaN) set to 0 (the training mean)."""
    z = (np.asarray(context, dtype=np.float64) - np.asarray(mean)) / np.asarray(std)
    return np.where(np.isfinite(z), z, 0.0).astype(np.float32)


def describe(mean, std, missing: Optional[Mapping[str, int]] = None) -> dict:
    """The record a run's meta carries (artifacts/meta.json via the normaliser, the eval report)."""
    out = {"features": list(VARIANCE_CONTEXT_FEATURES), "rv_windows_bars": list(RV_WINDOWS),
           "train_mean": [float(v) for v in mean], "train_std": [float(v) for v in std]}
    if missing is not None:
        out["n_missing_history"] = {k: int(v) for k, v in missing.items()}
    return out


__all__ = ["RV_WINDOWS", "append_context", "bar_context", "context_at", "context_size", "describe", "fit_stats",
           "missing_counts", "standardise"]
