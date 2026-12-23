"""The labels of the unsigned head (NT-320; the events: ``core.unsigned``).

For each sequence's decision bar t (its last window bar, ``anchor - 1``), each horizon of ``s`` bars
(``Config.HORIZON_STEPS``) and each event of ``Config.UNSIGNED_TARGETS``, the label is 1.0 when the event happens and
0.0 when it does not. It is computed from the bars of the prepared frame (``Close``, and ``High`` / ``Low`` for the
path events), exactly as acc_recheck_v1's ``unsigned.py`` (``TARG``):

* ``rend = C[t+s] / C[t] - 1`` (the end events and ``big20``);
* ``exc = max(max(H[t+1 .. t+s]) / C[t] - 1, 1 - min(L[t+1 .. t+s]) / C[t])`` (the path events);
* ``sigma_t = sqrt(mean(r_j^2 for j = t-59 .. t))``, ``r_j = ln(C_j / C_{j-1})`` (:func:`bar_sigma`);
* the event: ``|rend|`` or ``exc`` above ``k sigma_t sqrt(s)``, or ``|rend|`` above 20 bps.

**Only the label reads the future.** Its future part, bars t+1 .. t+s, lies inside the bars that a sequence's own
price targets read (``C[t+s] - C[t]``; ``data.windowing``): the same anchors, so the same block boundaries, purge gaps
and timestamp holes apply to it (NT-041: an anchor whose window or targets span a hole is never built). ``sigma_t``
reads only bars t-60 .. t; like the variance-context features (``data.variance_context``) a return across a hole in
the timestamps is read as an ordinary bar return.

**A label that cannot be computed is NaN** (masked by the loss and the scorer), never guessed: a bar beyond the data's
end, a non-finite close, high or low in the bars it reads, or, for the sigma events, fewer than 60 returns before t
(the first 60 bars of the data). The reference script fills those with False instead; no scored block of
acc_recheck_v1 has one.

On resampled bars (``RESAMPLE_MINUTES > 1``) the bars, the 60 returns and the horizons are the resampled ones, and
``big20`` stays 20 bps.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from neural_trade.core.unsigned import EVENT_SPECS, SIGMA_RETURNS, events_of, unknown_events


def bar_sigma(close, n_returns: int = SIGMA_RETURNS) -> np.ndarray:
    """``[n_bars]`` float64: per bar t, the root mean square of the ``n_returns`` one-bar log returns ending at t
    (bars t - n_returns .. t). NaN where one of them is missing (t < n_returns) or not finite."""
    c = np.asarray(close, dtype=np.float64).reshape(-1)
    n, w = c.shape[0], int(n_returns)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= w:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.diff(np.log(c))                          # r[j - 1] is the return of bar j
    bad = ~np.isfinite(r)
    r2 = np.where(bad, 0.0, r * r)
    cs = np.concatenate([[0.0], np.cumsum(r2)])         # cs[k] = sum of r2[0 .. k-1]
    cb = np.concatenate([[0], np.cumsum(bad)])
    t = np.arange(w, n)                                 # returns of bars t-w+1 .. t are r[t-w .. t-1]
    mean_r2 = (cs[t] - cs[t - w]) / w
    ok = (cb[t] - cb[t - w]) == 0
    out[t] = np.where(ok, np.sqrt(np.maximum(mean_r2, 0.0)), np.nan)
    return out


def _forward(x: np.ndarray, s: int, fn) -> np.ndarray:
    """``out[t] = fn(x[t+1 .. t+s])`` (NaN when a value is missing or t + s is past the end)."""
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n > s:
        view = np.lib.stride_tricks.sliding_window_view(x[1:], s)    # row t: x[t+1 .. t+s], t = 0 .. n-1-s
        out[:n - s] = fn(view, axis=1)
    return out


def _compare(stat: np.ndarray, thr: np.ndarray) -> np.ndarray:
    """1.0 where ``stat > thr``, 0.0 where not, NaN where either is missing."""
    ok = np.isfinite(stat) & np.isfinite(thr)
    out = np.full(stat.shape, np.nan, dtype=np.float64)
    out[ok] = (stat[ok] > thr[ok]).astype(np.float64)
    return out


def labels_at(df, decision_bars, horizon_steps: Sequence[int], events: Sequence[str]) -> np.ndarray:
    """``[N, n_horizons, n_events]`` float32: the labels of the decision bars ``decision_bars`` (rows of the prepared
    OHLCV frame ``df``; a sequence's decision bar is ``anchor - 1``; module docstring), per horizon (``horizon_steps``,
    bars) and event (``events``, names). NaN where not computable."""
    events = tuple(events)
    bad = unknown_events(events)
    if bad:
        raise ValueError(f"UNSIGNED_TARGETS: unknown event(s) {bad}; known: {list(EVENT_SPECS)}")
    rows = np.asarray(decision_bars, dtype=np.int64).reshape(-1)
    close = np.asarray(df["Close"], dtype=np.float64).reshape(-1)
    n = close.shape[0]
    if rows.size and (rows.min() < 0 or rows.max() >= n):
        raise ValueError(f"decision bars outside the frame's {n} bars: {int(rows.min())} .. {int(rows.max())}")
    specs = [EVENT_SPECS[e] for e in events]
    need_path = any(sp.kind == "path" for sp in specs)
    if need_path and not {"High", "Low"} <= set(df.columns):
        raise ValueError("UNSIGNED_TARGETS: the path events need the bars' High and Low columns; the frame has "
                         f"{list(df.columns)}")
    high = np.asarray(df["High"], dtype=np.float64).reshape(-1) if need_path else None
    low = np.asarray(df["Low"], dtype=np.float64).reshape(-1) if need_path else None
    sigma = bar_sigma(close)[rows] if any(sp.uses_sigma for sp in specs) else None
    c0 = close[rows]
    steps = [int(s) for s in horizon_steps]
    out = np.full((rows.size, len(steps), len(specs)), np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i, s in enumerate(steps):
            if s <= 0:
                raise ValueError(f"horizon steps must be positive, got {s}")
            inside = rows + s < n
            ahead = np.where(inside, rows + s, 0)
            rend = np.where(inside, close[ahead] / c0 - 1.0, np.nan)
            exc = None
            if need_path:
                up = _forward(high, s, np.max)[rows] / c0 - 1.0
                down = 1.0 - _forward(low, s, np.min)[rows] / c0
                exc = np.maximum(up, down)                 # NaN when either side is missing
            for e, sp in enumerate(specs):
                stat = np.abs(rend) if sp.kind == "end" else exc
                thr = (sp.k * sigma * math.sqrt(s)) if sp.uses_sigma else np.full(rows.size, sp.bps * 1e-4)
                out[:, i, e] = _compare(stat, thr)
    return out.astype(np.float32)


def labels_for_anchors(config, df, anchors) -> Optional[np.ndarray]:
    """The labels of the sequences with ``anchors`` (their decision bars are ``anchors - 1``) for
    ``Config.UNSIGNED_TARGETS`` and ``Config.HORIZON_STEPS``; None when the switch is off."""
    events = events_of(config)
    if not events:
        return None
    if df is None:
        raise ValueError("UNSIGNED_TARGETS is on: the labels need the bar frame (build the windows with the frame)")
    return labels_at(df, np.asarray(anchors, dtype=np.int64) - 1, config.HORIZON_STEPS, events)


def event_rates(labels: np.ndarray) -> np.ndarray:
    """``[N_h, E]``: the share of 1.0 among the computable labels (NaN where none is)."""
    lab = np.asarray(labels, dtype=np.float64)
    ok = np.isfinite(lab)
    n = ok.sum(axis=0)
    pos = np.where(ok, lab, 0.0).sum(axis=0)
    return np.where(n > 0, pos / np.maximum(n, 1), np.nan)


__all__ = ["bar_sigma", "event_rates", "labels_at", "labels_for_anchors"]
