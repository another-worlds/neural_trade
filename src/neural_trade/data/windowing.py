"""Sliding windows, forward targets and past-delta features (moved from DataProcessor in B9).

For an anchor bar i (the first bar AFTER the window):
    window         = close[i - LOOKBACK : i]
    last_close     = close[i - 1]
    target[k]      = close[i + h_k - 1] - last_close           (raw dollar delta, horizon h_k)
    extended[k]    = last_close - close[i - 1 - p_k]           (past delta over EXTENDED_TREND_PERIODS[k])
Targets are strictly after every input bar; see tests/test_data_processor.py.
"""
from __future__ import annotations

import numpy as np


def compute_extended_trend_features(close_values, index, periods):
    """Compute extended trend features as ABSOLUTE DELTAS (not percent-changes).

    CRITICAL: Extended trends must be in the same units as prediction targets (absolute deltas in $).
    Note: `periods` are expressed in numbers of resampled bars (i.e., multiples of `config.RESAMPLE_MINUTES` minutes).
    This ensures semantic consistency in the trend loss function.

    Previously computed as percent-changes (returns), which caused:
    - Semantic mismatch with targets (deltas in dollars)
    - Apples-to-oranges comparison in trend_loss
    - Weak/confused supervision signal

    Now computes: delta[t, t-period] = price[t] - price[t-period] (in dollars)
    This matches the target semantics exactly.

    Ensures that any period-based indexing uses integer offsets and
    guards against negative indices or out-of-bounds access.
    """
    features = []
    # Ensure we have a 1-D numpy array for safe integer indexing
    close_values = np.asarray(close_values).reshape(-1)
    n = close_values.shape[0]
    idx = int(index)
    # Clamp idx to valid range just in case
    if idx < 0:
        idx = 0
    elif idx >= n:
        idx = n - 1

    current_price = close_values[int(idx)]
    for period in periods:
        # Convert possible float periods (e.g., 60/4 -> 15.0) to int steps
        p = int(period)
        if p <= 0:
            features.append(0.0)
            continue

        ref_idx = int(idx - p)
        if ref_idx >= 0:
            past_price = close_values[ref_idx]
            # FIXED: Compute absolute delta (in dollars), not percent-change
            # This matches the semantics of targets: delta = future_price - current_price
            delta = current_price - past_price
            features.append(float(delta))
        else:
            features.append(0.0)

    return np.array(features, dtype='float32')


def input_reach(lookback, periods) -> int:
    """W, the input reach: how many bars before its anchor ``i`` a sequence's inputs read (bars ``i - W .. i - 1``).

    The window reads ``close[i - lookback : i]`` and the longest past-delta lag ``p`` of ``periods``
    (``EXTENDED_TREND_PERIODS``) reads ``close[i - 1 - p]``, so ``W = max(lookback, p + 1)``. This is D-034's W, "the
    longest finite window any consumer reads" (NT-193): the purge gap between blocks is ``W + max(H)`` bars
    (:func:`neural_trade.data.splits.purge_gap`), the first anchor is ``W`` (:func:`first_anchor`) and a hole within
    ``W`` bars before an anchor drops it (:func:`anchor_positions`). The direction skip's lags are read inside the
    window, so they never exceed it.

    Not counted: the volatility context (``VARIANCE_CONTEXT``, trailing windows of up to 1,440 bars,
    ``data.variance_context``). By D-034 it is a state that reads its past as it does live: no later label reaches a
    gradient, an epoch choice or a calibrator through it, and counting it would move every block of the default
    setup."""
    longest = int(max(periods)) if len(periods) else 0
    return int(max(int(lookback), longest + 1))


def first_anchor(lookback, periods) -> int:
    """The first anchor bar (the first bar after the window) a sequence can have: its inputs read the
    :func:`input_reach` ``W`` bars before it, so ``i >= W``. (Before NT-041 it was ``max(lookback, p)``: with
    ``p >= lookback`` the first anchor's longest lag fell before the data and was filled with 0.0; the
    reference setup, p = 20 < lookback = 60, is unchanged.)"""
    return input_reach(lookback, periods)


def sequence_counts(config, n_bars):
    """``(n_total, dropped)``: the sequences ``n_bars`` bars give, and how many of the OLDEST
    ``Config.MAX_SEQUENCE_COUNT`` drops (0 without a cap). Pass ``dropped`` as ``first_seq`` to the
    window builders to build only the kept (newest) sequences (NT-177)."""
    start = first_anchor(config.LOOKBACK, config.EXTENDED_TREND_PERIODS)
    step = int(max(1, getattr(config, "WINDOW_STEP", 1)))
    end = int(n_bars - (int(max(config.HORIZON_STEPS)) - 1))
    total = len(range(start, end, step))
    cap = getattr(config, "MAX_SEQUENCE_COUNT", None)
    return total, (max(0, total - int(cap)) if cap else 0)


def anchor_positions(config, n_bars, gap_before=None):
    """Every anchor (the first bar after a window; the loop variable of the window builders) of ``n_bars`` bars, in
    order, WINDOW_STEP apart. ``gap_before`` (a bool array of ``n_bars``: True where a bar follows a hole in the
    timestamps, ``data.gaps.gap_flags``) drops each anchor whose window, past-delta lags or targets would span a
    hole (NT-041, GAP_POLICY "drop"); without it every anchor is kept and the result is
    ``range(start, end, step)`` exactly."""
    start = first_anchor(config.LOOKBACK, config.EXTENDED_TREND_PERIODS)
    step = int(max(1, getattr(config, "WINDOW_STEP", 1)))
    end = int(n_bars - (int(max(config.HORIZON_STEPS)) - 1))
    anchors = np.arange(start, end, step, dtype=np.int64)
    if gap_before is None or not len(anchors) or not np.any(gap_before):
        return anchors
    # bars an anchor i reads: i - back .. i + max(H) - 1; a hole between two of them is a flag at j in (lo, hi]
    back = input_reach(config.LOOKBACK, config.EXTENDED_TREND_PERIODS)
    forward = int(max(config.HORIZON_STEPS)) - 1
    prefix = np.cumsum(np.asarray(gap_before, dtype=np.int64))
    lo = anchors - back
    hi = anchors + forward
    return anchors[prefix[hi] - prefix[lo] == 0]


def make_sequences_with_extended_trends(config, close_array, lookback, *, first_seq=0, anchors=None):
    """``first_seq``: skip that many leading sequences (their anchors are never built); the rest
    are identical to the same rows of the full result. ``anchors`` (:func:`anchor_positions`, possibly cut): the
    exact anchor list to build, in place of the consecutive range (``first_seq`` is then 0)."""
    X, y, last_close, extended_trends = [], [], [], []
    # Ensure start index is an integer even if periods are provided as floats
    start_idx = first_anchor(lookback, config.EXTENDED_TREND_PERIODS)
    step = int(max(1, getattr(config, 'WINDOW_STEP', 1)))

    horizon_steps = [int(h) for h in getattr(config, 'HORIZON_STEPS', [1, 5, 15])]
    if not horizon_steps:
        raise ValueError("Config.HORIZON_STEPS must be a non-empty list of positive integers")
    if any(h <= 0 for h in horizon_steps):
        raise ValueError(f"Invalid horizon steps: {horizon_steps}")
    max_h = int(max(horizon_steps))

    # Ensure targets are within bounds for all horizons
    end_idx = int(len(close_array) - (max_h - 1))

    positions = range(start_idx + int(first_seq) * step, end_idx, step) if anchors is None else anchors
    for i in positions:
        i = int(i)
        window = close_array[i-lookback:i]
        # Targets (Option A): predict DELTAS relative to last_close at time t.
        #   delta_h = close[t+h] - last_close[t]
        # This is more stationary than absolute price and aligns with trading semantics.
        lc = float(close_array[i - 1])
        target = np.array([float(close_array[i + (h - 1)]) - lc for h in horizon_steps], dtype='float32')
        ext_features = compute_extended_trend_features(close_array, int(i-1), config.EXTENDED_TREND_PERIODS)
        X.append(window)
        y.append(target)
        last_close.append(close_array[i-1])
        extended_trends.append(ext_features)

    return (
        np.array(X, dtype='float32'),
        np.array(y, dtype='float32'),
        np.array(last_close, dtype='float32'),
        np.array(extended_trends, dtype='float32')
    )


#: bar series a window may carry, in channel order (Config.INPUT_SERIES is a subsequence);
#: keys = the standardised OHLCV frame's column names (data.loaders.validate_ohlcv_frame)
SERIES_COLUMNS = {"open": "Open", "high": "High", "low": "Low", "close": "Close",
                  "volume": "Volume"}


def frame_series(config, df) -> dict:
    """``{series name: float32 array}`` for the configured ``Config.INPUT_SERIES`` of a
    standardised OHLCV frame (NT-047)."""
    return {name: df[SERIES_COLUMNS[name]].to_numpy(dtype="float32")
            for name in (getattr(config, "INPUT_SERIES", None) or ["close"])}


def make_multichannel_windows(config, series: dict, lookback, *, first_seq=0, anchors=None):
    """Input windows ``[N, lookback, C]`` over the ``Config.INPUT_SERIES`` channels (NT-047).

    ``series`` maps each configured series name to its bar array (:func:`frame_series`); the
    anchors (start, end, step and count) are exactly those of
    :func:`make_sequences_with_extended_trends`, so window k here and window k there end at
    the same decision bar (asserted by the processor). Every channel's window ends at the
    decision bar; the close channel equals the close window bit-for-bit."""
    names = list(getattr(config, "INPUT_SERIES", None) or ["close"])
    arrays = [np.asarray(series[name], dtype="float32").reshape(-1) for name in names]
    n = arrays[0].shape[0]
    if any(a.shape[0] != n for a in arrays):
        raise ValueError("all INPUT_SERIES arrays must have the same length")
    start_idx = first_anchor(lookback, config.EXTENDED_TREND_PERIODS)
    step = int(max(1, getattr(config, "WINDOW_STEP", 1)))
    end_idx = int(n - (int(max(config.HORIZON_STEPS)) - 1))
    positions = range(start_idx + int(first_seq) * step, end_idx, step) if anchors is None else anchors
    X = [np.stack([a[int(i) - lookback:int(i)] for a in arrays], axis=-1) for i in positions]
    return np.array(X, dtype="float32")


def sequence_anchor_bars(config, n_bars, n_total_seq=None, seq_index=None):
    """Bar index of each sequence's LAST input bar (its decision bar), for ``make_sequences_with_extended_trends``.

    Sequence k (after the MAX_SEQUENCE_COUNT cap kept the newest ones) ends at bar
    ``start + (k + dropped) * step - 1``. ``n_total_seq`` is the uncapped sequence count
    (derived from ``n_bars`` when omitted); ``seq_index`` selects sequences (default all kept).
    """
    start = first_anchor(config.LOOKBACK, config.EXTENDED_TREND_PERIODS)
    step = int(max(1, getattr(config, "WINDOW_STEP", 1)))
    end = int(n_bars - (int(max(config.HORIZON_STEPS)) - 1))
    total = len(range(start, end, step)) if n_total_seq is None else int(n_total_seq)
    cap = getattr(config, "MAX_SEQUENCE_COUNT", None)
    dropped = max(0, total - int(cap)) if cap else 0
    kept = total - dropped
    k = np.arange(kept) if seq_index is None else np.asarray(seq_index, dtype=int)
    return start + (k + dropped) * step - 1


def make_inference_windows(close_array, lookback, *, extended_trend_periods=None):
    """Windows for PREDICTION: every complete window, including the latest, with no targets.

    ``make_sequences_with_extended_trends`` needs max(HORIZON_STEPS) future bars per window,
    so it can never produce the window ending at the newest bar - the one a live prediction
    needs. Returns ``(X [N, lookback], last_close [N], extended [N, len(periods)])`` for the
    anchors ``lookback .. len(close)`` (the last window ends at the final bar).
    """
    close = np.asarray(close_array, dtype="float32").reshape(-1)
    periods = [int(p) for p in (extended_trend_periods or [])]
    start = first_anchor(lookback, periods)
    if len(close) < start:
        raise ValueError(f"need at least {start} bars, got {len(close)}")
    X, lc, ext = [], [], []
    for i in range(start, len(close) + 1):
        X.append(close[i - lookback:i])
        lc.append(close[i - 1])
        ext.append(compute_extended_trend_features(close, i - 1, periods) if periods else np.zeros(0, "float32"))
    return (np.array(X, dtype="float32"), np.array(lc, dtype="float32"),
            np.array(ext, dtype="float32").reshape(len(X), len(periods)))


def make_inference_input_windows(config, df):
    """:func:`make_inference_windows` over the configured ``Config.INPUT_SERIES`` (NT-047).

    ``df`` is a standardised OHLCV frame. Returns ``(X, last_close, extended)`` with ``X``
    ``[N, LOOKBACK]`` (close-only mode: exactly :func:`make_inference_windows`) or
    ``[N, LOOKBACK, C]``; ``last_close`` is always the close channel's last bar. With
    ``Config.VARIANCE_CONTEXT`` (NT-306) the raw variance-context channels of each window's last bar
    follow the C series channels (``[N, LOOKBACK, C + 7]``), as in training."""
    names = list(getattr(config, "INPUT_SERIES", None) or ["close"])
    close = df["Close"].to_numpy(dtype="float32")
    Xc, lc, ext = make_inference_windows(close, config.LOOKBACK,
                                         extended_trend_periods=config.EXTENDED_TREND_PERIODS)
    if names == ["close"]:
        return Xc, lc, ext
    arrays = [df[SERIES_COLUMNS[name]].to_numpy(dtype="float32") for name in names]
    start = first_anchor(config.LOOKBACK, [int(p) for p in config.EXTENDED_TREND_PERIODS])
    X = np.stack([np.stack([a[i - config.LOOKBACK:i] for a in arrays], axis=-1)
                  for i in range(start, len(close) + 1)]).astype("float32")
    from neural_trade.data.variance_context import append_context, context_at, context_size

    if context_size(config):
        X = append_context(X, context_at(df, np.arange(start, len(close) + 1)))
    return X, lc, ext
