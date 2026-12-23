"""DataProcessor: the data pipeline facade (moved from model.py in Phase B9).

load (DataLoaders registry, Config.DATA_LOADER) -> preprocess (Preprocessors registry,
Config.PREPROCESSORS, in order) -> validate -> windows + forward targets -> purged
train | val | cal | test split -> target scaler and window normaliser fit on TRAIN only.
The public methods and return values are those of the original class.
"""
from __future__ import annotations

import logging

import math
from typing import Optional

import numpy as np
import pandas as pd

from neural_trade.data.loaders import validate_ohlcv_frame
from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler, transform_targets
from neural_trade.data.plan import make_plan
from neural_trade.data.splits import FoldIndices, make_purged_splits
from neural_trade.data.unsigned_targets import labels_for_anchors
from neural_trade.data.variance_context import append_context, context_at, context_size, missing_counts
from neural_trade.data.windowing import (compute_extended_trend_features, frame_series, make_multichannel_windows,
                                         make_sequences_with_extended_trends, sequence_counts)

logger = logging.getLogger(__name__)


#: The default protected span, in days (``Config.DATA_END_PROTECTED_DAYS``'s default). On a file that spans at least
#: this long the span cannot be lowered (NT-091).
DEFAULT_PROTECTED_DAYS = 64.0


def _as_file_time(value, ts):
    """``value`` as a timestamp comparable with the frame's ``timestamp`` column (its time zone or none)."""
    end = pd.Timestamp(value)
    tz = getattr(ts.dtype, "tz", None)
    if end.tzinfo is None and tz is not None:
        end = end.tz_localize(tz)
    elif end.tzinfo is not None and tz is None:
        end = end.tz_localize(None)
    return end


def default_test_block_start(df, config):
    """The first bar the test block of the default layout's latest fold reads (its earliest input bar), on ``df``'s
    bars: the block notebooks 02 to 05 report (NT-091). The default layout is ``Config()``'s, on bars of the run's own
    size (``RESAMPLE_MINUTES``). ``None`` when the default layout cannot be placed on ``df`` (too few bars)."""
    from neural_trade.core.config import Config
    from neural_trade.data.windowing import input_reach

    ref = Config()
    if int(getattr(config, "RESAMPLE_MINUTES", 1) or 1) != int(ref.RESAMPLE_MINUTES):
        ref = ref.copy(RESAMPLE_MINUTES=int(config.RESAMPLE_MINUTES))
    try:
        plan = make_plan(ref, df)
        test = plan.anchors[plan.fold(-1).test]
    except (ValueError, IndexError):
        return None
    if not len(test):
        return None
    first_bar = max(0, int(np.min(test)) - input_reach(ref.LOOKBACK, ref.EXTENDED_TREND_PERIODS))
    return df["timestamp"].iloc[first_bar]


def protected_start(df, config):
    """``(start, why)``: where the protected dev/test span of ``df`` (the preprocessed frame of the WHOLE file) begins
    for ``config``, and the reason it begins there; ``DATA_END`` must fall before ``start``. Raises ValueError when
    ``config`` lowers ``DATA_END_PROTECTED_DAYS`` on a file that spans at least the default protected span (NT-091).

    The rule (NT-091, D-020), one home for every path (:func:`apply_data_end`):

    * a file that spans at least :data:`DEFAULT_PROTECTED_DAYS` days: the file's last ``DATA_END_PROTECTED_DAYS``
      days, which may be raised but not lowered below the default;
    * a shorter file: the last ``DATA_END_PROTECTED_DAYS`` days, and at least the test block of the default layout's
      latest fold (:func:`default_test_block_start`), the block notebooks 02 to 05 report. When the default layout
      cannot be placed on the file, the whole file is protected (no ``DATA_END`` is allowed)."""
    ts = df["timestamp"]
    first, last = ts.min(), ts.max()
    days = float(getattr(config, "DATA_END_PROTECTED_DAYS", DEFAULT_PROTECTED_DAYS))
    span_days = (last - first).total_seconds() / 86400.0
    by_days = last - pd.Timedelta(days=days)
    if span_days >= DEFAULT_PROTECTED_DAYS:
        if days < DEFAULT_PROTECTED_DAYS:
            raise ValueError(
                f"DATA_END_PROTECTED_DAYS={days:g} is below the default ({DEFAULT_PROTECTED_DAYS:g}) against a file "
                f"spanning {span_days:.1f} days; only a file shorter than the default protected span may lower it "
                "(D-020, NT-091)")
        return by_days, f"the file's last {days:g} days start at {by_days}"
    block = default_test_block_start(df, config)
    if block is None:
        return first, (f"the file spans {span_days:.1f} days, too few bars to place the default layout's latest "
                       "fold, so the whole file is protected")
    if block < by_days:
        return block, (f"the test block of the default layout's latest fold (the block notebooks 02 to 05 report) "
                       f"starts at {block}, before the file's last {days:g} days ({by_days})")
    return by_days, f"the file's last {days:g} days start at {by_days}"


def apply_data_end(df, config):
    """Slice ``df`` (already preprocessed, sorted by timestamp) to end at ``Config.DATA_END``, taken
    BEFORE ``MAX_SEQUENCE_COUNT`` trims from the end of the slice (NT-088 screen mode: trials pick a
    volatility regime anywhere in history, not only the file's newest bars). ``None`` (the default): no
    slicing, today's behaviour (the newest data, with the fold layout's own test block).

    Refuses a ``DATA_END`` that falls within the protected dev/test span (:func:`protected_start`: the file's last
    ``DATA_END_PROTECTED_DAYS`` days, not lowerable on a file of at least 64 days, and on a shorter file at least the
    default layout's test block), so no run can train on the held-out period (D-020). This is the rule's only home
    (NT-091): a plain Config, a scenario, a screen and the CLI all load their bars through it.

    A configuration read back from a stored run (``Config.from_stored_dict``, :func:`is_stored_record`) is not
    refused: reading or rescoring a stored run keeps working, and the refusal is logged as a warning."""
    data_end = getattr(config, "DATA_END", None)
    if data_end is None:
        return df
    ts = df["timestamp"]
    try:
        end = _as_file_time(data_end, ts)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"DATA_END={data_end!r} is not a valid timestamp: {exc}") from exc
    refusal = None
    try:
        start, why = protected_start(df, config)
    except ValueError as exc:
        refusal = str(exc)
    else:
        if end >= start:
            refusal = (f"DATA_END={data_end} falls within the protected dev/test span: {why} (last bar {ts.max()}); "
                       "choose an earlier DATA_END, or the run's dev/test period could leak into training (D-020)")
    if refusal is not None:
        if not is_stored_record(config):
            raise ValueError(refusal)
        logger.warning("a stored run's configuration would be refused today (NT-091), read as recorded: %s", refusal)
    sliced = df[ts <= end]
    if sliced.empty:
        raise ValueError(f"DATA_END={data_end} is before the data starts ({ts.min()})")
    return sliced.reset_index(drop=True)


def is_stored_record(config) -> bool:
    """Whether ``config`` was read back from a stored run or bundle (``Config.from_stored_dict``, NT-091)."""
    return bool(getattr(config, "_stored_record", False))


def _select_fold(folds, index):
    """The fold at ``index`` of make_purged_splits' list (folds with an empty train block are omitted,
    so index -1 is always the latest; an out-of-range positive index is an error)."""
    try:
        return folds[index]
    except IndexError:
        raise ValueError(f"FOLD_INDEX={index} but only {len(folds)} usable folds exist") from None


def split_arrays(config, read_csv_kwargs=None):
    """RAW (unscaled) CLOSE windows, targets, last closes and trend features of every block of
    the configured fold: ``{"train": {...}, "val": {...}, "cal": {...}, "test": {...}, "fold": FoldIndices}``.
    Every consumer of these blocks (baselines, realized vol, backtests) reads close windows;
    the model's multi-series input (Config.INPUT_SERIES, NT-047) is built by ``prepare_datasets``.

    Deterministic given the config, so any saved run can rebuild its splits (baselines,
    backtests, re-evaluation) without having stored them.
    """
    dp = DataProcessor(config)
    df, close = dp.load_and_prepare_data(read_csv_kwargs=read_csv_kwargs)
    # NT-041: one plan decides the anchors (the hole policy, the MAX_SEQUENCE_COUNT cap) and the folds; NT-177:
    # only the sequences the fold reads are windowed
    plan = make_plan(config, df)
    fold = plan.fold(int(getattr(config, "FOLD_INDEX", -1)))
    lo, hi = plan.read(fold)
    anchors = plan.anchors[lo:hi]
    fold = _shift_fold(fold, lo)
    X, y, lc, ext = make_sequences_with_extended_trends(config, close, config.LOOKBACK, anchors=anchors)
    # model-input windows (NT-047): identical to X in close-only mode, [N, L, C] otherwise
    series_names = list(getattr(config, "INPUT_SERIES", None) or ["close"])
    Xm = X if series_names == ["close"] else make_multichannel_windows(
        config, frame_series(config, df), config.LOOKBACK, anchors=anchors)
    if context_size(config):
        # NT-306: the raw variance-context channels ride after the series channels (the run's normaliser
        # standardises them), so X_model is the window the model was trained on
        Xm = append_context(Xm, context_at(df, anchors))
    out = {"fold": fold, "close": close, "df": df, "gaps": plan.gaps}
    for name in ("train", "val", "cal", "test"):
        idx = getattr(fold, name)
        out[name] = {"X": X[idx], "X_model": Xm[idx], "y": y[idx], "last_close": lc[idx],
                     "extended_trends": ext[idx], "index": idx,
                     "anchor_bar": (anchors[idx] - 1).astype(int)}   # bar positions, the platform int as before (int32 on Windows)
    return out


def _split_unsigned(config, unsigned, n_sequences: int, fold) -> Optional[dict]:
    """NT-320: the unsigned labels of each block (``{"train", "val", "cal", "test"}``), or None without
    ``Config.UNSIGNED_TARGETS``. Refuses a head without labels for every sequence."""
    from neural_trade.core.unsigned import head_on
    if not head_on(config):
        return None
    if unsigned is None or len(unsigned) != n_sequences:
        raise ValueError("UNSIGNED_TARGETS is set: pass unsigned= (the labels of the same sequences; "
                         "DataProcessor.build_windows(close, df) keeps them as ._unsigned), got "
                         f"{None if unsigned is None else len(unsigned)} rows for {n_sequences} sequences")
    return {name: np.asarray(unsigned)[getattr(fold, name)] for name in ("train", "val", "cal", "test")}


def _shift_fold(fold: FoldIndices, lo: int) -> FoldIndices:
    """``fold`` with its indices counted from sequence ``lo`` (the first one its windows hold)."""
    if not lo:
        return fold
    return FoldIndices(fold.fold, fold.gap, fold.train - lo, fold.val - lo, fold.cal - lo, fold.test - lo)


class DataProcessor:
    def __init__(self, config):
        self.config = config
        self.target_scaler = None
        self.input_scaler = None

    def clean_numeric(self, series):
        return series.astype(str).str.replace(r'[\$,]', '', regex=True).replace('', np.nan).astype(float)

    def load_raw(self, read_csv_kwargs: Optional[dict] = None, **loader_kwargs):
        """Raw frame from the configured loader (Config.DATA_LOADER)."""
        from neural_trade.data.loaders_registry import DataLoaders

        name = getattr(self.config, 'DATA_LOADER', 'csv')
        if name == 'csv':
            loader_kwargs['read_csv_kwargs'] = read_csv_kwargs
        return DataLoaders.build(name, self.config, **loader_kwargs)

    def preprocess(self, df):
        """Apply Config.PREPROCESSORS in order, then validate the standardised frame."""
        from neural_trade.data.preprocessors_registry import run_preprocessors

        return validate_ohlcv_frame(run_preprocessors(df, self.config),
                                    bar_minutes=getattr(self.config, 'RESAMPLE_MINUTES', None))

    def load_and_prepare_data(self, read_csv_kwargs: Optional[dict] = None, **loader_kwargs):
        """Load and prepare minute-level data; returns ``(df, close_values float32)``.

        ``read_csv_kwargs`` is passed through to ``pd.read_csv`` for the csv loader.
        """
        return self.prepare_frame(self.preprocess(self.load_raw(read_csv_kwargs, **loader_kwargs)))

    def prepare_frame(self, df):
        """:meth:`load_and_prepare_data` from an already loaded and preprocessed frame of the WHOLE file (``df`` is
        not changed): the ``DATA_END`` slice and its checks (:func:`apply_data_end`), then ``(df, close_values)``. A
        caller that prepares several ``DATA_END`` slices of one file (NT-091, screen mode) loads and preprocesses it
        once and slices it here; the result is the one :meth:`load_and_prepare_data` gives."""
        df = apply_data_end(df, self.config)
        logger.info(f"Dataset length after cleaning: {len(df)}")
        logger.info('%s %s %s %s', "Date range after cleaning:", df['Date'].min(), "to", df['Date'].max())

        if len(df) < self.config.LOOKBACK + 2:
            raise ValueError(f"Not enough rows ({len(df)}) for lookback={self.config.LOOKBACK}")

        return df, df['Close'].values.astype('float32')

    def compute_extended_trend_features(self, close_values, index, periods):
        return compute_extended_trend_features(close_values, index, periods)

    def make_sequences_with_extended_trends(self, close_array, lookback):
        return make_sequences_with_extended_trends(self.config, close_array, lookback)

    def build_windows(self, close_values, df=None):
        """Sliding windows/targets (:func:`make_sequences_with_extended_trends`) trimmed to
        ``MAX_SEQUENCE_COUNT`` (most recent kept): the part of :meth:`prepare_datasets` that loops
        every bar and is therefore worth caching. A pure function of ``self.config`` and
        ``close_values`` (every field it reads - LOOKBACK, HORIZON_STEPS, EXTENDED_TREND_PERIODS,
        WINDOW_STEP, MAX_SEQUENCE_COUNT - is part of :func:`neural_trade.experiments.dataset.data_key`),
        so a caller that trains many configurations sharing a data key (NT-088 screen mode) can build
        it once and reuse it across all of them, only redoing the split/scale/normalise step below.

        Returns ``(X_seq, y_seq, last_close_seq, extended_trends, X_model)``: ``X_model`` is the model
        input (NT-047), ``X_seq`` itself in close-only mode, otherwise the [N, LOOKBACK, C] windows over
        ``Config.INPUT_SERIES`` built from ``df`` (required then; INPUT_SERIES is part of the data key).
        """
        # NT-177: only the newest MAX_SEQUENCE_COUNT sequences are built (the oldest are never windowed).
        # NT-041: with the bar frame the plan also applies the hole policy and, for the timed layout, windows only
        # the span the chosen fold reads (remembered for prepare_datasets_from_windows)
        self._plan = self._lo = None
        self._context = None
        self._unsigned = None   # NT-320: the unsigned labels of the same sequences (UNSIGNED_TARGETS only)
        self._anchors = None    # NT-320: the sequences' anchors (with the bar frame), for labels computed later
        if df is not None:
            plan = make_plan(self.config, df)
            lo, hi = plan.read(plan.fold(int(getattr(self.config, "FOLD_INDEX", -1))))
            self._plan, self._lo = plan, lo
            anchors, n_total, dropped = plan.anchors[lo:hi], plan.n_total, 0
            self._anchors = anchors
            X_seq, y_seq, last_close_seq, extended_trends = make_sequences_with_extended_trends(
                self.config, close_values, self.config.LOOKBACK, anchors=anchors
            )
        else:
            anchors = None
            n_total, dropped = sequence_counts(self.config, len(close_values))
            X_seq, y_seq, last_close_seq, extended_trends = make_sequences_with_extended_trends(
                self.config, close_values, self.config.LOOKBACK, first_seq=dropped
            )
        logger.info(f"Sequences with extended trends: {X_seq.shape}, {y_seq.shape}, Extended: {extended_trends.shape}")

        # Model input windows (NT-047): the close windows themselves in close-only mode
        # (Config.INPUT_SERIES == ['close']: the pre-NT-047 path, bit-for-bit), otherwise
        # [N, LOOKBACK, C] over the configured series, on the SAME anchors. The raw close
        # windows (X_seq) stay what every downstream consumer of "raw windows" reads
        # (conformal realized vol, baselines, backtests).
        series_names = list(getattr(self.config, 'INPUT_SERIES', None) or ['close'])
        if series_names == ['close']:
            X_model = X_seq
        else:
            if df is None:
                raise ValueError(f"INPUT_SERIES={series_names} needs the bar frame: call build_windows(close, df)")
            X_model = make_multichannel_windows(self.config, frame_series(self.config, df),
                                                self.config.LOOKBACK, first_seq=dropped, anchors=anchors)
            if X_model.shape[0] != X_seq.shape[0]:
                raise RuntimeError(f"model windows ({X_model.shape[0]}) and close windows "
                                   f"({X_seq.shape[0]}) disagree - a windowing bug")

        if context_size(self.config) and anchors is not None:
            # NT-306: the raw variance-context features of each sequence's decision bar (not part of the
            # returned windows, so a cache of build_windows keyed by data_key stays valid either way)
            self._context = context_at(df, anchors)
        if anchors is not None:
            # NT-320: the labels of the unsigned events at each sequence's decision bar ([N, H, E], NaN masked);
            # None without Config.UNSIGNED_TARGETS
            self._unsigned = labels_for_anchors(self.config, df, anchors)

        if n_total > len(X_seq):
            logger.info(f"[OK] Limited sequence set from {n_total} to {len(X_seq)} (most recent window)")
        return X_seq, y_seq, last_close_seq, extended_trends, X_model

    def prepare_datasets(self, df, close_values):
        X_seq, y_seq, last_close_seq, extended_trends, X_model = self.build_windows(close_values, df)
        unsigned_kw = {} if self._unsigned is None else {"unsigned": self._unsigned}   # NT-320
        if self._context is None:
            return self.prepare_datasets_from_windows(X_seq, y_seq, last_close_seq, extended_trends, X_model=X_model,
                                                      **unsigned_kw)
        return self.prepare_datasets_from_windows(X_seq, y_seq, last_close_seq, extended_trends, X_model=X_model,
                                                  context=self._context, **unsigned_kw)

    def prepare_datasets_from_windows(self, X_seq, y_seq, last_close_seq, extended_trends, X_model=None, *,
                                      context=None, unsigned=None):
        """The fold split, target scaling and window normalisation of :meth:`prepare_datasets`, given
        already-built (and, for MAX_SEQUENCE_COUNT, already-trimmed) windows. Splitting an array by
        index and fitting a scaler on it is cheap next to building the windows themselves (no
        per-bar Python loop), so a caller that caches :meth:`build_windows` per data key (NT-088)
        still pays this part once per trial - the fields it reads beyond the window/data_key ones
        (N_FOLDS, VAL_FRACTION, CAL_FRACTION, WINDOW_STEP, BATCH_SIZE, WINDOW_NORMALIZER, WINDOW_SIGMA_FLOOR,
        FOLD_INDEX) may differ per trial even when the data key does not.

        ``context`` (NT-306, required when ``Config.VARIANCE_CONTEXT`` is on): the ``[N, 7]`` raw
        variance-context features of the same sequences (``data.variance_context.context_at``, kept by
        :meth:`build_windows` as ``self._context``); they are appended to the model windows as extra
        channels and standardised by the normaliser on the training block's anchors only.

        ``unsigned`` (NT-320, required when ``Config.UNSIGNED_TARGETS`` is non-empty): the ``[N, H, E]`` labels of
        the unsigned events at the same sequences (``data.unsigned_targets.labels_for_anchors``, kept by
        :meth:`build_windows` as ``self._unsigned``); split by the same fold into ``self.unsigned_labels`` and the
        ``unsigned`` entries of ``val_block`` and ``cal_block``.
        """
        series_names = list(getattr(self.config, 'INPUT_SERIES', None) or ['close'])
        if X_model is None:
            if series_names != ['close']:
                raise ValueError(f"INPUT_SERIES={series_names}: pass X_model from build_windows(close, df)")
            X_model = X_seq
        n_context = context_size(self.config)
        if n_context:
            if context is None or len(context) != X_seq.shape[0]:
                raise ValueError("VARIANCE_CONTEXT is on: pass context= (the raw features of the same sequences, "
                                 "DataProcessor.build_windows(close, df) keeps them as ._context); this path "
                                 "(for example the screen's window cache) does not build them")
            X_model = append_context(X_model, context)
        logger.info("[INFO] Dataset Statistics:")
        logger.info(f"   Total sequences: {X_seq.shape[0]}")

        # Four-way PURGED chronological split: train | gap | val | gap | cal | gap | test.
        #   train -> gradients and the target scaler;  val -> early stopping / checkpoint / LR;
        #   cal   -> post-hoc calibration (temperature, conformal);  test -> reported once.
        # Previously the last TimeSeriesSplit fold was BOTH validation and test with no gap:
        # 79 "validation" windows contained bars that were training labels, model selection
        # happened on the test set, and calibration was fit on the test set too.
        plan = getattr(self, '_plan', None)
        if plan is not None and getattr(self.config, 'FOLD_LAYOUT', 'tscv') == 'tscv' and                 X_seq.shape[0] != plan.n_sequences:
            plan = None                 # windows from elsewhere than this plan: cut them by count, as before
        if plan is not None or getattr(self.config, 'FOLD_LAYOUT', 'tscv') == 'timed':
            if plan is None:
                raise ValueError("FOLD_LAYOUT 'timed' places the folds by timestamps: build the windows with "
                                 "this DataProcessor's build_windows(close, df) (or prepare_datasets), not a "
                                 "cache made elsewhere")
            fold = _shift_fold(plan.fold(int(getattr(self.config, 'FOLD_INDEX', -1))), self._lo)
        else:
            fold = make_purged_splits(
                X_seq.shape[0],
                lookback=self.config.LOOKBACK,
                horizon_steps=self.config.HORIZON_STEPS,
                window_step=int(max(1, getattr(self.config, 'WINDOW_STEP', 1))),
                n_folds=int(getattr(self.config, 'N_FOLDS', 5)),
                val_fraction=float(getattr(self.config, 'VAL_FRACTION', 0.066)),
                cal_fraction=float(getattr(self.config, 'CAL_FRACTION', 0.066)),
                extended_trend_periods=self.config.EXTENDED_TREND_PERIODS,     # the gap is W + max(H) (NT-193)
            )
            fold = _select_fold(fold, int(getattr(self.config, 'FOLD_INDEX', -1)))
        self.fold = fold
        self.unsigned_labels = _split_unsigned(self.config, unsigned, X_seq.shape[0], fold)   # NT-320 (None: off)

        def _take(idx):
            return X_model[idx], y_seq[idx], last_close_seq[idx], extended_trends[idx]

        X_train_seq, y_train, last_close_train, extended_trends_train = _take(fold.train)
        X_val_seq, y_val, last_close_val, extended_trends_val = _take(fold.val)
        X_cal_seq, y_cal, last_close_cal, extended_trends_cal = _take(fold.cal)
        X_test_seq, y_test, last_close_test, extended_trends_test = _take(fold.test)

        train_batches = math.ceil(X_train_seq.shape[0] / self.config.BATCH_SIZE)
        test_batches = math.ceil(X_test_seq.shape[0] / self.config.BATCH_SIZE)
        logger.info(f"   Train sequences: {X_train_seq.shape[0]} (batches/epoch: {train_batches})")
        logger.info(f"   Val sequences:   {X_val_seq.shape[0]}   Cal sequences: {X_cal_seq.shape[0]}   "
              f"(purge gap: {fold.gap} sequences, fold {fold.fold})")
        logger.info(f"   Test sequences:  {X_test_seq.shape[0]} (batches: {test_batches})")

        # Targets are multi-horizon [N, 3]: one scaler, fit on TRAIN only, shared across horizons.
        target_scaler = fit_target_scaler(y_train)
        y_train_scaled = transform_targets(target_scaler, y_train)
        y_val_scaled = transform_targets(target_scaler, y_val)
        y_cal_scaled = transform_targets(target_scaler, y_cal)
        y_test_scaled = transform_targets(target_scaler, y_test)

        # Window normalisation (Config.WINDOW_NORMALIZER, default window_relative:
        # (x - last_close) / target_scale). The previous per-lag-position StandardScaler z-scored the
        # absolute price LEVEL, so the model's dominant signal was "where is BTC vs. its multi-week
        # mean" - noise w.r.t. a delta target. See neural_trade.data.scaling.
        normalizer_kind = getattr(self.config, 'WINDOW_NORMALIZER', 'window_relative')
        # NT-107 (window_sigma): the horizons and the floor of each window's own scale, and the training windows'
        # last closes for its level-free sigma feature (fit on TRAIN only, like everything else here)
        sigma_kw = ({"horizon_steps": list(self.config.HORIZON_STEPS),
                     "sigma_floor": float(self.config.WINDOW_SIGMA_FLOOR), "last_close": last_close_train}
                    if normalizer_kind == 'window_sigma' else {})
        normalizer = WindowNormalizer.fit(normalizer_kind,
                                          X_train_seq, target_scaler,
                                          input_series=series_names if X_train_seq.ndim == 3 else None,
                                          **({"n_context": n_context} if n_context else {}), **sigma_kw)
        if n_context:
            normalizer.context_missing = missing_counts(context, {name: getattr(fold, name)
                                                                  for name in ("train", "val", "cal", "test")})
            logger.info("Variance context (NT-306): sequences with missing history per block %s",
                        normalizer.context_missing)
        if normalizer_kind == 'window_sigma':
            normalizer.sigma_floored = {name: normalizer.sigma_floored_count(block) for name, block in
                                        (("train", X_train_seq), ("val", X_val_seq), ("cal", X_cal_seq),
                                         ("test", X_test_seq))}
            logger.info("Scale-free inputs (NT-107, window_sigma): sigma feature train mean %.4f std %.4f, windows at "
                        "the scale floor %g per block %s", normalizer.sigma_mean, normalizer.sigma_std,
                        normalizer.sigma_floor, normalizer.sigma_floored)
        input_scale = normalizer.scale
        _normalise = normalizer.transform

        X_train_seq_scaled = _normalise(X_train_seq, last_close_train)
        X_test_seq_scaled = _normalise(X_test_seq, last_close_test)
        input_scaler = normalizer.per_lag  # None for window_relative (nothing to persist)

        # NT-028: the target scaler is no longer dumped here. Nothing loads SCALER_PATH (the serving
        # bundle carries the target scale in meta.json); train_and_evaluate writes it into a run
        # directory only, so a run without a RunContext leaves no unread file behind.

        # Keep references for programmatic use without changing the return signature.
        self.target_scaler = target_scaler
        self.input_scaler = input_scaler
        self.input_scale = input_scale
        self.normalizer = normalizer
        # Validation and calibration blocks, consumed by train_and_evaluate.
        # RAW close windows for the consumers of "raw windows" (conformal realized vol,
        # baselines, backtests): in multi-series mode (NT-047) that is the close CHANNEL of
        # the model windows (identical to the close windows: same anchors).
        def _raw_close(Xb):
            return Xb if Xb.ndim == 2 else np.ascontiguousarray(Xb[..., series_names.index('close')])

        self.val_block = dict(X=_normalise(X_val_seq, last_close_val), y_scaled=y_val_scaled, y_raw=y_val,
                              last_close=last_close_val, extended_trends=extended_trends_val)
        self.cal_block = dict(X=_normalise(X_cal_seq, last_close_cal), y_scaled=y_cal_scaled, y_raw=y_cal,
                              last_close=last_close_cal, extended_trends=extended_trends_cal,
                              X_raw=_raw_close(X_cal_seq))
        # RAW test CLOSE windows (conformal realized-vol scales, baselines, backtests).
        self.test_windows_raw = _raw_close(X_test_seq)
        if self.unsigned_labels is not None:   # NT-320: the blocks' unsigned labels, beside their windows
            self.val_block["unsigned"] = self.unsigned_labels["val"]
            self.cal_block["unsigned"] = self.unsigned_labels["cal"]

        return (X_train_seq_scaled, y_train_scaled, last_close_train, extended_trends_train,
                X_test_seq_scaled, y_test_scaled, last_close_test, extended_trends_test,
                y_train, y_test, target_scaler)
