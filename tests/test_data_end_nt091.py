"""NT-091: the protected end of the data, one rule in ``data.processor.apply_data_end`` for every path.

* a file spanning at least 64 days: ``DATA_END_PROTECTED_DAYS`` cannot be lowered;
* a shorter file: the protected part is at least the test block of the default layout's latest fold (the block
  notebooks 02 to 05 report);
* ``DATA_END`` unset: today's behaviour, nothing is checked;
* a configuration read back from a stored run is not refused: it is read with a warning;
* the screen loads a file once for all its ``DATA_END`` slices, and the slices equal the plain path's bit for bit.

No TensorFlow (``NT_BLOCK_TF=1`` runs these).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
import yaml

from neural_trade.core.config import Config
from neural_trade.data.processor import (DataProcessor, apply_data_end, default_test_block_start, is_stored_record,
                                         protected_start)

BUNDLED = "binance_btcusdt_1min_ccxt.csv"


def _frame(days: float, start="2020-01-01", minutes=1) -> pd.DataFrame:
    n = int(days * 1440 / minutes)
    ts = pd.date_range(start, periods=n, freq=f"{minutes}min", tz="UTC")
    close = 100.0 + np.cumsum(np.random.default_rng(0).normal(0, 0.1, n))
    return pd.DataFrame({"timestamp": ts, "Close": close})


@pytest.fixture(scope="module")
def bundled_frame():
    dp = DataProcessor(Config())
    return dp.preprocess(dp.load_raw())


OTHER_LAYOUT = {"MAX_SEQUENCE_COUNT": 3000, "N_FOLDS": 2}


# ------------------------------------------------------------------ the rule
def test_a_long_file_refuses_a_lowered_protected_span():
    df = _frame(100)
    with pytest.raises(ValueError, match="DATA_END_PROTECTED_DAYS=1 is below the default"):
        apply_data_end(df, Config(DATA_END="2020-01-10", DATA_END_PROTECTED_DAYS=1.0))
    # the default (and a raised) span keeps today's behaviour: an early DATA_END is a plain slice
    out = apply_data_end(df, Config(DATA_END="2020-01-10"))
    assert out["timestamp"].max() == pd.Timestamp("2020-01-10", tz="UTC")
    apply_data_end(df, Config(DATA_END="2020-01-10", DATA_END_PROTECTED_DAYS=80.0))
    with pytest.raises(ValueError, match="protected dev/test span"):
        apply_data_end(df, Config(DATA_END="2020-02-01", DATA_END_PROTECTED_DAYS=80.0))


def test_a_file_of_exactly_the_default_span_is_a_long_file():
    """A file spanning exactly 64 days takes the long-file rule: its span cannot be lowered."""
    ts = pd.date_range("2020-01-01", periods=64 * 1440 + 1, freq="1min", tz="UTC")
    df = pd.DataFrame({"timestamp": ts, "Close": 100.0})      # 64 days from the first bar to the last
    assert (df["timestamp"].max() - df["timestamp"].min()) == pd.Timedelta(days=64)
    with pytest.raises(ValueError, match="is below the default"):
        protected_start(df, Config(DATA_END_PROTECTED_DAYS=63.0))
    shorter = _frame(64)                     # one minute short of 64 days: a short file, the span may be lowered
    protected_start(shorter, Config(DATA_END_PROTECTED_DAYS=63.0))


def test_a_long_file_with_data_end_unset_is_not_checked():
    df = _frame(100)
    assert apply_data_end(df, Config(DATA_END_PROTECTED_DAYS=1.0)) is df


def test_on_a_short_file_the_default_test_block_is_protected_whatever_the_span(bundled_frame):
    """The bundled 30-day file: the default layout's latest test block starts at 2025-11-05 05:35 (its first input
    bar). A DATA_END inside that block is refused even with a 2-day span; one before it is allowed."""
    block = default_test_block_start(bundled_frame, Config())
    assert block == pd.Timestamp("2025-11-05 05:35:00", tz="UTC")
    start, why = protected_start(bundled_frame, Config(DATA_END_PROTECTED_DAYS=2.0))
    assert start == block and "test block of the default layout" in why
    with pytest.raises(ValueError, match="test block of the default layout"):
        apply_data_end(bundled_frame, Config(DATA_END="2025-11-06T00:00:00", DATA_END_PROTECTED_DAYS=2.0))
    with pytest.raises(ValueError, match="protected dev/test span"):
        apply_data_end(bundled_frame, Config(DATA_END=str(block), DATA_END_PROTECTED_DAYS=0.0))
    ok = apply_data_end(bundled_frame, Config(DATA_END="2025-11-05T05:34:00", DATA_END_PROTECTED_DAYS=0.0))
    assert ok["timestamp"].max() == pd.Timestamp("2025-11-05 05:34:00", tz="UTC")
    # a span longer than the block protects its own (larger) tail
    start10, _ = protected_start(bundled_frame, Config(DATA_END_PROTECTED_DAYS=10.0))
    assert start10 == bundled_frame["timestamp"].max() - pd.Timedelta(days=10) and start10 < block


def test_the_block_comes_from_the_default_layout_not_the_runs_own(bundled_frame):
    """A run with another layout (a shorter tail) is protected by the DEFAULT layout's test block, the one notebooks
    02 to 05 report, not by its own."""
    from neural_trade.data.plan import make_plan
    from neural_trade.data.windowing import input_reach

    own = Config(DATA_END_PROTECTED_DAYS=2.0, **OTHER_LAYOUT)
    plan = make_plan(own, bundled_frame)
    own_first = int(plan.anchors[plan.fold(-1).test].min()) - input_reach(own.LOOKBACK, own.EXTENDED_TREND_PERIODS)
    own_block = bundled_frame["timestamp"].iloc[own_first]
    block = default_test_block_start(bundled_frame, Config())
    assert own_block != block                 # the two layouts place their test blocks differently
    assert default_test_block_start(bundled_frame, own) == block
    assert protected_start(bundled_frame, own)[0] == block


def test_the_block_is_the_one_the_default_layout_tests(bundled_frame):
    """The protected block is where the default run's test windows start reading (notebooks 02 to 05)."""
    from neural_trade.data.plan import make_plan
    from neural_trade.data.windowing import input_reach

    cfg = Config()
    plan = make_plan(cfg, bundled_frame)
    first = int(plan.anchors[plan.fold(-1).test].min())
    assert bundled_frame["timestamp"].iloc[first - input_reach(cfg.LOOKBACK, cfg.EXTENDED_TREND_PERIODS)] == \
        default_test_block_start(bundled_frame, cfg)


def test_a_file_too_short_for_the_default_layout_protects_everything():
    df = _frame(0.05)       # 72 bars: no default fold fits
    assert default_test_block_start(df, Config()) is None
    with pytest.raises(ValueError, match="whole file is protected"):
        apply_data_end(df, Config(DATA_END=str(df["timestamp"].iloc[10]), DATA_END_PROTECTED_DAYS=0.0))


def test_shipped_screen_spec_example_6h_is_still_allowed(bundled_frame):
    spec = yaml.safe_load(open("configs/screens/example_6h.yaml", encoding="utf-8"))
    days = spec["overrides"]["DATA_END_PROTECTED_DAYS"]
    for slice_ in spec["slices"]:
        apply_data_end(bundled_frame, Config(DATA_END=slice_, DATA_END_PROTECTED_DAYS=days))


# ------------------------------------------------------------------ stored runs stay readable
def test_a_stored_record_is_read_with_a_warning_not_refused(monkeypatch):
    import neural_trade.data.processor as proc

    warned = []
    monkeypatch.setattr(proc.logger, "warning", lambda msg, *a: warned.append(msg % a))
    df = _frame(100)
    data = Config(DATA_END_PROTECTED_DAYS=1.0).to_dict()
    data["DATA_END"] = "2020-04-05"      # 4.6 days before the end: refused for a new run
    fresh = Config.from_dict(data)
    assert not is_stored_record(fresh)
    with pytest.raises(ValueError):
        apply_data_end(df, fresh)
    stored = Config.from_stored_dict(data)
    assert is_stored_record(stored) and is_stored_record(stored.copy(EPOCHS=3))
    out = apply_data_end(df, stored)
    assert out["timestamp"].max() == pd.Timestamp("2020-04-05", tz="UTC")
    assert len(warned) == 1 and "would be refused today" in warned[0] and "DATA_END_PROTECTED_DAYS=1" in warned[0]
    # the mark is not a field: the identity and the file do not see it
    from neural_trade.experiments.scenario import config_hash
    assert config_hash(stored) == config_hash(fresh) and stored.to_dict() == fresh.to_dict()


def test_a_stored_record_moved_to_another_end_of_data_is_a_new_run():
    """A copy or override that changes DATA_END or DATA_END_PROTECTED_DAYS drops the stored mark, so today's rule
    refuses it; any other copy, and one that sets the same values, keeps it."""
    df = _frame(100)
    data = Config(DATA_END_PROTECTED_DAYS=1.0).to_dict()
    data["DATA_END"] = "2020-04-05"
    stored = Config.from_stored_dict(data)
    assert is_stored_record(stored.copy(EPOCHS=3))
    assert is_stored_record(stored.copy(DATA_END="2020-04-05", DATA_END_PROTECTED_DAYS=1.0))
    moved = stored.copy(DATA_END=str(df["timestamp"].max()))
    assert not is_stored_record(moved) and is_stored_record(stored)
    with pytest.raises(ValueError):
        apply_data_end(df, moved)
    assert not is_stored_record(stored.copy(DATA_END_PROTECTED_DAYS=2.0))
    overridden = Config.from_stored_dict(data)
    overridden.override(DATA_END="2020-04-06")
    assert not is_stored_record(overridden)
    with pytest.raises(ValueError):
        apply_data_end(df, overridden)
    kept = Config.from_stored_dict(data)
    kept.override(EPOCHS=2)
    assert is_stored_record(kept)


def test_a_stored_record_still_refuses_a_data_end_before_the_data():
    df = _frame(100)
    stored = Config.from_stored_dict({"DATA_END": "2019-01-01"})
    with pytest.raises(ValueError, match="before the data starts"):
        apply_data_end(df, stored)


# ------------------------------------------------------------------ every path goes through apply_data_end
def _long_csv(tmp_path, days=100):
    n = days * 1440
    ts = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    close = 100 + np.cumsum(np.random.default_rng(1).normal(0, 0.05, n))
    path = tmp_path / "long.csv"
    pd.DataFrame({"datetime": ts, "open": close, "high": close + 0.1, "low": close - 0.1, "close": close,
                  "volume": 1.0}).to_csv(path, index=False)
    return path


def test_every_loader_path_refuses_a_lowered_span_on_a_long_file(tmp_path):
    """The plain processor (training, the CLI's train, split_arrays, notebooks), the screen's frame path
    (``prepare_frame``) and the engine's dataset path (``experiments.dataset``: the scenario's layout and the run's
    fingerprint) all refuse."""
    from neural_trade.data.processor import split_arrays
    from neural_trade.experiments.dataset import data_layout, dataset_fingerprint

    csv = _long_csv(tmp_path)
    cfg = Config(CSV_PATH=str(csv), DATA_END="2024-02-01", DATA_END_PROTECTED_DAYS=1.0)
    with pytest.raises(ValueError, match="DATA_END_PROTECTED_DAYS"):
        DataProcessor(cfg).load_and_prepare_data()
    dp = DataProcessor(cfg)
    with pytest.raises(ValueError, match="DATA_END_PROTECTED_DAYS"):
        dp.prepare_frame(dp.preprocess(dp.load_raw()))
    with pytest.raises(ValueError, match="DATA_END_PROTECTED_DAYS"):
        split_arrays(cfg)
    with pytest.raises(ValueError, match="DATA_END_PROTECTED_DAYS"):
        data_layout(cfg)
    assert "DATA_END_PROTECTED_DAYS" in dataset_fingerprint(cfg)["error"]
    # the same configuration at the default span is allowed everywhere
    ok = cfg.copy(DATA_END_PROTECTED_DAYS=64.0)
    df, _ = DataProcessor(ok).load_and_prepare_data()
    assert df["timestamp"].max() == pd.Timestamp("2024-02-01", tz="UTC")
    assert "error" not in dataset_fingerprint(ok)


# ------------------------------------------------------------------ the screen's frame path is the plain path
def _digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def _blocks(cfg, df, close):
    b = DataProcessor(cfg)
    X, y, lc, ext, Xm = b.build_windows(close, df)
    out = b.prepare_datasets_from_windows(X, y, lc, ext, X_model=Xm, context=b._context)
    folds = [getattr(b.fold, n) for n in ("train", "val", "cal", "test")]
    return _digest(X, y, lc, ext, Xm, *[o for o in out[:10]], out[10].mean_, out[10].scale_, *folds,
                   b.val_block["X"], b.cal_block["X"])


def test_one_load_for_every_slice_gives_bit_identical_windows_folds_scalers_and_labels():
    """NT-091 (4): the screen loads and preprocesses the file once and cuts each DATA_END slice from that frame
    (``DataProcessor.prepare_frame``); every array a trial trains and is scored on equals the plain path's."""
    base = dict(CSV_PATH=BUNDLED, N_FOLDS=2, VAL_FRACTION=0.1, CAL_FRACTION=0.1, MAX_SEQUENCE_COUNT=4500,
                FOLD_INDEX=-2, DATA_END_PROTECTED_DAYS=2.0)
    dp0 = DataProcessor(Config(**base))
    frame = dp0.preprocess(dp0.load_raw())
    before = frame.copy()
    for slice_ in ("2025-10-20T00:00:00", "2025-10-28T00:00:00"):
        cfg = Config(**base, DATA_END=slice_)
        df_a, close_a = DataProcessor(cfg).load_and_prepare_data()
        df_b, close_b = DataProcessor(cfg).prepare_frame(frame)
        assert df_a.equals(df_b) and np.array_equal(close_a, close_b)
        assert _blocks(cfg, df_a, close_a) == _blocks(cfg, df_b, close_b)
    assert frame.equals(before)          # the shared frame is never changed by a slice
