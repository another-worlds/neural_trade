"""NT-319 (1), carried over from ``nt-tactical-harscale`` (e84fea7e, tactical findings H85 / H87) onto the one HAR of
NT-438 (``calibration.har``): ``CONFORMAL_SCALE: har`` scales the conformal intervals by the HAR reference's sigma.

The tactical branch had a HAR of its own (ridge on time-of-day features, fitted on the training block). NT-438 keeps one
HAR, the report's (OLS with hour dummies, k by CRPS, fitted on the calibration block), so these tests are its tests
rewritten for that HAR: hand-computed numbers, causality, a fit that reads only its own block, the interval-scale mode,
the default unchanged, and the refusals (a fit span under two days, too little history, a missing hour, no timestamp)
kept as refusals, never clipped. The trainer hook at the end reads the bundled 30-day file (TensorFlow)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neural_trade.calibration.conformal import SCALE_MODES, interval_scale
from neural_trade.calibration.har import (HISTORY_BARS, MIN_FIT_SPAN_BARS, HarError, HarReference, har_context,
                                          reference_context)
from neural_trade.calibration.pipeline import CalibrationPipeline
from neural_trade.metrics.numpy_metrics import gaussian_crps

STEPS = (10, 15, 20)


def _frame(n=7000, seed=3):
    """One-minute bars with a slow volatility cycle and a busier afternoon (so the hour terms matter)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    vol = 0.0004 * np.exp(0.5 * np.sin(t / 700.0)) * (1.0 + 0.6 * ((t // 60) % 24 >= 13))
    close = 30000.0 * np.exp(np.cumsum(rng.normal(0.0, vol)))
    ts = pd.Timestamp("2024-01-01") + pd.to_timedelta(t, unit="min")
    return pd.DataFrame({"timestamp": ts, "open": close, "high": close, "low": close, "close": close, "volume": 1.0})


def _y(close, bars, steps=STEPS):
    return np.stack([close[bars + s] - close[bars] for s in steps], axis=1)


def _preds(n, keys, seed=0):
    rng = np.random.default_rng(seed)
    return {"delta": {h: rng.normal(0.0, 5.0, n) for h in keys},
            "direction_prob": {h: rng.uniform(0.3, 0.7, n) for h in keys},
            "variance": {h: rng.uniform(0.5, 2.0, n) for h in keys}}


def _har_pipeline(df, cal, steps=STEPS, *, conformal_scale="har", variance_calibration="none", pred_scale=40.0):
    close = df["close"].to_numpy()
    keys = tuple(f"h{i}" for i in range(len(steps)))
    return CalibrationPipeline(conformal_scale=conformal_scale, variance_calibration=variance_calibration).fit_from_arrays(
        _preds(len(cal), keys), _y(close, cal, steps), close[cal], pred_scale=pred_scale, horizon_steps=steps,
        har_context=har_context(df, cal, horizon_steps=steps))


def test_hand_computed_har_on_a_small_series():
    """Features, OLS coefficients, the CRPS scale and sigma against an independent loop-based computation."""
    df = _frame()
    close = df["close"].to_numpy()
    steps = (10, 20)
    cal = np.arange(1500, 4500)
    y = _y(close, cal, steps)
    ref = HarReference().fit(har_context(df, cal, horizon_steps=steps), y, close[cal], steps)
    r = np.r_[0.0, np.diff(np.log(close))]

    def feats(a):
        rv = [math.log(np.mean(r[a - W + 1:a + 1] ** 2) + 1e-12) for W in (15, 60, 240, 1440)]
        hour = df["timestamp"].iloc[a].hour
        return [1.0] + rv + [float(hour == k) for k in range(1, 24)]

    X = np.array([feats(a) for a in cal])
    probe = np.array([4800, 5500, 6100])
    Xp = np.array([feats(a) for a in probe])
    served = ref.sigma(har_context(df, probe), close[probe])
    for i, (h, s) in enumerate(zip(("h0", "h1"), steps)):
        target = np.log(np.array([np.sum(r[a + 1:a + s + 1] ** 2) for a in cal]) + 1e-12)
        beta = np.linalg.solve(X.T @ X, X.T @ target)
        np.testing.assert_allclose(ref.beta[h], beta, rtol=1e-6, atol=1e-9)
        s0 = np.sqrt(np.exp(X @ beta)) * close[cal]
        k = ref.k[h]
        # k minimises the mean CRPS of N(0, (k s0)^2): its first-order condition, and no better k nearby
        z = y[:, i] / (k * s0)
        foc = np.mean(s0 * (2 * np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi)))
        assert abs(foc) < 1e-4 * np.mean(s0)
        crps = [np.mean(gaussian_crps(y[:, i], 0.0, f * k * s0)) for f in (1 - 1e-3, 1.0, 1 + 1e-3)]
        assert crps[1] <= min(crps[0], crps[2])
        np.testing.assert_allclose(served[h], k * np.sqrt(np.exp(Xp @ beta)) * close[probe], rtol=1e-6)


def test_the_context_and_the_forecast_are_causal():
    """Changing every bar after a decision bar leaves its context and its sigma identical."""
    df = _frame()
    close = df["close"].to_numpy()
    cal = np.arange(1500, 4500)
    ref = HarReference().fit(har_context(df, cal, horizon_steps=STEPS), _y(close, cal), close[cal], STEPS)
    t = np.arange(4600, 6900)
    base = ref.sigma(har_context(df, t), close[t])
    cut = 5500
    df2 = df.copy()
    df2.loc[cut + 1:, "close"] = close[cut + 1:] * np.exp(np.random.default_rng(1).normal(0, 0.05, len(df) - cut - 1))
    early = t <= cut
    ctx_early = har_context(df2, t[early])
    for key in ("rv15", "rv60", "rv240", "rv1440", "hour", "decision_bar"):
        np.testing.assert_array_equal(ctx_early[key], har_context(df, t[early])[key])
    # the same rows on both sides (a matrix product of another row count may differ in the last bit)
    moved = ref.sigma(ctx_early, close[t[early]])
    same = ref.sigma(har_context(df, t[early]), close[t[early]])
    for h in base:
        np.testing.assert_array_equal(moved[h], same[h])
        np.testing.assert_allclose(moved[h], base[h][early], rtol=1e-13)
    late = ref.sigma(har_context(df2, t[~early]), close[t[~early]])
    assert not np.allclose(late["h1"], base["h1"][~early], rtol=1e-6)


def test_the_fit_reads_only_the_calibration_bars():
    """Every bar after the last calibration target (the test block, here) cannot move the fit."""
    df = _frame()
    cal = np.arange(1500, 4500)
    a = _har_pipeline(df, cal, variance_calibration="har")
    df2 = df.copy()
    df2.loc[cal[-1] + max(STEPS) + 1:, "close"] *= 3.0
    b = _har_pipeline(df2, cal, variance_calibration="har")
    for h in a.horizons:
        np.testing.assert_array_equal(a.har.beta[h], b.har.beta[h])
        assert a.har.k[h] == b.har.k[h]
        np.testing.assert_array_equal(a.conformal[h]._scores, b.conformal[h]._scores)


def test_interval_scale_har_mode():
    assert "har" in SCALE_MODES
    sig = {h: np.full(7, 2.0) for h in ("h0", "h1", "h2")}
    out = interval_scale("har", har_sigma=sig, horizon_steps=STEPS)
    assert set(out) == {"h0", "h1", "h2"} and all((v == 2.0).all() for v in out.values())
    with pytest.raises(ValueError, match="har_sigma"):
        interval_scale("har")
    sig["h1"][0] = 0.0
    with pytest.raises(ValueError, match="finite and positive"):
        interval_scale("har", har_sigma=sig)
    sig["h1"][0] = np.nan
    with pytest.raises(ValueError, match="finite and positive"):
        interval_scale("har", har_sigma=sig)


def test_config_accepts_har_and_the_default_is_realized_vol():
    from neural_trade.core.config import Config

    assert Config().CONFORMAL_SCALE == "realized_vol"
    cfg = Config()
    cfg.CONFORMAL_SCALE = "har"
    cfg.validate()
    cfg.CONFORMAL_SCALE = "iqr"
    with pytest.raises(Exception, match="CONFORMAL_SCALE"):
        cfg.validate()


def test_the_pipeline_needs_the_har_context_and_the_realized_vol_path_is_unchanged():
    """realized_vol ignores the new keywords bit for bit; 'har' refuses without its context and scales by the HAR
    sigma with it, for any number of horizons."""
    rng = np.random.default_rng(5)
    n, keys = 400, ("h0", "h1", "h2")
    win = 100 + np.cumsum(rng.normal(0, 1.0, (n, 60)), axis=1)
    y = rng.normal(0, 3.0, (n, 3))
    preds = {"delta": {h: rng.normal(0, 1, n) for h in keys}, "direction_prob": {h: rng.uniform(0.3, 0.7, n) for h in keys},
             "variance": {h: np.ones(n) for h in keys}}
    base = CalibrationPipeline(conformal_scale="realized_vol").fit_from_arrays(preds, y, win[:, -1], windows=win)
    again = CalibrationPipeline(conformal_scale="realized_vol").fit_from_arrays(preds, y, win[:, -1], windows=win,
                                                                               har_context=None)
    a, b = base.apply(preds, windows=win), again.apply(preds, windows=win, har_context=None, last_close=None)
    for h in keys:
        np.testing.assert_array_equal(a["intervals"][h][0], b["intervals"][h][0])
        np.testing.assert_array_equal(a["intervals"][h][1], b["intervals"][h][1])
    df = _frame()
    close = df["close"].to_numpy()
    for steps in ((10, 20), (5, 10, 15, 20)):
        cal, test = np.arange(1500, 4500), np.arange(4600, 6900)
        pipe = _har_pipeline(df, cal, steps)
        hk = tuple(f"h{i}" for i in range(len(steps)))
        assert pipe.horizons == hk and set(pipe.har.beta) == set(hk)
        tp = _preds(len(test), hk, seed=9)
        with pytest.raises(HarError, match="CONFORMAL_SCALE='har'.*har_context"):
            pipe.apply(tp)
        out = pipe.apply(tp, har_context=har_context(df, test), last_close=close[test])
        sig = pipe.har.sigma(har_context(df, test), close[test])
        for h in hk:
            lo, hi = out["intervals"][h]
            assert np.isfinite(lo).all() and (hi > lo).all()
            # normalised split conformal: the half-width is the score quantile times the HAR sigma
            np.testing.assert_allclose((hi - lo) / 2, pipe.conformal[h].predict_interval(
                np.zeros(len(test)), alpha=0.1, scale=sig[h])[1], rtol=1e-12)
            # the interval scale alone never changes the served variance
            np.testing.assert_array_equal(out["variance"][h], np.asarray(tp["variance"][h]))


def test_a_short_fit_span_is_refused_not_clipped():
    """A calibration block whose decision bars span under two days (2 x the 1440-bar window) is refused by name."""
    assert MIN_FIT_SPAN_BARS == 2880 == 2 * HISTORY_BARS
    df = _frame()
    with pytest.raises(HarError, match="span"):
        _har_pipeline(df, np.arange(1500, 2500))
    with pytest.raises(HarError, match="2880"):
        _har_pipeline(df, np.arange(1500, 1500 + 2880))          # span 2879
    _har_pipeline(df, np.arange(1500, 1500 + 2881))              # span 2880: fitted


def test_too_little_history_is_refused_by_name():
    df = _frame()
    close = df["close"].to_numpy()
    with pytest.raises(HarError, match=r"VARIANCE_CALIBRATION='har'.*1440 bars"):
        _har_pipeline(df, np.arange(1000, 4000), conformal_scale="realized_vol", variance_calibration="har")
    pipe = _har_pipeline(df, np.arange(1500, 4500))
    early = np.arange(1400, 1600)
    with pytest.raises(HarError, match=r"CONFORMAL_SCALE='har'.*1440 bars.*40 of the 200"):
        pipe.apply(_preds(len(early), pipe.horizons), har_context=har_context(df, early), last_close=close[early])


def test_a_missing_hour_or_timestamp_is_refused():
    df = _frame()
    cal = np.arange(1500, 6500)
    morning = cal[(cal // 60) % 24 < 12]                      # spans 4 days, never an afternoon bar
    with pytest.raises(HarError, match="hour"):
        _har_pipeline(df, morning)
    with pytest.raises(HarError, match="timestamp"):
        har_context(df.drop(columns="timestamp"), cal)
    # the report's reference keeps reading hour 0 for a frame without time (NT-309 behaviour)
    assert (reference_context(df.drop(columns="timestamp"), cal)["hour"] == 0).all()


def test_trainer_hook_aligns_with_the_blocks_and_refuses_the_tiny_layout(tf, tiny_close_only_config, tmp_path):
    """_har_contexts: the blocks' decision bars (anchor - 1) hold their last closes and are the bars split_arrays gives
    the report; the calibration targets never read the test block; the tiny layout is refused before training."""
    from neural_trade.data.processor import DataProcessor, split_arrays
    from neural_trade.training.trainer import _har_contexts

    bundled = Path(__file__).resolve().parents[1] / "binance_btcusdt_1min_ccxt.csv"
    if not bundled.exists():
        pytest.skip("bundled csv not present")
    cfg = tiny_close_only_config
    cfg.CSV_PATH = str(bundled)
    cfg.SCALER_PATH = str(tmp_path / "scaler.joblib")
    cfg.CONFORMAL_SCALE = "har"
    cfg.MAX_SEQUENCE_COUNT = 600
    dp = DataProcessor(cfg)
    df, close = dp.load_and_prepare_data()
    out = dp.prepare_datasets(df, close)
    with pytest.raises(HarError, match="span"):
        _har_contexts(cfg, dp, df, out[6])
    cfg = cfg.override(FOLD_LAYOUT="timed", TRAIN_MINUTES=2160.0, VAL_MINUTES=360.0, CAL_MINUTES=3000.0,
                       TEST_MINUTES=360.0, N_FOLDS=3, FOLD_SPACING_DAYS=7.0, FOLD_INDEX=-2,
                       MAX_SEQUENCE_COUNT=1440 * 37)
    dp = DataProcessor(cfg)
    df, close = dp.load_and_prepare_data()
    out = dp.prepare_datasets(df, close)
    ctx_cal, ctx_test = _har_contexts(cfg, dp, df, out[6])
    f = dp.fold
    assert len(ctx_cal["decision_bar"]) == len(f.cal) and len(ctx_test["decision_bar"]) == len(f.test)
    np.testing.assert_array_equal(close[ctx_cal["decision_bar"]], dp.cal_block["last_close"])
    assert {f"frv{s}" for s in cfg.HORIZON_STEPS} <= set(ctx_cal) and not any(k.startswith("frv") for k in ctx_test)
    assert ctx_cal["decision_bar"].max() + max(cfg.HORIZON_STEPS) < ctx_test["decision_bar"].min()
    arrays = split_arrays(cfg)
    np.testing.assert_array_equal(ctx_cal["decision_bar"], arrays["cal"]["anchor_bar"])
    np.testing.assert_array_equal(ctx_test["decision_bar"], arrays["test"]["anchor_bar"])
    ref = reference_context(arrays["df"], arrays["cal"]["anchor_bar"], horizon_steps=cfg.HORIZON_STEPS)
    for k, v in ref.items():
        np.testing.assert_array_equal(ctx_cal[k], v)
