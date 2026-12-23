"""NT-438: the served variance, ``Config.VARIANCE_CALIBRATION: none | scale | har``, fitted on the calibration block.

* ``none`` (the default) changes nothing: the head is served, ``pipeline_meta.json`` keeps its keys, a bundle written
  before loads, stored identities do not move (with the golden record, runs/impl_logs/nt-438/).
* ``scale``: one k per horizon by the report's CRPS (around the served delta): literal numbers, any N.
* ``har``: the report's HAR reference (``calibration.har``), bit for bit the report's ``har`` forecast on the same
  bars, any N; the history it needs is refused by name when missing.
* every reader sees the one number: the frame (report, stored predictions, strategies), the bundle's ``var_scale``,
  the interval scale and ``Predictor`` (served == offline). The end-to-end runs at the end train a tiny network.

The tests that take the ``tf`` fixture import the evaluation and serving layers (TensorFlow) and skip without it; the
rest are pure numpy."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from neural_trade.calibration.har import HarError, HarReference, fit_crps_scale, har_context, reference_context
from neural_trade.calibration.pipeline import CalibrationPipeline
from neural_trade.core.config import Config
from neural_trade.core.horizons import horizon_keys

P = 40.0                                     # the target scale (pred_scale) of the synthetic network
CAL = np.arange(3100, 6100)                  # decision bars: 1440 bars of history, a 2999-bar span, every hour
TEST = np.arange(6200, 8900)
TRAIN = np.arange(1500, 3000)
LEGACY = Path(__file__).parent / "data" / "legacy_bundle_426de4f" / "calibration"
#: pipeline_meta.json's keys before NT-438: a 'none' pipeline still writes exactly these
OLD_META_KEYS = {"fitted", "conformal_scale", "pred_scale", "horizon_steps", "shrink_delta", "delta_scale",
                 "temperature_at_bound", "direction_signal"}


def _frame(n=9000, seed=3):
    """One-minute bars with a slow volatility cycle and a busier afternoon."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    vol = 0.0004 * np.exp(0.5 * np.sin(t / 700.0)) * (1.0 + 0.6 * ((t // 60) % 24 >= 13))
    close = 30000.0 * np.exp(np.cumsum(rng.normal(0.0, vol)))
    ts = pd.Timestamp("2024-01-01") + pd.to_timedelta(t, unit="min")
    return pd.DataFrame({"timestamp": ts, "open": close, "high": close, "low": close, "close": close, "volume": 1.0})


DF = _frame()
CLOSE = DF["close"].to_numpy()


def _y(bars, steps):
    return np.stack([CLOSE[bars + s] - CLOSE[bars] for s in steps], axis=1)


def _lc(bars):
    return CLOSE[bars].astype(np.float32)          # the data path's float32 last closes


def _raw(bars, steps, seed):
    """A network's raw heads on ``bars``: a variance head that ranks the moves but is half the right size."""
    rng = np.random.default_rng(seed)
    keys = horizon_keys(len(steps))
    rv60 = reference_context(DF, bars)["rv60"]
    return {"delta": {h: rng.normal(0.0, 5.0, len(bars)) for h in keys},
            "direction_prob": {h: rng.uniform(0.35, 0.65, len(bars)) for h in keys},
            "variance": {h: (0.5 * (np.sqrt(s * rv60) * CLOSE[bars] / P) ** 2 * rng.lognormal(0.0, 0.3, len(bars)))
                         .astype(np.float32) for h, s in zip(keys, steps)}}


def _windows(bars):
    """The raw close windows (60 bars ending at each decision bar), float32 as the data path makes them."""
    return np.stack([CLOSE[a - 59:a + 1] for a in bars]).astype(np.float32)


def _fit(mode, steps=(10, 15, 20), conformal="none"):
    uses_har = mode == "har" or conformal == "har"
    raw_cal = _raw(CAL, steps, 1)
    pipe = CalibrationPipeline(conformal_scale=conformal, shrink_delta=True, variance_calibration=mode).fit_from_arrays(
        raw_cal, _y(CAL, steps), _lc(CAL), windows=_windows(CAL), pred_scale=P, horizon_steps=steps,
        har_context=har_context(DF, CAL, horizon_steps=steps) if uses_har else None)
    return pipe, raw_cal, _raw(TEST, steps, 2)


def _apply_kw(pipe, bars):
    return {"har_context": har_context(DF, bars), "last_close": _lc(bars)} if pipe.uses_har else {}


# ---------------------------------------------------------------------- the switch, 'none' and old bundles
def test_the_switch_defaults_to_none_and_validate_names_the_field():
    from neural_trade.core.exceptions import InvalidConfigurationError

    assert Config().VARIANCE_CALIBRATION == "none"
    for mode in ("none", "scale", "har"):
        Config(VARIANCE_CALIBRATION=mode).validate()
    with pytest.raises(InvalidConfigurationError, match="VARIANCE_CALIBRATION must be 'none', 'scale' or 'har'"):
        Config(VARIANCE_CALIBRATION="isotonic").validate()
    with pytest.raises(ValueError, match="VARIANCE_CALIBRATION"):
        CalibrationPipeline(variance_calibration="isotonic")


def test_none_serves_the_head_and_writes_the_old_file(tmp_path):
    pipe, raw_cal, raw_test = _fit("none", conformal="sigma")
    plain = CalibrationPipeline(conformal_scale="sigma", shrink_delta=True).fit_from_arrays(
        raw_cal, _y(CAL, (10, 15, 20)), _lc(CAL), pred_scale=P, horizon_steps=(10, 15, 20))
    a, b = pipe.apply(raw_test), plain.apply(raw_test)
    for h in pipe.horizons:
        np.testing.assert_array_equal(a["variance"][h], raw_test["variance"][h])
        assert a["variance"][h].dtype == raw_test["variance"][h].dtype
        for j in (0, 1):
            np.testing.assert_array_equal(a["intervals"][h][j], b["intervals"][h][j])
    np.testing.assert_array_equal(pipe.served_variance(raw_test)["h1"], raw_test["variance"]["h1"])
    pipe.save(str(tmp_path / "cal"))
    meta = json.loads((tmp_path / "cal" / "pipeline_meta.json").read_text())
    assert set(meta) == OLD_META_KEYS
    back = CalibrationPipeline.load(str(tmp_path / "cal"))
    assert back.variance_calibration == "none" and back.har is None and back.variance_scale == {}


def test_a_bundle_written_before_the_switch_loads_as_none():
    """The committed legacy bundle (426de4f): no variance keys in its pipeline_meta.json; it serves the head."""
    meta = json.loads((LEGACY / "pipeline_meta.json").read_text())
    assert "variance_calibration" not in meta
    pipe = CalibrationPipeline.load(str(LEGACY))
    assert pipe.variance_calibration == "none" and not pipe.uses_har
    n = 64
    rng = np.random.default_rng(4)
    preds = {"delta": {h: rng.normal(0, 30, n) for h in pipe.horizons},
             "direction_prob": {h: rng.uniform(0.3, 0.7, n) for h in pipe.horizons},
             "variance": {h: rng.uniform(0.5, 2.0, n) for h in pipe.horizons}}
    win = 30000 + np.cumsum(rng.normal(0, 5, (n, 60)), axis=1)
    out = pipe.apply(preds, windows=win)
    for h in pipe.horizons:
        np.testing.assert_array_equal(out["variance"][h], preds["variance"][h])


def test_stored_identities_do_not_move(tmp_path):
    """Only fields away from their default enter a cell's identity, so the new field at 'none' changes none, and a
    config.yaml written before the field existed reads back at 'none' with the same identity."""
    from neural_trade.experiments.scenario import config_hash, config_identity

    assert "VARIANCE_CALIBRATION" not in config_identity(Config())
    assert config_identity(Config(VARIANCE_CALIBRATION="har"))["VARIANCE_CALIBRATION"] == "har"
    old = "\n".join(line for line in Config(SEED=7).to_yaml().splitlines()
                    if not line.startswith("VARIANCE_CALIBRATION"))
    (tmp_path / "config.yaml").write_text(old + "\n", encoding="utf-8")
    stored = Config.from_stored_yaml(tmp_path / "config.yaml")
    assert stored.VARIANCE_CALIBRATION == "none"
    assert config_hash(stored) == config_hash(Config(SEED=7))


# ---------------------------------------------------------------------- 'scale'
def test_scale_fits_one_constant_per_horizon_by_the_report_crps():
    """Literal numbers. With y = mu +- c_h around the served delta mu and a constant head sigma, the CRPS-optimal
    sigma is c_h / sqrt(ln 2) (d CRPS / d sigma = 2 phi(c / sigma) - 1 / sqrt(pi) vanishes there), so the served
    variance is c_h^2 / (pred_scale^2 ln 2) whatever the head says: 1 / (4 ln 2) = 0.36067376022224085, 1 / ln 2,
    9 / (4 ln 2) and 4 / ln 2 for c = 1, 2, 3, 4 at pred_scale 2. Two and four horizons."""
    n, mu, pred_scale = 400, 3.0, 2.0
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    c, v = (1.0, 2.0, 3.0, 4.0), (1.0, 4.0, 0.25, 1.0)
    literal = (0.36067376022224085, 1.4426950408889634, 3.246063842000168, 5.770780163555854)
    rng = np.random.default_rng(0)
    for N, steps in ((2, (10, 20)), (4, (5, 10, 15, 20))):
        keys = horizon_keys(N)
        y = np.stack([mu + c[i] * sign for i in range(N)], axis=1)
        preds = {"delta": {h: np.full(n, mu) for h in keys},
                 "direction_prob": {h: rng.uniform(0.4, 0.6, n) for h in keys},
                 "variance": {h: np.full(n, v[i]) for i, h in enumerate(keys)}}
        pipe = CalibrationPipeline(shrink_delta=True, variance_calibration="scale").fit_from_arrays(
            preds, y, np.full(n, 30000.0), pred_scale=pred_scale, horizon_steps=steps)
        assert pipe.horizons == keys and set(pipe.variance_scale) == set(keys)
        served = pipe.apply(preds)["variance"]
        for i, h in enumerate(keys):
            assert pipe.delta_scale[h] == pytest.approx(1.0)            # the served delta is mu
            assert pipe.variance_scale[h] == pytest.approx(c[i] / (math.sqrt(v[i]) * pred_scale
                                                                    * math.sqrt(math.log(2))), rel=1e-5)
            np.testing.assert_allclose(served[h], literal[i], rtol=2e-5)
            # around mean 0 (encompass.py's CRPS) the optimum is elsewhere: the fit is the report's, not that one
            k0 = fit_crps_scale(y[:, i], 0.0, np.full(n, math.sqrt(v[i]) * pred_scale))
            assert abs(k0 / pipe.variance_scale[h] - 1) > 0.05


def test_scale_is_the_crps_argmin_on_the_calibration_block():
    pipe, raw_cal, raw_test = _fit("scale")
    y = _y(CAL, (10, 15, 20))
    from neural_trade.metrics.numpy_metrics import gaussian_crps

    for i, h in enumerate(pipe.horizons):
        mu = pipe.delta_scale[h] * np.asarray(raw_cal["delta"][h], float)
        s = np.sqrt(np.asarray(raw_cal["variance"][h], float)) * P
        k = pipe.variance_scale[h]
        assert k == fit_crps_scale(y[:, i], mu, s)
        crps = [np.mean(gaussian_crps(y[:, i], mu, f * k * s)) for f in (0.999, 1.0, 1.001)]
        assert crps[1] <= min(crps[0], crps[2])
        assert 1.2 < k < 1.7                        # the head is half the right variance: k near sqrt(2)
        np.testing.assert_array_equal(pipe.apply(raw_test)["variance"][h],
                                      k ** 2 * np.asarray(raw_test["variance"][h], float))


def test_scale_needs_pred_scale():
    rng = np.random.default_rng(1)
    preds = {"delta": {h: rng.normal(0, 1, 50) for h in ("h0", "h1", "h2")},
             "direction_prob": {h: rng.uniform(0.4, 0.6, 50) for h in ("h0", "h1", "h2")},
             "variance": {h: np.ones(50) for h in ("h0", "h1", "h2")}}
    with pytest.raises(ValueError, match="VARIANCE_CALIBRATION='scale' needs pred_scale"):
        CalibrationPipeline(variance_calibration="scale").fit_from_arrays(preds, rng.normal(0, 1, (50, 3)),
                                                                          np.full(50, 100.0))


# ---------------------------------------------------------------------- 'har'
@pytest.mark.parametrize("steps", [(10, 20), (10, 15, 20), (5, 10, 15, 20)])
def test_har_is_the_reports_har_forecast_on_the_same_bars(steps, tf):
    """The served variance (and the 'har' interval scale) equals the evaluation report's ``har`` baseline, bit for
    bit, on the test block and on the calibration block, for N = 2, 3 and 4 horizons."""
    from neural_trade.evaluation.baselines import BaselineSet, attach_reference_context
    from neural_trade.evaluation.frame import PredictionFrame

    pipe, raw_cal, raw_test = _fit("har", steps, conformal="har")
    arrays = {"df": DF, "cal": {"anchor_bar": CAL, "y": _y(CAL, steps), "last_close": _lc(CAL)},
              "test": {"anchor_bar": TEST}}
    bs = BaselineSet.fit(None, _y(TRAIN, steps), _lc(TRAIN), 0.0).fit_references(arrays, steps)
    for name, bars, raw in (("test", TEST, raw_test), ("cal", CAL, raw_cal)):
        arrays[name]["anchor_bar"] = bars
        frame = PredictionFrame(_y(bars, steps), _lc(bars), raw["delta"], raw["direction_prob"], raw["variance"], P,
                                0.0, steps, name)
        report = bs.predict(attach_reference_context(frame, arrays, name))["har"]
        served = pipe.apply(raw, **_apply_kw(pipe, bars))
        sigma = pipe.har.sigma(har_context(DF, bars), _lc(bars))
        for h in pipe.horizons:
            np.testing.assert_array_equal(served["variance"][h], report.variance_scaled[h])
            np.testing.assert_array_equal(pipe.har.beta[h], bs.har_beta[h])
            assert pipe.har.k[h] == bs.har_k[h]
            # the interval scale is the same HAR sigma: the half-width is the score quantile times it
            lo, hi = served["intervals"][h]
            q = pipe.conformal[h].predict_interval(np.zeros(len(bars)), alpha=0.1, scale=sigma[h])[1]
            np.testing.assert_allclose((hi - lo) / 2, q, rtol=1e-12)
            np.testing.assert_allclose(report.sigma(h), sigma[h], rtol=1e-12)


def test_har_refuses_without_its_context_or_history():
    pipe, _raw_cal, raw_test = _fit("har")
    with pytest.raises(HarError, match="VARIANCE_CALIBRATION='har'.*har_context"):
        pipe.apply(raw_test)
    with pytest.raises(HarError, match="last_close"):
        pipe.apply(raw_test, har_context=har_context(DF, TEST))
    early = np.arange(1000, 1000 + len(TEST))
    with pytest.raises(HarError, match=r"VARIANCE_CALIBRATION='har'.*1440 bars"):
        pipe.apply(raw_test, har_context=har_context(DF, early), last_close=_lc(early))
    with pytest.raises(HarError, match="has .* rows for"):
        pipe.served_variance(raw_test, har_context=har_context(DF, TEST[:-1]), last_close=_lc(TEST[:-1]))
    with pytest.raises(HarError, match=r"VARIANCE_CALIBRATION='har'.*1440 bars"):
        CalibrationPipeline(variance_calibration="har").fit_from_arrays(
            _raw(np.arange(1000, 4000), (10, 15, 20), 1), _y(np.arange(1000, 4000), (10, 15, 20)),
            _lc(np.arange(1000, 4000)), pred_scale=P, horizon_steps=(10, 15, 20),
            har_context=har_context(DF, np.arange(1000, 4000), horizon_steps=(10, 15, 20)))
    with pytest.raises(HarError, match="lacks"):                   # the fit needs its targets
        CalibrationPipeline(variance_calibration="har").fit_from_arrays(
            _raw(CAL, (10, 15, 20), 1), _y(CAL, (10, 15, 20)), _lc(CAL), pred_scale=P, horizon_steps=(10, 15, 20),
            har_context=har_context(DF, CAL))


def test_har_and_scale_round_trip_through_the_saved_pipeline(tmp_path):
    for mode, conformal in (("scale", "sigma"), ("har", "har"), ("none", "har")):
        pipe, _raw_cal, raw_test = _fit(mode, conformal=conformal)
        pipe.save(str(tmp_path / mode))
        meta = json.loads((tmp_path / mode / "pipeline_meta.json").read_text())
        assert meta["variance_calibration"] == mode
        back = CalibrationPipeline.load(str(tmp_path / mode))
        assert back.variance_calibration == mode and back.variance_scale == pipe.variance_scale
        a, b = pipe.apply(raw_test, **_apply_kw(pipe, TEST)), back.apply(raw_test, **_apply_kw(back, TEST))
        for h in pipe.horizons:
            np.testing.assert_array_equal(a["variance"][h], b["variance"][h])
            np.testing.assert_array_equal(a["intervals"][h][0], b["intervals"][h][0])
        if pipe.har is not None:
            assert meta["har"]["rv_windows"] == [15, 60, 240, 1440]
            again = HarReference.from_dict(json.loads(json.dumps(pipe.har.to_dict())))
            for h in pipe.horizons:
                np.testing.assert_array_equal(again.beta[h], pipe.har.beta[h])
                assert again.k[h] == pipe.har.k[h]


# ---------------------------------------------------------------------- every reader sees one number (TensorFlow)
def _result(pipe, raw_cal, raw_test, steps=(10, 15, 20)):
    """A TrainResult as the trainer builds it (the fields the frame, the bundle and the report read)."""
    cfg = Config(HORIZON_STEPS=list(steps))
    return SimpleNamespace(
        config=cfg, target_scaler=SimpleNamespace(scale_=np.array([P]), mean_=np.array([0.0])),
        predictions=raw_test, y_test=_y(TEST, steps), last_close_test=_lc(TEST),
        predictions_calibrated=pipe.apply(raw_test, alpha=0.1, **_apply_kw(pipe, TEST)), windows_test=None,
        predictions_cal=raw_cal, y_cal=_y(CAL, steps), last_close_cal=_lc(CAL), windows_cal=None,
        calibration_pipeline=pipe, har_context_cal=har_context(DF, CAL, horizon_steps=steps) if pipe.uses_har else None,
        har_context_test=har_context(DF, TEST) if pipe.uses_har else None)


@pytest.mark.parametrize("mode", ["none", "scale", "har"])
def test_the_frame_the_stored_predictions_the_strategies_and_the_bundle_read_the_served_variance(mode, tf, tmp_path):
    from neural_trade.evaluation.frame import PredictionFrame
    from neural_trade.strategy.signals import var_scale_from
    from neural_trade.training.artifacts import _served_cal_predictions, _var_scale

    pipe, raw_cal, raw_test = _fit(mode)
    res = _result(pipe, raw_cal, raw_test)
    served_test = res.predictions_calibrated["variance"]
    served_cal = pipe.served_variance(raw_cal, **_apply_kw(pipe, CAL))
    for split, served, raw in (("test", served_test, raw_test), ("cal", served_cal, raw_cal)):
        frame = PredictionFrame.from_result(res, split)
        path = frame.save_npz(tmp_path / f"{mode}_{split}.npz")
        back = PredictionFrame.load_npz(path)
        with np.load(path) as z:
            keys = set(z.files)
        for h in frame.horizons:
            np.testing.assert_array_equal(frame.variance_scaled[h], np.asarray(served[h], float))
            np.testing.assert_array_equal(back.variance_scaled[h], frame.variance_scaled[h])
            np.testing.assert_allclose(frame.sigma(h), np.sqrt(np.asarray(served[h], float)) * P, rtol=1e-15)
        if mode == "none":
            assert "variance_raw" not in frame.meta and "variance_calibration" not in keys
            assert not any(k.startswith("variance_raw__") for k in keys)
        else:
            assert frame.meta["variance_calibration"] == back.meta["variance_calibration"] == mode
            for h in frame.horizons:
                np.testing.assert_array_equal(frame.meta["variance_raw"][h], np.asarray(raw["variance"][h], float))
                np.testing.assert_array_equal(back.meta["variance_raw"][h], frame.meta["variance_raw"][h])
    cal_frame = PredictionFrame.from_result(res, "cal")
    want = var_scale_from(cal_frame)                     # what the evaluation path's strategies use
    assert _var_scale(_served_cal_predictions(res)) == want
    if mode == "none":
        assert _var_scale(res.predictions_cal) == want     # unchanged for the default
    else:
        assert _var_scale(res.predictions_cal) != want


def _stub_predictor(monkeypatch, pipe, steps=(10, 15, 20)):
    """A Predictor over the real pipeline whose 'model' returns the raw heads of whatever windows it gets."""
    from neural_trade.serving import predictor as pm

    cfg = Config(VARIANCE_CONTEXT=False, INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, HORIZON_STEPS=list(steps),
                 EXTENDED_TREND_PERIODS=list(steps))
    state = {}

    def heads(_heads, n, *a, **k):
        return state["raw"] if len(next(iter(state["raw"]["delta"].values()))) == n else _raw(
            np.arange(1500, 1500 + n), steps, 7)

    bundle = SimpleNamespace(config=cfg, pred_scale=P, pred_mean=0.0, calibration_pipeline=pipe, meta={},
                             normalizer=SimpleNamespace(transform=lambda X, lc: np.asarray(X, "float32")),
                             build_model=lambda: None)
    monkeypatch.setattr(pm, "heads_to_predictions", heads)
    monkeypatch.setattr("neural_trade.utils.seeding.set_arithmetic_rewrite", lambda c: None)
    return pm.Predictor(bundle, model=SimpleNamespace(predict=lambda ds, verbose=0: None)), state


@pytest.mark.parametrize("mode,conformal", [("scale", "sigma"), ("har", "har"), ("har", "realized_vol"),
                                            ("none", "har")])
def test_predictor_serves_what_the_pipeline_serves_offline(mode, conformal, tf, monkeypatch):
    pipe, _raw_cal, raw_test = _fit(mode, conformal=conformal)
    pr, state = _stub_predictor(monkeypatch, pipe)
    state["raw"] = raw_test
    X = _windows(TEST)
    kw = {"har_context": har_context(DF, TEST)} if pr.needs_history else {}
    assert pr.needs_history == pipe.uses_har
    batch = pr.predict(X, _lc(TEST), **kw)
    offline = pipe.apply(raw_test, windows=X, **_apply_kw(pipe, TEST))
    frame = batch.to_prediction_frame(P)
    for h in pipe.horizons:
        np.testing.assert_array_equal(batch.variance_scaled[h], offline["variance"][h])
        np.testing.assert_array_equal(frame.variance_scaled[h], np.asarray(offline["variance"][h], float))
        np.testing.assert_allclose(batch.sigma[h], np.sqrt(np.asarray(offline["variance"][h], float)) * P, rtol=1e-6)
        for j in (0, 1):
            np.testing.assert_array_equal(batch.interval[h][j], offline["intervals"][h][j])
    if mode == "none":
        assert batch.variance_raw is None and "variance_raw" not in frame.meta
    else:
        assert batch.variance_calibration == mode and frame.meta["variance_calibration"] == mode
        np.testing.assert_array_equal(frame.meta["variance_raw"]["h1"], np.asarray(raw_test["variance"]["h1"], float))
    raw_batch = pr.predict(X, _lc(TEST), calibrated=False)       # the raw heads, e.g. to refit
    np.testing.assert_array_equal(raw_batch.variance_scaled["h1"], raw_test["variance"]["h1"])
    if pr.needs_history:
        with pytest.raises(HarError, match="har_context"):
            pr.predict(X, _lc(TEST))
        with pytest.raises(HarError, match="bare close series"):
            pr.predict_last(CLOSE[:6000])


@pytest.mark.parametrize("mode", ["scale", "har"])
@pytest.mark.parametrize("steps", [(10, 20), (5, 10, 15, 20)])
def test_predictor_serves_the_offline_variance_for_two_and_four_horizons(mode, steps, tf, monkeypatch):
    pipe, _raw_cal, raw_test = _fit(mode, steps, conformal="har" if mode == "har" else "sigma")
    pr, state = _stub_predictor(monkeypatch, pipe, steps)
    state["raw"] = raw_test
    X = _windows(TEST)
    batch = pr.predict(X, _lc(TEST), **({"har_context": har_context(DF, TEST)} if pr.needs_history else {}))
    offline = pipe.apply(raw_test, windows=X, **_apply_kw(pipe, TEST))
    assert batch.horizons == pipe.horizons == horizon_keys(len(steps))
    for h in pipe.horizons:
        np.testing.assert_array_equal(batch.variance_scaled[h], offline["variance"][h])
        for j in (0, 1):
            np.testing.assert_array_equal(batch.interval[h][j], offline["intervals"][h][j])


def test_predictor_frame_paths_serve_only_windows_with_the_history(tf, monkeypatch):
    """predict_windows_frame / predict_frame build the HAR context from the frame, drop the windows without 1440
    bars of history (counted in the log) and serve the rest exactly as the pipeline does offline on those bars;
    a frame with no such window is refused by name."""
    from neural_trade.data.windowing import first_anchor

    pipe, _raw_cal, _raw_test = _fit("har", conformal="har")
    pr, state = _stub_predictor(monkeypatch, pipe)
    raw_frame = DF.iloc[:2600].copy()
    n_windows = len(raw_frame) - first_anchor(pr.config.LOOKBACK, pr.config.EXTENDED_TREND_PERIODS) + 1
    kept = np.arange(1440, 2600)
    state["raw"] = _raw(kept, (10, 15, 20), 7)
    batch, df, rows = pr.predict_windows_frame(raw_frame)
    assert n_windows > len(kept)
    np.testing.assert_array_equal(rows, kept)
    offline = pipe.served_variance(state["raw"], har_context=har_context(df, rows),
                                   last_close=df["Close"].to_numpy("float32")[rows])
    for h in pipe.horizons:
        np.testing.assert_array_equal(batch.variance_scaled[h], offline[h])
    table = pr.predict_frame(raw_frame)
    assert len(table) == len(kept)
    np.testing.assert_array_equal(table.index.to_numpy(), df["timestamp"].iloc[kept].to_numpy())
    last = pr.predict_last(raw_frame)
    assert last["h1"]["sigma"] == pytest.approx(float(batch.sigma["h1"][-1]), rel=1e-12)
    with pytest.raises(HarError, match="no window with that history"):
        pr.predict_windows_frame(DF.iloc[:1400].copy())


# ---------------------------------------------------------------------- end to end: a trained run (TensorFlow)
def _trained(tf, tiny_close_only_config, tmp_path, mode, conformal):
    from neural_trade.training.trainer import train_and_evaluate

    bundled = Path(__file__).resolve().parents[1] / "binance_btcusdt_1min_ccxt.csv"
    if not bundled.exists():
        pytest.skip("bundled csv not present")
    cfg = tiny_close_only_config.override(
        CSV_PATH=str(bundled), FOLD_LAYOUT="timed", TRAIN_MINUTES=2160.0, VAL_MINUTES=360.0, CAL_MINUTES=3000.0,
        TEST_MINUTES=360.0, N_FOLDS=3, FOLD_SPACING_DAYS=7.0, FOLD_INDEX=-2, MAX_SEQUENCE_COUNT=1440 * 37,
        BATCH_SIZE=64, VARIANCE_CALIBRATION=mode, CONFORMAL_SCALE=conformal,
        MODEL_PATH=str(tmp_path / "w.h5"), SCALER_PATH=str(tmp_path / "s.joblib"),
        ARTIFACTS_DIR=str(tmp_path / "artifacts"))
    res = train_and_evaluate(config=cfg, epochs=1, force=True, calibrate=False, fit_calibration=True,
                             save_artifacts=True)
    return cfg, res


@pytest.mark.slow
@pytest.mark.parametrize("mode,conformal", [("har", "har"), ("scale", "sigma")])
def test_a_trained_run_serves_one_variance_to_every_reader(mode, conformal, tf, tiny_close_only_config, tmp_path):
    """Train one tiny epoch with the switch on: the report's frame, its stored file, the report's har baseline (for
    'har'), the bundle's var_scale, the saved pipeline and the Predictor (windows and the raw frame) all serve the one
    variance; the fit read only the calibration block."""
    from neural_trade.data.processor import split_arrays
    from neural_trade.evaluation.baselines import BaselineSet, attach_reference_context
    from neural_trade.evaluation.frame import PredictionFrame
    from neural_trade.serving.predictor import Predictor
    from neural_trade.strategy.signals import var_scale_from

    cfg, res = _trained(tf, tiny_close_only_config, tmp_path, mode, conformal)
    steps = tuple(cfg.HORIZON_STEPS)
    pipe = res.calibration_pipeline
    assert pipe.variance_calibration == mode and pipe.conformal_scale == conformal
    test = PredictionFrame.from_result(res, "test")
    cal = PredictionFrame.from_result(res, "cal")
    arrays = split_arrays(res.config)
    np.testing.assert_array_equal(arrays["test"]["y"], test.y)
    for h in test.horizons:
        np.testing.assert_array_equal(test.variance_scaled[h], np.asarray(res.predictions_calibrated["variance"][h], float))
        np.testing.assert_array_equal(test.meta["variance_raw"][h], np.asarray(res.predictions["variance"][h], float))
    if mode == "har":
        bs = BaselineSet.fit(None, arrays["train"]["y"], arrays["train"]["last_close"], 0.0).fit_references(arrays, steps)
        report = bs.predict(attach_reference_context(test, arrays, "test"))["har"]
        for h in test.horizons:
            np.testing.assert_array_equal(test.variance_scaled[h], report.variance_scaled[h])
    else:
        ycal = np.asarray(res.y_cal, float)
        for i, h in enumerate(test.horizons):
            mu = pipe.delta_scale[h] * np.asarray(res.predictions_cal["delta"][h], float)
            s = np.sqrt(np.maximum(np.asarray(res.predictions_cal["variance"][h], float), 0.0)) * test.pred_scale
            assert pipe.variance_scale[h] == fit_crps_scale(ycal[:, i], mu, s)
    pr = Predictor.from_artifacts(tmp_path / "artifacts")
    assert pr.bundle.calibration_pipeline.variance_calibration == mode
    assert pr.bundle.meta["var_scale"] == var_scale_from(cal)
    b = arrays["test"]
    kw = {"har_context": har_context(arrays["df"], b["anchor_bar"])} if pr.needs_history else {}
    batch = pr.predict(b.get("X_model", b["X"]), b["last_close"], **kw)
    for h in test.horizons:
        if mode == "har":     # the HAR does not read the network: bit for bit
            np.testing.assert_array_equal(batch.variance_scaled[h], test.variance_scaled[h])
        else:                 # k^2 x the head, which the served model reproduces to float32 round-off
            np.testing.assert_allclose(batch.variance_scaled[h], test.variance_scaled[h], rtol=1e-4)
    raw = pd.read_csv(cfg.CSV_PATH)
    fb, _df, rows = pr.predict_windows_frame(raw, batch_size=cfg.BATCH_SIZE)
    pos = np.searchsorted(rows, b["anchor_bar"])
    np.testing.assert_array_equal(rows[pos], b["anchor_bar"])
    for h in test.horizons:
        np.testing.assert_allclose(fb.variance_scaled[h][pos], test.variance_scaled[h], rtol=1e-4 if mode == "scale"
                                   else 1e-12)
