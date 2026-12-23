"""NT-320 criteria 4 and 5 end to end: the unsigned head in the training preflight, in a trained run, in the serving
bundle and the Predictor, and in the scorer's report, its ``result.json`` numbers and its stored predictions.

Pinned here: the maths preflight measures the head's terms at their expectation (the HAR logistic's BCE on the census
batch) and the head adds no violation to it; the census sees ``LAMBDA_UNSIGNED`` move the loss with the head and
declares it inactive without the head; one CPU run of ``train_and_evaluate`` with the head on calibrates its weight,
logs its term, records its probabilities, its baseline's and the labels on the test and calibration blocks, and saves a
bundle whose Predictor serves the same probabilities (``predict_windows_frame``, ``to_frame``, ``predict_last``); the
scorer writes the head against its baseline into the report, its markdown, the leaderboard scores (``result.json``) and
``predictions_oos.npz``. The graph, the start at the baseline and the loss term: ``tests/test_unsigned_head.py``.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from neural_trade.core.config import Config

pytestmark = pytest.mark.slow

EVENTS = ["end_k1", "path_k2", "big20"]


def _small(**overrides):
    """A small gru_attention that can carry the head: close and volume (the variance context needs a multi-series
    window), one instance of the four close-only indicator families."""
    base = dict(INPUT_SERIES=["close", "volume"], INDICATOR_FAMILIES={}, MA_SPANS=[5],
                MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}], RSI_PERIODS=[14], BB_PERIODS=[20],
                BATCH_SIZE=32)
    base.update(overrides)
    cfg = Config().override(**base)
    cfg.validate()
    return cfg


def _bars(n=3000, seed=0):
    """Synthetic 1-minute OHLCV bars (UTC) with a flat stretch, as tests/test_variance_context.py draws them."""
    rng = np.random.default_rng(seed)
    close = 50_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=n)))
    close[700:720] = close[699]
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 10.0, size=n))
    ts = pd.date_range("2025-10-10 21:07:00", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame({"datetime": ts, "open": open_, "high": np.maximum(open_, close) + spread,
                         "low": np.minimum(open_, close) - spread, "close": close,
                         "volume": rng.gamma(2.0, 20.0, size=n)})


# ------------------------------------------------------------------------------------------------ the preflight
@pytest.fixture(scope="module")
def maths():
    """The maths preflight's measurements of the small configuration without and with the head, judged by the
    thresholds file the preflight reads: ``{"off" | "on": (cfg, measurement, findings)}``."""
    pytest.importorskip("tensorflow")
    from neural_trade.registries import load_all
    from neural_trade.training import preflight_maths as pm

    thr = pm.load_thresholds()
    out = {}
    for name, cfg in (("off", _small()), ("on", _small(UNSIGNED_TARGETS=EVENTS))):
        load_all(cfg, strict=False)
        meas = pm.measure(cfg, steps=10)
        out[name] = (cfg, meas, pm.judge(meas, thr, cfg))
    return out


def test_the_maths_preflight_finds_the_head_at_its_expectation_and_no_new_violation(maths):
    _, off, f_off = maths["off"]
    _, on, f_on = maths["on"]
    names = [f"unsigned_h{i}" for i in range(3)] + ["unsigned_val"]
    assert not [n for n in off["terms"] if n.startswith("unsigned")]
    for name in names:
        row = on["terms"][name]
        assert row["active"] and row["kind"] == "formula" and row["derivation"], name
        assert row["check"]["ok"], (name, row)
        assert 0.0 < row["measured"] < (3 if name == "unsigned_val" else 1) * np.log(2.0), (name, row["measured"])
    assert on["terms"]["total"]["check"]["ok"]       # the term is added to the total the expectation adds it to
    violations = lambda fs: {(f.kind, f.field) for f in fs if f.level == "violation"}  # noqa: E731
    assert violations(f_on) <= violations(f_off), sorted(violations(f_on) - violations(f_off))
    # the gradient census: the term reaches the head's variables; with the deep kernels at 0 it reaches neither the
    # trunk nor the indicators at initialisation, and no thresholds file has its floor yet: a note, never a block
    g = on["gradient"]
    assert g["values"]["unsigned"] > 0.0
    assert g["terms"]["unsigned"]["head"]["norm"] > 0.0
    assert g["terms"]["unsigned"].get("trunk", {"norm": 0.0})["norm"] == 0.0
    own = [(f.kind, f.level) for f in f_on if f.field == "unsigned"]
    assert own == [("gradient_unchecked", "note")], own
    assert "unsigned" not in off["gradient"]["values"]


def test_the_census_sees_the_unsigned_weight_only_with_the_head():
    from neural_trade.training import preflight as pf

    on = pf.census(_small(UNSIGNED_TARGETS=EVENTS), fields=["LAMBDA_UNSIGNED"])
    row = on["fields"]["LAMBDA_UNSIGNED"]
    assert on["findings"] == [] and row["status"] == "effect" and row["stage"] == "loss", (on["findings"], row)
    off = pf.census(_small(), fields=["LAMBDA_UNSIGNED"])
    assert off["findings"] == [] and off["fields"]["LAMBDA_UNSIGNED"]["status"] == "declared_inactive", off


# ------------------------------------------------------------------------------------------------ a trained run
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One CPU epoch of ``train_and_evaluate`` with the head on, the weights calibrated and a bundle saved:
    ``(directory, raw bars, config, TrainResult)``."""
    pytest.importorskip("tensorflow")
    from neural_trade.training.trainer import train_and_evaluate

    d = tmp_path_factory.mktemp("unsigned_run")
    raw = _bars()
    raw.to_csv(d / "bars.csv", index=False)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        cfg = _small(EPOCHS=1, BATCH_SIZE=16, MAX_SEQUENCE_COUNT=1200, PATIENCE=1, EARLY=1, FOLD_INDEX=-1, SEED=0,
                     UNSIGNED_TARGETS=EVENTS, CSV_PATH=str(d / "bars.csv"), MODEL_PATH=str(d / "w.h5"),
                     SCALER_PATH=str(d / "s.joblib"), ARTIFACTS_DIR=str(d / "artifacts"))
        result = train_and_evaluate(config=cfg, epochs=1, force=True, calibrate=True, save_artifacts=True)
    finally:
        os.chdir(cwd)
    return d, raw, cfg, result


def test_the_run_calibrates_the_weight_logs_the_term_and_records_both_probabilities(trained):
    _, _, cfg, result = trained
    u = result.unsigned
    assert u["events"] == EVENTS and u["horizon_steps"] == [10, 15, 20]
    assert np.asarray(u["baseline"]["coef"]).shape == (3, 7, len(EVENTS)) and all(map(all, u["baseline"]["fitted"]))
    n = len(result.y_test)
    for block, rows in (("test", n), ("cal", None)):
        arrays = u[block]
        for name in ("prob", "baseline_prob", "label"):
            assert arrays[name].shape[1:] == (3, len(EVENTS)) and (rows is None or len(arrays[name]) == rows)
        assert np.isfinite(arrays["prob"]).all() and ((arrays["prob"] > 0) & (arrays["prob"] < 1)).all()
        assert np.isfinite(arrays["baseline_prob"]).all()
        known = arrays["label"][np.isfinite(arrays["label"])]
        assert set(np.unique(known)) <= {0.0, 1.0} and 0 < known.sum() < known.size
    # one epoch moved the head away from its start: the deep kernels learned
    assert np.abs(u["test"]["prob"] - u["test"]["baseline_prob"]).max() > 1e-4
    # the weight was calibrated like the others, and the trained model carries it
    lam = result.calibration_lambdas["lambda_unsigned"]
    assert np.isfinite(lam) and cfg.CALIB_LAMBDA_MIN <= lam <= cfg.CALIB_LAMBDA_MAX
    assert float(result.model.lambda_unsigned) == pytest.approx(lam)
    hist = result.history.history
    for key in ("unsigned_loss", "unsigned_h0", "unsigned_h2", "val_unsigned_loss", "contrib_unsigned",
                "masked_unsigned_total"):
        assert key in hist and np.isfinite(hist[key]).all(), key
    # on the validation block every step is logged (the training means of the terms skip steps, TRAIN_METRICS_EVERY)
    assert hist["val_contrib_unsigned"][0] == pytest.approx(lam * hist["val_unsigned_loss"][0], rel=1e-4)


def test_the_bundle_and_the_predictor_serve_the_heads_probabilities(trained):
    from neural_trade.data.processor import split_arrays
    from neural_trade.data.windowing import first_anchor
    from neural_trade.serving.predictor import Predictor

    d, raw, cfg, result = trained
    meta = json.loads((d / "artifacts" / "meta.json").read_text(encoding="utf-8"))
    assert meta["unsigned"]["events"] == EVENTS and meta["unsigned"]["baseline"] == json.loads(
        json.dumps(result.unsigned["baseline"]))
    assert meta["lambda_values_final"]["lambda_unsigned"] == pytest.approx(float(result.model.lambda_unsigned))
    p = Predictor.from_artifacts(d / "artifacts")
    assert p.config.UNSIGNED_TARGETS == EVENTS and p.model.output_names[-1] == "unsigned_logits"
    batch, _df, _anchors = p.predict_windows_frame(raw, batch_size=cfg.BATCH_SIZE)
    test = split_arrays(result.config)["test"]
    rows = test["anchor_bar"] - (first_anchor(cfg.LOOKBACK, cfg.EXTENDED_TREND_PERIODS) - 1)
    want = result.unsigned["test"]["prob"]
    assert set(batch.unsigned_prob) == {"h0", "h1", "h2"}
    for i, h in enumerate(("h0", "h1", "h2")):
        assert list(batch.unsigned_prob[h]) == EVENTS
        for j, event in enumerate(EVENTS):
            np.testing.assert_allclose(batch.unsigned_prob[h][event][rows], want[:, i, j], rtol=0, atol=1e-5,
                                       err_msg=f"{h} {event}")
    frame = batch.to_frame()
    cols = [c for c in frame.columns if "_unsigned_" in c]
    assert cols == [f"{h}_unsigned_{e}" for h in ("h0", "h1", "h2") for e in EVENTS]
    np.testing.assert_array_equal(frame["h1_unsigned_path_k2"].to_numpy(), batch.unsigned_prob["h1"]["path_k2"])
    last = p.predict_last(raw)
    assert last["h2"]["unsigned_big20"] == pytest.approx(float(batch.unsigned_prob["h2"]["big20"][-1]), abs=2e-6)
    # the price, direction and variance outputs are the ones the run reported: the head left them where they were
    np.testing.assert_allclose(batch.direction_prob["h1"][rows], result.predictions["direction_prob"]["h1"],
                               rtol=0, atol=1e-5)


def test_the_scorer_writes_the_head_against_its_baseline(trained, tmp_path):
    from neural_trade.evaluation.frame import PredictionFrame
    from neural_trade.evaluation.unsigned import SCORE_KEYS, score_unsigned
    from neural_trade.experiments.scorer import score_result

    _, _, cfg, result = trained
    scored = score_result(result, role="dev", out_dir=tmp_path, backtest_params={"random_seeds": 5})
    test = result.unsigned["test"]
    want = score_unsigned(test["prob"], test["label"], EVENTS, cfg.HORIZON_STEPS, baseline_prob=test["baseline_prob"])
    for h, per_event in want.items():
        for event, row in per_event.items():
            for key in SCORE_KEYS:
                got = scored.scores[f"{h}/unsigned/{event}/{key}"]
                if not np.isfinite(row[key]):
                    assert got is None, (h, event, key)       # result.json writes a missing number as null
                else:
                    assert got == pytest.approx(row[key], rel=1e-12, abs=1e-12), (h, event, key)
    assert scored.scores["h1/unsigned/end_k1/auc_diff"] == pytest.approx(
        scored.scores["h1/unsigned/end_k1/auc"] - scored.scores["h1/unsigned/end_k1/baseline_auc"])
    report = json.loads((tmp_path / "eval_report_dev.json").read_text(encoding="utf-8"))
    assert set(report["unsigned"]["horizons"]) == {"h0", "h1", "h2"}
    assert set(report["unsigned"]["horizons"]["h0"]) == set(EVENTS)
    md = (tmp_path / "eval_report_dev.md").read_text(encoding="utf-8")
    assert "## Unsigned events (NT-320)" in md and "| h1 (15 bars) | path_k2 |" in md
    stored = PredictionFrame.load_npz(tmp_path / "predictions_oos.npz").meta["unsigned"]
    assert stored["events"] == EVENTS
    for name in ("prob", "baseline_prob", "label"):
        np.testing.assert_array_equal(stored[name], np.asarray(test[name], dtype=np.float64))
    cal = PredictionFrame.load_npz(tmp_path / "predictions_cal.npz").meta["unsigned"]
    np.testing.assert_array_equal(cal["prob"], np.asarray(result.unsigned["cal"]["prob"], dtype=np.float64))
