"""Train -> save the artifact bundle -> load a Predictor -> identical predictions (plan B5/B13)."""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def trained(tmp_path_factory, synthetic_bars):
    import os

    import tensorflow as tf

    from neural_trade.core.config import Config
    from neural_trade.training.trainer import train_and_evaluate

    tmp = tmp_path_factory.mktemp("rt")
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        tf.keras.utils.set_random_seed(0)
        synthetic_bars.to_csv(tmp / "bars.csv", index=False)
        # NT-323 (D-073): this round trip feeds plain series windows; the variance context has its own predictor tests
        cfg = Config(EPOCHS=1, BATCH_SIZE=16, MAX_SEQUENCE_COUNT=1200, PATIENCE=1, EARLY=1, VARIANCE_CONTEXT=False,
                     CSV_PATH=str(tmp / "bars.csv"), MODEL_PATH=str(tmp / "w.h5"),
                     SCALER_PATH=str(tmp / "s.joblib"), ARTIFACTS_DIR=str(tmp / "artifacts"))
        result = train_and_evaluate(config=cfg, epochs=1, force=True, calibrate=False, save_artifacts=True)
    finally:
        os.chdir(cwd)
    return cfg, result


def _raw_test_windows(cfg, result):
    """The raw MODEL-INPUT windows of the test block: OHLCV [N, L, C] at the NT-047
    default, close windows [N, L] in close-only mode."""
    from neural_trade.data.processor import DataProcessor
    from neural_trade.data.windowing import (frame_series, make_multichannel_windows,
                                             make_sequences_with_extended_trends)

    df, close = DataProcessor(cfg).load_and_prepare_data()
    if len(cfg.input_series()) > 1:
        X = make_multichannel_windows(cfg, frame_series(cfg, df), cfg.LOOKBACK)
    else:
        X = make_sequences_with_extended_trends(cfg, close, cfg.LOOKBACK)[0]
    X = X[-cfg.MAX_SEQUENCE_COUNT:] if len(X) > cfg.MAX_SEQUENCE_COUNT else X
    return X[result.fold.test]


def test_bundle_contents(trained):
    cfg, result = trained
    from pathlib import Path

    d = Path(result.artifacts_dir)
    assert (d / "weights.h5").exists() and (d / "config.yaml").exists() and (d / "meta.json").exists()
    assert (d / "calibration").is_dir()


def test_served_predictions_equal_the_reported_ones(trained):
    from neural_trade.serving.predictor import Predictor

    cfg, result = trained
    p = Predictor.from_artifacts(result.artifacts_dir)
    batch = p.predict(_raw_test_windows(cfg, result), result.last_close_test)
    for kind, served in (("direction_prob", batch.direction_prob), ("variance", batch.variance_scaled)):
        for h in ("h0", "h1", "h2"):
            np.testing.assert_array_equal(served[h], result.predictions[kind][h], err_msg=f"{kind}/{h}")
    for h in ("h0", "h1", "h2"):  # the served delta is the calibration pipeline's (delta shrinkage)
        np.testing.assert_allclose(batch.delta[h], result.predictions_calibrated["delta"][h], rtol=1e-12,
                                   err_msg=f"delta/{h}")
    for h in ("h0", "h1", "h2"):
        np.testing.assert_allclose(batch.direction_prob_calibrated[h],
                                   result.predictions_calibrated["direction_prob"][h], rtol=1e-12)
        lo, hi = batch.interval[h]
        assert np.all(lo < hi)
        # NT-132 (5): the served intervals are the reported ones, not only well-ordered
        rep_lo, rep_hi = result.predictions_calibrated["intervals"][h]
        np.testing.assert_allclose(lo, rep_lo, rtol=1e-12, err_msg=f"interval lo/{h}")
        np.testing.assert_allclose(hi, rep_hi, rtol=1e-12, err_msg=f"interval hi/{h}")


def test_uncalibrated_predict_returns_the_raw_heads(trained):
    """calibrated=False must skip the pipeline: raw delta, raw probabilities, no intervals."""
    from neural_trade.serving.predictor import Predictor

    cfg, result = trained
    p = Predictor.from_artifacts(result.artifacts_dir)
    batch = p.predict(_raw_test_windows(cfg, result), result.last_close_test, calibrated=False)
    for h in ("h0", "h1", "h2"):
        np.testing.assert_array_equal(batch.delta[h], result.predictions["delta"][h], err_msg=f"delta/{h}")
        np.testing.assert_array_equal(batch.direction_prob_calibrated[h], result.predictions["direction_prob"][h])
        assert np.all(np.isnan(batch.interval[h][0]))


def test_predict_frame_and_predict_last(trained, synthetic_bars):
    from neural_trade.serving.predictor import Predictor

    cfg, result = trained
    p = Predictor.from_artifacts(result.artifacts_dir)
    frame = p.predict_frame(synthetic_bars)
    assert frame.index[-1] == synthetic_bars["datetime"].iloc[-1]
    assert {"h1_delta", "h1_p_up_calibrated", "h1_lo90", "h1_hi90", "h1_gauss_p_up"} <= set(frame.columns)
    last = p.predict_last(synthetic_bars)  # OHLCV bundle: predict_last takes the raw frame (NT-047)
    assert set(last) == {"h0", "h1", "h2"} and last["h1"]["horizon_bars"] == cfg.HORIZON_STEPS[1]
    # one window vs a batch: different GEMM tiling, float32 round-off only
    np.testing.assert_allclose(last["h2"]["delta"], frame["h2_delta"].iloc[-1], rtol=1e-4)
