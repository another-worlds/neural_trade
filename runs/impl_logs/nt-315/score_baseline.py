"""NT-315 bit-identity proof of score_result: score fixed TrainResult stand-ins and write every output file, so the
base source and the branch can be compared file by file.

    python score_baseline.py <out dir>          (PYTHONPATH picks the source)

Cases:
  synth_uncal   the engine tests' fake result (synthetic bars, no calibration pipeline)
  synth_cal     the same with a real CalibrationPipeline fitted like the trainer's (realized_vol, delta shrinkage)
  real_hygiene  funnel_night_v1_confirm hygiene f-10 s0 (read-only): its stored raw heads, the pipeline refitted on
                its stored calibration-block predictions with split_arrays' cal block, scored on its fold
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import neural_trade  # noqa: F401
from neural_trade.calibration import CalibrationPipeline
from neural_trade.core.config import Config
from neural_trade.data.processor import split_arrays
from neural_trade.evaluation.frame import PredictionFrame
from neural_trade.experiments.scorer import score_result

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
HORIZONS = ("h0", "h1", "h2")
CELL = Path("D:/Разобрать/nt/neural_trade/runs/scenarios/funnel_night_v1_confirm/"
            "20261201T200823Z-006d0d20-3884bc80-hygiene__f-10__s0-ea9dd3")


def synthetic_csv(path: Path) -> Path:
    rng = np.random.default_rng(0)
    close = (110_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=3_000)))).astype(np.float32).astype(np.float64)
    rng = np.random.default_rng(1)
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 15.0, size=close.shape[0]))
    df = pd.DataFrame({"datetime": pd.date_range("2025-10-11 02:30:00", periods=close.shape[0], freq="1min", tz="UTC"),
                       "open": open_, "high": np.maximum(open_, close) + spread,
                       "low": np.minimum(open_, close) - spread, "close": close,
                       "volume": rng.gamma(shape=2.0, scale=20.0, size=close.shape[0])})
    df.to_csv(path, index=False)
    return path


def fake(cfg, calibrated: bool):
    from sklearn.preprocessing import StandardScaler

    arrays = split_arrays(cfg)
    rng = np.random.default_rng([int(cfg.SEED), int(cfg.FOLD_INDEX) % 97])
    scaler = StandardScaler().fit(arrays["train"]["y"].reshape(-1, 1))
    scale = float(scaler.scale_[0])

    def heads(block):
        y = np.asarray(block["y"], float)
        signal = y / scale + rng.normal(0.0, 3.0, y.shape)
        return {"delta": {h: 0.1 * scale * signal[:, i] for i, h in enumerate(HORIZONS)},
                "direction_prob": {h: 1.0 / (1.0 + np.exp(-0.5 * signal[:, i])) for i, h in enumerate(HORIZONS)},
                "variance": {h: (1.0 + 0.1 * i) * (1.0 + 0.2 * rng.random(len(y))) for i, h in enumerate(HORIZONS)}}

    test, cal = heads(arrays["test"]), heads(arrays["cal"])
    pipe, served = None, None
    if calibrated:
        pipe = CalibrationPipeline(conformal_scale="realized_vol", shrink_delta=True)
        pipe.fit_from_arrays(predictions_dict=cal, y_true_delta_raw=np.asarray(arrays["cal"]["y"], float),
                             last_close=np.asarray(arrays["cal"]["last_close"], float),
                             deadband_bps=float(cfg.DIR_DEADBAND_BPS), windows=arrays["cal"]["X"],
                             pred_scale=scale, horizon_steps=tuple(cfg.HORIZON_STEPS))
        served = pipe.apply(test, alpha=0.1, windows=arrays["test"]["X"])
    return SimpleNamespace(
        config=cfg, target_scaler=scaler, predictions=test, y_test=arrays["test"]["y"],
        last_close_test=arrays["test"]["last_close"], predictions_calibrated=served, windows_test=arrays["test"]["X"],
        predictions_cal=cal, y_cal=arrays["cal"]["y"], last_close_cal=arrays["cal"]["last_close"],
        windows_cal=arrays["cal"]["X"], calibration_pipeline=pipe, history=None, weights_epoch=1,
        weights_val_loss=0.5), arrays


def from_cell(run_dir: Path):
    cfg = Config.from_stored_yaml(run_dir / "config.yaml")
    arrays = split_arrays(cfg)
    oos, cal = (PredictionFrame.load_npz(run_dir / f) for f in ("predictions_oos.npz", "predictions_cal.npz"))

    def raw(frame):
        return {"delta": {h: frame.meta["delta_raw"][h] for h in frame.horizons},
                "direction_prob": dict(frame.direction_prob), "variance": dict(frame.variance_scaled)}

    test_raw, cal_raw = raw(oos), raw(cal)
    scaler = SimpleNamespace(scale_=np.asarray([oos.pred_scale]), mean_=np.asarray([oos.pred_mean]))
    pipe = CalibrationPipeline(conformal_scale=cfg.CONFORMAL_SCALE, shrink_delta=bool(cfg.DELTA_SHRINKAGE))
    pipe.fit_from_arrays(predictions_dict=cal_raw, y_true_delta_raw=np.asarray(arrays["cal"]["y"], float),
                         last_close=np.asarray(arrays["cal"]["last_close"], float),
                         deadband_bps=float(cfg.DIR_DEADBAND_BPS), windows=arrays["cal"]["X"],
                         pred_scale=float(oos.pred_scale), horizon_steps=tuple(cfg.HORIZON_STEPS))
    served = pipe.apply(test_raw, alpha=0.1, windows=arrays["test"]["X"])
    diag = {}
    for h in oos.horizons:   # does the refit reproduce what the trained cell stored?
        diag[h] = {"served_delta_max_abs": float(np.max(np.abs(served["delta"][h] - oos.delta[h]))),
                   "p_cal_max_abs": float(np.max(np.abs(served["direction_prob"][h] - oos.direction_prob_calibrated[h]))),
                   "lo_max_abs": float(np.max(np.abs(served["intervals"][h][0] - oos.intervals[h][0]))),
                   "beta_refit": float(pipe.delta_scale[h]), "beta_stored": float(oos.meta["delta_scale"][h])}
    result = SimpleNamespace(
        config=cfg, target_scaler=scaler, predictions=test_raw, y_test=oos.y, last_close_test=oos.last_close,
        predictions_calibrated=served, windows_test=arrays["test"]["X"], predictions_cal=cal_raw, y_cal=cal.y,
        last_close_cal=cal.last_close, windows_cal=arrays["cal"]["X"], calibration_pipeline=pipe, history=None,
        weights_epoch=None, weights_val_loss=None)
    return result, arrays, diag


csv = synthetic_csv(OUT / "bars.csv")
tiny = Config(CSV_PATH=str(csv), MAX_SEQUENCE_COUNT=1500, EPOCHS=1, BATCH_SIZE=32, FOLD_INDEX=-2, SEED=0)
cases = {}
for name, calibrated in (("synth_uncal", False), ("synth_cal", True)):
    res, arrays = fake(tiny, calibrated)
    d = OUT / name
    d.mkdir(exist_ok=True)
    scored = score_result(res, role="dev", strategy="calibrated_quantile", backtest_params={"random_seeds": 5},
                          run_id=name, out_dir=d, meta={"case": name}, arrays=arrays)
    (d / "scores.json").write_text(json.dumps(scored.scores, indent=1, sort_keys=True), encoding="utf-8")
    cases[name] = len(scored.scores)
if "--no-real" not in sys.argv:
    res, arrays, diag = from_cell(CELL)
    d = OUT / "real_hygiene"
    d.mkdir(exist_ok=True)
    scored = score_result(res, role="dev", strategy="calibrated_quantile", backtest_params={}, run_id="real_hygiene",
                          out_dir=d, meta={"case": "real_hygiene"}, arrays=arrays)
    (d / "scores.json").write_text(json.dumps(scored.scores, indent=1, sort_keys=True), encoding="utf-8")
    (d / "refit_diag.json").write_text(json.dumps(diag, indent=1), encoding="utf-8")
    stored = json.loads((CELL / "result.json").read_text(encoding="utf-8"))["scores"]
    keys = ["h0/direction/auc", "h1/direction/auc", "h2/direction/auc", "h1/variance/crpss", "backtest/sharpe_net"]
    print("real cell: refit vs stored scores", {k: (scored.scores.get(k), stored.get(k)) for k in keys})
    print("refit diag", json.dumps(diag))
    cases["real_hygiene"] = len(scored.scores)
print("scored", cases)
