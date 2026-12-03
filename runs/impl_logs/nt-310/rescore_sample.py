"""NT-310 criterion 4: rescore stored runs with the code on PYTHONPATH and dump every scored number.

    PYTHONPATH=<checkout>/src python rescore_sample.py OUT.json

Run from the main checkout (D:/Разобрать/nt/neural_trade), where the runs and the data files are, once with the
base commit's src and once with nt-310's; the two JSON files must be identical. Engine cells: the stored
predictions_oos.npz / predictions_cal.npz are scored the way experiments.scorer.score_result scores a fresh
run (baselines fitted on the rebuilt train block, the reference context attached, evaluate() with the
backtest of the default strategy fitted on the calibration block). The notebook run (a CLI train run, no
stored predictions) is re-predicted from its serving bundle on the rebuilt test and calibration blocks and
scored the way cli.cmd_train scores it. With nt-310's code the alignment checks (load_block's anchor
timestamps, check_block_alignment, check_future_information) run on every block.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import neural_trade  # noqa: F401  (CUDA DLLs, before tensorflow)
import numpy as np

RUNS = Path("runs")
CELLS = [
    "scenarios/reference_default/20260929T091815Z-82a848f-dc68ab72-default__f-3__s0",
    "scenarios/funnel_night_v1_confirm/20261201T184026Z-006d0d20-514b1470-control__f-10__s0-ea9dd3",
    "scenarios/acc_recheck_h1/20261127T193817Z-e3f02624-42f64fc6-no_skip__f-10__s0-267f40",
]
NOTEBOOK_RUN = "20261202T223511Z-0d2047cd-dirty-09778eb4"


def _clean(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            v = float(v)
            out[k] = None if math.isnan(v) else v
    return out


def _new_code() -> bool:
    import neural_trade.evaluation.frame as fr
    return hasattr(fr, "check_block_alignment")


def score_cell(run_dir: Path) -> dict:
    from neural_trade.core.config import Config
    from neural_trade.core.costs import cost_profile_of
    from neural_trade.data.processor import split_arrays
    from neural_trade.evaluation.baselines import BaselineSet, attach_reference_context
    from neural_trade.evaluation.report import evaluate
    from neural_trade.experiments.scorer import BlockSignals, fit_and_backtest, load_block
    from neural_trade.strategy import Strategies

    cfg = Config.from_stored_yaml(run_dir / "config.yaml")
    arrays = split_arrays(cfg)
    if _new_code():
        from neural_trade.evaluation.frame import check_future_information
        frame, bars, _ = load_block(run_dir / "predictions_oos.npz", arrays=arrays)
        cal, _, _ = load_block(run_dir / "predictions_cal.npz", arrays=arrays)
        check_future_information(frame, run=run_dir.name)
    else:
        frame, bars, _ = load_block(run_dir / "predictions_oos.npz")
        cal, _, _ = load_block(run_dir / "predictions_cal.npz")
    frame.X_raw = arrays["test"]["X"]
    steps = tuple(int(s) for s in cfg.HORIZON_STEPS)
    tr = arrays["train"]
    baselines = BaselineSet.fit(tr["X"], tr["y"], tr["last_close"], float(cfg.DIR_DEADBAND_BPS),
                                horizon_steps=steps).fit_references(arrays, steps)
    attach_reference_context(frame, arrays, "test")
    signals = BlockSignals.build(cal, frame)
    res, _ = fit_and_backtest(signals, bars, strategy=Strategies.default, bar_minutes=float(cfg.RESAMPLE_MINUTES),
                              cost_profile=cost_profile_of(cfg))
    report = evaluate(frame, cfg, baselines=baselines, cal_frame=cal, backtest=res.to_dict())
    return {"n": len(frame), "flat": _clean(report.flat()), "backtest": _clean(res.summary or {})}


def score_notebook_run(run_dir: Path) -> dict:
    from neural_trade.data.processor import split_arrays
    from neural_trade.evaluation.baselines import BaselineSet, attach_reference_context
    from neural_trade.evaluation.report import evaluate
    from neural_trade.serving.predictor import Predictor

    pred = Predictor.from_artifacts(run_dir / "artifacts")
    cfg = pred.config
    if not Path(cfg.CSV_PATH).exists():          # the notebook ran in notebooks/: "../binance_btcusdt_1min_ccxt.csv"
        cfg.override(CSV_PATH=Path(cfg.CSV_PATH).name)
    arrays = split_arrays(cfg)
    b = pred.bundle

    def frame_of(name):
        blk = arrays[name]
        batch = pred.predict(blk["X_model"], blk["last_close"])
        f = batch.to_prediction_frame(b.pred_scale, b.pred_mean, y=blk["y"], split=name)
        f.X_raw = blk["X"]
        return f

    test, cal = frame_of("test"), frame_of("cal")
    steps = tuple(int(s) for s in cfg.HORIZON_STEPS)
    tr = arrays["train"]
    baselines = BaselineSet.fit(tr["X"], tr["y"], tr["last_close"], float(cfg.DIR_DEADBAND_BPS),
                                horizon_steps=steps).fit_references(arrays, steps)
    if _new_code():
        from neural_trade.evaluation.frame import check_block_alignment, check_future_information
        check_block_alignment(test, arrays["test"], run=run_dir.name, df=arrays["df"], what="test block")
        check_future_information(test, run=run_dir.name)
    attach_reference_context(test, arrays, "test")
    report = evaluate(test, cfg, baselines=baselines, cal_frame=cal, run_id=run_dir.name)
    return {"n": len(test), "flat": _clean(report.flat())}


def main(out: str) -> None:
    result = {"new_code": _new_code(), "runs": {}}
    result["runs"][NOTEBOOK_RUN] = score_notebook_run(RUNS / NOTEBOOK_RUN)
    for c in CELLS:
        result["runs"][c] = score_cell(RUNS / c)
    for k, v in result["runs"].items():
        print(k, "n", v["n"], "numbers", len(v["flat"]))  # noqa: T201
    Path(out).write_text(json.dumps(result, indent=1, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
