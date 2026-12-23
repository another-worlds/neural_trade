"""Record or verify a small deterministic training run, to prove a refactor changed no behaviour.

    python scripts/golden_run.py record OUT.npz [--setup tiny|wide] [--repo PATH]
    python scripts/golden_run.py verify OUT.npz [--setup tiny|wide] [--repo PATH] [--atol 1e-6] [--set KEY=VALUE ...]
    python scripts/golden_run.py record tests/fixtures/golden_scoring.npz --tier scoring    # NT-128, no training
    python scripts/golden_run.py verify tests/fixtures/golden_scoring.npz                   # tier from the record

Two tiers (``--tier``; a record stores its tier under ``_tier`` and ``verify`` uses it):

* ``training`` (the default): the training run below.
* ``scoring`` (NT-128): the scoring path alone, in seconds and without importing TensorFlow (``run_scoring``). The
  blocks come from the bundled 30-day file (``split_arrays`` of the shipped defaults at the tiny setup's size); the
  network's raw head outputs on the calibration and out-of-sample blocks are replaced by a seeded synthetic set made
  from the blocks' own targets and windows (a real but noisy signal, so every fit has an interior answer). From
  there the code is the scorer's (``experiments.scorer.score_result``): the calibration pipeline fitted on the
  calibration block (temperatures, the delta betas, the conformal quantiles), the served frames, the baselines,
  ``evaluate`` (``EvalReport.flat()``) and a backtest of every registered strategy with its random null. The record
  is ``tests/fixtures/golden_scoring.npz``; ``tests/test_golden_scoring.py`` verifies it in the fast suite.

``--set`` (repeatable; value parsed as YAML: ``false``, ``0.1``, ``none``) adds config overrides to the run,
for example to reach an old default after a default change (NT-323).

Runs train_and_evaluate on CPU with TF_DETERMINISTIC_OPS and 2 epochs (lambda calibration pass
included), then stores the per-epoch history, calibrated lambdas, learned periods, the test
predictions and the fold's block boundaries. `verify` re-runs and compares every array. A pure code
move reproduces the numbers to float32 round-off or better; anything larger means the move changed
behaviour.

Two setups (``--setup``), both on the shipped defaults (OHLCV input with all 14 indicator families,
D-047, and the hygiene bundle, D-073) and the bundled 30-day file:

* ``tiny`` (the default, as before NT-312): the 'tscv' layout capped at 3,000 sequences, the
  newest fold. Records golden_nt117 / nt124 / nt323.
* ``wide`` (NT-312 point 4): the walk-forward 'timed' layout of the micro and Binance studies, with
  wall-clock blocks (train 36 h, val / cal / test 6 h each, the 80-bar purge gap between them) on fold
  -2 of 3 placed 7 days apart from the file's end, so the timed fold placement, the purge and the
  span windowing are on the recorded path. Record golden_nt312.

A record stores its setup under ``_setup``; ``verify`` uses it when ``--setup`` is not given.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYTHONHASHSEED", "0")

OVERRIDES = {"MAX_SEQUENCE_COUNT": 3000, "BATCH_SIZE": 64}
# NT-312 (4): the timed walk-forward split path at a size that still trains in minutes on the CPU.
WIDE_OVERRIDES = {"FOLD_LAYOUT": "timed", "TRAIN_MINUTES": 2160.0, "VAL_MINUTES": 360.0, "CAL_MINUTES": 360.0,
                  "TEST_MINUTES": 360.0, "N_FOLDS": 3, "FOLD_SPACING_DAYS": 7.0, "FOLD_INDEX": -2,
                  "BATCH_SIZE": 64}
SETUPS = {"tiny": OVERRIDES, "wide": WIDE_OVERRIDES}
EPOCHS = 2
META_KEY = "_setup"
TIER_KEY = "_tier"
TIERS = ("training", "scoring")
SCORING_SEED = 128
# the scoring tier's blocks: the tiny setup's size (the backtests stay fast); the shipped defaults otherwise
SCORING_OVERRIDES = {"MAX_SEQUENCE_COUNT": 3000}


def _train_and_evaluate():
    try:
        from neural_trade.training.trainer import train_and_evaluate  # after Phase B
    except ImportError:
        from model import train_and_evaluate  # Phase A layout
    return train_and_evaluate


def run(repo: Path, extra_overrides: dict | None = None, setup: str = "tiny") -> dict:
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "src"))
    train_and_evaluate = _train_and_evaluate()
    work = Path(tempfile.mkdtemp(prefix="golden_"))
    os.chdir(work)
    overrides = dict(SETUPS[setup], **(extra_overrides or {}), MODEL_PATH=str(work / "w.h5"), SCALER_PATH=str(work / "s.joblib"))
    res = train_and_evaluate(csv_path=str(repo / "binance_btcusdt_1min_ccxt.csv"),
                             config_overrides=overrides, epochs=EPOCHS, force=True,
                             calibrate=True, fit_calibration=True)
    import numpy as np
    out = {}
    hist = res.history.history
    for k in sorted(hist):
        out[f"hist/{k}"] = np.asarray(hist[k], dtype=np.float64)
    for kind in ("delta", "direction_prob", "variance"):
        for h, v in res.predictions[kind].items():
            out[f"pred/{kind}/{h}"] = np.asarray(v, dtype=np.float64)
    for k, v in sorted((res.calibration_lambdas or {}).items()):
        out[f"calib_lambda/{k}"] = np.asarray([v], dtype=np.float64)
    layer = res.model._indicator_layer
    for k, v in sorted(layer.get_learned_parameters().items()):
        out[f"period/{k}"] = np.asarray([v], dtype=np.float64)
    # NT-124: the fitted temperature per horizon and the calibrated P(up) on the test block.
    pipe = res.calibration_pipeline
    if pipe is not None:
        for h, t in sorted(pipe.temperature_scaler.temperatures.items()):
            out[f"temperature/{h}"] = np.asarray([t], dtype=np.float64)
    for h, v in sorted(((res.predictions_calibrated or {}).get("direction_prob") or {}).items()):
        out[f"calibrated/direction_prob/{h}"] = np.asarray(v, dtype=np.float64)
    # NT-128 (3): the rest of predictions_calibrated (served delta, conformal bounds), the betas and the conformal
    # quantiles. New keys: a record made before them verifies with these listed as extra.
    if pipe is not None:
        out.update(_pipeline_arrays(pipe))
    out.update(_calibrated_arrays(res.predictions_calibrated or {}, skip=("direction_prob",)))
    for h, rep in sorted((res.calibration_report or {}).items()):
        out[f"coverage/{h}"] = np.asarray([rep["coverage90"], rep["width90"]], dtype=np.float64)
    # NT-312 (4): the fold's blocks (first index, last index, length), so a split or purge change fails
    # here by name, not only through the numbers it moves.
    fold = res.fold
    if fold is not None:
        for b in ("train", "val", "cal", "test"):
            idx = np.asarray(getattr(fold, b))
            out[f"split/{b}"] = np.asarray([idx[0], idx[-1], len(idx)] if len(idx) else [0, 0, 0], dtype=np.float64)
        out["split/gap"] = np.asarray([fold.gap], dtype=np.float64)
    return out


def _pipeline_arrays(pipe) -> dict:
    """A fitted CalibrationPipeline's numbers: temperature, delta beta and 90% conformal quantile per horizon."""
    import numpy as np
    out = {}
    for h in pipe.horizons:
        out[f"temperature/{h}"] = np.asarray([pipe.temperature_scaler.temperatures[h]], dtype=np.float64)
        out[f"delta_scale/{h}"] = np.asarray([pipe.delta_scale[h]], dtype=np.float64)
        out[f"conformal_q90/{h}"] = np.asarray([pipe.conformal[h].empirical_quantile(0.1)], dtype=np.float64)
    return out


def _calibrated_arrays(cal: dict, *, skip=()) -> dict:
    """``CalibrationPipeline.apply``'s dict as flat arrays: ``calibrated/<kind>/<h>`` (intervals as lo and hi)."""
    import numpy as np
    out = {}
    for kind in ("delta", "direction_prob", "variance"):
        if kind in skip:
            continue
        for h, v in sorted((cal.get(kind) or {}).items()):
            out[f"calibrated/{kind}/{h}"] = np.asarray(v, dtype=np.float64)
    for h, (lo, hi) in sorted((cal.get("intervals") or {}).items()):
        out[f"calibrated/interval_lo/{h}"] = np.asarray(lo, dtype=np.float64)
        out[f"calibrated/interval_hi/{h}"] = np.asarray(hi, dtype=np.float64)
    return out


def synthetic_heads(block: dict, horizon_steps, pred_scale: float, seed: int) -> dict:
    """Seeded stand-ins for the network's raw heads on one block (``split_arrays`` block): ``result.predictions``
    format. Built from the block's realised targets (the signal) and its windows (the scale), with noise, so the
    temperature, the betas and the strategies all meet a weak, real edge. Not a model: only the scoring code that
    consumes these numbers is under test."""
    import numpy as np
    rng = np.random.default_rng(seed)
    y = np.asarray(block["y"], dtype=np.float64)
    close = np.asarray(block["X"], dtype=np.float64)
    close = close[..., 0] if close.ndim == 3 else close
    lc = np.asarray(block["last_close"], dtype=np.float64)
    r = np.diff(np.log(close), axis=1)
    rv = np.sqrt(np.mean(r ** 2, axis=1))               # per-bar realised vol of the window
    preds = {"delta": {}, "direction_prob": {}, "variance": {}}
    for i, k in enumerate(horizon_steps):
        h = f"h{i}"
        sd = float(np.std(y[:, i])) or 1.0
        sigma = np.sqrt(k) * rv * lc * np.exp(rng.normal(0.0, 0.2, len(y)))
        preds["delta"][h] = 0.3 * y[:, i] + rng.normal(0.0, 1.5 * sd, len(y))
        logit = 0.4 * y[:, i] / sd + rng.normal(0.0, 1.0, len(y))
        preds["direction_prob"][h] = 1.0 / (1.0 + np.exp(-1.6 * logit))   # over-confident: T > 1
        preds["variance"][h] = (sigma / pred_scale) ** 2
    return preds


def run_scoring(repo: Path, extra_overrides: dict | None = None) -> dict:
    """The scoring tier (NT-128; see the module docstring). Imports no TensorFlow (raises if the code it runs does)."""
    tf_before = sys.modules.get("tensorflow") is not None
    sys.path.insert(0, str(repo / "src"))
    import numpy as np

    from neural_trade.calibration.pipeline import CalibrationPipeline
    from neural_trade.core.config import Config
    from neural_trade.core.costs import cost_profile_of
    from neural_trade.data.processor import split_arrays
    from neural_trade.evaluation.baselines import BaselineSet, attach_reference_context
    from neural_trade.evaluation.frame import PredictionFrame
    from neural_trade.evaluation.report import evaluate
    from neural_trade.experiments.scorer import BlockSignals, fit_and_backtest
    from neural_trade.strategy import Bars, Strategies

    cfg = Config().override(**dict(SCORING_OVERRIDES, CSV_PATH=str(repo / "binance_btcusdt_1min_ccxt.csv"),
                                   **(extra_overrides or {})))
    arrays = split_arrays(cfg)
    steps = tuple(int(s) for s in cfg.HORIZON_STEPS)
    train_y = np.asarray(arrays["train"]["y"], dtype=np.float64)
    pred_scale, pred_mean = float(np.std(train_y)), float(np.mean(train_y))
    raw = {b: synthetic_heads(arrays[b], steps, pred_scale, SCORING_SEED + i) for i, b in enumerate(("cal", "test"))}

    pipe = CalibrationPipeline(conformal_scale=cfg.CONFORMAL_SCALE, shrink_delta=bool(cfg.DELTA_SHRINKAGE))
    pipe.fit_from_arrays(raw["cal"], np.asarray(arrays["cal"]["y"], float), np.asarray(arrays["cal"]["last_close"], float),
                         deadband_bps=float(cfg.DIR_DEADBAND_BPS), windows=arrays["cal"]["X"], pred_scale=pred_scale,
                         horizon_steps=steps)
    served = {b: pipe.apply(raw[b], alpha=0.1, windows=arrays[b]["X"]) for b in ("cal", "test")}

    def frame(b):        # as PredictionFrame.from_result builds it from a TrainResult
        blk, cal = arrays[b], served[b]
        f = PredictionFrame(blk["y"], blk["last_close"], cal["delta"], raw[b]["direction_prob"], raw[b]["variance"],
                            pred_scale, pred_mean, steps, "test" if b == "test" else "cal", cal["direction_prob"],
                            cal["intervals"], blk["X"])
        f.meta["delta_raw"] = {h: np.asarray(v, float) for h, v in raw[b]["delta"].items()}
        f.meta["direction_signal"] = dict(pipe.direction_signal())
        f.meta["delta_scale"] = {h: float(pipe.delta_scale[h]) for h in f.horizons}
        return f

    test, cal = frame("test"), frame("cal")
    train = arrays["train"]
    baselines = BaselineSet.fit(train["X"], train["y"], train["last_close"], float(cfg.DIR_DEADBAND_BPS),
                                horizon_steps=steps).fit_references(arrays, steps)
    attach_reference_context(test, arrays, "test")
    signals = BlockSignals.build(cal, test)
    bars = Bars.from_frame(arrays["df"], arrays["test"]["anchor_bar"])

    out = dict(_pipeline_arrays(pipe))
    out.update(_calibrated_arrays(served["test"]))
    out["signals/var_scale"] = np.asarray([signals.var_scale], dtype=np.float64)
    bt_default = None
    for name in sorted(Strategies.list_names()):
        res, _ = fit_and_backtest(signals, bars, strategy=name, bar_minutes=float(cfg.RESAMPLE_MINUTES),
                                  cost_profile=cost_profile_of(cfg))
        summ = res.summary
        null = (res.baselines or {}).get("random_same_freq") or {}      # the size-matched random null
        out[f"strategy/{name}/n_trades"] = np.asarray([summ["n_trades"]], dtype=np.float64)
        for k in ("sharpe_net", "max_drawdown", "total_return"):
            out[f"strategy/{name}/{k}"] = np.asarray([summ[k]], dtype=np.float64)
        for k in ("percentile_sharpe_net", "percentile_total_return"):
            out[f"strategy/{name}/null_{k}"] = np.asarray([null.get(k, np.nan)], dtype=np.float64)
        # every trade: entry and exit bar, side (+1 long, -1 short), fill prices, net P&L
        out[f"strategy/{name}/trades"] = np.asarray(
            [[t.entry_bar, t.exit_bar, 1.0 if str(t.side).upper() == "LONG" else -1.0, t.entry_price, t.exit_price, t.net_pnl]
             for t in res.trades], dtype=np.float64).reshape(-1, 6)
        if name == Strategies.default:
            bt_default = res.to_dict()
    report = evaluate(test, cfg, baselines=baselines, cal_frame=cal, backtest=bt_default)
    for k, v in sorted(report.flat().items()):
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            out[f"report/{k}"] = np.asarray([v], dtype=np.float64)
    if not tf_before and sys.modules.get("tensorflow") is not None:
        raise RuntimeError("the scoring tier imported tensorflow: some module on the scoring path imports it")
    return out


def parse_sets(items) -> dict:
    """``["KEY=VALUE", ...]`` -> {KEY: YAML-parsed VALUE}."""
    import yaml
    out = {}
    for it in items or []:
        key, sep, val = it.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--set expects KEY=VALUE, got {it!r}")
        out[key.strip()] = yaml.safe_load(val)
    return out


def _compare(a, b, atol: float, rtol: float):
    """(excess, message) for one array pair; excess > 0 means FAIL, inf for any non-finite or shape mismatch.

    Equal: same shape, and at every position either both NaN, or both the same infinity, or both finite
    within atol + rtol * |recorded|. A NaN or an infinity on one side only is a failure, never ignored.
    """
    import numpy as np
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf"), f"shape {a.shape} vs {b.shape}"
    same = (np.isnan(a) & np.isnan(b)) | ((np.isinf(a) | np.isinf(b)) & (a == b))
    fin = np.isfinite(a) & np.isfinite(b)
    bad_nonfinite = ~(same | fin)
    diff = np.zeros(a.shape)
    excess = np.zeros(a.shape)
    with np.errstate(invalid="ignore", over="ignore"):
        diff[fin] = np.abs(a[fin] - b[fin])
        excess[fin] = diff[fin] - (atol + rtol * np.abs(a[fin]))
    n_nf = int(bad_nonfinite.sum())
    worst = float(excess.max()) if excess.size else 0.0
    if n_nf:
        return float("inf"), f"{n_nf} non-finite mismatch(es), max|diff|(finite)={diff.max() if diff.size else 0:.3g}"
    return worst, f"max|diff|={diff.max() if diff.size else 0:.3g}"


def _detail(a, b) -> str:
    """Where a failing pair differs, readably: the values of a one-number key, else the worst position's values."""
    import numpy as np
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return f"recorded shape {a.shape}, now {b.shape}"
    if a.size == 1:
        return f"recorded {a.item():.10g}, now {b.item():.10g}"
    with np.errstate(invalid="ignore", over="ignore"):
        d = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))
    d = np.where(np.isnan(d), np.inf, d)
    i = np.unravel_index(int(np.argmax(d)), a.shape)
    n_diff = int(np.sum(d > 0))
    return f"{n_diff} of {a.size} differ; at {list(map(int, i))} recorded {a[i]:.10g}, now {b[i]:.10g}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["record", "verify"])
    ap.add_argument("path")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--tier", choices=TIERS, default=None,
                    help="training (default for record) or scoring (NT-128: no training, no TensorFlow); verify "
                         "defaults to the record's own tier")
    ap.add_argument("--setup", choices=sorted(SETUPS), default=None,
                    help="tiny (default for record) or wide (NT-312); verify defaults to the record's own setup")
    ap.add_argument("--atol", type=float, default=1e-6)
    ap.add_argument("--rtol", type=float, default=1e-5)
    ap.add_argument("--skip", action="append", default=[], metavar="PREFIX",
                    help="ignore arrays whose key starts with PREFIX (e.g. hist/ after a logging change)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="sets",
                    help="extra config override, repeatable (value parsed as YAML)")
    args = ap.parse_args(argv)
    path = Path(args.path).resolve()
    sets = parse_sets(args.sets)

    import numpy as np
    ref = None
    setup = args.setup
    tier = args.tier
    if args.mode == "verify":
        ref = dict(np.load(path).items())
        recorded = str(ref.pop(META_KEY)) if META_KEY in ref else "tiny"
        recorded_tier = str(ref.pop(TIER_KEY)) if TIER_KEY in ref else "training"
        if setup is None:
            setup = recorded
        elif setup != recorded:
            raise SystemExit(f"--setup {setup} but {path.name} was recorded with setup {recorded}")
        if tier is None:
            tier = recorded_tier
        elif tier != recorded_tier:
            raise SystemExit(f"--tier {tier} but {path.name} was recorded with tier {recorded_tier}")
    setup = setup or "tiny"
    tier = tier or "training"
    if tier == "scoring":
        if args.setup not in (None, "tiny") or setup != "tiny":
            raise SystemExit("--setup applies to the training tier only")
        out = run_scoring(Path(args.repo).resolve(), sets) if sets else run_scoring(Path(args.repo).resolve())
    else:
        kwargs = {"setup": setup} if setup != "tiny" else {}
        out = run(Path(args.repo).resolve(), sets, **kwargs) if sets else run(Path(args.repo).resolve(), **kwargs)

    if args.mode == "record":
        stamp = {META_KEY: np.asarray(setup)}
        if tier != "training":
            stamp[TIER_KEY] = np.asarray(tier)
        np.savez_compressed(path, **out, **stamp)
        print(f"[golden] recorded {len(out)} arrays (tier {tier}, setup {setup}) -> {path}")
        return 0

    ref = {k: v for k, v in ref.items() if not any(k.startswith(p) for p in args.skip)}
    out = {k: v for k, v in out.items() if not any(k.startswith(p) for p in args.skip)}
    missing = sorted(set(ref) - set(out))
    extra = sorted(set(out) - set(ref))
    worst = []
    for k in sorted(set(ref) & set(out)):
        excess, msg = _compare(ref[k], out[k], args.atol, args.rtol)
        worst.append((excess, k, msg))
    worst.sort(key=lambda w: (-w[0], w[1]))
    bad = [w for w in worst if w[0] > 0]
    where = f"tier {tier}, setup {setup}" if tier != "training" else f"setup {setup}"
    print(f"[golden] {where}: compared {len(worst)} arrays; missing={missing} extra={extra}")
    for excess, k, msg in worst[:max(12, len(bad))]:     # every failing key, then the closest passing ones
        if excess > 0:
            msg = f"{msg}; {_detail(ref[k], out[k])}"
        print(f"   {'FAIL' if excess > 0 else 'ok  '} {k:45s} {msg}")
    by_prefix = {}
    for excess, k, _ in worst:
        pre = k.split("/")[0]
        by_prefix.setdefault(pre, [0, 0])[0 if excess <= 0 else 1] += 1
    print("   by prefix (ok, fail): " + ", ".join(f"{p}={v[0]}/{v[1]}" for p, v in sorted(by_prefix.items())))
    ok = not bad and not missing
    print(json.dumps({"golden_equal": ok, "n_fail": len(bad), "n_missing": len(missing)}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
