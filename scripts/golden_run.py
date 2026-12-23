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
  from the blocks' own targets and windows (a real but noisy signal, so every fit has an interior answer). The NT-128
  keys (``calibrated/``, ``conformal_q90/``, ``delta_scale/``, ``temperature/``, ``signals/``, ``strategy/``,
  ``report/``) come from the scorer's parts called one by one: the calibration pipeline fitted on the calibration
  block, the baselines, ``fit_and_backtest`` of every registered strategy with its random null, and ``evaluate``
  (``EvalReport.flat()``). **Rebuilt by hand** there: the two PredictionFrames (as ``PredictionFrame.from_result``
  builds them) and the order of the calls (as ``score_result`` makes them). NT-470 added, under new prefixes:

  * ``scored/``: the same heads through ``score_result`` itself (``from_result``, the alignment and
    future-information guards, ``leaderboard_scores``), from a stand-in TrainResult, the only part built by hand;
  * ``book0/`` and ``book10/``: every strategy's whole summary, whole random null and every fill (the exposure
    strategies' fills too), at cost 0 and at ``BOOK10_COSTS`` (10 bps per side, slippage included);
  * ``tie/``: a stop and a target reached in one bar, under both ``same_bar_tiebreak`` rules;
  * ``edge/``: NaN predictions, every delta beta 0, the temperature fit at its bounds, two horizons
    (``_edge_states``). An error there is recorded as its type and message: the record pins today's behaviour.

  The new one-number keys are stored packed by group (``pack``; ``verify`` unpacks them, so each is still compared by
  name). The record is ``tests/fixtures/golden_scoring.npz``; ``tests/test_golden_scoring.py`` verifies it in the fast
  suite with ``--strict`` (a key the code produces that the record lacks fails). **When a change adds a key** (a report
  field, a strategy): run ``verify`` without ``--strict`` to see that every old key is equal, then re-record.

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
# NT-470: the scoring tier's second book, ten bps per side with each cost part non-zero, and a smaller null
BOOK10_COSTS = {"fee_bps": 7.0, "half_spread_bps": 1.0, "slippage_bps": 2.0}
BOOK10_SEEDS = 20
# NT-470: a stop and a target a few bps from the entry, so that one-minute bars reach both (the same-bar tie)
TIE_STRATEGY = "threshold_spike"
TIE_PARAMS = {"tp_pct": 0.0004, "sl_pct": 0.0004, "p_long": 0.52, "p_short": 0.48, "min_confidence": 0.0,
              "min_agreeing_horizons": 1}
TIE_SEEDS = 5
# NT-470: the edge states score these strategies (a discrete one on P(up), the default, two exposure ones)
EDGE_STRATEGIES = ("calibrated_quantile", "enhanced_multi_horizon", "threshold_spike", "net_edge_kelly", "vol_target")
EDGE_SUMMARY_KEYS = ("n_trades", "sharpe_net", "total_return", "max_drawdown", "fees_paid", "exposure")
EDGE_TWO_HORIZONS = {"HORIZON_STEPS": [10, 20], "EXTENDED_TREND_PERIODS": [10, 20]}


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


def _num(v) -> float:
    """A float of a number (None and a non-number: NaN)."""
    try:
        return float(v) if v is not None and not isinstance(v, str) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _numbers(prefix: str, d) -> dict:
    """``{prefix/k: [v]}`` for every number (and bool) in ``d``; None becomes NaN, so it is pinned too."""
    import numpy as np
    out = {}
    for k, v in sorted((d or {}).items()):
        if v is None or isinstance(v, (bool, int, float, np.bool_, np.integer, np.floating)):
            out[f"{prefix}/{k}"] = np.asarray([_num(v)], dtype=np.float64)
    return out


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _trade_table(prefix: str, res) -> dict:
    """A backtest's fills in full. Discrete: one row per trade (entry and exit bar, side +1/-1, entry and exit
    price, notional, gross P&L, costs, net P&L, take-profit and stop levels; NaN when unset) plus the exit
    reasons as text. Exposure (``mode`` "exposure", no trades): one row per fill (decision bar, fill bar, from,
    to, notional, costs, fill price, side) plus the reasons."""
    import numpy as np
    out = {}
    if getattr(res, "mode", "discrete") == "exposure":
        rows = [[d["bar"], d["fill_bar"], d["from"], d["to"], d["notional"], d["costs"], d["fill"],
                 1.0 if d["side"] == "LONG" else -1.0] for d in res.decisions]
        out[f"{prefix}/fills"] = np.asarray(rows, dtype=np.float64).reshape(-1, 8)
        out[f"{prefix}/fill_reasons"] = np.asarray([str(d["reason"]) for d in res.decisions] or [""])
        return out
    rows = [[t.entry_bar, t.exit_bar, 1.0 if str(t.side).upper() == "LONG" else -1.0, t.entry_price, t.exit_price,
             t.notional, t.gross_pnl, t.costs, t.net_pnl, _num(t.tp), _num(t.sl)] for t in res.trades]
    out[f"{prefix}/trades"] = np.asarray(rows, dtype=np.float64).reshape(-1, 11)
    out[f"{prefix}/exit_reasons"] = np.asarray([str(t.exit_reason) for t in res.trades] or [""])
    return out


def _book_details(prefix: str, books: dict) -> dict:
    """NT-470: per strategy of a book, the whole summary, the whole random-null record (its size-matched means,
    not only its percentiles) and every fill (``_trade_table``; the exposure strategies' fills included)."""
    out = {}
    for name, res in sorted(books.items()):
        out.update(_numbers(f"{prefix}/{name}/summary", res.summary))
        out.update(_numbers(f"{prefix}/{name}/null", (res.baselines or {}).get("random_same_freq")))
        out.update(_trade_table(f"{prefix}/{name}", res))
    return out


def _second_book(signals, bars, cfg) -> dict:
    """NT-470 (``book10/``): every registered strategy again at ``BOOK10_COSTS`` (10 bps per side: fee, half-spread
    and slippage each non-zero), with a ``BOOK10_SEEDS``-seed null, so the costs and the null's size matching
    move recorded numbers."""
    from neural_trade.experiments.scorer import fit_and_backtest
    from neural_trade.strategy import Strategies
    import numpy as np
    books, out = {}, {}
    for name in sorted(Strategies.list_names()):
        try:
            books[name], _ = fit_and_backtest(signals, bars, strategy=name, bar_minutes=float(cfg.RESAMPLE_MINUTES),
                                              backtest_params={"random_seeds": BOOK10_SEEDS},
                                              cost_profile=BOOK10_COSTS)
        except Exception as exc:   # pinned as text: a strategy that cannot run at a cost is a state too
            out[f"book10/{name}/error"] = np.asarray(_error_text(exc))
    out.update(_book_details("book10", books))
    return out


def _same_bar_tie(signals, bars, cfg) -> dict:
    """NT-470 (``tie/``): ``TIE_STRATEGY`` with a stop and a target ``TIE_PARAMS`` close to the entry, under both
    ``same_bar_tiebreak`` values and at ``BOOK10_COSTS``. ``tie/<rule>/n_both`` counts the trades whose exit bar's
    high and low reach both levels (from the bars, not the engine): the record has such bars."""
    from neural_trade.experiments.scorer import fit_and_backtest
    import numpy as np
    out = {}
    for rule in ("sl_first", "tp_first"):
        res, _ = fit_and_backtest(signals, bars, strategy=TIE_STRATEGY, strategy_params=TIE_PARAMS,
                                  bar_minutes=float(cfg.RESAMPLE_MINUTES), cost_profile=BOOK10_COSTS,
                                  backtest_params={"random_seeds": TIE_SEEDS, "same_bar_tiebreak": rule})
        both = sum(1 for t in res.trades if t.tp is not None and t.sl is not None
                   and bars.low[t.exit_bar] <= min(t.tp, t.sl) and bars.high[t.exit_bar] >= max(t.tp, t.sl))
        out[f"tie/{rule}/n_both"] = np.asarray([both], dtype=np.float64)
        out.update(_numbers(f"tie/{rule}/summary", res.summary))
        out.update(_trade_table(f"tie/{rule}", res))
    return out


def _through_score_result(ctx: dict, raw: dict, served: dict, pipe) -> dict:
    """NT-470 (``scored/``): the same heads through ``experiments.scorer.score_result`` itself, from a stand-in
    TrainResult that carries only what a trained run would (so ``PredictionFrame.from_result``, the alignment and
    future-information guards, the default strategy's backtest and ``leaderboard_scores`` are the code's own).
    The stand-in is the one thing built by hand here."""
    from types import SimpleNamespace

    from neural_trade.experiments.scorer import score_result
    import numpy as np
    arrays = ctx["arrays"]
    result = SimpleNamespace(
        config=ctx["cfg"], target_scaler=SimpleNamespace(scale_=np.asarray([ctx["pred_scale"]]),
                                                         mean_=np.asarray([ctx["pred_mean"]])),
        predictions=raw["test"], predictions_calibrated=served["test"], y_test=arrays["test"]["y"],
        last_close_test=arrays["test"]["last_close"], windows_test=arrays["test"]["X"],
        predictions_cal=raw["cal"], y_cal=arrays["cal"]["y"], last_close_cal=arrays["cal"]["last_close"],
        windows_cal=arrays["cal"]["X"], calibration_pipeline=pipe, calibration_lambdas={}, normalizer=None,
        history=None)
    try:
        scored = score_result(result, role="dev", arrays=arrays, save_predictions_npz=False)
    except Exception as exc:
        return {"scored/error": np.asarray(_error_text(exc))}
    return _numbers("scored", scored.scores)


def _score_case(prefix: str, cfg, arrays, raw: dict, steps, pred_scale: float, pred_mean: float, baselines) -> dict:
    """NT-470: one edge state scored as the cost-0 book is (the calibration pipeline, ``evaluate(...).flat()``,
    ``EDGE_STRATEGIES`` with a ``TIE_SEEDS``-seed null at ``BOOK10_COSTS``). What it reaches is recorded, and an
    error is recorded as its type and message (``<prefix>/error``) where it is raised: the record pins today's
    behaviour, it does not judge it."""
    from neural_trade.calibration.pipeline import CalibrationPipeline
    from neural_trade.evaluation.baselines import BaselineSet, attach_reference_context
    from neural_trade.evaluation.frame import PredictionFrame
    from neural_trade.evaluation.report import evaluate
    from neural_trade.experiments.scorer import BlockSignals, fit_and_backtest
    from neural_trade.strategy import Bars, Strategies
    import numpy as np
    out = {}
    try:
        pipe = CalibrationPipeline(conformal_scale=cfg.CONFORMAL_SCALE, shrink_delta=bool(cfg.DELTA_SHRINKAGE))
        pipe.fit_from_arrays(raw["cal"], np.asarray(arrays["cal"]["y"], float),
                             np.asarray(arrays["cal"]["last_close"], float), deadband_bps=float(cfg.DIR_DEADBAND_BPS),
                             windows=arrays["cal"]["X"], pred_scale=pred_scale, horizon_steps=steps)
        out.update({f"{prefix}/{k}": v for k, v in _pipeline_arrays(pipe).items()})
        for h, state in sorted(pipe.direction_signal().items()):
            out[f"{prefix}/direction_signal/{h}"] = np.asarray(str(state))
        served = {b: pipe.apply(raw[b], alpha=0.1, windows=arrays[b]["X"]) for b in ("cal", "test")}
        frames = {}
        for b in ("cal", "test"):
            blk, sv = arrays[b], served[b]
            f = PredictionFrame(blk["y"], blk["last_close"], sv["delta"], raw[b]["direction_prob"],
                                raw[b]["variance"], pred_scale, pred_mean, steps, b, sv["direction_prob"],
                                sv["intervals"], blk["X"])
            f.meta["delta_raw"] = {h: np.asarray(v, float) for h, v in raw[b]["delta"].items()}
            f.meta["direction_signal"] = dict(pipe.direction_signal())
            f.meta["delta_scale"] = {h: float(pipe.delta_scale[h]) for h in f.horizons}
            frames[b] = f
        if baselines is None:
            train = arrays["train"]
            baselines = BaselineSet.fit(train["X"], train["y"], train["last_close"], float(cfg.DIR_DEADBAND_BPS),
                                        horizon_steps=steps).fit_references(arrays, steps)
        attach_reference_context(frames["test"], arrays, "test")
        signals = BlockSignals.build(frames["cal"], frames["test"])
        bars = Bars.from_frame(arrays["df"], arrays["test"]["anchor_bar"])
    except Exception as exc:
        out[f"{prefix}/error"] = np.asarray(_error_text(exc))
        return out
    bt_default = None
    for name in EDGE_STRATEGIES:
        if name not in Strategies.list_names():
            continue
        try:
            res, _ = fit_and_backtest(signals, bars, strategy=name, bar_minutes=float(cfg.RESAMPLE_MINUTES),
                                      backtest_params={"random_seeds": TIE_SEEDS}, cost_profile=BOOK10_COSTS)
        except Exception as exc:
            out[f"{prefix}/strategy/{name}/error"] = np.asarray(_error_text(exc))
            continue
        out.update(_numbers(f"{prefix}/strategy/{name}", {k: res.summary.get(k) for k in EDGE_SUMMARY_KEYS}))
        if name == Strategies.default:
            bt_default = res.to_dict()
    try:
        report = evaluate(frames["test"], cfg, baselines=baselines, cal_frame=frames["cal"], backtest=bt_default)
        flat = report.flat()
        out.update(_numbers(f"{prefix}/report", {k: v for k, v in flat.items() if not isinstance(v, str)}))
        for k, v in sorted(flat.items()):
            if isinstance(v, str):
                out[f"{prefix}/report_text/{k}"] = np.asarray(v)
    except Exception as exc:
        out[f"{prefix}/report_error"] = np.asarray(_error_text(exc))
    return out


def _edge_states(ctx: dict, raw: dict, repo: Path, extra_overrides) -> dict:
    """NT-470 (``edge/``): the degenerate states the synthetic heads above avoid, each scored by ``_score_case``.

    * ``edge/nan``: NaN in the out-of-sample raw heads (every 50th row of P(up) h0, the delta of h1, the variance
      of h2);
    * ``edge/beta0``: calibration-block raw deltas against the realised move, so every delta beta is clipped to 0
      (D-007: the served delta is exactly 0);
    * ``edge/tbound``: calibration-block P(up) heads whose temperature fit ends at a bound (D-066: "no direction
      signal"): h0 right in sign with near-zero logits (the lower bound), the others against the move (the upper);
    * ``edge/h2``: two horizons (``EDGE_TWO_HORIZONS``), blocks, heads and baselines of their own.
    """
    import copy

    import numpy as np
    from neural_trade.core.config import Config
    from neural_trade.data.processor import split_arrays
    cfg, arrays, steps = ctx["cfg"], ctx["arrays"], ctx["steps"]
    args = (ctx["pred_scale"], ctx["pred_mean"], ctx["baselines"])
    out = {}

    nan = copy.deepcopy(raw)
    hs = sorted(nan["test"]["delta"])
    for kind, h in (("direction_prob", hs[0]), ("delta", hs[1 % len(hs)]), ("variance", hs[-1])):
        v = np.array(nan["test"][kind][h], dtype=np.float64)
        v[::50] = np.nan
        nan["test"][kind][h] = v
    out.update(_score_case("edge/nan", cfg, arrays, nan, steps, *args))

    beta0 = copy.deepcopy(raw)
    rng = np.random.default_rng(SCORING_SEED + 10)
    ycal = np.asarray(arrays["cal"]["y"], dtype=np.float64)
    for i, h in enumerate(sorted(beta0["cal"]["delta"])):
        beta0["cal"]["delta"][h] = -0.5 * ycal[:, i] + rng.normal(0.0, 0.1 * (np.std(ycal[:, i]) or 1.0), len(ycal))
    out.update(_score_case("edge/beta0", cfg, arrays, beta0, steps, *args))

    tb = copy.deepcopy(raw)
    rng = np.random.default_rng(SCORING_SEED + 11)
    for i, h in enumerate(sorted(tb["cal"]["direction_prob"])):
        sd = float(np.std(ycal[:, i])) or 1.0
        if i == 0:      # right in sign, with near-zero logits: the fit wants T below T_MIN (the lower bound)
            logit = 1e-3 * np.sign(ycal[:, i])
        else:           # against the move: the fit wants a negative T, so T ends at T_MAX (the upper bound)
            logit = -4.0 * ycal[:, i] / sd + rng.normal(0.0, 0.5, len(ycal))
        tb["cal"]["direction_prob"][h] = 1.0 / (1.0 + np.exp(-logit))
    out.update(_score_case("edge/tbound", cfg, arrays, tb, steps, *args))

    cfg2 = Config().override(**dict(SCORING_OVERRIDES, CSV_PATH=str(repo / "binance_btcusdt_1min_ccxt.csv"),
                                    **(extra_overrides or {}), **EDGE_TWO_HORIZONS))
    try:
        arrays2 = split_arrays(cfg2)
        steps2 = tuple(int(s) for s in cfg2.HORIZON_STEPS)
        ty = np.asarray(arrays2["train"]["y"], dtype=np.float64)
        ps2, pm2 = float(np.std(ty)), float(np.mean(ty))
        raw2 = {b: synthetic_heads(arrays2[b], steps2, ps2, SCORING_SEED + 20 + i) for i, b in enumerate(("cal", "test"))}
        out["edge/h2/horizon_steps"] = np.asarray(steps2, dtype=np.float64)
        out.update(_score_case("edge/h2", cfg2, arrays2, raw2, steps2, ps2, pm2, None))
    except Exception as exc:
        out["edge/h2/error"] = np.asarray(_error_text(exc))
    return out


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
    books = {}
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
        books[name] = res
        if name == Strategies.default:
            bt_default = res.to_dict()
    report = evaluate(test, cfg, baselines=baselines, cal_frame=cal, backtest=bt_default)
    for k, v in sorted(report.flat().items()):
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            out[f"report/{k}"] = np.asarray([v], dtype=np.float64)
    # NT-470: the cases beside the cost-0 book above, each under its own key prefix (see the module docstring)
    ctx = dict(cfg=cfg, arrays=arrays, steps=steps, pred_scale=pred_scale, pred_mean=pred_mean, baselines=baselines,
               bars=bars)
    out.update(_book_details("book0", books))
    out.update(_second_book(signals, bars, cfg))
    out.update(_same_bar_tie(signals, bars, cfg))
    out.update(_through_score_result(ctx, raw, served, pipe))
    out.update(_edge_states(ctx, raw, repo, extra_overrides))
    if not tf_before and sys.modules.get("tensorflow") is not None:
        raise RuntimeError("the scoring tier imported tensorflow: some module on the scoring path imports it")
    return out


#: NT-470: the scoring tier's new one-number keys are stored packed, one array per group (``<group>/#packed`` with
#: the names in ``<group>/#names``), which keeps the record small; ``verify`` unpacks them, so every number is still
#: compared, reported, missing or extra by its own name. The NT-128 keys are stored as they were.
PACKED_DEPTH = {"book0": 3, "book10": 3, "tie": 3, "scored": 1, "edge": 2}


def pack(out: dict) -> dict:
    """``out`` with the one-number float keys under ``PACKED_DEPTH``'s prefixes packed by group."""
    import numpy as np
    groups, rest = {}, {}
    for k, v in out.items():
        depth = PACKED_DEPTH.get(k.split("/")[0])
        a = np.asarray(v)
        if depth and a.shape == (1,) and a.dtype.kind == "f" and k.count("/") >= depth:
            parts = k.split("/")
            groups.setdefault("/".join(parts[:depth]), []).append(("/".join(parts[depth:]), float(a[0])))
        else:
            rest[k] = v
    for g, items in groups.items():
        items.sort()
        rest[f"{g}/#packed"] = np.asarray([v for _, v in items], dtype=np.float64)
        rest[f"{g}/#names"] = np.asarray([n for n, _ in items])
    return rest


def unpack(rec: dict) -> dict:
    """The inverse of ``pack``: every packed number back under its own key."""
    out = {k: v for k, v in rec.items() if not k.endswith(("/#packed", "/#names"))}
    for k in rec:
        if k.endswith("/#names"):
            g = k[: -len("/#names")]
            vals = rec[f"{g}/#packed"]
            for i, n in enumerate(rec[k].tolist()):
                out[f"{g}/{n}"] = vals[i: i + 1]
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


def _is_text(a) -> bool:
    import numpy as np
    return np.asarray(a).dtype.kind in "USO"


def _compare(a, b, atol: float, rtol: float):
    """(excess, message) for one array pair; excess > 0 means FAIL, inf for any non-finite or shape mismatch.

    Equal: same shape, and at every position either both NaN, or both the same infinity, or both finite
    within atol + rtol * |recorded|. A NaN or an infinity on one side only is a failure, never ignored.
    """
    import numpy as np
    if _is_text(a) or _is_text(b):       # NT-470: a recorded state or error message, compared exactly
        a, b = np.asarray(a), np.asarray(b)
        if not (_is_text(a) and _is_text(b)) or a.shape != b.shape or not np.array_equal(a.astype(str), b.astype(str)):
            return float("inf"), "text differs"
        return 0.0, "text equal"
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
    if _is_text(a) or _is_text(b):
        return f"recorded {np.asarray(a).tolist()!r:.300}, now {np.asarray(b).tolist()!r:.300}"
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
    ap.add_argument("--strict", action="store_true",
                    help="verify: a key the code produces that the record lacks is a failure too (NT-470)")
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
        ref = unpack(dict(np.load(path).items()))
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
        np.savez_compressed(path, **(pack(out) if tier == "scoring" else out), **stamp)
        print(f"[golden] recorded {len(out)} arrays (tier {tier}, setup {setup}) -> {path}")
        return 0

    ref = {k: v for k, v in ref.items() if not any(k.startswith(p) for p in args.skip)}
    out = {k: v for k, v in out.items() if not any(k.startswith(p) for p in args.skip)}
    where = f"tier {tier}, setup {setup}" if tier != "training" else f"setup {setup}"
    verdict, lines = compare(ref, out, atol=args.atol, rtol=args.rtol, strict=args.strict, where=where)
    print("\n".join(lines))
    print(json.dumps(verdict))
    return 0 if verdict["golden_equal"] else 1


def compare(ref: dict, out: dict, *, atol: float, rtol: float, strict: bool = False, where: str = "") -> tuple:
    """(verdict, report lines) of a recorded dict against a fresh one. A key of the record that the run lacks
    fails (``missing``); a key of the run that the record lacks fails only with ``strict`` (NT-470: the record is
    stale; check that every old key is equal, then re-record), and the verdict then has ``n_extra``."""
    missing = sorted(set(ref) - set(out))
    extra = sorted(set(out) - set(ref))
    worst = []
    for k in sorted(set(ref) & set(out)):
        excess, msg = _compare(ref[k], out[k], atol, rtol)
        worst.append((excess, k, msg))
    worst.sort(key=lambda w: (-w[0], w[1]))
    bad = [w for w in worst if w[0] > 0]
    lines = [f"[golden] {where}: compared {len(worst)} arrays; missing={missing} extra={extra}"]
    for excess, k, msg in worst[:max(12, len(bad))]:     # every failing key, then the closest passing ones
        if excess > 0:
            msg = f"{msg}; {_detail(ref[k], out[k])}"
        lines.append(f"   {'FAIL' if excess > 0 else 'ok  '} {k:45s} {msg}")
    by_prefix = {}
    for excess, k, _ in worst:
        pre = k.split("/")[0]
        by_prefix.setdefault(pre, [0, 0])[0 if excess <= 0 else 1] += 1
    lines.append("   by prefix (ok, fail): " + ", ".join(f"{p}={v[0]}/{v[1]}" for p, v in sorted(by_prefix.items())))
    ok = not bad and not missing
    verdict = {"golden_equal": ok, "n_fail": len(bad), "n_missing": len(missing)}
    if strict:
        verdict["n_extra"] = len(extra)
        verdict["golden_equal"] = ok and not extra
    return verdict, lines

if __name__ == "__main__":
    raise SystemExit(main())
