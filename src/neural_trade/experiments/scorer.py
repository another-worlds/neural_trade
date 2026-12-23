"""The experiment engine's one scorer (NT-026): every run's out-of-sample block, scored the same way.

For a trained run of fold f (a TrainResult of train_and_evaluate on FOLD_INDEX f):

* **The report.** The fold's out-of-sample block (the test block of its purged split, D-005) is
  scored by :func:`neural_trade.evaluation.report.evaluate`, with the baselines fit on the fold's
  train block and the confidence threshold from its calibration block. The report is labelled by
  the fold's role: ``dev`` (an earlier fold: rows rank on these) or ``test`` (the latest fold:
  shown, never used to rank or choose; D-020). It is written as ``eval_report_<role>.json`` / ``.md``.
* **The backtest.** The scenario's strategy (default ``Strategies.default``, calibrated_quantile,
  D-009) trades the same block through :func:`neural_trade.strategy.backtest.backtest`: decisions at
  a bar's close, fills at the next bar's open, stops on high/low, the cost profile of
  ``BacktestConfig`` (0 per side by default, D-044, unless the scenario sets it) and the annualisation
  of the run's bar size. Its knobs are fitted on the fold's CALIBRATION block only: the confidence
  scale (``var_scale_from(cal)``) and, for a strategy with ``from_calibration``, its entry lines.
  The result carries buy-and-hold, always-flat and the size-matched random null
  (``random_same_frequency``: the strategy's trade rate, holding time and mean position size).
* **The stored predictions (NT-076).** With an output directory the scorer also writes
  ``predictions_oos.npz`` and ``predictions_cal.npz`` (:func:`save_predictions`): each block's
  PredictionFrame with its bars, so experiments.rescore re-scores other strategies on the cell
  through the same :func:`fit_and_backtest` without retraining.

``scores`` (what the run store indexes) are the report's flat metrics (``EvalReport.flat()``: per
horizon direction / delta / variance, coherence, ``backtest/<summary>``), the backtest baselines
(``backtest/<baseline>/<key>``), the fitted baselines' ranked metrics (``baseline/<name>/<h>/...``: const_var, contrarian, rv_gauss, har among them), the network minus
the honest references (``baseline_gap/<name>/<h>/<group>/<metric>`` and its noise z
``baseline_margin_z/...``, NT-309) and the training facts (``train/...``). The leaderboard's ranking number is ``backtest/sharpe_net``
(net Sharpe after costs) on dev rows.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from neural_trade.core.costs import cost_profile_of

logger = logging.getLogger(__name__)

ROLES = ("dev", "test")


class ScoringError(RuntimeError):
    """A run cannot be scored honestly (for example: no calibration-block predictions to fit on)."""


@dataclass
class Scored:
    role: str
    report: Any                     # evaluation.report.EvalReport
    backtest: Any                   # strategy.backtest.BacktestResult
    strategy: Any                   # the fitted Strategy instance
    scores: Dict[str, Optional[float]]
    paths: Dict[str, Path] = field(default_factory=dict)


def _numbers(d: Mapping[str, Any], prefix: str = "") -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for k, v in d.items():
        if isinstance(v, (bool, np.bool_)):
            out[prefix + k] = float(v)
        elif isinstance(v, (int, float, np.integer, np.floating)):
            v = float(v)
            out[prefix + k] = None if math.isnan(v) else v
    return out


def _strategy_params(strategy) -> Dict[str, Any]:
    if dataclasses.is_dataclass(strategy):
        return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in dataclasses.asdict(strategy).items()}
    return {}


def training_facts(result) -> Dict[str, Optional[float]]:
    """Deterministic facts of the training run (timings stay out of the scores)."""
    hist = getattr(getattr(result, "history", None), "history", None) or {}
    facts = {"train/epochs_run": len(hist.get("loss", []) or []),
             "train/weights_epoch": getattr(result, "weights_epoch", None),
             "train/weights_val_loss": getattr(result, "weights_val_loss", None)}
    return {k: v for k, v in _numbers({k: v for k, v in facts.items() if v is not None}).items()}


#: The references whose gap to the network is written as ``baseline_gap/...`` (NT-309).
HONEST_REFERENCES = ("rv_gauss", "har", "contrarian")


def leaderboard_scores(report, backtest_result, result=None) -> Dict[str, Optional[float]]:
    """The flat scores of one scored run (see the module docstring for the key families)."""
    from neural_trade.evaluation.baselines import RELEVANT
    from neural_trade.evaluation.report import HIGHER_IS_BETTER, LOWER_IS_BETTER

    out = _numbers(report.flat())
    for name, summary in (backtest_result.baselines or {}).items():
        out.update(_numbers(summary or {}, f"backtest/{name}/"))
    ranked = HIGHER_IS_BETTER | LOWER_IS_BETTER
    for name, scored in (report.baselines or {}).items():
        for h, row in (scored.get("horizons") or {}).items():
            for group in RELEVANT.get(name, ()):
                vals = {k: v for k, v in (row.get(group) or {}).items() if k in ranked}
                out.update(_numbers(vals, f"baseline/{name}/{h}/{group}/"))
    # NT-309: the network minus each honest reference, per ranked metric: the signed difference and the report's
    # own noise z (Diebold-Mariano for a mean loss, the paired block bootstrap otherwise; positive = the network wins)
    from neural_trade.evaluation.report import margin_z

    for name in HONEST_REFERENCES:
        for key, per_h in ((report.baseline_margins or {}).get(name) or {}).items():
            for h, mg in per_h.items():
                m, b = mg.get("model"), mg.get("baseline")
                if m is None or b is None or not (math.isfinite(m) and math.isfinite(b)):
                    continue
                out[f"baseline_gap/{name}/{h}/{key}"] = float(m) - float(b)
                z, _ = margin_z(mg)
                if z is not None:       # positive: the network is better than the reference
                    out[f"baseline_margin_z/{name}/{h}/{key}"] = float(z)
    if result is not None:
        out.update(training_facts(result))
    return dict(sorted(out.items()))


def _write_new(path: Path, text: str) -> Path:
    """Write a file that must not exist yet (the engine never overwrites a run's files)."""
    with open(path, "x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path


def _pct(v) -> str:
    return "n/a" if v is None or not math.isfinite(float(v)) else f"{100.0 * float(v):+.2f}%"


def _num(v, fmt="{:+.2f}") -> str:
    return "n/a" if v is None or not math.isfinite(float(v)) else fmt.format(float(v))


def _periods_per_year(bar_minutes) -> Any:
    """``strategy.performance.periods_per_year`` of a stored config's ``bar_minutes`` (a run with no
    config, or an older stored ``config`` dict missing the key, reports "n/a" rather than guessing)."""
    from neural_trade.strategy.performance import periods_per_year

    return periods_per_year(float(bar_minutes)) if bar_minutes is not None else "n/a"


def engine_markdown(report, bt: Dict[str, Any]) -> str:
    """The section the engine adds to the report's markdown: role, fold, the fitted knobs and the
    backtest against buy-and-hold, always-flat and the size-matched random null."""
    meta = report.meta or {}
    role = meta.get("role", report.split)
    ranks = "rows rank on it" if role == "dev" else "shown, never used to rank or choose (D-020)"
    s = bt.get("summary") or {}
    base = bt.get("baselines") or {}
    bh, flat, rnd = base.get("buy_and_hold") or {}, base.get("always_flat") or {}, base.get("random_same_freq") or {}
    cfg = bt.get("config") or {}
    params = bt.get("params") or {}
    knobs = ", ".join(f"{k} {params[k]:.4f}" for k in ("long_above", "short_below", "median")
                      if isinstance(params.get(k), (int, float)))
    blocks = meta.get("blocks") or {}
    oos = blocks.get("test") or {}
    L = ["", "## Experiment engine: out-of-sample block and backtest", "",
         f"Role: **{role}** ({ranks}). Fold {meta.get('fold')} (TimeSeriesSplit fold {meta.get('fold_id')}, "
         f"{meta.get('n_usable_folds')} usable folds); this report scores the fold's out-of-sample block"
         + (f": {oos.get('n')} sequences, {oos.get('first_timestamp')} .. {oos.get('last_timestamp')}." if oos else "."),
         "",
         f"Strategy `{bt.get('strategy')}`, knobs fitted on the calibration block only: var_scale "
         f"{_num(bt.get('var_scale'), '{:.4g}')}" + (f", {knobs}" if knobs else "") + ". Costs per side: fee "
         f"{cfg.get('fee_bps')} bps + half-spread {cfg.get('half_spread_bps')} bps + slippage {cfg.get('slippage_bps')} "
         f"bps; fills at the next bar's open ({cfg.get('fill')}); stops on {cfg.get('tp_sl_on')}; Sharpe annualised "
         f"over {_periods_per_year(cfg.get('bar_minutes'))} periods per year at {cfg.get('bar_minutes')}-minute bars "
         "(calendar '24/7').", "",
         "| | net return | net Sharpe | max drawdown | trades |", "|---|---|---|---|---|",
         f"| strategy | {_pct(s.get('total_return'))} | {_num(s.get('sharpe_net'))} | {_pct(s.get('max_drawdown'))} | "
         f"{s.get('n_trades', 'n/a')} |",
         f"| buy and hold | {_pct(bh.get('total_return'))} | {_num(bh.get('sharpe_net'))} | "
         f"{_pct(bh.get('max_drawdown'))} | {bh.get('n_trades', 'n/a')} |",
         f"| always flat | {_pct(flat.get('total_return'))} | {_num(flat.get('sharpe_net'))} | "
         f"{_pct(flat.get('max_drawdown'))} | {flat.get('n_trades', 'n/a')} |"]
    if rnd.get("n_seeds"):
        L += [f"| random null, mean of {rnd['n_seeds']} seeds (p05 .. p95 of the net return: "
              f"{_pct(rnd.get('random_p05_total_return'))} .. {_pct(rnd.get('random_p95_total_return'))}) | "
              f"{_pct(rnd.get('random_mean_total_return'))} | {_num(rnd.get('random_mean_sharpe_net'))} | | |", "",
              f"The random null enters at the strategy's rate ({_num(rnd.get('trade_rate'), '{:.4f}')} per flat bar), "
              f"holds {rnd.get('hold_bars')} bars and sizes each entry at the strategy's mean position size "
              f"({_num(rnd.get('size_frac'), '{:.3f}')}). The strategy beats "
              f"{_num(rnd.get('percentile_total_return'), '{:.0f}')}% of its seeds on net return, "
              f"{_num(rnd.get('percentile_sharpe_net'), '{:.0f}')}% on net Sharpe and "
              f"{_num(rnd.get('percentile_gross_return'), '{:.0f}')}% before costs (each at zero cost, NT-145)."]
    else:
        L += ["", "No random null: the strategy made no trade (or the scenario set random_seeds to 0)."]
    return "\n".join(L) + "\n"


PREDICTION_FILES = {"cal": "predictions_cal.npz", "oos": "predictions_oos.npz"}


@dataclass
class BlockSignals:
    """The signals of one cell's backtest: ``var_scale`` fitted on the calibration block
    (``var_scale_from(cal)``), the calibration block's SignalFrame (the entry lines of a strategy with
    ``from_calibration`` come from it) and the out-of-sample block's SignalFrame at that scale."""

    var_scale: float
    cal: Any
    oos: Any

    @classmethod
    def build(cls, cal_frame, frame) -> "BlockSignals":
        from neural_trade.strategy import SignalFrame, var_scale_from

        var_scale = var_scale_from(cal_frame)
        return cls(float(var_scale), SignalFrame.build(cal_frame, var_scale), SignalFrame.build(frame, var_scale))


def fit_and_backtest(signals: BlockSignals, bars, *, bar_minutes: float, strategy: Optional[str] = None,
                     strategy_params: Optional[Mapping[str, Any]] = None,
                     backtest_params: Optional[Mapping[str, Any]] = None,
                     cost_profile: Optional[Mapping[str, float]] = None):
    """Fit ``strategy`` on the calibration block and backtest the out-of-sample block with the
    baselines (buy-and-hold, always-flat, the size-matched random null); returns (BacktestResult,
    the fitted Strategy). The scorer and the re-scorer (experiments.rescore) both call this, so a
    stored cell re-scored with the scenario's own settings reproduces its scores exactly.

    ``bar_minutes`` has no default (NT-113): a silent 1-minute default was wrong on any other bar
    size. Every caller names it; a live caller (not a fixed 1-minute record script) reads it from
    the run's own stored bar size (``load_block``'s ``extra["bar_minutes"]``). ``cost_profile`` is the setup's
    per-side costs (NT-041: ``cost_profile_of(config)``); the scenario's ``backtest:`` entries override it."""
    from neural_trade.strategy import Strategies, backtest, build_backtest_config, build_strategy

    strat = build_strategy(strategy or Strategies.default, strategy_params, calibration=signals.cal)
    bcfg = build_backtest_config({**dict(backtest_params or {}), "bar_minutes": float(bar_minutes)},
                                 cost_profile=cost_profile)
    return backtest(signals.oos, bars, strat, bcfg), strat


def _timestamps(df, anchors) -> np.ndarray:
    from neural_trade.experiments.dataset import _iso

    col = "timestamp" if "timestamp" in df.columns else ("Date" if "Date" in df.columns else None)
    if col is None:
        return np.asarray([], dtype=str)
    times = df[col]
    return np.asarray([_iso(times.iloc[int(i)]) for i in anchors], dtype=str)


def save_predictions(out_dir, frame, cal, arrays, *, bar_minutes: float) -> Dict[str, Path]:
    """Write the cell's ``predictions_oos.npz`` (the out-of-sample block) and ``predictions_cal.npz``
    (the calibration block) into ``out_dir`` (files that must not exist yet). Each holds the block's
    PredictionFrame (PredictionFrame.save_npz: served and raw deltas, probabilities, variances,
    intervals, scales, betas) plus its OHLC bars at the anchor bars (``bar_open`` .. ``bar_close``),
    ``anchor_timestamp``, ``anchor_bar``, ``sequence_index`` and ``bar_minutes``, so
    experiments.rescore can backtest any strategy on the cell without retraining. Heavy,
    machine-local files (``*.npz`` under runs/ is git-ignored)."""
    from neural_trade.strategy import Bars

    out = {}
    for key, block_name, block_frame in (("oos", "test", frame), ("cal", "cal", cal)):
        block = arrays[block_name]
        anchors = np.asarray(block["anchor_bar"], dtype=np.int64)
        bars = Bars.from_frame(arrays["df"], anchors)
        extra = {"bar_open": bars.open, "bar_high": bars.high, "bar_low": bars.low, "bar_close": bars.close,
                 "anchor_timestamp": _timestamps(arrays["df"], anchors), "anchor_bar": anchors,
                 "sequence_index": np.asarray(block["index"], dtype=np.int64), "bar_minutes": float(bar_minutes),
                 "block": block_name}
        if bars.breaks is not None:                  # a hole inside the block (NT-041): rescoring must see it too
            extra["bar_break"] = bars.breaks
        out[f"predictions_{key}"] = block_frame.save_npz(Path(out_dir) / PREDICTION_FILES[key], extra=extra)
    return out


def load_block(path, *, arrays=None, run: Optional[str] = None, require_timestamps: bool = True):
    """(PredictionFrame, Bars, extra arrays) of a file written by :func:`save_predictions`.

    With ``arrays`` (``data.processor.split_arrays`` of the run's config) the stored block is checked
    against the rebuilt one first (NT-310): its stored ``anchor_timestamp`` must equal the rebuilt
    block's anchor timestamps, and its last closes and realised targets the rebuilt ones, else
    :class:`ScoringError` names the run (``run``, default the file's folder) and the first mismatching
    anchor. A file without stamps (none stored, or an empty array: the data had no timestamp column) is
    refused, unless ``require_timestamps`` is False: then it is tied to the rebuilt block by content alone
    (lengths, last closes, realised targets; NT-367)."""
    from neural_trade.evaluation.frame import AlignmentError, PredictionFrame, check_block_alignment
    from neural_trade.strategy import Bars

    frame = PredictionFrame.load_npz(path)
    extra = frame.meta["extra"]
    if arrays is not None:
        name = str(extra.get("block", "test"))
        stamps = extra.get("anchor_timestamp")
        if stamps is not None and np.asarray(stamps).size == 0:
            stamps = None
        if stamps is None and require_timestamps:
            raise ScoringError(f"{path}: no anchor_timestamp stored with the predictions, so their alignment with "
                               "the rebuilt block cannot be checked")
        try:
            check_block_alignment(frame, arrays[name], run=run or Path(path).parent.name, df=arrays.get("df"),
                                  stored_timestamps=stamps, what=f"{name} block")
        except AlignmentError as exc:
            raise ScoringError(str(exc)) from exc
    bars = Bars(extra["bar_open"], extra["bar_high"], extra["bar_low"], extra["bar_close"], extra.get("bar_break"))
    return frame, bars, extra


# the rebuilt blocks of recent (data, fold) pairs: rebuilding one costs a CSV read and the fold's windows (NT-367).
# An entry is light (per block y, last_close, anchor_bar; the bars' timestamp column, shared by the folds of one data
# file), so a rescore that walks the folds once per arm still rebuilds each fold once.
_BLOCK_CACHE: "Dict[tuple, Dict[str, Any]]" = {}
_BLOCK_CACHE_SIZE = 32


def rebuilt_blocks(config) -> Dict[str, Any]:
    """The light part of ``data.processor.split_arrays(config)`` that the stored-prediction checks read:
    ``df`` (only its timestamp column) and, per block (train / val / cal / test), ``y``, ``last_close`` and
    ``anchor_bar``.

    Cached per (data file, its size and modification time, :func:`experiments.dataset.data_key`, FOLD_INDEX):
    the cells of one fold share a rebuild whatever their model settings. The last 32 pairs are kept."""
    from neural_trade.data.loaders import resolve_data_path
    from neural_trade.data.processor import split_arrays
    from neural_trade.experiments.dataset import data_key

    path = resolve_data_path(str(getattr(config, "CSV_PATH", "")))
    try:
        st = path.stat()
        stamp = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    except OSError:                         # no such file (another loader): key on the configured text only
        stamp = (str(path),)
    data = (stamp, data_key(config))
    key = (data, int(getattr(config, "FOLD_INDEX", -1)))
    hit = _BLOCK_CACHE.pop(key, None)
    if hit is None:
        arrays = split_arrays(config)
        df = next((v["df"] for k, v in _BLOCK_CACHE.items() if k[0] == data), None)
        if df is None:
            df = arrays["df"][[c for c in ("timestamp", "Date") if c in arrays["df"].columns]]
        hit = {"df": df}
        for name in ("train", "val", "cal", "test"):
            hit[name] = {k: arrays[name][k] for k in ("y", "last_close", "anchor_bar")}
        while len(_BLOCK_CACHE) >= _BLOCK_CACHE_SIZE:
            _BLOCK_CACHE.pop(next(iter(_BLOCK_CACHE)))
    _BLOCK_CACHE[key] = hit                 # most recently used last
    return hit


def load_checked_block(path, blocks: Mapping[str, Any], *, run: Optional[str] = None):
    """:func:`load_block` for a reader of stored predictions (the rescore, the run report, the notebooks;
    NT-367): the stored block is tied to the rebuilt one (``blocks``: :func:`rebuilt_blocks` or
    ``split_arrays`` of the run's config) by its stored anchor timestamps, or by content for a file without
    them, and then :func:`evaluation.frame.check_future_information` refuses a head that has seen the
    outcome. Either failure raises :class:`ScoringError` naming the run (``run``, default the file's folder)."""
    from neural_trade.evaluation.frame import FutureInformationError, check_future_information

    who = run or Path(path).parent.name
    frame, bars, extra = load_block(path, arrays=blocks, run=who, require_timestamps=False)
    try:
        check_future_information(frame, run=who)
    except FutureInformationError as exc:
        raise ScoringError(f"{exc} [{Path(path).name}]") from exc
    return frame, bars, extra


def check_oos_block(frame, arrays, *, run_id: Optional[str] = None, fold_index=None) -> None:
    """NT-310, before an out-of-sample block is scored: anchor by anchor (last close and realised targets; the
    stored timestamps when a frame has them) against the block rebuilt from the data (``arrays["test"]``), then the
    future-information guard. Raises AlignmentError or FutureInformationError (the callers turn them into
    :class:`ScoringError`)."""
    from neural_trade.evaluation.frame import check_block_alignment, check_future_information

    check_block_alignment(frame, arrays["test"], run=run_id, df=arrays.get("df"),
                          what=f"out-of-sample block of FOLD_INDEX {fold_index}")
    check_future_information(frame, run=run_id)


def score_result(result, *, role: str, strategy: Optional[str] = None,
                 strategy_params: Optional[Mapping[str, Any]] = None,
                 backtest_params: Optional[Mapping[str, Any]] = None, run_id: Optional[str] = None,
                 out_dir=None, meta: Optional[Mapping[str, Any]] = None, arrays=None,
                 save_predictions_npz: bool = True) -> Scored:
    """Score a TrainResult's out-of-sample block (see the module docstring).

    ``role``: "dev" or "test" (the fold's role in the scenario). ``meta`` is added to the report's
    meta (fold, blocks, scenario, cell). ``arrays``: ``data.processor.split_arrays(result.config)``
    when the caller has it. With ``out_dir`` the report is written there (files that must not exist)
    and, unless ``save_predictions_npz`` is False, the out-of-sample and calibration predictions with
    their bars (:func:`save_predictions`: ``predictions_oos.npz``, ``predictions_cal.npz``).

    The TrainResult gives the two blocks' PredictionFrames and the training sections of the report (the
    variance-context record, training health, the DIRECTION_SKIP share, the applied periods, the ``train/``
    facts); everything else is :func:`score_frames`, which a seed ensemble (experiments.ensemble, NT-315) scores
    through too.
    """
    from neural_trade.data.processor import split_arrays
    from neural_trade.evaluation.frame import AlignmentError, FutureInformationError, PredictionFrame

    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    _calib = getattr(result, "calibration_lambdas", None) or {}
    if _calib.get("calib_failed"):
        # NT-111: a run whose pre-training loss-weight calibration failed must not be scored and
        # ranked as if it were an ordinary one (the configured lambdas it trained with were never
        # measured against each other). The caller (experiments.runner.run_cell) catches this the
        # same way as any other scoring failure and marks the run "failed" in result.json.
        _err = _calib.get("calib_error") or {}
        raise ScoringError(
            f"loss-weight calibration failed (CALIB_MODE={_calib.get('calib_mode', '?')}): "
            f"{_err.get('type', 'Error')}: {_err.get('message', '?')}")
    cfg = result.config
    arrays = arrays if arrays is not None else split_arrays(cfg)
    try:
        frame = PredictionFrame.from_result(result, "test", X_raw=arrays["test"]["X"])
        check_oos_block(frame, arrays, run_id=run_id, fold_index=cfg.FOLD_INDEX)
    except (AlignmentError, FutureInformationError) as exc:
        raise ScoringError(str(exc)) from exc
    if getattr(result, "predictions_cal", None) is None:
        raise ScoringError("the run has no calibration-block predictions: the strategy's knobs are fitted on the "
                           "calibration block only (train with fit_calibration=True)")
    cal = PredictionFrame.from_result(result, "cal")
    return score_frames(frame, cal, cfg, arrays, role=role, strategy=strategy, strategy_params=strategy_params,
                        backtest_params=backtest_params, run_id=run_id, out_dir=out_dir, meta=meta,
                        save_predictions_npz=save_predictions_npz, result=result,
                        annotate=lambda report: _training_sections(report, result, cfg, arrays, out_dir))


def score_frames(frame, cal, cfg, arrays, *, role: str, strategy: Optional[str] = None,
                 strategy_params: Optional[Mapping[str, Any]] = None,
                 backtest_params: Optional[Mapping[str, Any]] = None, run_id: Optional[str] = None,
                 out_dir=None, meta: Optional[Mapping[str, Any]] = None, save_predictions_npz: bool = True,
                 result=None, annotate=None) -> Scored:
    """Score one out-of-sample block from its two PredictionFrames (``frame``: the fold's test block, already
    checked by :func:`check_oos_block`; ``cal``: its calibration block) and the fold's ``arrays``
    (``data.processor.split_arrays(cfg)``): the baselines fitted on the train block, the backtest with its knobs
    fitted on ``cal``, the report, the scores and, with ``out_dir``, the written files (as :func:`score_result`).

    ``annotate(report)``, when given, adds the caller's own report sections after the report's meta is set and
    before the scores are read; ``result`` (a TrainResult) adds its ``train/`` facts to the scores. A seed
    ensemble (NT-315) passes neither."""
    from neural_trade.evaluation.baselines import BaselineSet, attach_reference_context
    from neural_trade.evaluation.report import evaluate
    from neural_trade.strategy import Bars, Strategies

    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    test_block, train = arrays["test"], arrays["train"]
    steps = tuple(int(s) for s in cfg.HORIZON_STEPS)
    baselines = BaselineSet.fit(train["X"], train["y"], train["last_close"], float(cfg.DIR_DEADBAND_BPS),
                                horizon_steps=steps).fit_references(arrays, steps)    # rv_gauss and har: cal block (NT-309)
    attach_reference_context(frame, arrays, "test")

    signals = BlockSignals.build(cal, frame)
    bars = Bars.from_frame(arrays["df"], test_block["anchor_bar"])
    if len(bars) != len(frame) or not np.allclose(bars.close, frame.last_close, rtol=1e-6):
        raise ScoringError(f"the out-of-sample bars ({len(bars)}) do not line up with its predictions ({len(frame)})")
    bar_minutes = float(cfg.RESAMPLE_MINUTES)
    res, strat = fit_and_backtest(signals, bars, strategy=strategy or Strategies.default,
                                  strategy_params=strategy_params, backtest_params=backtest_params,
                                  bar_minutes=bar_minutes, cost_profile=cost_profile_of(cfg))
    bt = res.to_dict()
    bt.update(params=_strategy_params(strat), fitted_on="cal", var_scale=float(signals.var_scale), n_bars=len(bars),
              calibrated_probabilities=frame.direction_prob_calibrated is not None)

    frame.split = role
    report = evaluate(frame, cfg, baselines=baselines, cal_frame=cal, run_id=run_id, backtest=bt)
    report.meta.update({"role": role, "ranks": role == "dev", "block": "out-of-sample (the fold's test block)",
                        **dict(meta or {})})
    if annotate is not None:
        annotate(report)
    scores = leaderboard_scores(report, res, result)
    scored = Scored(role, report, res, strat, scores)
    if out_dir is not None:
        out = Path(out_dir)
        scored.paths["json"] = _write_new(out / f"eval_report_{role}.json", report.to_json())
        scored.paths["md"] = _write_new(out / f"eval_report_{role}.md", report.to_markdown() + engine_markdown(report, bt))
        if save_predictions_npz:
            scored.paths.update(save_predictions(out, frame, cal, arrays, bar_minutes=bar_minutes))
    return scored


def _training_sections(report, result, cfg, arrays, out_dir) -> None:
    """The report sections only a TrainResult has (score_result's ``annotate``): the variance-context record
    (NT-306) and, with ``out_dir``, the training health with the monitor's alarms, the DIRECTION_SKIP share and the
    applied periods (best-effort, as before NT-315 moved them here unchanged)."""
    _norm = getattr(result, "normalizer", None)
    if getattr(_norm, "context_mean", None) is not None:
        # NT-306: the variance-context standardisation and the missing-history counts per block
        report.meta["variance_context"] = _norm.to_dict()["variance_context"]
    if out_dir is not None:
        # Training health (D-026, NT-037): best-effort - a run without a metrics.jsonl (an older
        # run, or one scored from saved predictions only) simply gets no health section.
        try:
            from neural_trade.evaluation.report import health_block
            from neural_trade.telemetry.epoch_logger import read_metrics
            mpath = Path(out_dir) / "metrics.jsonl"
            if mpath.exists():
                report.health = health_block(read_metrics(mpath), cfg)
                # NT-327: what the training monitor raised (alarms.jsonl); absent when it did not run.
                from neural_trade.telemetry.alarms import ALARMS_FILE, alarm_summary, read_alarms
                if (Path(out_dir) / "monitor.json").is_file() or (Path(out_dir) / ALARMS_FILE).is_file():
                    recs = read_alarms(Path(out_dir))
                    report.health["alarms"] = {**alarm_summary(recs), "records": [
                        {k: a.get(k) for k in ("epoch", "step", "detector", "severity", "value", "threshold", "op",
                                               "cause", "check", "detail")} for a in recs]}
        except Exception:
            logger.exception("could not build the training-health section")
        # DIRECTION_SKIP's share of the direction-logit variance (D-045 A4), on the validation
        # block, through the run's own fitted WindowNormalizer (QA repair round 2: X_model/
        # normalizer.transform handles the OHLCV default's 3-D windows and volume scaling, unlike
        # the naive (X - last_close) / pred_scale this used to reconstruct by hand). Also
        # best-effort (an older run with no stored normalizer, or no skip layers, returns {}).
        try:
            from neural_trade.evaluation.report import direction_skip_share
            val = arrays.get("val") if arrays else None
            normalizer = getattr(result, "normalizer", None)
            if val is not None and normalizer is not None and report.health is not None:
                x_scaled = normalizer.transform(val["X_model"], val["last_close"])
                report.health["direction_skip_share"] = direction_skip_share(result.model, x_scaled)
        except Exception:
            logger.exception("could not compute the DIRECTION_SKIP variance share")
        # Applied-period p5/p50/p95 (NT-097 point 5): the per-window period each learnable
        # indicator actually applies (base logit + the per-window meta_adjust shift), measured on
        # the validation block through the run's own fitted WindowNormalizer - the same block and
        # the same pattern as direction_skip_share above. Best-effort: an older run with no stored
        # normalizer, or a model without a 'meta_adjust' layer, simply gets no applied_periods
        # section.
        try:
            from neural_trade.evaluation.applied_periods import applied_period_stats
            val = arrays.get("val") if arrays else None
            normalizer = getattr(result, "normalizer", None)
            if val is not None and normalizer is not None and report.health is not None:
                x_scaled = normalizer.transform(val["X_model"], val["last_close"])
                report.health["applied_periods"] = applied_period_stats(result.model, x_scaled)
        except Exception:
            logger.exception("could not compute the applied-period report")


def strategy_only_scores(backtest_result) -> Dict[str, Optional[float]]:
    """The flat scores of a rule-only cell: the backtest's summary (``backtest/<key>``, the keys the
    store's headline columns and the leaderboard read) and its baselines (``backtest/<baseline>/<key>``)."""
    out = _numbers(backtest_result.summary or {}, "backtest/")
    for name, summary in (backtest_result.baselines or {}).items():
        out.update(_numbers(summary or {}, f"backtest/{name}/"))
    return dict(sorted(out.items()))


def score_strategy_only(config, *, role: str, strategy: str, strategy_params: Optional[Mapping[str, Any]] = None,
                        backtest_params: Optional[Mapping[str, Any]] = None, out_dir=None,
                        meta: Optional[Mapping[str, Any]] = None, arrays=None) -> Scored:
    """Score a price-only strategy on a fold with no network (NT-033: the classic TA rules).

    The same fold layout, out-of-sample block, bars, backtest settings, costs and baselines as
    :func:`score_result` (:func:`fit_and_backtest`); the model heads are neutral placeholders
    (``ta_rules.price_only_frame``), so a strategy that reads a head is refused (the scenario check
    refuses it earlier). A rule needs nothing from the calibration block: it is built from the
    placeholder frame only to keep the one scoring path. The score is ``strategy_only_scores``; the
    report written to ``out_dir`` is ``strategy_report_<role>.json`` with the backtest's ``config``
    (so the leaderboard reads the cost profile as for a trained cell)."""
    from neural_trade.data.processor import split_arrays
    from neural_trade.strategy import Bars, Strategies
    from neural_trade.strategy.ta_rules import price_only_frame

    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    cls = Strategies.get(strategy)
    if not getattr(cls, "price_only", False):
        raise ScoringError(f"strategy {strategy!r} reads model heads; only a price-only strategy can be scored "
                           "without a trained network")
    arrays = arrays if arrays is not None else split_arrays(config)
    test_block, cal_block = arrays["test"], arrays["cal"]
    steps = tuple(config.HORIZON_STEPS)
    frame = price_only_frame(test_block["last_close"], test_block["y"], steps, role)
    cal = price_only_frame(cal_block["last_close"], cal_block["y"], steps, "cal")
    signals = BlockSignals.build(cal, frame)
    bars = Bars.from_frame(arrays["df"], test_block["anchor_bar"])
    if len(bars) != len(frame) or not np.allclose(bars.close, frame.last_close, rtol=1e-6):
        raise ScoringError(f"the out-of-sample bars ({len(bars)}) do not line up with its prices ({len(frame)})")
    res, strat = fit_and_backtest(signals, bars, strategy=strategy, strategy_params=strategy_params,
                                  backtest_params=backtest_params, bar_minutes=float(config.RESAMPLE_MINUTES),
                                  cost_profile=cost_profile_of(config))
    bt = res.to_dict()
    bt.update(params=_strategy_params(strat), fitted_on="none (price-only rule)", n_bars=len(bars))
    scores = strategy_only_scores(res)
    scored = Scored(role, None, res, strat, scores)
    if out_dir is not None:
        doc = {"role": role, "ranks": role == "dev", "block": "out-of-sample (the fold's test block)",
               "trained_network": False, **dict(meta or {}), "backtest": bt}
        scored.paths["json"] = _write_new(Path(out_dir) / f"strategy_report_{role}.json",
                                          json.dumps(doc, indent=2, default=str))
    return scored


def scores_json(scores: Mapping[str, Optional[float]]) -> str:
    return json.dumps(dict(scores), indent=2, sort_keys=True)


__all__ = ["BlockSignals", "PREDICTION_FILES", "ROLES", "Scored", "ScoringError", "engine_markdown",
           "fit_and_backtest", "leaderboard_scores", "load_block", "load_checked_block", "rebuilt_blocks",
           "save_predictions", "score_result",
           "score_strategy_only", "strategy_only_scores", "training_facts"]
