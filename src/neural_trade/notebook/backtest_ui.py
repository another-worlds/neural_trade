"""BacktestExplorer: pick a strategy, edit its knobs and the costs, press Run.

Everything is replayed on the saved run's own TEST block (the purged split is rebuilt from the
run's config, so it is out of sample for that model). The calibration block's predictions give
the strategies' confidence scale (var_scale) and the calibrated_quantile thresholds.

    ex = BacktestExplorer.from_run("runs/<id>", csv_path="binance_btcusdt_1min_ccxt.csv")
    display(ex.widget())
    res = ex.run("liberal", {"min_agreement": 0.4}, {"fee_bps": 5})   # programmatic use
    runs, fig = ex.compare_strategies()     # every model strategy next to its matched random null
"""
from __future__ import annotations

import dataclasses
import typing
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from neural_trade.core.costs import cost_profile_of
from neural_trade.notebook._display import show

COST_FIELDS = ("fee_bps", "half_spread_bps", "slippage_bps", "max_hold", "tp_sl_on", "same_bar_tiebreak",
               "random_seeds")
_DERIVED = {"long_above", "short_below", "median"}   # set from the calibration block, not by hand
_BENCHMARKS = ("buy_and_hold", "always_flat")          # the baselines compare_strategies keeps by default
SUMMARY_COLS = ["n_trades", "total_return", "sharpe_net", "max_drawdown", "hit_rate", "hit_rate_gross", "profit_factor",
                "avg_win", "avg_loss", "expectancy", "n_long", "n_short", "gross_long", "gross_short", "net_long",
                "net_short", "exposure", "fees_paid", "costs_paid"]


def hold_cap(value) -> Optional[int]:
    """The explorer's hold-cap field as ``BacktestConfig.max_hold``: 0 or empty means no cap (None). Any other value
    goes through unchanged, so ``BacktestConfig`` refuses one that is not a whole number >= 1 instead of it being
    cut to an int here (NT-468: 30.7 became a 30-bar cap)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, bool) and isinstance(value, (int, float)) and value == 0:
        return None
    return value


def trade_stats(result) -> Dict[str, float]:
    """The per-trade figures of a backtest: average win / loss and expectancy (net $ per trade), and the long /
    short split (count, gross $, net $); NaN where there is nothing to average.

    A thin wrapper (NT-016): the backtest summary carries these keys (``performance.TRADE_STAT_KEYS``, computed
    by ``performance.trade_statistics``); this computes them from ``result.trades`` with the same function, so
    a result whose trades were replaced gets figures that match its trades. An exposure result has no round
    trips: every figure is NaN, as in its summary."""
    from neural_trade.strategy.performance import TRADE_STAT_KEYS, trade_statistics

    if getattr(result, "mode", "discrete") == "exposure":
        return {k: float("nan") for k in TRADE_STAT_KEYS}
    return trade_statistics(result.trades)


def _word(n: int) -> str:
    return {2: "two", 3: "three", 4: "four", 5: "five"}.get(int(n), str(n))


def _zero_delta_flag_notes(delta, *, coherence_on_raw: bool = False) -> Dict[str, str]:
    """Notes for the flags table when a served delta is 0 on a horizon (the calibration's beta = 0).

    Without raw heads the strategies still see ``magnitude_coherent`` and ``direction_aligned``, but they
    are then decided by the 0 (ties, P(up) alone). With raw heads (D-051) those flags are measured on the
    raw heads, and the note says the 0 does not decide them. {} when every served delta varies.
    """
    from neural_trade.core.horizons import horizon_keys

    d = np.asarray(delta, float)
    if d.ndim != 2 or not len(d):
        return {}
    HORIZONS = horizon_keys(d.shape[1])      # one column per horizon (NT-042)
    zero = [h for h, z in zip(HORIZONS, ~np.any(d, axis=0)) if z]
    if not zero:
        return {}
    lead = f"served delta is 0 on {', '.join(zero)} (beta = 0)"
    if coherence_on_raw:
        measured = f"{lead}: measured on the raw heads, not decided by the 0"
        return {"magnitude_coherent": measured, "direction_aligned": measured}
    if len(zero) == len(HORIZONS):
        return {"magnitude_coherent": f"{lead}: true on every bar by ties (|0| <= |0|), not a measured ordering",
                "direction_aligned": f"{lead}: the share of bars where all {_word(len(HORIZONS))} P(up) <= 0.5, not a "
                                     "sign agreement"}
    return {"magnitude_coherent": f"{lead}: every comparison with it is fixed by the 0, not measured",
            "direction_aligned": f"{lead}: there it only asks P(up) <= 0.5"}


def _null_columns(null) -> Dict[str, float]:
    """The matched random null as table columns (empty when it was not run)."""
    if not null or not null.get("n_seeds"):
        return {}
    return {"random mean return": null.get("random_mean_total_return"),
            "random p05 (return)": null.get("random_p05_total_return"),
            "random p95 (return)": null.get("random_p95_total_return"),
            "random percentile (return)": null.get("percentile_total_return"),
            "random percentile (gross)": null.get("percentile_gross_return")}


def _table(rows: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """One row per key of ``rows`` (an empty dict stays, as an all-NaN row), columns in first-seen
    order, each with its own dtype: numbers stay numeric, so ``round`` applies. (``DataFrame(rows).T``
    makes EVERY column object as soon as one row holds text, and ``round`` then skips them all.)"""
    cols = list(dict.fromkeys(k for r in rows.values() for k in r))
    recs = [{c: (np.nan if r.get(c) is None else r.get(c)) for c in cols} for r in rows.values()]
    return pd.DataFrame(recs, index=list(rows), columns=cols).infer_objects()


# How metrics_view shows each column of summary_frame / comparison_table: (column, row label,
# format). Returns and rates are fractions and print as %, dollars with separators, counts as integers.
_METRIC_ROWS = (
    ("n_trades", "trades", "{:,.0f}"),
    ("total_return", "net return (after costs)", "{:+.2%}"),
    # two measures (NT-468): the zero-cost book of the same decisions (NT-145), and the P&L of the net-sized
    # trades with their costs added back (NT-409); they agree only at zero cost
    ("gross_return", "return at zero cost (same decisions)", "{:+.2%}"),
    ("gross_pnl", "trades' P&L with costs added back ($)", "{:+,.0f}"),
    ("costs_paid", "costs paid ($)", "{:,.0f}"),
    ("fees_paid", "of which fees ($)", "{:,.0f}"),
    ("sharpe_net", "Sharpe after costs (annualised)", "{:+.2f}"),
    ("max_drawdown", "max drawdown", "{:.2%}"),
    ("hit_rate", "hit rate after costs", "{:.1%}"),
    ("hit_rate_gross", "hit rate before costs", "{:.1%}"),
    ("profit_factor", "profit factor", "{:.2f}"),
    ("avg_win", "avg win ($)", "{:+,.2f}"),
    ("avg_loss", "avg loss ($)", "{:+,.2f}"),
    ("expectancy", "expectancy ($ per trade)", "{:+,.2f}"),
    ("n_long", "long trades", "{:,.0f}"),
    ("gross_long", "long P&L before costs ($)", "{:+,.0f}"),
    ("net_long", "long P&L after costs ($)", "{:+,.0f}"),
    ("n_short", "short trades", "{:,.0f}"),
    ("gross_short", "short P&L before costs ($)", "{:+,.0f}"),
    ("net_short", "short P&L after costs ($)", "{:+,.0f}"),
    ("exposure", "exposure (share of bars in a position)", "{:.1%}"),
    ("random mean return", "random null: mean net return", "{:+.2%}"),
    ("random p05 (return)", "random null: 5th percentile net return", "{:+.2%}"),
    ("random p95 (return)", "random null: 95th percentile net return", "{:+.2%}"),
    ("random percentile (return)", "beats this % of random runs (after costs)", "{:.0f}%"),
    ("random percentile (gross)", "beats this % of random runs (before costs)", "{:.0f}%"),
    ("exits", "exits by reason", "{}"),
)
_NA = "–"          # not applicable (no trades, nothing to average) or not measured (a baseline, the random null)
_INF = "∞"         # a ratio over nothing: profit factor with no losing trade


def _cell_format(fmt: str):
    """``fmt`` as a cell formatter: text as it is ('' -> '–'), an infinite value as '∞' / '-∞' (not
    'inf'), and no sign on an exact 0, a negative zero included ('0', not '+0' or '-0')."""
    def f(v):
        if isinstance(v, str):
            return v or _NA
        try:
            if np.isinf(v):
                return _INF if v > 0 else f"-{_INF}"
            if v == 0:
                return fmt.replace("+", "").format(abs(v))       # abs: -0.0 prints as 0
            return fmt.format(v)
        except (TypeError, ValueError):
            return str(v)
    return f


def _caption(table: pd.DataFrame, not_measured: str) -> str:
    """What '–' (and '∞', when the table has one) stands for in ``metrics_view(table)``: no trades,
    no winning / losing trade to average (avg win / avg loss), or ``not_measured``."""
    text = f"{_NA}: no trades, no winning / losing trade (avg win / avg loss), or {not_measured}"
    pf = pd.to_numeric(table["profit_factor"], errors="coerce") if "profit_factor" in table else pd.Series(dtype=float)
    return text + (f" · {_INF}: no losing trade (profit factor)" if np.isinf(pf.to_numpy(float)).any() else "")


def metrics_view(frame: pd.DataFrame, *, caption: Optional[str] = None):
    """``frame`` (one row per strategy, as ``summary_frame`` / ``comparison_table`` return it) as a
    pandas Styler with ONE ROW PER METRIC and one column per strategy, so a notebook shows every
    metric (pandas cuts a frame wider than ``display.max_columns`` = 20 with '...'). Each metric
    row has its own label and format: returns and rates in %, dollars with separators, counts as
    integers; '–' where a value does not apply (no trades) or was not measured, '∞' for a ratio over
    nothing (profit factor with no losing trade). The numbers stay in ``.data`` (unrounded)."""
    known = {k: (label, fmt) for k, label, fmt in _METRIC_ROWS}
    cols = [k for k, _, _ in _METRIC_ROWS if k in frame.columns] + [c for c in frame.columns if c not in known]
    labels = [known[c][0] if c in known else str(c) for c in cols]
    t = frame[cols].T
    t.index = pd.Index(labels)
    t.columns = [str(c) for c in frame.index]
    sty = t.style
    for c, label in zip(cols, labels):
        sty = sty.format(_cell_format(known[c][1] if c in known else "{:,.4g}"), subset=pd.IndexSlice[[label], :],
                         na_rep=_NA)
    sty = sty.set_table_styles([{"selector": "th.row_heading", "props": [("text-align", "left")]},
                                {"selector": "td", "props": [("text-align", "right"), ("white-space", "nowrap")]},
                                {"selector": "caption", "props": [("caption-side", "bottom"), ("text-align", "left"),
                                                                  ("font-size", "0.85em")]}])
    return sty.set_caption(caption) if caption else sty


def matched_random_null(signals, bars, result, *, seeds: Optional[int] = None, config=None) -> Dict[str, float]:
    """Random entries with ``result``'s trade rate, holding time AND mean position size, over
    ``seeds`` seeds (default: the config's ``random_seeds``): where the strategy ranks among them
    (after and before costs). A thin wrapper over the engine's null, ``strategy.random_same_frequency``
    (its docstring defines the matched size and the keys), so ``backtest(...).baselines
    ['random_same_freq']`` (what ``neural-trade backtest`` prints) is the same dict for the same seeds.
    """
    from neural_trade.strategy import random_same_frequency

    return random_same_frequency(signals, bars, result, config=config, seeds=seeds)


def load_run_blocks(run_dir, csv_path: Optional[str] = None) -> Dict[str, Any]:
    """Predictor, config, and the test/cal PredictionFrames + bars for a saved run (raw and served)."""
    from neural_trade.data.processor import split_arrays
    from neural_trade.serving.predictor import Predictor
    from neural_trade.strategy import Bars

    run_dir = Path(run_dir)
    predictor = Predictor.from_artifacts(run_dir / "artifacts")
    cfg = predictor.config.copy()
    if csv_path:
        cfg.override(CSV_PATH=str(csv_path))
    # NT-041: notebooks 02-04 rebuild the blocks from a CSV path of their own; it must be the run's dataset
    from neural_trade.experiments.dataset import verify_run_dataset

    verify_run_dataset(run_dir, cfg)
    blocks = split_arrays(cfg)
    out = {"run_dir": run_dir, "predictor": predictor, "config": cfg, "blocks": blocks}
    for name in ("test", "cal"):
        b = blocks[name]
        # NT-438: a bundle serving the HAR reference reads each decision bar's history and hour from the bar frame
        har_ctx = None
        if getattr(predictor, "needs_history", False):
            from neural_trade.calibration.har import har_context

            har_ctx = har_context(blocks["df"], b["anchor_bar"])
            out.setdefault("har_context", {})[name] = har_ctx
        for served in (True, False):
            # b["X_model"] is the model-input window (OHLCV, NT-047); b["X"] stays the raw
            # close windows every other consumer reads
            batch = predictor.predict(b.get("X_model", b["X"]), b["last_close"], calibrated=served,
                                      **({"har_context": har_ctx} if served and har_ctx is not None else {}))
            key = name if served else f"{name}_raw"
            out[key] = batch.to_prediction_frame(predictor.bundle.pred_scale, predictor.bundle.pred_mean,
                                                 y=b["y"], split=name)
            out[key].X_raw = b["X"]
        # the served frame carries its raw heads and betas, so evaluate() scores both without extra arguments
        out[name].meta["delta_raw"] = out[f"{name}_raw"].delta
        pipe = predictor.bundle.calibration_pipeline
        if pipe is not None:                     # served delta = beta x raw (beta = 1 without DELTA_SHRINKAGE)
            out[name].meta["delta_scale"] = dict(pipe.delta_scale)
    out["bars"] = Bars.from_frame(blocks["df"], blocks["test"]["anchor_bar"])
    out["times"] = _bar_times(blocks["df"], blocks["test"]["anchor_bar"])
    return out


def _bar_times(df, anchor_bars):
    """One timestamp per test bar (the decision bar), or None when the frame has no time column."""
    import numpy as np

    cols = [c for c in df.columns if str(c).lower() in ("datetime", "timestamp", "time", "date", "open_time")]
    if cols:
        values = df[cols[0]]
    elif isinstance(df.index, pd.DatetimeIndex):
        values = df.index.to_series()
    else:
        return None
    return pd.to_datetime(values).to_numpy()[np.asarray(anchor_bars, dtype=int)]


def _field_widget(field, value):
    import ipywidgets as w

    hint = field.type if not isinstance(field.type, str) else {"float": float, "int": int, "bool": bool,
                                                               "str": str}.get(field.type, str)
    style = {"description_width": "150px"}
    layout = w.Layout(width="300px")
    if hint is bool:
        return w.Checkbox(value=bool(value), description=field.name, style=style, layout=layout)
    if hint is int:
        return w.IntText(value=int(value), description=field.name, style=style, layout=layout)
    if hint is float:
        return w.FloatText(value=float(value), description=field.name, style=style, layout=layout)
    return None


class BacktestExplorer:
    def __init__(self, blocks: Dict[str, Any]):
        from neural_trade.strategy import SignalFrame

        self.blocks = blocks
        self.config = blocks["config"]
        var_scale = float(blocks["predictor"].bundle.meta.get("var_scale") or 1.0)
        self.signals = SignalFrame.build(blocks["test"], var_scale)
        self.cal_signals = SignalFrame.build(blocks["cal"], var_scale)
        self.bars = blocks["bars"]
        self.last = None
        self.last_strategy = None
        self._w = None

    @classmethod
    def from_run(cls, run_dir, csv_path: Optional[str] = None) -> "BacktestExplorer":
        return cls(load_run_blocks(run_dir, csv_path))

    # ------------------------------------------------------------------ programmatic
    def _backtest(self, strategy: str, params: Optional[Dict[str, Any]] = None,
                  costs: Optional[Dict[str, Any]] = None, baselines: bool = True):
        """(BacktestResult, Strategy) without touching ``last`` / ``last_strategy``.

        With ``baselines``: the engine's buy-and-hold, always-flat and random null (``matched_random_null``
        over ``random_seeds`` seeds: trade rate, hold AND size matched) - the same null, with the same
        seeds, that ``compare_strategies`` draws, so both report one rank.
        """
        from neural_trade.strategy import backtest, build_backtest_config, build_strategy

        strat = build_strategy(strategy, params, calibration=self.cal_signals)
        bcfg = build_backtest_config({**dict(costs or {}), "bar_minutes": float(self.config.RESAMPLE_MINUTES)},
                                   cost_profile=cost_profile_of(self.config))
        res = backtest(self.signals, self.bars, strat, bcfg, baselines=baselines)
        return res, strat

    def run(self, strategy: str, params: Optional[Dict[str, Any]] = None, costs: Optional[Dict[str, Any]] = None,
            baselines: bool = True):
        """Backtest ``strategy`` and make it the explorer's current result (``last``)."""
        self.last, self.last_strategy = self._backtest(strategy, params, costs, baselines)
        return self.last

    def dashboard(self, res=None, *, start=None, end=None, max_line_points=None, block="test", calibrated=None):
        """Price / signals / confidence / sigma / equity / drawdown for the last run (or ``res``).

        ``max_line_points``: ``None`` (the default) draws every per-bar line at full resolution, as
        before; a number thins them for a long whole-block view (``trading_dashboard_figure``'s own
        parameter; trade and decision markers are never thinned). ``block`` names the block the bars
        come from in the title and axes ("test" by default; notebook 09 shows the dev block, NT-211);
        ``calibrated`` titles the P(up) panel calibrated or raw (``None``: just "P(up)", NT-021)."""
        from neural_trade.visualization.trading_dashboard import trading_dashboard_figure

        res = res or self.last
        strat = self.last_strategy if res is self.last else None
        return trading_dashboard_figure(res, self.bars, self.signals, strat, start=start, end=end,
                                        config=self.config, times=self.blocks.get("times"),
                                        max_line_points=max_line_points, block=block, calibrated=calibrated)

    def trade_analytics(self, res=None):
        """Per-trade view of the last run (or ``res``): P&L before / after costs, exit reasons,
        holding time, excursions, the entry signal vs the outcome (the predicted h1 move against
        the realised move over the same h1 bars), long vs short. The test frame's raw heads and
        shrink betas go along, so a served delta shrunk to 0 (beta = 0) is replaced by the raw h1
        head in the predicted-vs-realised panel instead of being scored as a forecast."""
        from neural_trade.visualization.trade_analytics import trade_analytics_figure

        test = self.blocks.get("test")
        meta = getattr(test, "meta", None) or {}
        steps = getattr(test, "horizon_steps", None) or getattr(self.config, "HORIZON_STEPS", None)
        return trade_analytics_figure(res or self.last, self.bars, signals=self.signals, horizon_steps=steps,
                                      raw_delta=meta.get("delta_raw"), delta_scale=meta.get("delta_scale"))

    def compare_strategies(self, names=None, costs=None, *, null_seeds: Optional[int] = None):
        """Model strategies (or ``names``) with default knobs, plus buy-and-hold and always-flat:
        ({name: BacktestResult}, figure). Leaves ``last`` / ``last_strategy`` alone.

        Each model strategy that trades gets a matched random null (``null_seeds`` seeds, default the
        costs' ``random_seeds`` as in ``run``, with its trade rate, holding time and size) in
        ``result.baselines['random_same_freq']``, drawn on its bar: ``run(name)`` and this report
        the same rank. The standalone ``random_signal`` (5% entries, 10-bar hold, one seed) is not a
        matched null, so it is only run when named, and then labelled with its knobs.
        """
        from neural_trade.strategy import Strategies, build_backtest_config
        from neural_trade.visualization.trade_analytics import strategy_comparison_figure

        baseline = set(Strategies.filter_by_tag("baseline"))
        if names is None:
            names = [n for n in Strategies.list_names() if n not in baseline] + \
                    [n for n in _BENCHMARKS if Strategies.has(n)]
        k = (build_backtest_config({**dict(costs or {}), "bar_minutes": float(self.config.RESAMPLE_MINUTES)},
                                   cost_profile=cost_profile_of(self.config)).random_seeds
             if null_seeds is None else int(null_seeds))
        runs, labels = {}, {}
        for n in names:
            res, strat = self._backtest(n, costs=costs, baselines=False)
            if n not in baseline and res.summary["n_trades"] > 0 and k > 0:
                res.baselines["random_same_freq"] = matched_random_null(self.signals, self.bars, res, seeds=k,
                                                                        config=res.config)
            if n == "random_signal":
                labels[n] = (f"random_signal ({100 * strat.trade_rate:.0f}%/bar, {strat.hold_bars}-bar hold, "
                             f"size {strat.size_frac:.2f}, seed {strat.seed})")
            runs[n] = res
        return runs, strategy_comparison_figure(runs, self.bars, labels=labels)

    def comparison_table(self, runs, *, styled: bool = False):
        """One row per strategy of ``compare_strategies``: summary, win / loss and long / short
        figures, exit reasons, and the rank among its matched random null. Numeric columns stay
        numeric (``round`` applies to them; ``exits`` is text).

        ``styled=True``: the same numbers as a Styler with one row per metric and one column per
        strategy, each metric formatted for its unit (see ``metrics_view``): the whole table shows in
        a notebook, where the one-row-per-strategy frame (25 columns) is cut with '...'."""
        rows = {}
        for name, r in runs.items():
            row = {k: r.summary.get(k) for k in ("n_trades", "total_return", "sharpe_net", "max_drawdown", "hit_rate",
                                                  "hit_rate_gross", "profit_factor", "exposure", "gross_pnl", "costs_paid")}
            row.update(trade_stats(r))
            row.update(_null_columns(r.baselines.get("random_same_freq")))
            reasons = pd.Series([t.exit_reason for t in r.trades], dtype=object).value_counts()
            row["exits"] = ", ".join(f"{k} {v}" for k, v in reasons.items()) if len(reasons) else ""
            rows[name] = row
        table = _table(rows)
        if not styled:
            return table
        return metrics_view(table, caption=_caption(table, "no matched random null (not run)"))

    def signal_summary(self) -> Dict[str, pd.DataFrame]:
        """What the strategies see on the test block: numeric features (count / mean / quantiles),
        the share of bars where each boolean flag is true, consensus and horizon-vote shares, and
        the confidence scale. (``DataFrame.describe`` silently drops boolean columns.) Where a served
        delta is 0 on a horizon (beta = 0), the flags table gets a ``note`` column. Without raw heads,
        magnitude_coherent and direction_aligned are then fixed by the 0. With raw heads they are measured
        on those heads, and the note says the 0 does not decide them."""
        s = self.signals
        feats = pd.DataFrame({"weighted_direction": s.weighted_direction, "weighted_move_$": s.weighted_move,
                              "strength": s.strength, "avg_confidence": s.avg_confidence, "agreement": s.agreement,
                              "volatility_$": s.volatility})
        flags = pd.DataFrame({"magnitude_coherent": s.magnitude_coherent, "direction_aligned": s.direction_aligned,
                              "var_spike": s.var_spike}).astype(float)
        shares = flags.mean().to_frame("share true").assign(bars=len(flags))
        notes = _zero_delta_flag_notes(s.delta, coherence_on_raw=bool(s.coherence_on_raw))
        if notes:
            shares["note"] = [notes.get(k, "") for k in shares.index]
        p = np.asarray(s.p, float)
        votes = (p > 0.55).sum(1) + (p < 0.45).sum(1)
        return {
            "features": feats.describe().T,
            "flags (share of bars true)": shares,
            "consensus": pd.Series(s.consensus).map({1: "up", -1: "down", 0: "neutral"}).value_counts(normalize=True)
                           .reindex(["up", "down", "neutral"]).fillna(0.0).to_frame("share of bars"),
            "horizon votes (P > 0.55 or < 0.45)": pd.Series(np.minimum(votes, 2)).map({0: "0 votes", 1: "1 vote",
                                                                                      2: "2+ votes"})
                                                     .value_counts(normalize=True).to_frame("share of bars"),
            "confidence scale": pd.DataFrame({"var_scale": [s.var_scale]},
                                             index=["confidence = exp(-var / var_scale); var_scale = median "
                                                    "predicted variance on the CAL block"]),
        }

    def summary_frame(self, res=None, *, styled: bool = False):
        """The run (default: ``last``) next to its baselines. The random null is a distribution over
        seeds, not one run: its row holds the random mean (return, Sharpe, gross return) and the
        5th / 95th percentiles of the random return; the strategy's row holds its rank among the
        seeds after and before costs (the same numbers ``compare_strategies`` shows).

        ``styled=True``: a Styler with one row per metric and one column per row of this frame, each
        metric formatted for its unit (see ``metrics_view``), so a notebook shows all of it (the
        one-row-per-strategy frame has 24 columns, and pandas cuts it with '...')."""
        from neural_trade.strategy.backtest import before_costs_return

        res = res or self.last
        # before costs: the same decisions at zero cost (NT-145), one number with the summary's gross_return
        rows = {res.strategy: {**{k: res.summary.get(k) for k in SUMMARY_COLS}, **trade_stats(res),
                               "gross_return": before_costs_return(res.summary, res.config)}}
        for name, s in res.baselines.items():
            if name == "random_same_freq":
                if not s.get("n_seeds"):
                    rows["random same freq (not run: no trades or 0 seeds)"] = {}
                    continue
                label = f"random same freq (mean of {s['n_seeds']} seeds" + \
                        (f", size {s['size_frac']:.2f})" if "size_frac" in s else ")")
                rows[label] = {"total_return": s.get("random_mean_total_return"),
                               "sharpe_net": s.get("random_mean_sharpe_net"),
                               "gross_return": s.get("random_mean_gross_return"),
                               "random p05 (return)": s.get("random_p05_total_return"),
                               "random p95 (return)": s.get("random_p95_total_return")}
                rows[res.strategy].update({k: v for k, v in _null_columns(s).items() if "percentile" in k})
                continue
            rows[name] = {k: s.get(k) for k in SUMMARY_COLS if k in s}
            if s.get("gross_pnl") is not None:                   # a baseline's run summary
                rows[name]["gross_return"] = before_costs_return(s, res.config)
        table = _table(rows)
        if not styled:
            return table
        return metrics_view(table, caption=_caption(table, "not measured (buy-and-hold and always-flat keep their "
                                                           "run summary only, without the null's ranks; the random "
                                                           "null is a distribution over seeds: its mean return, "
                                                           "Sharpe and gross return and its 5th / 95th percentiles "
                                                           "only)"))

    # ------------------------------------------------------------------ widgets
    def widget(self):
        import ipywidgets as w

        from neural_trade.strategy import BacktestConfig, Strategies
        from neural_trade.strategy.backtest import before_costs_return
        from neural_trade.strategy.strategies import fitted_params

        if self._w is not None:
            return self._w["box"]
        strategy = w.Dropdown(options=Strategies.list_names(), value=Strategies.default, description="strategy")
        knobs = w.VBox()
        defaults = dataclasses.replace(BacktestConfig(), **cost_profile_of(self.config))   # the setup's costs (NT-041)
        cost_w = {
            "fee_bps": w.FloatText(value=defaults.fee_bps, description="fee bps / side"),
            "half_spread_bps": w.FloatText(value=defaults.half_spread_bps, description="half-spread bps"),
            "slippage_bps": w.FloatText(value=defaults.slippage_bps, description="slippage bps"),
            # a cap on every order's holding time (NT-146); 0 = no cap (each strategy keeps its own)
            "max_hold": w.IntText(value=defaults.max_hold or 0, description="hold cap (bars, 0 = none)"),
            "tp_sl_on": w.Dropdown(options=["high_low", "close"], value=defaults.tp_sl_on, description="TP/SL on"),
            "same_bar_tiebreak": w.Dropdown(options=["sl_first", "tp_first"], value=defaults.same_bar_tiebreak,
                                            description="same-bar"),
            # the same seed count compare_strategies uses by default, so both report one random rank
            "random_seeds": w.IntText(value=defaults.random_seeds, description="random seeds"),
        }
        for c in cost_w.values():
            c.style = {"description_width": "120px"}
        run = w.Button(description="Run backtest", icon="play", button_style="primary")
        status = w.HTML()
        table, trades, fig, per_trade = w.Output(), w.Output(), w.Output(), w.Output()

        def rebuild(_=None):
            cls = Strategies.get(strategy.value)
            inst = cls() if not hasattr(cls, "from_calibration") else cls.from_calibration(self.cal_signals)
            fitted = set(fitted_params(cls))
            items = []
            for f in dataclasses.fields(cls):
                # thresholds the calibration block sets are not knobs: build_strategy refuses them (NT-151)
                if f.name in _DERIVED or f.name in fitted or typing.get_origin(f.type) is typing.ClassVar \
                        or f.name == "name":
                    continue
                wid = _field_widget(f, getattr(inst, f.name))
                if wid is not None:
                    wid._field = f.name
                    items.append(wid)
            knobs.children = items

        def do_run(_=None):
            status.value = "<i>running...</i>"
            params = {c._field: c.value for c in knobs.children}
            costs = {k: c.value for k, c in cost_w.items()}
            costs["max_hold"] = hold_cap(costs["max_hold"])         # 0 or empty: no cap
            try:
                res = self.run(strategy.value, params, costs)
            except Exception as exc:
                status.value = f"<b style='color:#b91c1c'>{exc}</b>"
                return
            show(table, self.summary_frame(res, styled=True))     # every metric, one row each (no '...')
            show(fig, self.dashboard(res))
            show(per_trade, self.trade_analytics(res))
            tf_ = res.trades_frame()
            show(trades, tf_.tail(30) if len(tf_) else pd.DataFrame({"trades": []}))
            s = res.summary
            null = res.baselines.get("random_same_freq") or {}
            rank = (f", beats {null['percentile_total_return']:.0f}% of {null['n_seeds']} matched random runs"
                    if null.get("n_seeds") else "")
            status.value = (f"<b>{s['n_trades']}</b> trades, net <b>{100 * s['total_return']:+.2f}%</b>, "
                            f"before costs {100 * before_costs_return(s, res.config):+.2f}%, "
                            f"costs {s['costs_paid']:.0f} on {res.config.initial_equity:,.0f} equity{rank}")

        strategy.observe(rebuild, names="value")
        run.on_click(do_run)
        rebuild()
        box = w.VBox([
            w.HBox([strategy, run, status]),
            w.HBox([w.VBox([w.HTML("<b>Strategy knobs</b>"), knobs]),
                    w.VBox([w.HTML("<b>Costs and execution</b>"), *cost_w.values()])]),
            table, fig, per_trade, w.Accordion(children=[trades], titles=("Last 30 trades",)),
        ])
        self._w = {"box": box, "strategy": strategy, "knobs": knobs, "costs": cost_w, "run": run, "status": status,
                   "do_run": do_run}
        return box

    def click_run(self):
        """Press Run programmatically (tests, or a notebook cell that should render the first result)."""
        self.widget()
        self._w["do_run"]()
