"""Equity-curve statistics (not (y_true, y_pred) metrics, so not in the Metrics registry)."""
from __future__ import annotations

import math
from typing import Dict, Iterable

import numpy as np

MINUTES_PER_YEAR = 525_600

# Minutes per year under a named calendar assumption (NT-040). The default, ``"24/7"``, is the
# MVP's assumption (VISION "Not in the MVP": no trading sessions, D-022). A market with sessions
# registers its own minutes-per-year here instead of changing the annualisation formula.
CALENDARS: Dict[str, int] = {"24/7": MINUTES_PER_YEAR}


def periods_per_year(bar_minutes: float, calendar: str = "24/7") -> int:
    """Bars per year at ``bar_minutes``-minute bars, from one named calendar assumption.

    Every live path (the CLI backtest, the notebook explorer, the engine's scorer) and
    ``BacktestConfig.periods_per_year`` annualise Sharpe and Sortino through this one function, so
    the bar size always has to be set, and a market with sessions can switch calendars without a
    second formula to keep in sync."""
    try:
        minutes_per_year = CALENDARS[calendar]
    except KeyError:
        raise ValueError(f"unknown calendar {calendar!r}; known calendars: {sorted(CALENDARS)}") from None
    return int(round(minutes_per_year / bar_minutes))


def sharpe(returns, periods_per_year: int = MINUTES_PER_YEAR) -> float:
    """Annualised mean/std of per-bar returns (0 when flat)."""
    r = np.asarray(returns, dtype=float)
    sd = r.std()
    return float(r.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else 0.0


def sortino(returns, periods_per_year: int = MINUTES_PER_YEAR) -> float:
    r = np.asarray(returns, dtype=float)
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return float(r.mean() / downside * math.sqrt(periods_per_year)) if downside > 0 else 0.0


def max_drawdown(equity) -> float:
    """Largest peak-to-trough fall as a fraction of the peak (a positive number)."""
    e = np.asarray(equity, dtype=float)
    if not len(e):
        return 0.0
    peak = np.maximum.accumulate(e)
    return float(np.max((peak - e) / peak))


def profit_factor(pnls: Iterable[float]) -> float:
    p = np.asarray(list(pnls), dtype=float)
    gains, losses = p[p > 0].sum(), -p[p < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else float("nan")
    return float(gains / losses)


def traded_notional(trades) -> float:
    """$ notional traded over both sides of every trade: the entry notional (qty x entry mid) plus
    the exit notional (qty x exit mid = entry notional + side x gross P&L, since gross P&L is on mids)."""
    total = 0.0
    for t in trades:
        sign = 1.0 if t.side == "LONG" else -1.0
        total += 2.0 * t.notional + sign * t.gross_pnl
    return float(total)


def breakeven_cost_bps(gross_pnl: float, notional: float) -> float:
    """The round-trip cost (bps) at which net P&L is zero: gross P&L / traded notional x 1e4 x 2
    (costs are charged per side on the traded notional). NaN when nothing traded."""
    return float(gross_pnl / notional * 1e4 * 2.0) if notional > 0 else float("nan")


# The per-trade figures of a discrete backtest (NT-016), in this order: the average winning and losing
# trade and the expectancy (net $ per trade), then the long / short split (count, gross $, net $).
TRADE_STAT_KEYS = ("avg_win", "avg_loss", "expectancy", "n_long", "gross_long", "net_long", "n_short",
                   "gross_short", "net_short")


def trade_statistics(trades) -> Dict[str, float]:
    """The ``TRADE_STAT_KEYS`` of a list of trades: ``avg_win`` / ``avg_loss`` (mean net $ of the trades with
    net P&L > 0 / <= 0), ``expectancy`` (mean net $ per trade), and per side ``n_<side>`` (count),
    ``gross_<side>`` and ``net_<side>`` ($ sums). NaN where there is nothing to average; the side sums of no
    trade are 0. ``gross_<side>`` follows ``Trade.gross_pnl`` (see ``summarize`` on gross figures at a fee)."""
    net = np.array([t.net_pnl for t in trades], dtype=float)
    gross = np.array([t.gross_pnl for t in trades], dtype=float)
    side = np.array([t.side for t in trades], dtype=object)
    nan = float("nan")
    out: Dict[str, float] = {"avg_win": float(net[net > 0].mean()) if (net > 0).any() else nan,
                             "avg_loss": float(net[net <= 0].mean()) if (net <= 0).any() else nan,
                             "expectancy": float(net.mean()) if len(net) else nan}
    for s in ("long", "short"):
        m = side == s.upper()
        out.update({f"n_{s}": int(m.sum()), f"gross_{s}": float(gross[m].sum()), f"net_{s}": float(net[m].sum())})
    return out


def summarize(equity, bar_returns_net, bar_returns_gross, trades, fees_paid: float, exposure: float,
              periods_per_year: int = MINUTES_PER_YEAR) -> Dict[str, float]:
    """Equity and trade statistics of one backtest.

    Besides the classic keys: ``traded_notional`` ($ over both sides, ``traded_notional()``),
    ``breakeven_cost_bps`` (the round-trip cost that would zero the net P&L) and
    ``gross_edge_per_trade_bps`` (the mean over trades of gross P&L / entry notional, x 1e4; NaN
    without trades), then the per-trade figures ``TRADE_STAT_KEYS`` (``trade_statistics``; NT-016). The
    exposure engine overrides the trade-based ones (``backtest.run_exposure_backtest``).

    **Which gross figures are the zero-cost result.** ``sharpe_gross`` comes from ``bar_returns_gross``, the
    caller's gross book. The discrete engine's gross book is the same decisions at zero cost, each position
    sized on that book's own equity, so its ``sharpe_gross`` and ``gross_return`` equal a zero-cost backtest
    (NT-145). The trades' ``gross_pnl`` (the summary's ``gross_pnl``, ``gross_long``, ``gross_short``, and
    ``breakeven_cost_bps`` from it) stay the costs added back on the NET path: each entry is sized on the net
    equity left after the costs paid so far, so at a nonzero cost they differ from the zero-cost result and
    can even change sign (NT-409). In the exposure mode the drifted exposure, and so the rebalances, depend
    on the costs, so its whole gross book is the costs added back on the net path. At cost 0 gross equals
    net. ``hit_rate_gross`` and ``gross_edge_per_trade_bps`` (per-trade signs and ratios, independent of the
    size) are not affected in the discrete mode, where the trades' timing does not depend on the equity.
    """
    net = [t.net_pnl for t in trades]
    notional = traded_notional(trades)
    gross = float(sum(t.gross_pnl for t in trades))
    edges = [t.gross_pnl / t.notional for t in trades if t.notional > 0]
    return {
        "n_trades": len(trades),
        "total_return": float(equity[-1] / equity[0] - 1.0) if len(equity) else 0.0,
        "sharpe_net": sharpe(bar_returns_net, periods_per_year),
        "sharpe_gross": sharpe(bar_returns_gross, periods_per_year),
        "sortino": sortino(bar_returns_net, periods_per_year),
        "max_drawdown": max_drawdown(equity),
        "hit_rate": float(np.mean([p > 0 for p in net])) if net else float("nan"),
        "hit_rate_gross": float(np.mean([t.gross_pnl > 0 for t in trades])) if trades else float("nan"),  # before costs
        "profit_factor": profit_factor(net),
        "avg_hold_bars": float(np.mean([t.bars_held for t in trades])) if trades else 0.0,
        "exposure": float(exposure),
        "turnover": float(sum(2 * t.notional for t in trades) / equity[0]) if len(equity) else 0.0,
        "fees_paid": float(fees_paid),
        "traded_notional": notional,
        "breakeven_cost_bps": breakeven_cost_bps(gross, notional),
        "gross_edge_per_trade_bps": float(np.mean(edges) * 1e4) if edges else float("nan"),
        **trade_statistics(trades),
    }
