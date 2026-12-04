"""vol_sizing_s1: the figure (README "Outputs"): equity and drawdown of the arms at both costs, in theme.py.

Blocks are chained in time order (A-10, B-10, A-9, B-9, ..., A-6, B-6, A-5 .. A-2); the x axis counts trading days
over the chained active bars; equity compounds across blocks (log scale); drawdown is measured within each block,
as the metric in tables.txt. Writes vol_sizing_s1.png next to this file.
"""
import json
import os
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from neural_trade.visualization import theme
from neural_trade.visualization.leaderboard_fig import write_png

HERE = Path(__file__).resolve().parent
SCRATCH = Path(os.environ.get("VS1_SCRATCH", "C:/Users/Step/AppData/Local/Temp/claude/4114ecd83f67b572/"
                                             "574071de-1b33-4e29-8c38-362b67f1e890/scratchpad"))
Z = np.load(SCRATCH / "vs1_arrays.npz")
ORDER = ["A-10", "B-10", "A-9", "B-9", "A-8", "B-8", "A-7", "B-7", "A-6", "B-6", "A-5", "A-4", "A-3", "A-2"]
SEEDS = {b: ([0] if b.startswith("A") else [0, 1, 2]) for b in ORDER}
START = {"A-10": "01-07", "B-10": "01-17", "A-9": "02-07", "B-9": "02-17", "A-8": "03-10", "B-8": "03-20",
         "A-7": "04-10", "B-7": "04-20", "A-6": "05-11", "B-6": "05-21", "A-5": "06-11", "A-4": "07-12",
         "A-3": "08-12", "A-2": "09-12"}
STEP = 30                     # plot every 30th bar (half-hourly); drawdown keeps each chunk's deepest point
C_NET, C_HAR, C_EWMA = theme.SERIES[6], theme.SERIES[3], "#a58d6a"
C_BH, C_DEF = theme.NEUTRAL, "#c3c2b7"
P1 = [("VT-net", "VT, network sigma", C_NET, 2.2), ("VT-HAR", "VT, HAR sigma", C_HAR, 2.2),
      ("VT-EWMA", "VT, EWMA sigma", C_EWMA, 1.6), ("BHm-HAR", "buy-and-hold at VT-HAR's mean exposure", C_BH, 1.6)]
P2 = [("CQ-net", "CQ sized by network sigma", C_NET, 2.2), ("CQ-HAR", "CQ sized by HAR sigma", C_HAR, 2.2),
      ("CQm-HAR", "CQ, constant size = CQ-HAR's mean", theme.SERIES[4], 1.6),
      ("BH", "buy-and-hold (exposure 1)", C_DEF, 1.4)]
RES = json.load(open(HERE / "results.json", encoding="utf-8"))


def arm(part, name, cost, band=0.10):
    for a in RES["arms"]:
        if a["part"] == part and a["arm"] == name and a["cost_bps"] == cost and (part == 2 or abs(a["band"] - band) < 1e-9):
            return a
    raise KeyError((part, name, cost, band))


def dec(id_):
    return next(r for r in RES["decided"] if r["id"] == id_)


def sh(part, name, cost):
    return f"{arm(part, name, cost)['sharpe']['point']:+.2f}"


def dd(part, name, cost):
    return f"{100 * arm(part, name, cost)['maxdd_mean']:.1f}%"


def titles():
    """Subplot titles carrying the key numbers, read from results.json (D-074: never typed by hand)."""
    def cst(c):
        return "cost 0" if c == 0 else "10 bps per side"

    re = {s: dec(f"H1.{s}.RE")["point"] for s in ("net", "HAR", "EWMA")}
    t = {}
    for col, c in ((0, 0), (1, 10)):
        t[(0, col)] = (f"<b>Part 1, volatility targeting, {cst(c)}: equity (log)</b><br>net Sharpe: VT net "
                       f"{sh(1, 'VT-net', c)}, HAR {sh(1, 'VT-HAR', c)}, EWMA {sh(1, 'VT-EWMA', c)}; buy-and-hold "
                       f"{sh(1, 'BHm-HAR', c)}")
        extra = (f"risk per unit exposure -{100 * re['net']:.0f}% / -{100 * re['HAR']:.0f}% / -{100 * re['EWMA']:.0f}%"
                 if c == 0 else f"VT-HAR trades {arm(1, 'VT-HAR', c)['turnover_per_day']:.1f}x equity per day")
        t[(1, col)] = (f"<b>Part 1, {cst(c)}: drawdown within each block</b><br>mean max: VT net {dd(1, 'VT-net', c)}, "
                       f"HAR {dd(1, 'VT-HAR', c)}, B&H {dd(1, 'BHm-HAR', c)}; {extra}")
        t[(2, col)] = (f"<b>Part 2, calibrated_quantile, {cst(c)}: equity (log)</b><br>net Sharpe: sized by net "
                       f"{sh(2, 'CQ-net', c)}, by HAR {sh(2, 'CQ-HAR', c)}, constant {sh(2, 'CQm-HAR', c)}; "
                       f"buy-and-hold {sh(2, 'BH', c)}")
        t[(3, col)] = (f"<b>Part 2, {cst(c)}: drawdown within each block</b><br>mean max: sized by net "
                       f"{dd(2, 'CQ-net', c)}, by HAR {dd(2, 'CQ-HAR', c)}, constant {dd(2, 'CQm-HAR', c)}; "
                       f"{arm(2, 'CQ-1', c)['trades_per_day']:.0f} trades per day")
    return [t[(r, c)] for r in range(4) for c in range(2)]


def chained(key):
    """(x days, equity, within-block drawdown) of the seed-averaged per-bar returns chained in time order."""
    xs, eq, dd = [], [], []
    e0, day0 = 1.0, 0.0
    for b in ORDER:
        r = np.mean([Z[f"{b}|s{s}|{key}"] for s in SEEDS[b]], 0)
        e = e0 * np.cumprod(1.0 + r)
        peak = np.maximum.accumulate(np.concatenate([[e0], e]))[1:]
        d = (peak - e) / peak
        n = len(r)
        idx = np.arange(STEP - 1, n, STEP)
        dmax = np.array([d[max(0, i - STEP + 1): i + 1].max() for i in idx])
        xs.append(day0 + (idx + 1) / 1440.0)
        eq.append(e[idx])
        dd.append(dmax)
        xs.append([np.nan]), eq.append([np.nan]), dd.append([np.nan])     # a gap between blocks
        e0, day0 = float(e[-1]), day0 + n / 1440.0
    return np.concatenate(xs), np.concatenate(eq), np.concatenate(dd)


def block_edges(n_bars):
    edges, d = [], 0.0
    for b in ORDER:
        edges.append((d, b))
        d += n_bars / 1440.0
    return edges, d


def main():
    fig = make_subplots(rows=4, cols=2, subplot_titles=titles(), vertical_spacing=0.075, horizontal_spacing=0.07)
    for col, cost in ((1, "c0"), (2, "c10")):
        for row0, arms, fmt, n_bars in ((1, P1, "{a}|b10_{c}|net", 14610), (3, P2, "{a}|{c}|net", 14851)):
            for a, label, color, w in arms:
                x, e, d = chained(fmt.format(a=a, c=cost))
                show = col == 1
                fig.add_trace(go.Scatter(x=x, y=e, name=label, legendgroup=label, showlegend=show and row0 == 1 or
                                         (show and row0 == 3), line=dict(color=color, width=w),
                                         hovertemplate=f"{label}<br>day %{{x:.1f}}<br>equity %{{y:.4f}}<extra></extra>"),
                              row=row0, col=col)
                fig.add_trace(go.Scatter(x=x, y=-100 * d, name=label, legendgroup=label, showlegend=False,
                                         line=dict(color=color, width=w * 0.8),
                                         hovertemplate=f"{label}<br>day %{{x:.1f}}<br>drawdown %{{y:.2f}}%<extra></extra>"),
                              row=row0 + 1, col=col)
            edges, total = block_edges(n_bars)
            for r in (row0, row0 + 1):
                for d0, _b in edges[1:]:
                    fig.add_vline(x=d0, line=dict(color=theme.GRID, width=1, dash="dot"), row=r, col=col)
                fig.update_xaxes(range=[0, total], row=r, col=col)
            for d0, b in edges:
                fig.add_annotation(x=d0 + 0.3, y=1.0, xref=f"x{2 * (row0 - 1) + col}" if (row0, col) != (1, 1) else "x",
                                   yref=f"y{2 * (row0 - 1) + col} domain" if (row0, col) != (1, 1) else "y domain",
                                   text=f"{b}<br>{START[b]}", showarrow=False, xanchor="left", yanchor="top",
                                   font=dict(size=9, color=theme.MUTED))
            fig.update_yaxes(type="log", title_text="equity (start 1)", row=row0, col=col)
            fig.update_yaxes(title_text="drawdown, %", row=row0 + 1, col=col)
    for r in range(1, 5):
        for col in (1, 2):
            fig.update_xaxes(title_text="trading days, the 14 OOS blocks chained in time order (2026)" if r in (2, 4)
                             else None, row=r, col=col)
    theme.apply(fig, title="vol_sizing_s1: sizing by predicted volatility, 14 dev OOS blocks (Binance BTC/USDT 1m, "
                           "default network)",
                subtitle="Part 1: VT exposure min(1, sigma*/sigma_hat), sigma* = the calibration median, decided every 60 "
                         "bars, band 0.10, against buy-and-hold at the same mean exposure.<br>Part 2: the default "
                         "strategy with size min(1, sigma*/sigma_hat) against its own trades at a constant size. Set B "
                         "blocks are 3-seed means. Pass rule c346b583; numbers from results.json.", height=1750)
    fig.update_layout(width=1600, legend=dict(orientation="h", yanchor="bottom", y=1.035, x=0.0, font=dict(size=11)),
                      margin=dict(t=175))
    out = HERE / "vol_sizing_s1.png"
    ok = write_png(fig, out)
    print("png written:", ok, out)


if __name__ == "__main__":
    main()
