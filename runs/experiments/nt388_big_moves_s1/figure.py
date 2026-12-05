"""nt388_big_moves_s1: the figure (README "Outputs"): equity at both costs and the distribution of the edge per trade,
in visualization/theme.py. Numbers in titles and labels are read from results.json (D-074), never typed.

Row 1: equity of the six arms and buy-and-hold, the 14 OOS blocks chained in time order (A-10, B-10, ..., B-6, A-5 ..
A-2; set B blocks are 3-seed means), log scale, at cost 0 and at 10 bps per side.
Row 2, left: the gross edge per trade (bps) of each arm: a box of its trades, the pooled edge E with its 95% day
bootstrap interval, the 20 bps line of C1 and the 0 line. Right: E by the gate's share q (H = 15) with the same
interval, beside the oracle ceiling of H-LONG's trades (the edge with every side right).
Writes nt388_big_moves_s1.png next to this file.
"""
import json

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import nt388_lib as L
from neural_trade.visualization import theme
from neural_trade.visualization.leaderboard_fig import write_png

RES = json.load(open(L.HERE / "results.json", encoding="utf-8"))
ORDER = ["A-10", "B-10", "A-9", "B-9", "A-8", "B-8", "A-7", "B-7", "A-6", "B-6", "A-5", "A-4", "A-3", "A-2"]
SEEDS = {b: ([0] if b.startswith("A") else [0, 1, 2]) for b in ORDER}
START = {"A-10": "01-07", "B-10": "01-17", "A-9": "02-07", "B-9": "02-17", "A-8": "03-10", "B-8": "03-20",
         "A-7": "04-10", "B-7": "04-20", "A-6": "05-11", "B-6": "05-21", "A-5": "06-11", "A-4": "07-12",
         "A-3": "08-12", "A-2": "09-12"}
PRIMARY = L.tag(L.Q_PRIMARY, L.H_PRIMARY)
COLORS = {"H-LONG": "#a58d6a", "H-NET": theme.SERIES[6], "H-REV": theme.SERIES[3], "H-BRK": theme.SERIES[4],
          "N-NET": theme.SERIES[7], "R-REV": "#c3c2b7"}
STEP = 30


def chained(series):
    xs, eq = [], []
    e0, day0 = 1.0, 0.0
    for b in ORDER:
        files = [np.load(L.SCRATCH / "cells" / f"{b}_s{s}.npz") for s in SEEDS[b]]
        r = np.mean([f[f"R|{series}"] for f in files], 0)
        for f in files:
            f.close()
        e = e0 * np.cumprod(1.0 + r)
        idx = np.arange(STEP - 1, len(r), STEP)
        xs += [day0 + (idx + 1) / 1440.0, [np.nan]]
        eq += [e[idx], [np.nan]]
        e0, day0 = float(e[-1]), day0 + len(r) / 1440.0
    return np.concatenate(xs), np.concatenate(eq), day0


def trades_e(arm, tg):
    out = []
    for b in ORDER:
        for s in SEEDS[b]:
            with np.load(L.SCRATCH / "cells" / f"{b}_s{s}.npz") as f:
                t = f[f"T|{arm}|{tg}"]
                if len(t):
                    out.append(1e4 * t[:, 3])
    return np.concatenate(out) if out else np.zeros(0)


def dec(id_):
    return next(r for r in RES["decided"] if r["id"] == id_)


def main():
    a = RES["arms"]

    def sh(arm, c):
        return f"{a[arm][f'sharpe_{c}']['point']:+.1f}"

    bh = RES["references"]["BH1"]
    titles = [
        "<b>Equity at cost 0 (log)</b><br>net Sharpe: " + ", ".join(f"{x} {sh(x, 'c0')}" for x in L.ARMS)
        + f"; buy-and-hold {bh['sharpe_c0']['point']:+.1f}",
        "<b>Equity at 10 bps per side (log)</b><br>net Sharpe: " + ", ".join(f"{x} {sh(x, 'c10')}" for x in L.ARMS)
        + f"; buy-and-hold {bh['sharpe_c10']['point']:+.1f}",
        "<b>Gross edge per trade, bps (q = 5%, H = 15)</b><br>box: the arm's trades; marker: E with its 95% day "
        "bootstrap; C1 needs E >= 20",
        "<b>E by the gate's share q (H = 15), bps</b><br>with the oracle ceiling of H-LONG's trades (every side right)"]
    fig = make_subplots(rows=2, cols=2, subplot_titles=titles, vertical_spacing=0.13, horizontal_spacing=0.08,
                        row_heights=[0.55, 0.45])
    for col, c in ((1, "c0"), (2, "c10")):
        for arm in L.ARMS:
            x, e, total = chained(f"{arm}|{PRIMARY}|{c}")
            fig.add_trace(go.Scatter(x=x, y=e, name=arm, legendgroup=arm, showlegend=col == 1,
                                     line=dict(color=COLORS[arm], width=2.0),
                                     hovertemplate=f"{arm}<br>day %{{x:.1f}}<br>equity %{{y:.4f}}<extra></extra>"),
                          row=1, col=col)
        x, e, total = chained(f"BH1|ref|{c}")
        fig.add_trace(go.Scatter(x=x, y=e, name="buy-and-hold (exposure 1)", legendgroup="bh", showlegend=col == 1,
                                 line=dict(color=theme.NEUTRAL, width=1.4),
                                 hovertemplate="buy-and-hold<br>day %{x:.1f}<br>equity %{y:.4f}<extra></extra>"),
                      row=1, col=col)
        d = 0.0
        for b in ORDER:
            if d > 0:
                fig.add_vline(x=d, line=dict(color=theme.AXIS, width=1), row=1, col=col)
            ax = "" if col == 1 else str(col)                  # plotly names the first axes x / y, not x1 / y1
            fig.add_annotation(x=d + 0.3, xref=f"x{ax}", y=1.0, yref=f"y{ax} domain", text=f"{b}<br>{START[b]}",
                               showarrow=False, xanchor="left", yanchor="top", font=dict(size=9, color=theme.MUTED))
            d += 14851 / 1440.0
        fig.update_xaxes(range=[0, total], title_text="trading days, the 14 OOS blocks chained in time order (2026)",
                         row=1, col=col)
        fig.update_yaxes(type="log", title_text="equity (start 1)", row=1, col=col)
    # row 2 left: the edge distribution
    for arm in L.ARMS:
        ev = trades_e(arm, PRIMARY)
        E = dec(f"C1.{arm}")
        fig.add_trace(go.Box(y=ev, x=[arm] * len(ev), name=arm, legendgroup=arm, showlegend=False, boxpoints=False,
                             marker_color=COLORS[arm], line=dict(color=COLORS[arm], width=1.4),
                             fillcolor=theme.rgba(COLORS[arm], 0.18),
                             hovertemplate=f"{arm}<br>trade edge %{{y:.1f}} bps<extra></extra>"), row=2, col=1)
        fig.add_trace(go.Scatter(x=[arm], y=[E["point"]], mode="markers+text", showlegend=False,
                                 marker=dict(color=theme.INK, size=9, symbol="diamond",
                                             line=dict(color=COLORS[arm], width=2)),
                                 text=[f"E {E['point']:+.1f}"], textposition="middle right",
                                 textfont=dict(color=theme.INK_2, size=11),
                                 error_y=dict(type="data", symmetric=False, array=[E["boot_hi"] - E["point"]],
                                              arrayminus=[E["point"] - E["boot_lo"]], color=theme.INK, thickness=1.5,
                                              width=6),
                                 hovertemplate=(f"{arm}: E %{{y:.2f}} bps<br>95% day bootstrap [{E['boot_lo']:.2f}, "
                                                f"{E['boot_hi']:.2f}]<br>{E['verdict']}<extra></extra>")),
                      row=2, col=1)
    fig.add_hline(y=20.0, line=dict(color=theme.WARNING, width=1.2), row=2, col=1)
    fig.add_hline(y=0.0, line=dict(color=theme.NEUTRAL, width=1.0), row=2, col=1)
    # the label sits in the gap between the first two boxes (category positions 0 and 1)
    fig.add_annotation(x=0.5, xref="x3", y=20.0, yref="y3", text="C1: 20", showarrow=False, yanchor="bottom",
                       font=dict(size=10, color=theme.WARNING))
    fig.update_yaxes(title_text="gross edge per trade, bps (whiskers cut at +-120)", range=[-120, 120], row=2, col=1)
    # row 2 right: E by q at H = 15
    qs = [q for q in L.QS]
    xq = [100 * q for q in qs]
    def grid_row(arm, q):
        return next(g for g in RES["grid"] if g["arm"] == arm and g["setting"] == L.tag(q, 15))

    for arm in L.ARMS:
        ok = [(100 * q, grid_row(arm, q)) for q in qs if "E" in grid_row(arm, q)]
        hover = (f"{arm}<br>q %{{x:.0f}}%<br>E %{{y:.2f}} bps<br>trades/day %{{customdata[0]:.2f}}<br>"
                 f"ceiling %{{customdata[1]:.1f}} bps<extra></extra>")
        fig.add_trace(go.Scatter(x=[x for x, _ in ok], y=[r["E"]["point"] for _, r in ok],
                                 mode="lines+markers", name=arm, legendgroup=arm, showlegend=False,
                                 line=dict(color=COLORS[arm], width=1.8), marker=dict(size=7),
                                 error_y=dict(type="data", symmetric=False,
                                              array=[r["E"]["boot_hi"] - r["E"]["point"] for _, r in ok],
                                              arrayminus=[r["E"]["point"] - r["E"]["boot_lo"] for _, r in ok],
                                              color=COLORS[arm], thickness=1, width=3),
                                 customdata=[[r["trades_per_day"], r["ceiling"]] for _, r in ok],
                                 hovertemplate=hover), row=2, col=2)
    ceil = [grid_row("H-LONG", q)["ceiling"] for q in qs]
    fig.add_trace(go.Scatter(x=xq, y=ceil, mode="lines+markers+text", name="oracle ceiling (H-LONG's trades)",
                             line=dict(color=theme.INK_2, width=1.2), marker=dict(size=6, symbol="circle-open"),
                             text=[f"{v:.0f}" for v in ceil], textposition="top center",
                             textfont=dict(color=theme.INK_2, size=10),
                             hovertemplate="ceiling %{y:.1f} bps at q %{x:.0f}%<extra></extra>"), row=2, col=2)
    fig.add_hline(y=20.0, line=dict(color=theme.WARNING, width=1.2), row=2, col=2)
    fig.add_hline(y=0.0, line=dict(color=theme.NEUTRAL, width=1.0), row=2, col=2)
    fig.add_annotation(x=0.0, xref="x4 domain", y=20.0, yref="y4", text="C1: 20 bps", showarrow=False, xanchor="left",
                       yanchor="bottom", font=dict(size=10, color=theme.WARNING))
    fig.update_xaxes(type="log", tickvals=xq, ticktext=[f"{v:g}%" for v in xq], autorange="reversed",
                     title_text="gate share q on the calibration block (fewer, larger predicted moves to the right)",
                     row=2, col=2)
    fig.update_yaxes(title_text="E, bps per round trip", row=2, col=2)
    leads = RES["leads"] or "none"
    theme.apply(fig, title="nt388_big_moves_s1: fewer trades, on large predicted moves (14 dev OOS blocks, Binance "
                           "BTC/USDT 1m, default network)",
                subtitle=(f"Gate: top q of a large-move score on the calibration block (HAR logistic, the network's "
                          f"sigma, or trailing RV); side: always long, the network's P(up), against the last 15 bars, "
                          f"or a 1-sigma breakout; exit after 15 bars. Pass rule {RES['pass_rule_commit']}; leads: "
                          f"{leads}. Numbers from results.json."), height=1250)
    fig.update_layout(width=1600, legend=dict(orientation="h", yanchor="bottom", y=1.075, x=0.0, font=dict(size=11)),
                      margin=dict(t=185), boxmode="overlay", boxgap=0.45)
    out = L.HERE / "nt388_big_moves_s1.png"
    print("png written:", write_png(fig, out), out)


if __name__ == "__main__":
    main()
