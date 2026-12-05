"""nt398_hour_holds_s1: the figure (README "Outputs"), in visualization/theme.py. Numbers in titles and labels are read
from results.json (D-074), never typed.

Row 1: equity of the four decided arms and buy-and-hold, the 14 OOS blocks chained in time order (A-10, B-10, ..., B-6,
A-5 .. A-2), log scale, at cost 0 and at 10 bps per side.
Row 2: E with its 95% day-bootstrap interval for every fixed-hold line at the 1-hour hold (left) and at the 4-hour hold
(right): the decided arms (coloured diamonds), the grid's other side lines, the linear side model and the always-long
controls, each with its ceiling (the edge with every side right, open circle), the 20 bps line of C1 and the 0 line.
Writes nt398_hour_holds_s1.png next to this file.
"""
import json

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import nt398_lib as L
from neural_trade.visualization import theme
from neural_trade.visualization.leaderboard_fig import write_png

RES = json.load(open(L.HERE / "results.json", encoding="utf-8"))
ORDER = ["A-10", "B-10", "A-9", "B-9", "A-8", "B-8", "A-7", "B-7", "A-6", "B-6", "A-5", "A-4", "A-3", "A-2"]
START = {b["block"]: b["oos_first"][5:10] for b in RES["blocks"]}
COLORS = {"MOM-1h": theme.SERIES[3], "MOMG-1h": theme.SERIES[6], "REV-1h": theme.SERIES[7], "MOM-4h": "#a58d6a"}
SYMBOL = {"MOM": "circle", "MOMG": "triangle-up", "REV": "triangle-down", "LIN": "square", "LONG": "x",
          "LONGG": "x", "LONGZ": "x"}
STEP = 30


def chained(series):
    xs, eq = [], []
    e0, day0 = 1.0, 0.0
    for b in ORDER:
        with np.load(L.SCRATCH / "blocks" / f"{b}.npz") as f:
            r = f[f"R|{series}"]
        e = e0 * np.cumprod(1.0 + r)
        idx = np.arange(STEP - 1, len(r), STEP)
        xs += [day0 + (idx + 1) / 1440.0, [np.nan]]
        eq += [e[idx], [np.nan]]
        e0, day0 = float(e[-1]), day0 + len(r) / 1440.0
    return np.concatenate(xs), np.concatenate(eq), day0


def forest_order(H):
    """Decided arms first, then the other side lines, LIN, the controls (top to bottom)."""
    rows = [g for g in RES["grid"] if g["H"] == H and "E" in g]
    rank = {"MOM": 1, "MOMG": 2, "REV": 3, "LIN": 4, "LONG": 5, "LONGG": 6, "LONGZ": 7}
    return sorted(rows, key=lambda g: (0 if g["decided"] else 1, rank[g["family"]], g["setting"]))


def main():
    a = RES["arms"]

    def sh(arm, c):
        return f"{a[arm][f'sharpe_{c}']['point']:+.1f}"

    bh = RES["references"]["BH1"]
    titles = [
        "<b>Equity at cost 0 (log)</b><br>net Sharpe: " + ", ".join(f"{x} {sh(x, 'c0')}" for x in L.DECIDED)
        + f"; buy-and-hold {bh['sharpe_c0']['point']:+.1f}",
        "<b>Equity at 10 bps per side (log)</b><br>net Sharpe: " + ", ".join(f"{x} {sh(x, 'c10')}" for x in L.DECIDED)
        + f"; buy-and-hold {bh['sharpe_c10']['point']:+.1f}",
        "<b>Hold 1 hour: gross edge per round trip E, bps</b><br>marker: E with its 95% day bootstrap; open circle: "
        "the ceiling; C1 needs E >= 20",
        "<b>Hold 4 hours: gross edge per round trip E, bps</b><br>marker: E with its 95% day bootstrap; open circle: "
        "the ceiling; C1 needs E >= 20"]
    fig = make_subplots(rows=2, cols=2, subplot_titles=titles, vertical_spacing=0.12, horizontal_spacing=0.16,
                        row_heights=[0.45, 0.55])
    for col, c in ((1, "c0"), (2, "c10")):
        for arm in L.DECIDED:
            x, e, total = chained(f"{arm}|{c}")
            fig.add_trace(go.Scatter(x=x, y=e, name=arm, legendgroup=arm, showlegend=col == 1,
                                     line=dict(color=COLORS[arm], width=2.0),
                                     hovertemplate=f"{arm}<br>day %{{x:.1f}}<br>equity %{{y:.4f}}<extra></extra>"),
                          row=1, col=col)
        x, e, total = chained(f"BH1|{c}")
        fig.add_trace(go.Scatter(x=x, y=e, name="buy-and-hold (exposure 1)", legendgroup="bh", showlegend=col == 1,
                                 line=dict(color=theme.NEUTRAL, width=1.4),
                                 hovertemplate="buy-and-hold<br>day %{x:.1f}<br>equity %{y:.4f}<extra></extra>"),
                      row=1, col=col)
        d = 0.0
        ax = "" if col == 1 else str(col)
        for b in ORDER:
            if d > 0:
                fig.add_vline(x=d, line=dict(color=theme.AXIS, width=1), row=1, col=col)
            fig.add_annotation(x=d + 0.3, xref=f"x{ax}", y=1.0, yref=f"y{ax} domain", text=f"{b}<br>{START[b]}",
                               showarrow=False, xanchor="left", yanchor="top", font=dict(size=9, color=theme.MUTED))
            d += 14851 / 1440.0
        fig.update_xaxes(range=[0, total], title_text="trading days, the 14 OOS blocks chained in time order (2026)",
                         row=1, col=col)
        fig.update_yaxes(type="log", title_text="equity (start 1)", row=1, col=col)
    for col, H in ((1, 60), (2, 240)):
        rows = forest_order(H)
        names = [g["name"] + (" *" if g["decided"] else "") for g in rows]
        for g, nm in zip(rows, names):
            E = g["E"]
            dec = g["decided"]
            color = COLORS.get(g["name"], theme.INK_2 if not g["family"].startswith("LONG") else theme.NEUTRAL)
            fig.add_trace(go.Scatter(
                x=[E["point"]], y=[nm], mode="markers+text", showlegend=False,
                marker=dict(color=color, size=12 if dec else 8, symbol="diamond" if dec else SYMBOL[g["family"]],
                            line=dict(color=theme.INK if dec else color, width=1)),
                text=[f"{E['point']:+.1f}"], textposition="top center", textfont=dict(size=10, color=theme.INK_2),
                error_x=dict(type="data", symmetric=False, array=[E["boot_hi"] - E["point"]],
                             arrayminus=[E["point"] - E["boot_lo"]], color=color, thickness=1.6 if dec else 1.0,
                             width=4),
                hovertemplate=(f"{g['name']} ({g['setting']}, H {H})<br>E %{{x:.2f}} bps<br>95% day bootstrap "
                               f"[{E['boot_lo']:.2f}, {E['boot_hi']:.2f}]<br>fold t [{E['fold_lo']:.2f}, "
                               f"{E['fold_hi']:.2f}]<br>trades/day {g['trades_per_day']:.2f}<br>long twin "
                               f"{g['long_twin']:+.2f}<extra></extra>")), row=2, col=col)
            fig.add_trace(go.Scatter(
                x=[g["ceiling"]], y=[nm], mode="markers+text", showlegend=False,
                marker=dict(color=theme.MUTED, size=8, symbol="circle-open", line=dict(width=1.2)),
                text=[f"{g['ceiling']:.0f}"], textposition="middle right", textfont=dict(size=9, color=theme.MUTED),
                hovertemplate=f"{g['name']}: ceiling %{{x:.1f}} bps (every side right)<extra></extra>"), row=2, col=col)
        fig.add_vline(x=20.0, line=dict(color=theme.WARNING, width=1.2), row=2, col=col)
        fig.add_vline(x=0.0, line=dict(color=theme.NEUTRAL, width=1.0), row=2, col=col)
        ax = str(2 + col)
        fig.add_annotation(x=20.0, xref=f"x{ax}", y=0.0, yref=f"y{ax} domain", text=" C1: 20", showarrow=False,
                           xanchor="left", yanchor="bottom", font=dict(size=10, color=theme.WARNING))
        fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(names)), row=2, col=col)
        fig.update_xaxes(title_text="bps per round trip (* decided; x = always-long control)", row=2, col=col)
    leads = RES["leads"] or "none"
    theme.apply(fig, title="nt398_hour_holds_s1: price-only side rules at holds of 1 and 4 hours (14 dev OOS blocks, "
                           "Binance BTC/USDT 1m)",
                subtitle=(f"Side: the sign of the trailing 4-hour (1-hour hold) or 24-hour (4-hour hold) return, "
                          f"everywhere (MOM), in HAR-predicted volatile hours (MOMG), or against the largest fifth of "
                          f"trailing moves (REV); exit after H bars. Pass rule {RES['pass_rule_commit']}; leads: {leads}."
                          f" Numbers from results.json."), height=1350)
    fig.update_layout(width=1600, legend=dict(orientation="h", yanchor="bottom", y=1.07, x=0.0, font=dict(size=11)),
                      margin=dict(t=185, l=150))
    out = L.HERE / "nt398_hour_holds_s1.png"
    print("png written:", write_png(fig, out), out)


if __name__ == "__main__":
    main()
