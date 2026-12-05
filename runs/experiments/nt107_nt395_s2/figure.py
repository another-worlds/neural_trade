"""nt107_nt395_s2: the figure (SPEC "The material line"), in visualization/theme.py. Every number in a title or label is
read from results.json (D-074), never typed.

Row 1, the pass table: for each primary (h1 CRPSS, h1 size Spearman, mean direction AUC) the per-fold paired
differences arm - control (dots) and their mean with its 95% t-interval (diamond and bar), with window_sigma's effect
(dashed), ratio_floor's non-inferiority margin (dotted) and the zero line; on direction, -0.005 is both
ratio_floor's margin and window_sigma's guard-rail.
Row 2, the material line: the default strategy's net Sharpe and P&L per block, at cost 0 and at 10 bps per side, mean
over the folds with a 95% t-interval, for the three arms and buy-and-hold; x marks each arm's random entry at the same
frequency (the mean of 100 seeds).
Writes nt107_nt395_s2.png next to this file (and an interactive copy in logs/).
Run: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONPATH=<worktree>/src python figure.py
"""
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from neural_trade.visualization import theme
from neural_trade.visualization.leaderboard_fig import write_png

HERE = Path(__file__).resolve().parent
RES = json.load(open(HERE / "results.json", encoding="utf-8"))
COL = {"control": theme.NEUTRAL, "window_sigma": theme.SERIES[0], "ratio_floor": theme.SERIES[3],
       "BH1": theme.SERIES[2]}
LABEL = {"window_sigma": "window_sigma", "ratio_floor": "ratio_floor", "control": "control",
         "BH1": "buy-and-hold"}
METRIC = {"crpss": "h1 CRPSS", "size": "h1 size Spearman", "dir": "direction AUC, mean h0-h2"}
WHO = ["control", "window_sigma", "ratio_floor", "BH1"]


def verdict_text():
    r = RES["rules"]
    ws = r["window_sigma"]
    passed = [m for m in ("crpss", "size") if ws.get(f"WS-{m}")]
    a = ("window_sigma passes on " + " and ".join(METRIC[m] for m in passed)) if ws["arm_pass"] \
        else "window_sigma does not pass"
    b = {"pass": "ratio_floor passes non-inferiority", "harm": "ratio_floor shows harm",
         "undecided": "ratio_floor is undecided", "incomplete": "ratio_floor is incomplete"}[r["ratio_floor"]["arm"]]
    return f"{a}; {b}"


def main():
    th = RES["thresholds"]
    n = RES["n_complete"]
    titles = [f"<b>{METRIC[m]}</b>: arm - control, {n} folds" for m in ("crpss", "size", "dir")]
    titles += ["<b>Net Sharpe</b>, cost 0", "<b>P&L per block</b>, cost 0, %",
               "<b>Net Sharpe</b>, 10 bps per side", "<b>P&L per block</b>, 10 bps per side, %"]
    specs = [[{"colspan": 4}, None, None, None, {"colspan": 4}, None, None, None, {"colspan": 4}, None, None, None],
             [{"colspan": 3}, None, None, {"colspan": 3}, None, None, {"colspan": 3}, None, None,
              {"colspan": 3}, None, None]]
    fig = make_subplots(rows=2, cols=12, subplot_titles=titles, vertical_spacing=0.2, horizontal_spacing=0.03,
                        specs=specs)
    pos = {"crpss": 1, "size": 5, "dir": 9}
    for m, c in pos.items():
        for i, arm in enumerate(("window_sigma", "ratio_floor")):
            x = RES["pairs"].get(arm, {}).get(m)
            if not x:
                continue
            y = 1 - i
            fig.add_trace(go.Scatter(x=x["diffs"], y=[y + 0.14] * len(x["diffs"]), mode="markers",
                                     marker=dict(color=theme.rgba(COL[arm], 0.6), size=7), showlegend=False,
                                     hovertemplate=f"{arm}: fold difference %{{x:.4f}}<extra></extra>"), row=1, col=c)
            fig.add_trace(go.Scatter(x=[x["mean"]], y=[y], mode="markers+text", showlegend=False,
                                     marker=dict(color=COL[arm], size=13, symbol="diamond"),
                                     error_x=dict(type="data", symmetric=False, array=[x["hi"] - x["mean"]],
                                                  arrayminus=[x["mean"] - x["lo"]], color=COL[arm], thickness=2),
                                     text=[f"{x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"],
                                     textposition="bottom center", textfont=dict(color=COL[arm], size=11),
                                     hovertemplate=f"{arm}: mean %{{x:.4f}}<extra></extra>"), row=1, col=c)
        fig.add_vline(x=0, line=dict(color=theme.NEUTRAL, width=1), row=1, col=c)
        if m in th["window_sigma_effects"]:
            e = th["window_sigma_effects"][m]
            fig.add_vline(x=e, line=dict(color=COL["window_sigma"], dash="dash", width=1), row=1, col=c,
                          annotation_text=f"window_sigma effect +{e:.3f}", annotation_font_color=COL["window_sigma"],
                          annotation_font_size=10)
        if m in th["ratio_floor_margins"]:
            e = th["ratio_floor_margins"][m]
            txt = f"ratio_floor margin -{e:.3f}"
            if m == "dir":
                txt += f"; window_sigma guard {th['window_sigma_guard']:+.3f}"
            fig.add_vline(x=-e, line=dict(color=COL["ratio_floor"], dash="dot", width=1.5), row=1, col=c,
                          annotation_text=txt, annotation_position="bottom right",
                          annotation_font_color=COL["ratio_floor"], annotation_font_size=10)
        fig.update_yaxes(tickvals=[1, 0], ticktext=["window_sigma", "ratio_floor"], range=[-0.6, 1.6], row=1, col=c)

    mat = RES.get("material") or {}
    panels = [(0, "sharpe", 1), (0, "pnl", 4), (10, "sharpe", 7), (10, "pnl", 10)]
    for cost, metric, c in panels:
        key = f"sharpe_c{cost}" if metric == "sharpe" else f"pnl_block_c{cost}"
        mid = "point" if metric == "sharpe" else "mean"
        k = 100.0 if metric == "pnl" else 1.0
        fmt = "{:+.2f}%" if metric == "pnl" else "{:+.2f}"
        for j, w in enumerate(WHO):
            s = mat.get(w, {}).get(key)
            if not s:
                continue
            fig.add_trace(go.Scatter(x=[j], y=[k * s[mid]], mode="markers+text", showlegend=False,
                                     marker=dict(color=COL[w], size=11),
                                     error_y=dict(type="data", symmetric=False, array=[k * (s["hi"] - s[mid])],
                                                  arrayminus=[k * (s[mid] - s["lo"])], color=COL[w]),
                                     text=[fmt.format(k * s[mid])], textposition="middle right",
                                     textfont=dict(size=10, color=COL[w]),
                                     hovertemplate=f"{LABEL[w]}: %{{y:.2f}}<extra></extra>"), row=2, col=c)
            r = mat.get(f"random_{w}", {}).get(key)
            if r:
                fig.add_trace(go.Scatter(x=[j], y=[k * r[mid]], mode="markers", showlegend=False,
                                         marker=dict(color=theme.MUTED, size=10, symbol="x-thin-open",
                                                     line=dict(width=2)),
                                         hovertemplate=f"random entry at {LABEL[w]}'s frequency: %{{y:.2f}}"
                                                       "<extra></extra>"), row=2, col=c)
        fig.add_hline(y=0, line=dict(color=theme.NEUTRAL, width=1), row=2, col=c)
        fig.update_xaxes(tickvals=list(range(len(WHO))), ticktext=[LABEL[w] for w in WHO], range=[-0.5, 3.9],
                         tickangle=-30, row=2, col=c)
    fig.add_annotation(text="Row 1: dots = folds; diamond = mean with its 95% t-interval. Row 2: mean over the folds "
                            "with its 95% t-interval; x = random entry at the arm's own trade frequency.",
                       xref="paper", yref="paper", x=0.0, y=-0.13, showarrow=False,
                       font=dict(color=theme.MUTED, size=11), xanchor="left")
    theme.apply(fig, title=f"nt107_nt395_s2: funnel stage 2 on {n} Binance folds, seed 0. Card verdict: "
                           f"{RES['card_verdict']} ({verdict_text()})", height=950)
    fig.update_layout(width=1600, showlegend=False, margin=dict(b=120))
    out = HERE / "nt107_nt395_s2.png"
    ok = write_png(fig, out)
    (HERE / "logs").mkdir(exist_ok=True)
    fig.write_html(str(HERE / "logs" / "nt107_nt395_s2.html"))
    print("wrote", out, ok)


if __name__ == "__main__":
    main()
