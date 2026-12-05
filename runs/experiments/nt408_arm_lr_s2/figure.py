"""nt408_arm_lr_s2: the figure (SPEC "The material line"), in visualization/theme.py. Every number in a title or label is
read from results.json (D-074), never typed. Colours: control and window_sigma take two of the theme's non-horizon
series (D-014 keeps the horizon colours for horizons); the LR is the marker (1e-3 circle, 5e-4 diamond, 2.5e-4 square).

Row 1, per arm: the paired h1 CRPSS differences against LR 1e-3 at 5e-4 and 2.5e-4: dots per fold, the mean with its
95% t-interval (diamond and bar), the +0.005 minimum gain (dashed) and zero; the panel title gives the choice.
Row 2, per arm: the served epoch per fold at each LR, a line per fold.
Row 3, the material line: the default strategy's net Sharpe and P&L per block, at cost 0 and at 10 bps per side, mean
over the arm's complete folds with a 95% t-interval, per arm and LR, and buy-and-hold; x marks the random entry at the
same frequency.
Writes nt408_arm_lr_s2.png next to this file (and an interactive copy in logs/).
Run: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONPATH=<worktree>/src python figure.py [results.json] [out.png]
"""
import json
import sys
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from neural_trade.visualization import theme
from neural_trade.visualization.leaderboard_fig import write_png

HERE = Path(__file__).resolve().parent
RES_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results.json"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "nt408_arm_lr_s2.png"
RES = json.load(open(RES_PATH, encoding="utf-8"))
ARMS = ("control", "window_sigma")
LRS = ("1e-3", "5e-4", "2.5e-4")
COL = {"control": theme.OTHER_SERIES[0], "window_sigma": theme.OTHER_SERIES[3], "BH": theme.NEUTRAL}
SYM = {"1e-3": "circle", "5e-4": "diamond", "2.5e-4": "square"}


def main():
    th = RES["thresholds"]
    rules = RES["rules"]
    titles = []
    for a in ARMS:
        r = rules[a]
        titles.append(f"<b>{a}</b>: h1 CRPSS at LR - at 1e-3, {r['n']} folds. {r['outcome']}")
    for a in ARMS:
        titles.append(f"<b>{a}</b>: served epoch per fold")
    titles += ["<b>Net Sharpe</b>, cost 0", "<b>P&L per block</b>, cost 0, %",
               "<b>Net Sharpe</b>, 10 bps per side", "<b>P&L per block</b>, 10 bps per side, %"]
    specs = [[{"colspan": 6}, None, None, None, None, None, {"colspan": 6}, None, None, None, None, None],
             [{"colspan": 6}, None, None, None, None, None, {"colspan": 6}, None, None, None, None, None],
             [{"colspan": 3}, None, None, {"colspan": 3}, None, None, {"colspan": 3}, None, None,
              {"colspan": 3}, None, None]]
    fig = make_subplots(rows=3, cols=12, subplot_titles=titles, vertical_spacing=0.11, horizontal_spacing=0.04,
                        specs=specs)
    for i, a in enumerate(ARMS):
        c = 1 + 6 * i
        r = rules[a]
        xs = [0.0, th["delta"]]
        for lr in LRS[1:]:
            x = r.get(lr, {}).get("crpss")
            if x:
                xs += list(x["diffs"]) + [x["lo"], x["hi"]]
        xs = [v for v in xs if v == v]
        span = (max(xs) - min(xs)) or 0.01
        fig.update_xaxes(range=[min(xs) - 0.15 * span, max(xs) + 0.45 * span], row=1, col=c)
        for j, lr in enumerate(LRS[1:]):
            x = r.get(lr, {}).get("crpss")
            if not x:
                continue
            y = 1 - j
            fig.add_trace(go.Scatter(x=x["diffs"], y=[y + 0.16] * len(x["diffs"]), mode="markers",
                                     marker=dict(color=theme.rgba(COL[a], 0.6), size=7, symbol=SYM[lr]),
                                     showlegend=False,
                                     hovertemplate=f"{a} {lr}: fold difference %{{x:.4f}}<extra></extra>"), row=1, col=c)
            q = "qualifies" if r[lr]["qualifies"] else "does not qualify"
            fig.add_trace(go.Scatter(x=[x["mean"]], y=[y], mode="markers+text", showlegend=False,
                                     marker=dict(color=COL[a], size=13, symbol=SYM[lr]),
                                     error_x=dict(type="data", symmetric=False, array=[x["hi"] - x["mean"]],
                                                  arrayminus=[x["mean"] - x["lo"]], color=COL[a], thickness=2),
                                     text=[f"{x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}], {q}"],
                                     textposition="bottom center", textfont=dict(color=COL[a], size=11),
                                     hovertemplate=f"{a} {lr}: mean %{{x:.4f}}<extra></extra>"), row=1, col=c)
        fig.add_vline(x=0, line=dict(color=theme.NEUTRAL, width=1), row=1, col=c)
        fig.add_vline(x=th["delta"], line=dict(color=COL[a], dash="dash", width=1), row=1, col=c,
                      annotation_text=f"minimum gain +{th['delta']:.3f}", annotation_font_color=COL[a],
                      annotation_font_size=10)
        fig.update_yaxes(tickvals=[1, 0], ticktext=["LR 5e-4", "LR 2.5e-4"], range=[-0.6, 1.6], row=1, col=c)
        sec = RES["secondary"]
        folds = r["folds"]
        n_f = max(len(folds), 1)
        for k, f in enumerate(folds):
            jit = (k - (n_f - 1) / 2) * 0.05          # spread the folds so that equal paths stay visible
            ys = [sec[f"{a}@{lr}"]["served"]["per_fold"][k] for lr in LRS]
            fig.add_trace(go.Scatter(x=[p + jit for p in range(len(LRS))], y=ys, mode="lines+markers",
                                     showlegend=False, line=dict(color=theme.rgba(COL[a], 0.45), width=1),
                                     marker=dict(color=COL[a], size=8, symbol=[SYM[lr] for lr in LRS]),
                                     customdata=list(LRS),
                                     hovertemplate=(f"{a} fold {f}: served epoch %{{y}} at LR %{{customdata}}"
                                                    "<extra></extra>")),
                          row=2, col=c)
        meds = [sec[f"{a}@{lr}"]["served"]["median"] for lr in LRS]
        fig.add_trace(go.Scatter(x=[p + 0.22 for p in range(len(LRS))], y=meds, mode="markers+text",
                                 showlegend=False,
                                 marker=dict(color=theme.INK, size=10, symbol="line-ew-open", line=dict(width=3)),
                                 text=[f"median {m:g}" for m in meds], textposition="middle right",
                                 textfont=dict(color=theme.INK, size=10), hoverinfo="skip"), row=2, col=c)
        fig.update_yaxes(title_text="served epoch", rangemode="tozero", row=2, col=c)
        fig.update_xaxes(title_text="main LR (indicator LR 5 x main)", tickvals=list(range(len(LRS))),
                         ticktext=list(LRS), range=[-0.5, len(LRS) - 0.1], row=2, col=c)
    mat = RES.get("material") or {}
    who = [f"{a}@{lr}" for a in ARMS for lr in LRS]
    for cost, metric, c in ((0, "sharpe", 1), (0, "pnl_block", 4), (10, "sharpe", 7), (10, "pnl_block", 10)):
        k = 100.0 if metric == "pnl_block" else 1.0
        fmt = "{:+.2f}%" if metric == "pnl_block" else "{:+.2f}"
        for j, w in enumerate(who):
            s = mat.get(w, {}).get(f"{metric}_c{cost}")
            if not s:
                continue
            a, lr = w.split("@")
            fig.add_trace(go.Scatter(x=[j], y=[k * s["mean"]], mode="markers+text", showlegend=False,
                                     marker=dict(color=COL[a], size=11, symbol=SYM[lr]),
                                     error_y=dict(type="data", symmetric=False, array=[k * (s["hi"] - s["mean"])],
                                                  arrayminus=[k * (s["mean"] - s["lo"])], color=COL[a]),
                                     text=[fmt.format(k * s["mean"])], textposition="middle right",
                                     textfont=dict(size=9, color=COL[a]),
                                     hovertemplate=f"{w}: %{{y:.2f}}<extra></extra>"), row=3, col=c)
            rnd = mat.get(w, {}).get(f"random_{metric}_c{cost}")
            if rnd:
                fig.add_trace(go.Scatter(x=[j], y=[k * rnd["mean"]], mode="markers", showlegend=False,
                                         marker=dict(color=theme.MUTED, size=9, symbol="x-thin-open",
                                                     line=dict(width=2)),
                                         hovertemplate=f"random entry at {w}'s frequency: %{{y:.2f}}<extra></extra>"),
                              row=3, col=c)
        bh = mat.get("control@1e-3", {}).get(f"bh_{metric}_c{cost}")
        if bh:
            j = len(who)
            fig.add_trace(go.Scatter(x=[j], y=[k * bh["mean"]], mode="markers+text", showlegend=False,
                                     marker=dict(color=COL["BH"], size=11),
                                     error_y=dict(type="data", symmetric=False, array=[k * (bh["hi"] - bh["mean"])],
                                                  arrayminus=[k * (bh["mean"] - bh["lo"])], color=COL["BH"]),
                                     text=[fmt.format(k * bh["mean"])], textposition="middle right",
                                     textfont=dict(size=9, color=COL["BH"]),
                                     hovertemplate="buy-and-hold: %{y:.2f}<extra></extra>"), row=3, col=c)
        fig.add_hline(y=0, line=dict(color=theme.NEUTRAL, width=1), row=3, col=c)
        fig.update_xaxes(tickvals=list(range(len(who) + 1)), ticktext=who + ["buy-and-hold"], tickangle=-40,
                         range=[-0.5, len(who) + 0.9], row=3, col=c)
    ch = RES["chosen"]
    ec, en = RES["E_cv"], RES["E_naive"]
    pw = RES["stage3_power"]["at_E_cv"]["p_confirm"]
    fig.add_annotation(text=("Row 1: dots = folds; marker = mean with its 95% t-interval. Row 3: mean over the arm's "
                             "complete folds with its 95% t-interval; x = random entry at the same frequency."),
                       xref="paper", yref="paper", x=0.0, y=-0.115, showarrow=False,
                       font=dict(color=theme.MUTED, size=11), xanchor="left")
    theme.apply(fig, title=(f"nt408_arm_lr_s2: LR chosen: control {ch['control']['main_lr']}, window_sigma "
                            f"{ch['window_sigma']['main_lr']}. window_sigma - control at the chosen LRs: E_cv "
                            f"{ec['mean']:+.4f}, E_naive {en['mean']:+.4f}; a 5x3 stage 3 confirms with P {pw:.2f}"),
                height=1350)
    fig.update_layout(width=1700, showlegend=False, margin=dict(b=200))
    ok = write_png(fig, OUT)
    (HERE / "logs").mkdir(exist_ok=True)
    fig.write_html(str(HERE / "logs" / (OUT.stem + ".html")))
    print("wrote", OUT, ok)


if __name__ == "__main__":
    main()
