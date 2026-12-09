"""nt417_overfit_s2: the figure (SPEC "The material line"), in visualization/theme.py. Written while the cells ran, before
any result was read. Every number in a title or label is read from results.json (D-074), never typed. Colours: the arms
take three of the theme's non-horizon series (D-014 keeps the horizon colours for horizons); control is neutral.

Row 1, per arm: d = crpss_c(arm) - crpss_c(control) per fold (dots), its mean with the 95% t-interval (marker and bar),
the +0.010 minimum effect (dashed) and zero; the panel title gives the outcome.
Row 2, per arm: the served point per fold as training steps (served epoch x steps per epoch), control then the arm, a
line per fold; hover gives the epochs.
Row 3, the material line: the default strategy's net Sharpe and P&L per block at cost 0 and at 10 bps per side, mean over
each arm's complete folds with a 95% t-interval, for the arm and for control on the same folds, and buy-and-hold on
them; x marks the random entry at the same frequency.
Writes nt417_overfit_s2.png next to this file (and an interactive copy in logs/). The PNG is taken by headless Edge
as in leaderboard_fig.write_png, but render_png waits for the file (see its docstring).
Run: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONPATH=<worktree>/src python figure.py [results.json] [out.png]
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from neural_trade.visualization import theme

HERE = Path(__file__).resolve().parent
RES_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results.json"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "nt417_overfit_s2.png"
RES = json.load(open(RES_PATH, encoding="utf-8"))
_DL = HERE / "driver_log.txt"
DRIVER_LOG = _DL.read_text(encoding="utf-8").splitlines() if _DL.exists() else []
ARMS = ("train90", "compact", "train60")
COL = {"train90": theme.OTHER_SERIES[0], "compact": theme.OTHER_SERIES[3], "train60": theme.OTHER_SERIES[1],
       "control": theme.NEUTRAL, "BH": theme.INK_2}
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def render_png(fig, png, *, tries=3, wait_s=90):
    """Screenshot ``fig`` to ``png`` with headless Edge, with write_png's arguments, and wait for the file. On this
    machine (tested 2026-12-09) the msedge.exe launcher returns in about 0.05 s and the headless browser writes the PNG
    about 1-2 s later, so write_png's check right after the call finds no file, and it then deletes the HTML and the
    profile under the running browser: it returned False on every call. A finding for the lead (src/ is not this
    study's to edit). True when the PNG exists and its size is stable over 1 s."""
    png = Path(png).resolve()
    width, height = int(fig.layout.width), int(fig.layout.height)
    tmp = Path(tempfile.mkdtemp(prefix="nt417_fig_"))
    html = tmp / "fig.html"
    fig.write_html(str(html), include_plotlyjs=True, full_html=True, default_width=f"{width}px",
                   config={"displayModeBar": False})
    try:
        for _ in range(tries):
            png.unlink(missing_ok=True)
            profile = Path(tempfile.mkdtemp(prefix="edge_profile_", dir=tmp))
            subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                            "--no-default-browser-check", "--disable-extensions", f"--user-data-dir={profile}",
                            f"--window-size={width + 20},{height + 20}", "--virtual-time-budget=8000",
                            f"--screenshot={png}", html.as_uri()], capture_output=True, timeout=120)
            t0, last = time.time(), -1
            while time.time() - t0 < wait_s:
                size = png.stat().st_size if png.is_file() else 0
                if size > 0 and size == last:
                    return True
                last = size
                time.sleep(1.0)
        return False
    finally:
        time.sleep(3)
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    th = RES["thresholds"]
    rules = RES["rules"]
    sec = RES["secondary"]
    titles = []
    for a in ARMS:
        r = rules[a]
        titles.append(f"<b>{a}</b>: d = crpss_c(arm) - crpss_c(control), {r['n']} folds. {r['label']}")
    for a in ARMS:
        titles.append(f"<b>{a}</b>: served point, training steps")
    titles += ["<b>Net Sharpe</b>, cost 0", "<b>P&L per block</b>, cost 0, %",
               "<b>Net Sharpe</b>, 10 bps per side", "<b>P&L per block</b>, 10 bps per side, %"]
    specs = [[{"colspan": 4}, None, None, None, {"colspan": 4}, None, None, None, {"colspan": 4}, None, None, None],
             [{"colspan": 4}, None, None, None, {"colspan": 4}, None, None, None, {"colspan": 4}, None, None, None],
             [{"colspan": 3}, None, None, {"colspan": 3}, None, None, {"colspan": 3}, None, None,
              {"colspan": 3}, None, None]]
    fig = make_subplots(rows=3, cols=12, subplot_titles=titles, vertical_spacing=0.12, horizontal_spacing=0.05,
                        specs=specs)
    for i, a in enumerate(ARMS):
        c = 1 + 4 * i
        r = rules[a]
        x = r.get("d")
        if not x:
            # An empty subplot draws no plot area, so the note is placed in paper coordinates at the panel's centre.
            # Its text is the driver log's own line for this arm (the tail rule for train60), never typed here.
            why = [ln.split(" ", 1)[1] for ln in DRIVER_LOG if ln.split(" ", 1)[-1].startswith("tail:")]
            note = f"{a}: {r['label']}" + (f"<br>driver: {why[-1]}" if why and a == "train60" else "")
            for row in (1, 2):
                sp = fig.get_subplot(row, c)
                fig.add_annotation(text=note, xref="paper", yref="paper", x=sum(sp.xaxis.domain) / 2,
                                   y=sum(sp.yaxis.domain) / 2, showarrow=False,
                                   font=dict(color=theme.INK_2, size=11))
            continue
        xs = [0.0, th["delta"]] + list(x["diffs"]) + [x["lo"], x["hi"]]
        xs = [v for v in xs if v == v]
        span = (max(xs) - min(xs)) or 0.01
        fig.update_xaxes(range=[min(xs) - 0.15 * span, max(xs) + 0.25 * span], row=1, col=c)
        fig.add_trace(go.Scatter(x=x["diffs"], y=[0.25] * len(x["diffs"]), mode="markers", showlegend=False,
                                 marker=dict(color=theme.rgba(COL[a], 0.6), size=8),
                                 customdata=[str(f) for f in r["folds"]],
                                 hovertemplate=f"{a} fold %{{customdata}}: d %{{x:.4f}}<extra></extra>"), row=1, col=c)
        fig.add_trace(go.Scatter(x=[x["mean"]], y=[0], mode="markers+text", showlegend=False,
                                 marker=dict(color=COL[a], size=13, symbol="diamond"),
                                 error_x=dict(type="data", symmetric=False, array=[x["hi"] - x["mean"]],
                                              arrayminus=[x["mean"] - x["lo"]], color=COL[a], thickness=2),
                                 text=[f"{x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}], {x['pos']}/{x['n']} > 0"],
                                 textposition="bottom center", textfont=dict(color=COL[a], size=11),
                                 hovertemplate=f"{a}: mean d %{{x:.4f}}<extra></extra>"), row=1, col=c)
        fig.add_vline(x=0, line=dict(color=theme.NEUTRAL, width=1), row=1, col=c)
        fig.add_vline(x=th["delta"], line=dict(color=COL[a], dash="dash", width=1), row=1, col=c,
                      annotation_text=f"minimum effect +{th['delta']:.3f}", annotation_font_color=COL[a],
                      annotation_font_size=10)
        fig.update_yaxes(showticklabels=False, range=[-0.7, 0.7], row=1, col=c)
        fig.update_xaxes(title_text="h1 CRPSS on control's 30-day yardstick, arm - control", row=1, col=c)
        s_arm, s_ctl = sec.get(f"{a}@{a}_folds"), sec.get(f"control@{a}_folds")
        if s_arm and s_ctl:
            spe = {w: ", ".join(str(x) for x in RES["checks"]["steps_per_epoch_measured"][w]) for w in ("control", a)}
            # folds with the same (control, arm) served steps are drawn once, the line width and the label
            # giving how many folds share it
            pairs = {}
            for k, f in enumerate(r["folds"]):
                key = (s_ctl["served_steps"]["per_fold"][k], s_arm["served_steps"]["per_fold"][k],
                       s_ctl["served"]["per_fold"][k], s_arm["served"]["per_fold"][k])
                pairs.setdefault(key, []).append(f)
            ends = {}
            for (sc, sa, ec, ea), fs in sorted(pairs.items()):
                n = len(fs)
                ends.setdefault(sa, []).append((sc, n))
                fig.add_trace(go.Scatter(x=[0, 1], y=[sc, sa], mode="lines+markers",
                                         showlegend=False,
                                         line=dict(color=theme.rgba(COL[a], 0.55), width=1 + 1.5 * (n - 1)),
                                         marker=dict(color=[COL["control"], COL[a]], size=8),
                                         customdata=[[ec, ", ".join(str(f) for f in fs)],
                                                     [ea, ", ".join(str(f) for f in fs)]],
                                         hovertemplate=("folds %{customdata[1]}: served epoch %{customdata[0]}, "
                                                        "%{y} steps<extra></extra>")), row=2, col=c)
            # one label per arm end point: how many folds reach it, and from which control step count
            for sa, src in sorted(ends.items()):
                txt = "<br>".join(f"{n} fold{'s' if n > 1 else ''} from {sc:g}" for sc, n in src)
                fig.add_trace(go.Scatter(x=[1.04], y=[sa], mode="text", showlegend=False, text=[txt],
                                         textposition="bottom right", textfont=dict(color=COL[a], size=10),
                                         cliponaxis=False, hoverinfo="skip"), row=2, col=c)
            ma, mc = s_arm["served_steps"]["median"], s_ctl["served_steps"]["median"]
            fig.add_trace(go.Scatter(x=[-0.12, 1.12], y=[mc, ma], mode="markers+text", showlegend=False,
                                     marker=dict(color=theme.INK, size=10, symbol="line-ew-open", line=dict(width=3)),
                                     text=[f"median {mc:g}", f"median {ma:g}"],
                                     textposition=["middle left", "top right"],
                                     textfont=dict(color=theme.INK, size=10), hoverinfo="skip"), row=2, col=c)
            fig.update_yaxes(title_text="training steps to the served epoch", rangemode="tozero", row=2, col=c)
            fig.update_xaxes(tickvals=[0, 1], ticktext=[f"control ({spe['control']} steps per epoch)",
                                                        f"{a} ({spe[a]} steps per epoch)"],
                             range=[-0.6, 1.8], row=2, col=c)
    mat = RES.get("material") or {}
    who = []
    for a in ARMS:
        if a in mat:
            who += [a, f"control@{a}", f"BH_{a}"]
    for cost, metric, c in ((0, "sharpe", 1), (0, "pnl_block", 4), (10, "sharpe", 7), (10, "pnl_block", 10)):
        k = 100.0 if metric == "pnl_block" else 1.0
        fmt = "{:+.2f}%" if metric == "pnl_block" else "{:+.2f}"
        mid = "point" if metric == "sharpe" else "mean"
        for j, w in enumerate(who):
            s = mat.get(w, {}).get(f"{metric}_c{cost}")
            if not s:
                continue
            base = w.split("@")[-1].replace("BH_", "")
            colr = COL["BH"] if w.startswith("BH_") else (COL["control"] if w.startswith("control@") else COL[base])
            fig.add_trace(go.Scatter(x=[j], y=[k * s[mid]], mode="markers+text", showlegend=False,
                                     marker=dict(color=colr, size=11,
                                                 symbol="square" if w.startswith("BH_") else "circle"),
                                     error_y=dict(type="data", symmetric=False, array=[k * (s["hi"] - s[mid])],
                                                  arrayminus=[k * (s[mid] - s["lo"])], color=colr),
                                     text=[fmt.format(k * s[mid])], textposition="middle right",
                                     textfont=dict(size=9, color=colr),
                                     hovertemplate=f"{w}: %{{y:.2f}}<extra></extra>"), row=3, col=c)
            rnd = mat.get(f"random_{w}", {}).get(f"{metric}_c{cost}")
            if rnd:
                fig.add_trace(go.Scatter(x=[j], y=[k * rnd[mid]], mode="markers", showlegend=False,
                                         marker=dict(color=theme.MUTED, size=9, symbol="x-thin-open",
                                                     line=dict(width=2)),
                                         hovertemplate=f"random entry at {w}'s frequency: %{{y:.2f}}<extra></extra>"),
                              row=3, col=c)
        fig.add_hline(y=0, line=dict(color=theme.NEUTRAL, width=1), row=3, col=c)
        fig.update_xaxes(tickvals=list(range(len(who))),
                         ticktext=[w.replace("BH_", "buy-and-hold@") for w in who], tickangle=-40,
                         range=[-0.5, len(who) - 0.1], row=3, col=c)
    fig.add_annotation(text=("Row 1: dots = folds; diamond = mean with its 95% t-interval. Row 3: mean over the arm's "
                             "complete folds with its 95% t-interval; x = random entry at the same frequency."),
                       xref="paper", yref="paper", x=0.0, y=-0.12, showarrow=False,
                       font=dict(color=theme.MUTED, size=11), xanchor="left")
    cost_rec = RES.get("cost") or {}
    theme.apply(fig, title=(f"nt417_overfit_s2 (stage-2 screen, 1 seed): card arm {RES['card_arm']} -> "
                            f"{RES['card_verdict']}; GPU {cost_rec.get('gpu_time_min', float('nan')):.0f} of "
                            f"{cost_rec.get('cap_min', 180)} summed cell-minutes"),
                height=1350)
    fig.update_layout(width=1700, showlegend=False, margin=dict(b=200))
    ok = render_png(fig, OUT)
    (HERE / "logs").mkdir(exist_ok=True)
    fig.write_html(str(HERE / "logs" / (OUT.stem + ".html")))
    print("wrote", OUT, ok)


if __name__ == "__main__":
    main()
