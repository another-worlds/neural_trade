"""The hub cards of the four money studies (D-084): the net Sharpe ratio and the P&L per 10-day block of each study's arm and of buying and
holding, at 0 and 10 bps per side, with 95% intervals (blocks of 20 days resampled), and one picture. Nothing is chosen here: the
arms are the ones the REPORTs name, and every figure at 10 bps is checked against the study's stored one.
Importing spot_overlay runs that study again (it writes the same spot_overlay.json).
python cards.py -> <study>/material.json, <study>/<study>.png, <study>/card.json; prints the table for each REPORT"""
import contextlib
import importlib.util
import io
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(EXP / "slow_money_s1"), str(EXP / "policynet_s1")]
with contextlib.redirect_stdout(io.StringIO()):
    import spot_overlay as S
import data  # noqa: E402
from engine import account, stats  # noqa: E402
from followup import B, H, W, band, ensemble  # noqa: E402

O = B["open"]  # noqa: E741
DAY = np.arange(W.sum()) // 96
CARDS = {
    "policynet_s1": dict(seq=7, verdict="lead", arm="prod", ru="сеть, обученная на собственной прибыли", title="Сеть, обученная на прибыли",
                         reason="Произведения индикаторов дают выигрыш против линейной сети, но половину его принёс один год. Ручной поиск правил сеть не обогнала."),
    "slow_money_s1": dict(seq=8, verdict="stopped", arm="best5", ru="пять медленных правил с лучшим прошлым", title="Медленные правила с редкими сделками",
                          reason="Редкие сделки переживают издержки, а просадка вдвое меньше. Но преимущество над покупкой и держанием не доказано, и случайный выбор правил почти так же хорош."),
    "tail_reversal_s1": dict(seq=9, verdict="lead", arm="crash", ru="покупка после редкого обвала, остальное время в долларах", title="Покупка после обвала",
                             reason="В истории правило прибыльно, но доход зависит от цены исполнения, а за последний год он около нуля. Нужны новые данные."),
    "size_money_s1": dict(seq=10, verdict="stopped", arm="har", ru="доля биткоина по прогнозу размера движения", title="Меньше держать перед бурными днями",
                          reason="Размер движения предсказывается хорошо, и риск снижается. Но счёт отстал от простого держания, а разница не выходит за пределы шума.")}
INK, MUTE, GRID, SURF, ARM, REF = "#e8ecf8", "#8a99b8", "#22305c", "#0e1426", "#338ced", "#8a99b8"


def crash(cost):
    """The purchases after a crash alone, all free cash in each; ``cost`` per side. At 10 bps the same bars as spot_overlay.overlay."""
    delay, fill = S.FILLS["next open"]
    t, p, h, _ = S.walk(delay, fill)
    x, i, m = np.zeros(len(O)), np.searchsorted(S.E["b"], S.B["m"][t] // 15), S.B["m"]
    for k, g, n in zip(t + 1 + delay, p, h):
        j0, j1 = (int(np.searchsorted(S.E["b"], -(-m[q] // 15))) for q in (k, k + n))
        v = np.append(O[j0:j1] / S.B[fill[0]][k] - 1.0 - cost, g - 2 * cost)
        x[j0 - 2:j1 - 1] += np.diff(v, prepend=0.0)
    if cost == 10e-4:
        assert np.abs(x - S.overlay(np.zeros(len(O)), t, p, h, delay, fill)).max() < 1e-12 and len(i) == len(t)
    return x


def line(x, reps=4000):
    """Point and 95% interval of the Sharpe ratio (daily) and of the mean compounded return of a 10-day block."""
    d = np.bincount(DAY, x[W])
    r = np.array([np.prod(1.0 + b) - 1.0 for b in np.array_split(x[W], np.arange(960, W.sum(), 960))])
    full = r[: W.sum() // 960]
    nb, rng, A, P = len(d) // 20, np.random.default_rng(0), [], []
    for _ in range(reps):
        q = rng.integers(0, nb, nb)
        y = d[(q[:, None] * 20 + np.arange(20)).ravel()]
        A.append(y.mean() / y.std() * math.sqrt(365.25))
        P.append(full[(q[:, None] * 2 + np.arange(2)).ravel()].mean())
    f = lambda v, e: dict(point=float(e), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))  # noqa: E731
    return f(A, d.mean() / d.std() * math.sqrt(365.25)), f(P, full.mean())


def picture(study, c, X, M):
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": GRID,
                         "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
    fig = plt.figure(figsize=(12, 6.4), dpi=100)
    g = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], hspace=.5, wspace=.24, left=.06, right=.97, top=.86, bottom=.09)
    ax, t = fig.add_subplot(g[:, 0]), B["t"][W]
    for k, col, name in (("BH", REF, "buy and hold"), (c["arm"], ARM, c["arm"])):
        eq = np.cumprod(1.0 + X[k][10][W])[95::96]
        ax.plot(t[95::96][: len(eq)], eq, color=col, lw=1.6, label=f"{name}: x{eq[-1]:.1f}, largest drawdown {stats(X[k][10][W])['max_dd']:.0%}")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"x{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(True, color=GRID, lw=.7)
    ax.legend(loc="upper left", frameon=False, labelcolor=INK)
    ax.set_title("The account at 10 bps per side, 2019-01 to 2025-07-20 (log scale)", loc="left", fontsize=11.5, color=INK)
    for j, (m, title, sc, u) in enumerate((("sharpe", "Net Sharpe ratio", 1, ""), ("pnl_block", "P&L per 10-day block, %", 100, "%"))):
        ax = fig.add_subplot(g[j, 1])
        for i, (k, cost) in enumerate(((c["arm"], 0), ("BH", 0), (c["arm"], 10), ("BH", 10))):
            v, col = M[k][f"{m}_c{cost}"], ARM if k != "BH" else REF
            ax.plot([v["lo"] * sc, v["hi"] * sc], [-i, -i], color=col, lw=2.4, solid_capstyle="round")
            ax.plot(v["point"] * sc, -i, "o", color=col, ms=8, mec=SURF, mew=1.6)
            ax.annotate(f"{v['point'] * sc:+.2f}{u}", (v["point"] * sc, -i), textcoords="offset points", xytext=(0, 8), ha="center", color=INK, fontsize=10)
        ax.set_yticks([0, -1, -2, -3], [f"{c['arm']}, 0 bps", "hold, 0 bps", f"{c['arm']}, 10 bps", "hold, 10 bps"])
        ax.set_ylim(-3.6, .8)
        ax.axvline(0, color=MUTE, lw=1)
        ax.grid(True, axis="x", color=GRID, lw=.7)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK)
    fig.suptitle(f"{study} (stage-1 screen on Bitstamp): {c['arm']} -> {c['verdict']}", x=.06, ha="left", fontsize=13.5, fontweight="bold", color=INK)
    fig.savefig(EXP / study / f"{study}.png")
    plt.close(fig)


def sized():
    """size_money_s1's arm ``har``: the share of bitcoin by the forecast of the next day's volatility."""
    spec = importlib.util.spec_from_file_location("size_money_run", EXP / "size_money_s1/run.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    M = m.bars("bitstamp")
    assert np.array_equal(M["b"], B["b"])
    last, _, F = m.forecasts(M)
    return m.positions(F["har"], last, len(O), m.TARGET)


def main():
    pos = {"har": sized(), "BH": S.z["buy and hold"].astype(float), "best5": S.z["manual search, best 5"].astype(float), "prod": data.to_bars(H, B, band(ensemble("prod")[0]))}
    X = {k: {c: account(p, O, c * 1e-4) for c in (0, 10)} for k, p in pos.items()}
    X["crash"] = {c: crash(c * 1e-4) for c in (0, 10)}
    exact, over = json.load(open(EXP / "policynet_s1/out/exact.json"))["rows"], json.load(open(EXP / "slow_money_s1/spot_overlay.json"))["next open"]
    for k, s in (("har", json.load(open(EXP / "size_money_s1/out/report.json"))["rows"]["har"]["cost 10"]), ("BH", exact["buy and hold"]["cost 10"]), ("best5", over["cores"]["manual search, best 5"]["core"]), ("prod", exact["prod"]["cost 10"]), ("crash", over["alone"])):
        off = max(abs(stats(X[k][10][W])[q] - s[q]) for q in ("cagr", "sharpe", "max_dd"))
        assert off < 1e-9, (k, off)
    M = {k: {f"{m}_c{c}": r for c in (0, 10) for m, r in zip(("sharpe", "pnl_block"), line(v[c]))} for k, v in X.items()}
    for study, c in CARDS.items():
        out = dict(what="net Sharpe ratio (daily) and mean P&L of a 10-day block, 2019-01-01 to 2025-07-20, at 0 and 10 bps per side; 95% intervals, blocks of 20 days resampled 4000 times",
                   arms={c["arm"]: M[c["arm"]]}, refs={"BH": M["BH"]})
        json.dump(out, open(EXP / study / "material.json", "w"), indent=1)
        path = lambda who, m, cost: [f"{'refs.BH' if who == 'BH' else 'arms.' + c['arm']}.{m}_c{cost}.{q}" for q in ("point", "lo", "hi")]  # noqa: B023, E731
        card = dict(study=study, item=None, seq=c["seq"], stage=1, verdict=c["verdict"], title=c["title"], reason=c["reason"], report="REPORT.md", results="material.json", figure=f"{study}.png",
                    arm=dict(name=c["arm"], ru=c["ru"]), benchmark=dict(name="BH", ru="покупка и держание"),
                    lines=[dict(cost_bps=k, arm=dict(sharpe=path("arm", "sharpe", k), pnl=path("arm", "pnl_block", k)), benchmark=dict(sharpe=path("BH", "sharpe", k), pnl=path("BH", "pnl_block", k))) for k in (0, 10)])
        (EXP / study / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        picture(study, c, X, M)
        f = lambda v, s, u: f"{v['point'] * s:+.2f}{u} [{v['lo'] * s:+.2f}, {v['hi'] * s:+.2f}]"  # noqa: E731
        print(f"\n{study}\n| | Sharpe, 0 bps | Sharpe, 10 bps | P&L per 10-day block, 0 bps | 10 bps |\n|---|---|---|---|---|")
        for k, name in ((c["arm"], f"`{c['arm']}`"), ("BH", "buy and hold")):
            print(f"| {name} | " + " | ".join(f(M[k][f"{m}_c{q}"], s, u) for m, s, u in (("sharpe", 1, ""), ("pnl_block", 100, "%")) for q in (0, 10)) + " |")


if __name__ == "__main__":
    main()
