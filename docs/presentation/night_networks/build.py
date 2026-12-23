"""Build presentations/10_night_networks.html: the night of hypothesis tests and new trading networks (D-089), for the owner (Russian).

Every number on the page is read from the result files of runs/experiments/ when the page is built; a sentence of the template takes its
numbers from the marks {{name}} (the dictionary ``words`` below), and an assert stops the build when a result no longer supports the sentence
it stands in. Studies that still run are drawn as such. The style comes from ../hub_vision/board.html, the chart kit from docs/hub/viz.js.

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/night_networks/build.py
    D:/Разобрать/nt/desk_venv/Scripts/python.exe docs/presentation/text_budget.py board presentations/10_night_networks.html
"""
import csv
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXP = REPO / "runs" / "experiments"
OUT = REPO / "presentations" / "10_night_networks.html"
FOLDS = ["A-10", "A-9", "A-8", "A-7", "A-6", "A-5", "A-4", "A-3", "A-2", "B-10", "B-9", "B-8", "B-7", "B-6"]
TEXTBOOK = {"rsi": [7, 14, 28, 55], "dist": [7, 14, 28, 55], "boll": [10, 20, 40], "flow": [14, 28, 60], "stoch": [14, 28, 60]}


def load(rel, need=True):
    p = EXP / rel
    if not need and not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def num(v, d):
    return f"{abs(v):.{d}f}".replace(".", ",")


def sg(v, d):
    """A signed number the Russian way: +0,0077 or −0,0085; a bound just below zero keeps its minus: −0,0000."""
    return ("" if v == 0 else "−" if v < 0 else "+") + num(v, d)


def span(years):
    """A length of time in words: 7 недель, 6 месяцев, 2,3 года, 101 год."""
    for n, forms in ((years * 365.25 / 7, ("неделя", "недели", "недель")), (years * 12, ("месяц", "месяца", "месяцев")), (years, ("год", "года", "лет"))):
        if n < 12 or forms[0] == "год":
            break
    if forms[0] == "год" and n < 20:
        return f"{num(n, 1)} года"
    k = round(n)
    return f"{k} {forms[0] if k % 10 == 1 and k % 100 != 11 else forms[1] if 2 <= k % 10 <= 4 and not 12 <= k % 100 <= 14 else forms[2]}"


def ci(r, d=4, m="mean"):
    return f"{sg(r[m], d)} [{sg(r['lo'], d)}; {sg(r['hi'], d)}]"


def trio(r, m="mean"):
    return dict(est=r[m], lo=r["lo"], hi=r["hi"])


def unseen_effect_missed(uns):
    """The best blend's measured gain is below the minimum effect that was written before its run."""
    return uns["tests"]["U1"]["mean"] < uns["tests"]["U1"]["effect"]


def skip_result():
    """ind_skip_s2 (19 indicators as the input of the default network's direction skip): the rule passed on the blocks that had chosen the input, and on other days the same change shows no gain."""
    r, days = load("ind_skip_s2/out/report.json"), load("memory_s1/out/report.json")["table"]
    a, b = r["tests"]["S1: AUC, mean of the horizons"], r["tests"]["S2: CRPSS 15 min, as served"]
    many, nine = days["W - R8, since 2021"][0], days["W - R8, nine Binance"][0]                 # the network's own features and the formula it starts from
    assert r["verdict"] == "a lead" and b["mean"] >= -.005 and all(q["lo"] < 0 < q["hi"] for q in (many, nine)), "the words below say: passed where it was chosen, no gain shown on other days"
    return dict(S1=dict(s="weak", r=f"{ci(a)} на 14 блоках, по которым вход и выбирали; на других днях не видно: Bitstamp с 2021 года {ci(many)}"), S2=dict(s="ok", r=ci(b)), note="на других днях прибавки нет",
                words="Внутри нынешней сети 19 индикаторов помогли только на тех 14 блоках, по которым их выбрали. На других днях прибавки нет.",
                tip="В нынешней сети помогли на тех же днях, по которым их выбрали. На других днях прибавки не видно.")


def memory_cells():
    """memory_s1: inputs that look back further than the network's 60 minutes."""
    r = load("memory_s1/out/report.json")
    q, two = r["rules"], r["table"]["M - W, 23 Binance"][0]
    assert q["H1"]["holds"] and not q["H1"]["matters"] and two["lo"] > 0 and not q["H2"]["holds"] and not q["H3"]["holds"]
    return [("H1", "weak", "те же индикаторы и периоды, но средние не обрываются на границе часа", f"{ci(q['H1']['today'])} на Bitstamp с 2021 года, {ci(two)} на Binance; меньше +0,005, с которых эффект заметен"),
            ("H2", "no", "периоды до четырёх часов", ci(q["H2"]["today"])), ("H3", "no", "четыре более длинных изменения цены к нынешним входам", ci(q["H3"]["today"]))]


def chance():
    """luck_line_s1: how high the best of 17 settings without skill scores on the ten days of the planned sweep."""
    r, one = load("luck_line_s1/out/report.json"), "first reading, eight networks"
    a, n, top, bit, again = r["arms"]["rules"], r["arms"]["nets"][one], r["boards"]["B"], r["L5"]["Bitstamp since 2021"], r["L4"][one]
    L6, diff = r["L6"], [r["L3"][f"{k}, {one}"] for k in ("ta_ma_cross", "ta_rsi", "ta_bollinger")]
    assert not r["L1 holds"] and r["L2"]["holds"] and all(q["lo"] > 1 for q in diff) and r["L4 holds"] == dict(engine=True, new_seeds=False) and not r["L5 holds"] and 5 < top["sharpe"] < top["line"]
    assert [L6[f"{k}, seven networks"]["ranks"] for k in ("direction AUC", "CRPS skill", "Sharpe ratio at cost 0", "Sharpe ratio after 10 bps per side")] == [True, True, False, False] and not any(v["ranks"] for k, v in L6.items() if "D-073" in k)
    rows = [dict(label=w, short=s, v=q["mean"], line=q["line"], rule=k) for w, s, q, k in (("RSI", "RSI", a["ta_rsi"], 1), ("Полосы Боллинджера", "Боллинджер", a["ta_bollinger"], 1), ("Пересечение средних", "Средние", a["ta_ma_cross"], 1), ("Сеть проекта", "Сеть", n, 0))]
    see = [q["2"][0] for q in r["years to see"].values()]
    like = {k: sum(map(sum, (v[s] for s in "AGB"))) / sum(len(v[s]) for s in "AGB") for k, v in r["cross"]["textbook"].items()}      # today's network and a textbook rule, 23 blocks
    assert like["RSI 14, 30 and 70"] > .5 and like["Bollinger bands 20, 2"] < -.5
    nets, wins = [q["mean"] for q in r["arms"]["nets"].values()], r["cross"]["rules_win"]
    fair = {k: [q["mean"] - x for x in nets] for k, q in r["best of random settings"].items()}      # without the luck of the search itself, which only the rules' numbers contain
    single = sorted(100 * v for k, v in wins.items() if k != "any")
    assert min(fair["ta_rsi"]) > 3 and max(max(v) for k, v in fair.items() if k != "ta_rsi") < 2 and .75 < wins["any"], "the words say: clearly luckier is only the RSI"
    cells = [("L1", "no", "проверка на удачу честна и для перебора, который учится на своих результатах", f"у RSI она ошибается в {num(100 * r['L1']['ta_rsi'][0], 0)} % случаев вместо 5; у случайного перебора в {num(100 * r['L1 random settings']['ta_rsi'][0], 0)} %"),
             ("L2", "ok", "за 10 дней перебор не отличит умение от удачи", f"раз в двадцать переборов удача даёт Шарп выше {num(min(r['L2']['lines'].values()), 1)}, а рекорд таблицы {num(top['sharpe'], 1)}"),
             ("L3", "weak", "равное число попыток не даёт равной удачи", f"при равных условиях лучшему варианту RSI везёт больше, чем сети, на {num(min(fair['ta_rsi']), 1)}–{num(max(fair['ta_rsi']), 1)} Шарпа; у двух других правил разница мала"),
             ("L4", "weak", "три обучения оставляют не меньше половины удачи", f"остаётся {num(100 * again['kept_with_first'], 0)} %, а с тремя совсем новыми обучениями {num(100 * again['kept'], 0)} %"),
             ("L5", "no", "десять дней не выбирают ничего", f"выбирают, но мало: на других днях победитель лучше среднего варианта на {ci(bit, 2)} Шарпа, хотя показывал {num(bit['best'], 1)}"),
             ("L6", "ok", "точность прогноза различает сети там, где Шарп не различает", "да, но только прежнюю сеть от нынешней; варианты нынешней не различает ничто")]
    return dict(rows=rows, cells=cells, words=dict(blind_rules=f"{num(min(q['v'] for q in rows if q['rule']), 1)}–{num(max(q['v'] for q in rows if q['rule']), 1)}", blind_net=f"{min(nets):.0f}–{max(nets):.0f}", rule_one=f"{single[0]:.0f}–{single[-1]:.0f}", record=num(top["sharpe"], 1), record_p=num(top["p"], 2), luck_line=num(int(min(r["L2"]["lines"].values())), 0), rules_win=num(100 * wins["any"], 0), rsi_like=num(like["RSI 14, 30 and 70"], 1), see_years=f"{num(min(see), 1)}–{num(max(see), 1)}"))


def formulas():
    """Direction without a network: one indicator, a formula with a long memory, longer holding times (one_indicator_s1, prior_s1, beyond_rsi_s1, length_s1, horizon_s1)."""
    one, prior, more, hist, side = (load(k) for k in ("one_indicator_s1/out/report.json", "prior_s1/out/report.json", "beyond_rsi_s1/out/report.json", "length_s1/out/report.json", "length_s1/out/beside.json"))
    hor, sec = load("horizon_s1/out/report.json"), load("horizon_s1/out/second.json")
    Q, R, B, L, vs = one["rules"], prior["rules"], more["rules"], hist["rules"], side["against the network"]
    best, blend = (vs[f"state | half-life 365 - {k}"][0] for k in ("today's network", "five deep and a linear one"))
    assert [L[k]["holds"] for k in ("L1", "L2", "L3")] == [False, True, True] and L["L1"]["today"]["hi"] < 0 and [R[k]["holds"] for k in ("P1", "P2", "P3")] == [True] * 3 and prior["chosen"] == "rsi 30"
    assert not any(q["holds"] for q in Q.values()) and max(q["today"]["hi"] for q in Q.values()) < 0 and [B[k]["holds"] for k in ("B1", "B2", "B3")] == [False, False, True] and B["B3"]["below"]
    lev, top, rsi = one["levels"], *(side["levels"]["23 Binance"][k][0] for k in ("half-life 365", "rsi"))
    assert abs(top - best["mean"] - lev["network"]["23 Binance"][0]) < 1e-4, "the levels of the two studies are of the same blocks"
    assert R["P2"]["today"]["mean"] > .5 * best["mean"], "chapter 2 says: more than half of the lead is the network's own weakness"
    lead = [q["far pairs, today's move"]["mean"] for q in load("forward_v1/out/fresh.json").values()]
    assert .15 < 1 - lead[-1] / lead[0] < .25, "the tip says: about a fifth of the lead is fresher training days"
    level = [dict(label=w, short=c, v=v, color=k, tip=t) for w, c, v, k, t in (
        ("Нынешняя сеть", "Сеть сейчас", lev["network"]["23 Binance"][0], "now", "модель проекта, 54 обучаемых индикатора"),
        ("Её старт: формула из 8 доходностей", "Её старт", lev["start"]["23 Binance"][0], "now", "с неё сеть начинает обучение"),
        ("RSI 14 из учебника", "RSI 14", lev["RSI"]["23 Binance"][0], "rule", "без обучения: купить после падения, продать после роста"),
        ("RSI 30, период выбран на 2018–2020", "RSI 30", rsi, "rule", "без обучения: купить после падения, продать после роста"),
        ("Лучшая смесь сетей этой ночи", "Смесь сетей", top - blend["mean"], "net", "пять глубоких сетей и линейная модель, восемь лет Bitstamp"),
        ("Формула с долгой памятью", "Формула", top, "rule", "29 индикаторов и их произведения с состоянием рынка; вес дня за год падает вдвое; около пятой части отрыва от сети дают более свежие дни обучения"))]
    assert [r["v"] for r in level] == sorted(r["v"] for r in level) or level[0]["v"] - level[1]["v"] < 1e-3
    rows = lambda where: [dict(up=q["up"], n=q["n"], **trio(q)) for q in (hist["curve"][f"state, {k}, {where}"]["today"] for k in (  # noqa: E731
        "last 30", "last 90", "last 180", "last 365", "last 730", "last 1095", "all", "half-life 90", "half-life 365", "half-life 1095"))]
    history = dict(series=dict(bitstamp=rows("since 2021"), binance=rows("23 Binance")), net=-R["P2"]["today"]["mean"])
    since = history["series"]["bitstamp"]
    assert since[0]["hi"] < 0 < min(r["lo"] for r in since[2:]) and since[1]["lo"] < 0 and max(since, key=lambda r: r["est"]) in since[7:], "chapter 7: on Bitstamp thirty days are worse than RSI 30, half a year is better, a fading memory did best"
    there = history["series"]["binance"]
    assert max(r["lo"] for r in there[:5]) < 0 < min(r["lo"] for r in there[5:]) and max(there, key=lambda r: r["est"]) in there[7:], "chapter 7: on Binance no length under three years"
    money = [dict(label=w, bitstamp=dict(est=q["since 2021"]["gross"]["mean"], lo=q["since 2021"]["gross"]["ci"][0], hi=q["since 2021"]["gross"]["ci"][1]), binance=dict(est=q["binance"]["gross"]["mean"], lo=q["binance"]["gross"]["ci"][0], hi=q["binance"]["gross"]["ci"][1]),
                  net=q["trades"]["since 2021"]["net"]["mean"]) for w, q in ((w, sec[k]) for k, w in (("15", "15 минут"), ("30", "30 минут"), ("60", "час"), ("120", "2 часа"), ("240", "4 часа"), ("480", "8 часов"), ("720", "12 часов"), ("1440", "сутки")))]
    assert all(r[m]["hi"] < 20 for r in money[:4] for m in ("bitstamp", "binance")) and all(r["bitstamp"]["lo"] < 20 < r["bitstamp"]["hi"] for r in money[4:]) and not hor["rules"]["Z2"] and not hor["rules"]["Z3"] and not hor["rules"]["Z1"]
    acc, held = hor["account"], [sec[k] for k in ("240", "480", "720", "1440")]
    assert all(q["S1"] for q in held) and all(q["since 2021"]["corr"]["ci"][0] < 0 for q in held) and [q["S2"] for q in held] == ["cannot be said"] * 4
    earns = [side[f"earns, formula, {k}"][0]["mean"] for k in ("since 2021", "23 Binance")]
    d = lambda q: ci(q["today"])  # noqa: E731
    cells = dict(
        one=[("O1", "no", "нынешняя сеть точнее одного RSI 14, Binance", d(Q["O1"])), ("O2", "no", "её стартовая формула точнее RSI 14, Bitstamp с 2021 года", d(Q["O2"])),
             ("P1", "weak", "выбранное на 2018–2020 годах точнее RSI 14, с 2021 года", d(R["P1"]) + "; выбран RSI 30 без обучения; меньше +0,005, с которых эффект заметен"),
             ("P2", "weak", "RSI 30 точнее нынешней сети, Binance", d(R["P2"]) + "; на этих блоках уже видели, что RSI 14 её обгоняет"), ("P3", "ok", "RSI 30 точнее стартовой формулы сети, Bitstamp с 2021 года", d(R["P3"]))],
        more=[("B1", "no", "деревья точнее RSI 30, Bitstamp с 2021 года", d(B["B1"]) + "; минутой позже ноль внутри интервала"), ("B2", "no", "то же, Binance", d(B["B2"]) + "; минутой позже ноль внутри интервала"),
              ("B3", "weak", "формула с состоянием рынка точнее RSI 30, Bitstamp с 2021 года", d(B["B3"]) + "; меньше +0,005, с которых эффект заметен")],
        long=[("L1", "no", "тридцати дней достаточно, чтобы обогнать RSI 30", d(L["L1"])), ("L2", "ok", "все годы лучше тридцати дней", d(L["L2"])), ("L3", "ok", "год лучше тридцати дней", d(L["L3"]))],
        hold=[("Z1", "no", "уверенный прогноз окупает 20 б.п. хотя бы на одном сроке", "до двух часов точно нет, дальше сказать нельзя"),
              ("Z2", "no", "счёт, который знает издержки и сам выбирает срок сделки", f"{sg(100 * acc['with short sales, 10.0']['year'], 0)} % капитала в год; без издержек {sg(100 * acc['with short sales, 0.0']['year'], 0)} %, при 1 б.п. на сторону {sg(100 * acc['with short sales, 1.0']['year'], 0)} %"),
              ("Z3", "no", "то же без продаж в долг против «просто держать», по Шарпу", ci(dict(mean=acc["coins or cash, 10.0"]["more"], lo=acc["coins or cash, 10.0"]["more_ci"][0], hi=acc["coins or cash, 10.0"]["more_ci"][1]), 2)),
              ("S1", "weak", "направление на 4–24 часа угадывается, 2019–2020 годы", "да, на всех четырёх сроках; с 2021 года уже не доказано"), ("S2", "no", "и окупает 20 б.п.", "сказать нельзя: ноль и прибыль внутри интервала")])
    words = dict(form_up=f"{best['up']} из {best['n']}", rsi_up=f"{R['P2']['today']['up']} из {R['P2']['today']['n']}", form_bps=f"{num(min(earns), 1)}–{num(max(earns), 1)}", fade_bit=ci(hist["curve"]["state, half-life 365, since 2021"]["today"]),
                 hor_max=num(max(r[m]["est"] for r in money[:4] for m in ("bitstamp", "binance")), 0))
    assert min(earns) > 0 and side["by year"]["2021"][0] > 0 and min(v[0] for v in side["by year"].values()) > 0
    return dict(level=level, history=history, money=money, cells=cells, words=words)


def planted_result():
    """planted_indicator_v1: what the default network finds on the markets with a known answer, once enough of its cells are in (SPEC, amendment 2)."""
    r = (load("planted_indicator_v1/results.json", need=False) or {}).get("default", {})
    if not all(len(r.get(m, {}).get("folds", [])) >= n for m, n in (("X20", 3), ("X35", 1), ("R10", 3), ("N0", 2))):
        return None
    s = {"finds the combination": "ok", "partly": "weak", "does not find it": "no", "keeps a plain indicator": "ok", "loses a plain indicator": "no", "invents nothing": "ok", "invents a signal": "no"}
    keep, B = {m: max(0.0, r[m]["retention"]) for m in ("X20", "X35", "R10")}, load("planted_indicator_v1/out/beside.json")
    mean = lambda m, k: float(np.mean([q[k] for name, q in B.items() if name.split()[0] == m]))  # noqa: E731
    bars = {m: [dict(label=w, short=c, tip=t, color=col, auc=mean(m, k), top=mean(m, "oracle"), v=(mean(m, k) - .5) / (mean(m, "oracle") - .5)) for w, c, k, col, t in (
        ("Сеть с произведениями", "Малая сеть", "small network", "net", "раздельные части, произведения заданы явно, среднее трёх обучений"), ("Деревья решений", "Деревья", "boosting", "rule", "на учебных индикаторах"),
        ("Нынешняя сеть", "Сеть сейчас", "net", "now", "модель проекта"), ("Её стартовая формула", "Её старт", "start", "now", "восемь доходностей, до обучения сети"),
        ("Линейная модель", "Линейная", "linear", "rule", "учебные индикаторы без произведений"))] for m in ("X20", "X35")}
    assert all(abs(bars[m][2]["v"] - r[m]["retention"]) < 1e-9 for m in bars) and bars["X20"][0]["v"] > .85 and bars["X20"][2]["v"] - bars["X20"][3]["v"] < .05, "chapter 3 says: the network keeps what its start has, the small one finds almost all"
    assert .5 < bars["X35"][2]["v"] < .7 and .4 < bars["X35"][3]["v"] < bars["X35"][2]["v"] and .15 < (bars["X35"][2]["auc"] - bars["X35"][3]["auc"]) / (bars["X35"][2]["top"] - bars["X35"][3]["auc"]) < .25, "chapters 3 and 9: the strong one in part"
    kept = lambda m: f"нашла {num(100 * keep[m], 0)} % сигнала"  # noqa: E731
    assert [s[r[m]["verdict"]] for m in ("X20", "X35", "R10", "N0")] == ["no", "weak", "ok", "ok"], "chapter 3 says: the weak product is not found, the strong one in part, a plain indicator is kept, nothing is invented"
    moved = [q["typical"] for q in load("planted_indicator_v1/periods.json").values()] + [load("hyp_night_v1/period_travel.json")["summary"]["med_served"]["mean_factor"] - 1]      # how far the learned periods are from where they start, typical, at the served epoch
    days = {float(re.search(r"^TRAIN_MINUTES: ([\d.]+)", p.read_text(encoding="utf-8"), re.M).group(1)) / 1440 for p in (REPO / "runs/scenarios/planted_indicator_v1").glob("*/config.yaml")}
    assert days == {30.0}
    return dict(bars=bars, words=dict(own_strong=num(100 * bars["X35"][2]["v"], 0), start_strong=num(100 * bars["X35"][3]["v"], 0), own_found=num(100 * bars["X20"][2]["v"], 0), start_found=num(100 * bars["X20"][3]["v"], 0), prod_found=num(100 * bars["X20"][0]["v"], 0), per_n=str(next(iter(load("planted_indicator_v1/periods.json").values()))["periods"]),
                                      per_move=f"{100 * min(moved):.0f}–{100 * max(moved):.0f}", net_days=f"{days.pop():.0f}"),
                note="слабую связь не находит",
                cells=[(m, s[r[m]["verdict"]], w, kept(m) if m != "N0" else f"AUC {num(r[m]['auc']['net'], 3)}, монета 0,5") for m, w in (
                    ("X20", "слабая связь двух индикаторов"), ("X35", "та же связь, сильнее"), ("R10", "один простой индикатор"), ("N0", "где сигнала нет, ничего не выдумывает"))])


def mirror():
    """even_s1: is there a part of the direction that stays when the market is turned over? And planted_state_s2: does the network find an indicator that must be read together with the state of the market?"""
    r, two = load("even_s1/out/report.json"), load("even_s1/out/second.json")
    V, Z, U, seen = r["rules"], r["planted"], two["rules"], two["seen"]["rsis, 0.002"]
    assert not U["W1"]["holds"] and not U["W2"]["holds"] and U["W3"]["holds"] and U["W2"]["today"]["hi"] < min(seen["lo"]) and .0018 < seen["known"] < .0026, "chapter 3 says: a product of two RSIs worth +0.002 would have been seen, and none was"
    assert not any(V[k]["holds"] for k in ("V1", "V2", "V3")) and V["V1"]["today"]["hi"] < .001 and Z["X20"]["R"]["even"] > .9 and Z["X35"]["R"]["even"] > .9 and Z["R10"]["R"]["both"] < .5 < Z["R10"]["R"]["odd"], "chapter 3 says: nothing of the kind on real prices, a formula finds it where it was planted"
    cells = [("V1", "no", "у направления есть часть, которая не переворачивается вместе с ценой, Bitstamp с 2021 года", ci(V["V1"]["today"])), ("V2", "no", "то же, Binance", ci(V["V2"]["today"])),
             ("W1", "no", "то же, вес этой части подобран по прошлым блокам", ci(U["W1"]["today"])),
             ("W2", "no", "произведения RSI с подобранным весом добавляют точности", f"{ci(U['W2']['today'])}; подложенное произведение ценой {sg(seen['known'], 4)} там же видно: {' и '.join(sg(x, 4) for x in seen['found'])}"),
             ("W3", "weak", "сама по себе такая часть лучше монеты", f"с 2021 года да: AUC 0,5 {ci(U['W3']['today'])}; на Binance не показано"),
             ("V3", "no", "формула с обеими частями находит всё подложенное", f"связь двух RSI находит ({num(100 * Z['X20']['R']['both'], 0)} и {num(100 * Z['X35']['R']['both'], 0)} %), а один простой индикатор теряет ({num(100 * Z['R10']['R']['both'], 0)} %)")]
    s = load("planted_state_s2/out/report.json", need=False)
    w = dict(T1="сеть находит индикатор, который надо читать вместе с состоянием рынка", T2="формула с состоянием рынка находит его на тех же днях", T3="формула находит больше сети")
    words = dict(even=ci(U["W2"]["today"]), even_seen=sg(round(seen["known"], 3), 3))
    if not s:
        return dict(cells=cells, state=[(k, "wait", v, "") for k, v in w.items()], state_note="обучения идут", words=words)
    q, L = s["rules"], s["levels"]
    mark = {"finds the connection": "ok", "partly": "weak", "does not find it": "no"}
    share = lambda k: f"нашла {num(100 * max(0, L[k]['R']), 0)} % сигнала, плоская формула без состояния {num(100 * L['signed']['R'], 0)} %"  # noqa: E731
    d = s["differences"]["formula - net"]
    return dict(cells=cells, state=[("T1", mark[q["T1"]], w["T1"], share("net")), ("T2", mark[q["T2"]], w["T2"], share("formula")), ("T3", "ok" if q["T3"] else "no", w["T3"], ci(dict(mean=d["mean"], lo=d["ci"][0], hi=d["ci"][1])))],
                state_note={"ok": "сеть находит", "weak": "сеть находит частично", "no": "сеть не находит"}[mark[q["T1"]]], words=words)


def deeper():
    """mirror_net_s1: does a network find more in the formula's 43 inputs than the formula does? The words for every outcome were written before any number."""
    w = dict(M1="широкая сеть с зеркалом находит на входах формулы больше неё, Bitstamp с 2021 года", M2="то же, Binance", M3="зеркало помогает такой сети", M4="обученная сеть с зеркалом находит больше формулы, Bitstamp с 2021 года")
    r = load("mirror_net_s1/out/report.json", need=False)
    if not r:
        return dict(cells=[(k, "wait", v, "") for k, v in w.items()], note="считается")
    q, seen = r["rules"], r["seen"]["odd, 0.005"]
    part = float(np.mean(seen["found"])) / seen["known"]
    assert part < .1 and not any(q[k]["holds"] for k in w), "the row says: nothing found, and hardly anything could have been"
    limit = f"; из подложенного правила ценой {sg(seen['known'], 4)} эта проверка нашла лишь {num(100 * part, 0)} %"
    held, big = [k for k in ("M1", "M4") if q[k]["holds"]], [k for k in ("M1", "M4") if q[k]["today"]["lo"] >= .005]
    small = "; меньше +0,005, с которых эффект заметен"
    return dict(note="находит больше формулы" if big else "находит немного больше" if held else "не нашла, но и видит плохо",
                cells=[(k, "no" if not q[k]["holds"] else "ok" if q[k]["today"]["lo"] >= .005 or k == "M3" else "weak", v, f"{ci(q[k]['today'])}, минутой позже {ci(q[k]['later'])}" + (small if q[k]["holds"] and q[k]["today"]["lo"] < .005 and k != "M3" else limit if k == "M1" and not q[k]["holds"] else "")) for k, v in w.items()])


def searched():
    """state_search_s1: rules of the form "this input counts only while these two states hold", beside the direction formula."""
    r = load("state_search_s1/out/report.json")
    R, like, other = r["rules"], r["seen"]["member, 0.002"], r["seen"]["neighbour, 0.005"]
    n = re.search(r"= ([\d,]+) rules", (EXP / "state_search_s1/SPEC.md").read_text(encoding="utf-8"))[1].replace(",", " ")
    assert not R["S1"]["holds"] and not R["S2"]["holds"] and like["seen"] and not other["seen"]
    return [("S1", "no", "правила «вход считается, только пока держатся два состояния рынка» добавляют формуле точности, Bitstamp с 2021 года",
             f"{ci(R['S1']['today'])}, перебрано {n} правил; подложенное правило из этого списка ценой {sg(like['known'], 4)} нашлось, а с другими границами не нашлось и при {sg(other['known'], 4)}"),
            ("S2", "no", "то же, Binance", ci(R["S2"]["today"]))]


def fair_measure():
    """auc_fair_s1: inside a block the usual AUC flatters a bet on a reversal, on any market, the more the shorter the block. The night's six claims with a measure that compares only minutes far apart, and what a market without a signal gives on blocks of every length."""
    r, s = load("auc_fair_s1/out/report.json"), load("auc_fair_s1/out/short.json")
    C, H, k = r["claims"], {h: .5 + r["horizon"][h]["sign"]["fair"]["mean"] for h in ("15", "120", "240")}, s["back"].index(60)
    on, years = " on Binance", " in 2021-25"
    assert all(C[q]["stands"] for q in ("C1", "C1" + on, "C2", "C3", "C3" + on, "C4", "C4" + years, "C5", "C5" + years)) and not C["C2" + on]["stood"] and min(H["120"], H["240"]) > H["15"], "chapter 9 says: all six stand"
    two = lambda q, more, a, z: f"{a} {ci(C[q]['fair'][0])}, {z} {ci(C[q + more]['fair'][0])}; обычной мерой было {sg(C[q]['old'][0]['mean'], 4)} и {sg(C[q + more]['old'][0]['mean'], 4)}"  # noqa: E731
    since = "Bitstamp с 2021 года"
    cells = [("C1", "weak", "память дольше часа помогает угадать направление", two("C1", on, since, "Binance") + "; меньше +0,005, с которых эффект заметен"),
             ("C2", "weak", "периоды до суток лучше нынешних восьми входов", f"{since} {ci(C['C2']['fair'][0])}, было {sg(C['C2']['old'][0]['mean'], 4)}; на Binance не доказано ни одной мерой"),
             ("C3", "ok", "формула направления точнее RSI 30", two("C3", on, since, "Binance")), ("C4", "ok", "формула направления точнее сети", two("C4", years, "Binance", "2021–2025 годы")),
             ("C5", "ok", "RSI 30 без обучения точнее сети", two("C5", years, "Binance", "2021–2025 годы")),
             ("C6", "ok", "на два и четыре часа формула угадывает не хуже, чем на 15 минут", f"AUC {num(H['120'], 4)} и {num(H['240'], 4)} против {num(H['15'], 4)}")]
    rows = [dict(label=w, short=c, **{q: .5 + s["mean"][s["lengths"].index(n)][k][i] for i, q in enumerate(("old", "fair"))}) for n, w, c in (
        (450, "450 минут", "450 мин"), (1440, "сутки", "сутки"), (2880, "2 дня", "2 дня"), (7200, "5 дней", "5 дней"), (14851, "10 дней", "10 дней"))]
    assert rows[0]["old"] > .55 and rows[1]["old"] > .515 and abs(rows[-1]["old"] - .5) < .002 and max(abs(q["fair"] - .5) for q in rows) < .007 and s["markets"] == 48, "chapter 9 says: short blocks flatter, ten days hardly"
    return dict(cells=cells, rows=rows, words=dict(short_450=num(rows[0]["old"], 3), short_day=num(rows[1]["old"], 3), short_fair=num(rows[0]["fair"], 3), form_was=sg(C["C4"]["old"][0]["mean"], 4), form_net=ci(C["C4"]["fair"][0]), form_fair=sg(C["C4"]["fair"][0]["mean"], 4)))


def state_bars():
    """planted_state_s2: how much of a signal that must be read together with the state of the market each model finds on the same thirty days."""
    r = load("planted_state_s2/out/report.json")
    L, top, small = r["levels"], r["levels"]["oracle"]["auc"], float(np.mean(r["folds"]["small network"]))
    bars = [dict(label=w, short=c, tip=t, color=col, auc=v, top=top, v=(v - .5) / (top - .5)) for w, c, v, col, t in (
        ("Сеть с произведениями", "Малая сеть", small, "net", "раздельные части, произведения заданы явно, среднее трёх обучений"),
        ("Формула направления", "Формула", L["formula"]["auc"], "rule", "индикаторы и их произведения с состоянием рынка"), ("Деревья решений", "Деревья", L["trees"]["auc"], "rule", "на индикаторах и состоянии рынка"),
        ("Нынешняя сеть", "Сеть сейчас", L["net"]["auc"], "now", "модель проекта"), ("Её стартовая формула", "Её старт", L["start"]["auc"], "now", "восемь доходностей, до обучения сети"))]
    assert r["rules"] == {"T1": "does not find it", "T2": "finds the connection", "T3": True} and bars[1]["v"] > .7 and bars[3]["v"] < .2, "chapter 3 says: the network does not find it, the formula does"
    return bars


def takeover():
    """direction_formula_s1: the formula in one file and what its probability is worth. formula_net_s1: the formula against the network in other years, and both together."""
    r, s = load("direction_formula_s1/out/report.json"), load("formula_net_s1/out/report.json", need=False)
    q, L = r["rules"], load("direction_formula_s1/out/parity.json")
    same = max(abs(x["steps"][0] - x["length_s1"][0]) for x in L)
    assert not q["F0"]["holds"] and same < 1e-4 and q["F1"]["holds"] and q["F2"]["holds"] and r["beside"]["network, 23 Binance"]["lo"] < 0
    d2 = lambda x: ci(x, 2)  # noqa: E731
    cells = [("F0", "weak", "формула, собранная в одном файле, повторяет прежнюю", f"с первого раза нет: разница до {num(q['F0']['largest'], 3)} AUC; с прежним способом забывать старые дни совпадает до {num(same, 5)}"),
             ("F1", "weak", "её вероятности честны в среднем, Bitstamp с 2021 года", f"да: наклон {num(min(h['mean'] for h in q['F1']['horizons']), 2)}, честный равен 1; на Binance она слишком осторожна, {num(min(h['mean'] for h in r['beside']['honest, 23 Binance']), 1)}–{num(max(h['mean'] for h in r['beside']['honest, 23 Binance']), 1)}"),
             ("F2", "ok", "её вероятность точнее вероятности сети, Binance", f"{d2(q['F2'])} тысячных энтропии, лучше на {q['F2']['up']} блоках из {q['F2']['n']}; у сети против монеты {d2(r['beside']['network, 23 Binance'])}")]
    if s:
        n = s["rules"]
        a = lambda k: f"{ci(n[k]['today'], 2 if k == 'N3' else 4)}, лучше на {n[k]['today']['up']} блоках из {n[k]['today']['n']}"  # noqa: E731
        cells += [("N1", "ok" if n["N1"]["holds"] else "no", "формула точнее сети в 2021–2025 годах, Bitstamp", a("N1")), ("N2", "ok" if n["N2"]["holds"] else "no", "RSI 30 без обучения точнее сети там же", a("N2")),
                  ("N3", "ok" if n["N3"]["holds"] else "no", "вероятность формулы точнее вероятности сети там же", a("N3") + " тысячных энтропии"),
                  ("N4", "ok" if n["N4"]["holds"] else "no", "сеть знает то, чего не знает формула, все 38 блоков", f"вместе с сетью прибавка к формуле {ci(n['N4']['auc'])} AUC; независимую добавку сети от +0,005 проверка увидела бы")]
    else:
        cells += [(k, "wait", w, "") for k, w in (("N1", "формула точнее сети в 2021–2025 годах, Bitstamp"), ("N2", "RSI 30 без обучения точнее сети там же"), ("N3", "вероятность формулы точнее вероятности сети там же"), ("N4", "сеть знает то, чего не знает формула, все 38 блоков"))]
    return dict(cells=cells, read=s)


def years_result():
    """other_years_s3: HAR in the place of the network's forecast of the size, and what training adds to the direction, on 15 stretches of 2021 to 2025. The words for every outcome were written before any score was read."""
    w = dict(V1="размер движения: формула против прогноза нынешней сети", V2="формула против прогноза сети с поправкой масштаба", D1="обучение ничего не добавляет к регрессии, с которой сеть начинает")
    r = load("other_years_s3/out/report.json", need=False)
    if not r or not r["verdicts"]:
        return dict(note="обучения идут", cells=[(k, "wait", v, "") for k, v in w.items()], tip="Проверка на 15 блоках 2021–2025 годов идёт.", rows=None, head="простая формула точнее нынешней сети", lead="", words="", direction="")
    T, V = r["tests"], r["verdicts"]
    pp = lambda q: ci({k: 100 * q[k] for k in ("mean", "lo", "hi")}, 2) + " п.п."  # noqa: E731
    v1, v2, both = T["V1"], T["V2"], [T[f"direction, network - its start, {m}"] for m in ("today's move", "the later move")]
    kind = lambda k, q: "ok" if V[k] == "confirmed" else "rail" if q["lo"] >= q["effect"] else "short" if q["lo"] > 0 else "worse" if q["hi"] < 0 else "open"  # noqa: E731
    k1, k2, d = kind("V1", v1), kind("V2", v2), both[0]
    one = dict(ok=f"Формула точнее сети и здесь: {pp(v1)}, лучше на {v1['up']} из {v1['n']}. Порог +0,5 записали до обучения, он пройден.",
               rail=f"На 15 минутах формула точнее и здесь, {pp(v1)}, но на 10 или 20 минутах она может проигрывать. Правило не выполнено.",
               short=f"Выигрыш {pp(v1)} Но нижняя граница ниже записанного заранее порога +0,5: половину дали два блока.",
               open=f"Здесь преимущество формулы не доказано: {pp(v1)}", worse=f"Здесь точнее была сеть: {pp(v1)}")[k1]
    two = dict(ok=f"Сеть с поправкой масштаба она обгоняет на всех {v2['up']}, записанный заранее порог пройден: {pp(v2)}", rail=f"С поправкой масштаба сеть отстаёт на {pp(v2)}", short=f"С поправкой масштаба сеть отстаёт меньше, чем требовал порог: {pp(v2)}",
               open=f"Сеть с поправкой масштаба от формулы не отличить: {pp(v2)}", worse=f"Сеть с поправкой масштаба точнее формулы: {pp(v2)}")[k2]
    equal = V["D1"] == "equal"
    room = float(re.search(r"within ±([\d.]+)", (EXP / "other_years_s3/SPEC.md").read_text(encoding="utf-8"))[1])
    start, when, aside = "к логистической регрессии на восьми последних доходностях, с которой сеть начинает", "на 15 блоках 2021–2025 годов", load("other_years_s3/out/after.json")["training, today"]["all 38"]
    three = (f"Обучение почти ничего не добавляет {start}: {ci(d)} AUC {when}." if equal else f"Обучение немного добавляет {start}: {ci(d)} AUC {when}." if min(q["lo"] for q in both) > 0 else
             f"Обучение ухудшает формулу, с которой сеть начинает: {ci(d)} AUC {when}." if max(q["hi"] for q in both) < 0 else f"Обучение почти ничего не добавляет {start}: {ci(aside)} AUC на {aside['n']} блоках. Это подсчёт после проверки: записанное заранее правило на 15 блоках 2021–2025 годов не прошло (граница {sg(d['hi'], 4)}, допуск {num(room, 3)}).")
    S = load("other_years_s3/out/scores.json")
    rows = [dict(day=q["day"], none=q["none"][1], scale=q["scale"][1], har=q["har"][1]) for q in sorted(S.values(), key=lambda q: q["day"])]
    assert len(rows) == 15 and abs(sum(q["har"] - q["none"] for q in rows) / 15 - v1["mean"]) < 1e-9
    assert equal or d["hi"] > room, "the sentence about the direction names the bound that was missed"
    yes = lambda k: "ok" if k == "ok" else "no"  # noqa: E731
    return dict(note=dict(ok="формула точнее и в другие годы" if k2 == "ok" else "лучше всех сеть с поправкой" if k2 == "worse" else "формула точнее, поправка близка", rail="на 15 минутах да, правило нет", short="точнее, но главный порог не пройден", open="не подтвердилось", worse="точнее была сеть")[k1],
                cells=[("V1", yes(k1), w["V1"], pp(v1)), ("V2", yes(k2), w["V2"], pp(v2)), ("D1", "ok" if equal else "no", w["D1"], ci(d) + f"; без скачка последней цены {ci(both[1])}")],
                tip=dict(ok=f"На 15 блоках 2021–2025 годов подтвердилось: {pp(v1)}" + ("" if k2 == "ok" else " Поправка масштаба там лучше формулы." if k2 == "worse" else " Поправка масштаба там почти не хуже."), rail="На 15 блоках 2021–2025 годов правило не выполнено.", short=f"Но порог, записанный заранее, в 2021–2025 годах не пройден: {pp(v1)} Поэтому умолчание пока не меняется.",
                         open=f"На 15 блоках 2021–2025 годов не подтвердилось: {pp(v1)}", worse=f"На 15 блоках 2021–2025 годов точнее была сеть: {pp(v1)}")[k1],
                rows=rows, head="простая формула точнее нынешней сети" if k1 in ("ok", "rail", "short") else "на Binance формула точнее сети, в другие годы это не подтвердилось",
                lead=dict(ok=" На 15 блоках 2021–2025 годов она тоже точнее.", rail="", short=f" В 2021–2025 годах она точнее на {v1['up']} блоках из {v1['n']}.", open=" На 15 блоках 2021–2025 годов это не подтвердилось.", worse=" На 15 блоках 2021–2025 годов точнее была сеть.")[k1],
                words=f"{one} {two}", direction=" " + three)


def coins():
    """many_coins_s1: many coins instead of one, a model on top of their formulas, and the second look on days nobody had scored. The words for every outcome of the second look were written before its numbers."""
    S, A, T = (load(f"many_coins_s1/out/{n}.json") for n in ("slow", "fast", "second"))
    B, G, new, late = S["rows"], A["rules"], T["tenth, a model on top, all eight"], T["AUC, a model on top, all eight"]["diff"][4]
    old, one = (A["tenth"][f"{f}, all eight"] for f in ("a model on top", "alone"))
    assert [k for k, v in A["holm"].items() if v < .05] == ["F4"] and G["F4"]["lo"] > 0 and max(r["gross"] for q in (old, one) for r in q[:2]) < 5 and max(B, key=lambda k: B[k]["sharpe"]) == "trend, bitcoin", "the words of chapter 10 say so"
    est = lambda q: dict(est=q["gross"], lo=q["ci"][0], hi=q["ci"][1])  # noqa: E731
    gain = [dict(label=w, short=c, tip=t, old=trio(G[k]), new=trio(T[f"AUC, {f}"]["diff"][j])) for k, f, j, w, c, t in (
        ("F1", "with the others, bitcoin", 0, "Биткоин, видно и другие монеты", "Биткоин и другие", "прогноз на 15 минут; видны ещё семь монет"), ("F2", "a model on top, bitcoin", 0, "Биткоин, модель сверху", "Биткоин, модель", "прогноз на 15 минут"),
        ("F3", "one for all, all eight", 4, "Восемь монет, одна формула на всех", "Одна на всех", "среднее по восьми монетам и четырём срокам"), ("F4", "a model on top, all eight", 4, "Восемь монет, модель сверху", "Модель сверху", "среднее по восьми монетам и четырём срокам"))]
    tenth = [dict(label=w, one=est(one[j]), old=est(old[j]), new=est(new[j]), calls=new[j]["calls"]) for j, w in enumerate(("15 минут", "час", "4 часа", "сутки"))]
    days = [dict(label=w, short=c, v=B[k]["sharpe"], many=m, year=100 * B[k]["year"], fall=100 * B[k]["fall"], lo=B[k]["ci"][0], hi=B[k]["ci"][1]) for k, w, c, m in (
        ("hold bitcoin", "Держать биткоин", "Держать биткоин", 0), ("hold the market", "Держать 20 монет", "Держать 20 монет", 1), ("trend, bitcoin", "Тренд, один биткоин", "Тренд, биткоин", 0), ("trend, each coin", "Тренд, 20 монет", "Тренд, 20 монет", 1),
        ("learned, bitcoin", "Обученная формула, один биткоин", "Формула, биткоин", 0), ("learned, each coin", "Обученная формула, 20 монет", "Формула, 20 монет", 1), ("learned, each coin, a model on top", "Модель сверху, 20 монет", "Модель сверху", 1))]
    s1, s2, stays, acc, hold = T["rules"]["S1"], T["rules"]["S2"], T["rules"]["lead_stays"], T["account, a model on top, all eight"], T["account, hold, all eight"]
    head = {"pays": "прогноз на сутки окупил комиссию и на новых днях", "earns": "прогноз на сутки зарабатывает, но комиссию не доказал"}.get(s2, "прогноз чуть точнее, прибыль на сутках не доказана" if stays else "на новых днях комиссию не окупил ни один вариант")
    assert stays or max(r["gross"] for k, q in T.items() if k.startswith("tenth, ") for r in q) < 20, "the heading of chapter 10 says that nothing pays on the new days"
    lead = f"До июля 2025 она точнее формулы одной монеты: {ci(G['F4'])} AUC. На новых днях это " + ("подтвердилось" if s1 else "не подтвердилось") + f": {ci(late)}."
    words = dict(coin_head=head, coin_lead=lead,
                 coin_tenth=f"До часа прогноз приносит меньше четверти комиссии. На сутки модель сверху давала {num(old[3]['gross'], 0)} б.п., но этот случай выбран после расчёта, лучший из 32. На {T['days']} новых днях в среднем {sg(new[3]['gross'], 0)} б.п. на сделку: "
                            + ("больше комиссии даже с учётом разброса." if s2 == "pays" else "больше комиссии, но разброс слишком велик для вывода." if stays else "зацепка отпала.")
                            + f" Счёт по этим сигналам: {sg(100 * acc['total'], 0)}\u00a0%, просто держать те же монеты: {sg(100 * hold['total'], 0)}\u00a0%.",
                 coin_sharpe=f"Лучше всех один биткоин по тренду: {num(B['trend, bitcoin']['sharpe'], 2)}. С двадцатью монетами {num(B['trend, each coin']['sharpe'], 2)}, но разница в пределах шума.")
    d2 = lambda q: ci(dict(diff=q["diff"], lo=q["ci"][0], hi=q["ci"][1]), 2, "diff")  # noqa: E731
    cells = dict(
        days=[(k, "no", w, d2(S["rules"][k])) for k, w in (("D1", "тренд на 20 монетах против тренда на биткоине, по Шарпу после издержек"), ("D2", "формула для биткоина, которой видны другие монеты, против формулы без них"), ("D3", "обученная формула на 20 монетах против неё же на биткоине"),
                                                           ("D4", "модель сверху против формул без неё"), ("D5", "модель сверху против «держать 20 монет»"))],
        minutes=[("F1", "no", "биткоин, 15 минут: видны и другие монеты", ci(G["F1"])), ("F2", "no", "биткоин, 15 минут: модель сверху", ci(G["F2"]) + "; с поправкой на десять правил не доказано"), ("F3", "no", "восемь монет: одна формула на всех", ci(G["F3"])),
                 ("F4", "ok" if s1 else "weak", "восемь монет: модель сверху", ci(G["F4"]) + ("" if s1 else "; на новых днях не подтвердилось")), ("F5", "no", "счёт с моделью сверху против «держать восемь монет», по Шарпу", ci(G["F5"], 2))],
        new=[("S1", "ok" if s1 else "no", "восемь монет: модель сверху точнее формулы одной монеты", ci(late)), ("S2", {"pays": "ok", "earns": "weak"}.get(s2, "no"), "самая уверенная десятая часть прогнозов на сутки окупает 20 б.п.", ci(dict(mean=new[3]["gross"], lo=new[3]["ci"][0], hi=new[3]["ci"][1]), 0) + " б.п. до издержек")])
    note = dict(days="одним биткоином не хуже", minutes="точнее, но не прибыльнее" if s1 else "прибавка не подтвердилась", new={"pays": "окупает", "earns": "зарабатывает, комиссия не доказана"}.get(s2, "остаётся зацепкой" if stays else "комиссию не окупает"))
    tip = f"Модель поверх формул восьми монет до июля 2025 точнее формулы одной: {ci(G['F4'])} AUC; на новых днях {ci(late)}. " + words["coin_tenth"]
    return dict(gain=gain, tenth=tenth, days=days, words=words, cells=cells, note=note, lane=1 if stays else 0, tip=tip)


def tests(uns, sn, pol, sl, lp, dh, fr, tm, sh, nul, fair, skip, own, luck, yard, cond, money, delay, plus, later, audit, edge, stored, avg, pairs, years, blind, form, turned, swap, deep, found, measure, many):
    """The rows of the overview: every rule that was written before its run. s: ok, weak (held, with a caveat of the check), no, wait."""
    d4 = lambda r, m="diff": ci(r, 4, m)  # noqa: E731
    d2 = lambda r: ci(r, 2, "diff")  # noqa: E731
    seeds = lambda k: "; со случайностью старта [{}; {}]".format(*(sg(x, 2) for x in sl[k]["seeds_and_days"]))  # noqa: E731
    row = lambda name, sub, note, cells: dict(name=name, sub=sub, note=note, cells=[dict(t=t, s=s, w=w, r=r) for t, s, w, r in cells])  # noqa: E731
    no = lambda ok: "ok" if ok else "no"  # noqa: E731
    F, S, W, U, B = pol["tests"], dh["stop"]["tests"], dh["walk"]["tests"], uns["tests"], sn["tests"]
    lvl = lp["kinds"]
    fair_cells = [("P1", "wait", "градиент с тем же бюджетом против случайного перебора", ""), ("P2", "wait", "он же против учебных периодов", ""),
                  ("P3", "wait", "градиент после перебора", "")]
    fair_note = "ещё не закончено"
    if fair:
        by = {v["test"]: v for v in fair["tests"].values()}
        held = {k: by[k]["all"]["lo"] > 0 and (k != "P2" or by[k]["all"]["mean"] >= .002) for k in by}
        assert held == dict(P1=False, P2=True, P3=False) and by["P2"]["years"]["lo"] < 0, "the words of chapter 6 say otherwise"
        fair_cells = [(k, "weak" if held[k] else "no", w, ci(by[k]["all"]) + (f"; если считать целыми годами, {ci(by[k]['years'])}; без скачка последней цены не устояла" if held[k] else "")) for (k, _, w, _) in fair_cells]
        fair_note = "обучение догнало перебор"
    pc = lambda r: f"{100 * r['value']:.0f} % [{100 * r['lo']:.0f}; {100 * r['hi']:.0f}]"  # noqa: E731
    L = later and later["tests"]
    late_cells = [(k, "wait" if not later else "weak" if L[k]["passed"] else "no", w, ci(L[k]) if later else "") for k, w in (
        ("L1", "глубокая сеть, обученная без скачка, против обученной на нём"), ("L2", "она же против простой модели, обученной без скачка"))]
    pv = lambda p: f"p = {num(p, 4 if p < .01 else 3)}"  # noqa: E731
    late_rule = "; эту проверку записали после первой, на тех же годах"
    null_cells = [("N1", "weak" if nul["first"]["N1"]["passed"] else "no", "ручной поиск против случайных моментов, по Шарпу", pv(nul["first"]["N1"]["p"]) + "; такая проверка сама ошибается втрое чаще, чем должна"),
                  ("N2", "weak" if nul["first"]["N2"]["passed"] else "no", "сеть на прибыли против случайных моментов, по Шарпу", pv(nul["first"]["N2"]["p"]) + "; та же оговорка"),
                  ("N3", "wait", "весь ручной поиск на рынках без тренда", ""), ("N4", "weak" if nul["mean"]["N4"]["passed"] else "no", "сеть на прибыли, по среднему доходу", pv(nul["mean"]["N4"]["p"]) + late_rule)]
    if nul["search"]:
        null_cells[2] = ("N3", "weak" if nul["search"]["N3"]["passed"] else "no", "весь ручной поиск на рынках без тренда", pv(nul["search"]["N3"]["p"]) + late_rule)
    null_cells.append(("N5", "wait", "сеть на прибыли, обученная заново на рынках без тренда", ""))
    null_note = "у сети проверка не закончена"
    if nul["net"]:
        held5, near = nul["net"]["N5"]["passed"], [r["p"] for r in nul["margin"]["rows"].values()]
        null_cells[-1] = ("N5", "weak" if held5 else "no", null_cells[-1][2], f"p от {num(min(near), 3)} до {num(max(near), 3)}, смотря как округлять" + late_rule)
        null_note = "у сети лучше, но запас мал" if held5 else "может быть удачей"
    lz = {v["test"]: v for v in luck["tests"].values()}
    false = lambda k: f"без умения в лучших 5 % оказывается {num(100 * lz[k]['share'], 1)} % [{num(100 * lz[k]['lo'], 1)}; {num(100 * lz[k]['hi'], 1)}]"  # noqa: E731
    assert [lz[k]["verdict"] == "needs a repair" for k in ("Z1", "Z2", "Z3", "Z4")] == [True, False, False, False]
    skip_cells, skip_note = [(k, skip[k]["s"], w, skip[k]["r"]) for k, w in (("S1", "19 индикаторов на вход направления в нынешней сети"), ("S2", "при этом размер движения не портится"))], skip["note"]
    held_by = lambda p, d: "{}–{} %, девять групп на двух биржах".format(*(num(100 * f(r[p]["t, one scale"] for k, m in cond.items() if k not in ("V1", "V2") for r in m["groups"].values()), d) for f in (min, max)))  # noqa: E731
    return [
        row("Новые дни", "лучшие модели ночи", "направление не лучше, размер лучше", [
            ("U1", no(U["U1"]["passed"]), "направление: лучшая смесь против нынешней сети", ci(U["U1"])),
            ("U2", no(U["U2"]["passed"]), "направление: свежие дни против нынешней сети", ci(U["U2"])),
            ("U3", no(U["U3"]["passed"]), "направление: смесь против одних свежих дней", ci(U["U3"])),
            ("U4", "weak" if U["U4"]["passed"] else "no", "размер движения: сети на восьми годах против нынешней", ci(U["U4"]) + "; почти столько же даёт простая формула")]),
        row("Сеть на прибыли", "позиция каждый час", "ручной поиск не обогнала", [
            ("P1", "no", "обучаемые периоды против ручного поиска", d2(pol["first"]["P1"])), ("P2", "no", "обучаемые периоды против учебных", d2(pol["first"]["P2"])),
            ("P3", "weak", "произведения индикаторов против линейной сети", d2(pol["first"]["P3"])),
            *[(k, "weak" if F[k]["holds"] else "no", w, d2(F[k]) + seeds(k)) for k, w in (("F1", "повтор с другим стартом: произведения против линейной"), ("F2", "то же до издержек"),
                                                                                         ("F3", "то же с учебными периодами"), ("F4", "против ручного поиска"))]]),
        row("Выбор момента", "против случайного", null_note, null_cells),
        row("Случайные сделки", "честно ли сравнение", "по доходу ошибается вдвое чаще", [
            ("Z1", "no", "обычная стратегия, по доходу", false("Z1")), ("Z2", "ok", "обычная стратегия, по Шарпу без издержек", false("Z2")),
            ("Z3", "ok", "позиция по волатильности, по доходу", false("Z3")), ("Z4", "weak", "позиция по волатильности, по Шарпу без издержек", false("Z4") + "; чуть ниже порога 7,5 %")]),
        row("Вход минутой позже", "честная цена входа", "на Binance почти всё остаётся", [
            ("K1", "weak" if delay["K1"]["holds"] else "no", "нынешняя сеть, вход со следующей минуты, Binance", f"остаётся {pc(delay['K1'])} угадывания; следующая минута открывается той же ценой, иначе быть не могло"),
            ("K2", no(delay["K2"]["holds"]), "то же, ещё минутой позже", f"остаётся {pc(delay['K2'])}"),
            ("K3", no(delay["K3"]["holds"]), "на Bitstamp 2018–2020 часть угадывания — скачок цены", f"первая минута ожидания стоит на {pc(delay['K3'])} угадывания больше второй"),
            ("K4", "weak" if delay["K4"]["holds"] else "no", "простая модель, обученная без скачка, точнее на Binance", ci(delay["K4"], 4, "value") + "; прибавка маленькая, по одной подгонке на модель"), *late_cells]),
        row("Направление и размер", "вместе", "не окупаются", [*[(k, no(edge["tests"][h]["passes"]), f"сделки на {w}, где ожидаемое движение больше издержек", f"{ci(edge['tests'][h], 0)} б.п. после издержек, сделок {edge['tests'][h]['n']}")
                                                                   for k, h, w in (("E1", "15 min", "15 минут"), ("E2", "60 min", "час"), ("E3", "240 min", "четыре часа"))],
                                                                 ("E4", "weak" if edge["tests"]["E4"]["passes"] else "no", "отбор по ожидаемому движению против отбора по уверенности", f"{ci(edge['tests']['E4'], 1)} б.п. до издержек на Bitstamp; на Binance не видно")]),
        row("Без скачка цены", "выводы этой ночи", "два устояли, третий не доказан", [(k, {"stands": "ok", "shrinks": "weak", "falls": "no"}[audit[k]["verdict"]], w, f"{ci(audit[k])}, было {was}" + ("; больше не доказано" if audit[k]["verdict"] == "falls" else "")) for k, w, was in (
            ("A1", "свежие дни обучения, направление, Bitstamp", ci(fr["ind: refit - layout"], 4, "diff")), ("A2", "обученные периоды против учебных", ci(by["P2"]["all"]) if fair else ""),
            ("A3", "долгое обучение против ранней остановки", d4(S["S3"])))]),
        row("Старые выводы", "без скачка цены", "все три устояли, два хрупки", [(k, s, w, f"{ci(stored[f]['15']['l'])}, было {ci(stored[f]['15']['t'])}" + more) for k, s, f, w, more in (
            ("C1", "weak", "three seeds averaged - the mean seed", "среднее трёх обучений тогдашней сети против одного, Bitstamp, начало 2023", "; хрупко: пять блоков с общими днями обучения"),
            ("C2", "weak", "logistic - network", "простая модель против тогдашней сети, Bitstamp, начало 2023 и зима 2023/24", "; хрупко: у блоков общие дни обучения"),
            ("C3", "ok", "network - 0.5", "тогдашняя сеть (среднее трёх обучений) против монеты, те же дни", ""))]),
        row("Усреднение сетей", "несколько обучений", "нынешней сети почти не помогает", [
            ("E1", no(avg["passed"]["E1"]), "направление: среднее нескольких обучений против одного, Binance", f"{ci(avg['tests']['direction, AUC: average - single']['15'])}, нужно +0,005; прежней сети помогало: {ci(avg['tests']['direction, AUC: the network before D-073, three seeds - single, the same five']['15'])}"),
            ("E2", no(avg["passed"]["E2"]), "размер движения: то же", f"{ci(avg['tests']['size, CRPSS: average - single']['15'])}, нужно +0,002"),
            ("E3", no(avg["passed"]["E3"]), "простая формула размера против среднего нескольких сетей", f"{ci(avg['tests']['size, CRPSS: HAR - average']['15'])}; лучше на {avg['tests']['size, CRPSS: HAR - average']['15']['up']} блоках из {avg['tests']['size, CRPSS: HAR - average']['15']['n']}")]),
        row("Соседние блоки", "верен ли интервал", "слабым эффектам не верить", [
            ("R1", no(pairs["rules"]["R1"]), "общие дни обучения почти не связывают блоки", f"прибавка к связи {ci(pairs['R1'], 2)}, если блоки стоят через три и дальше; для соседних вопрос открыт"),
            ("R2", no(pairs["rules"]["R2"]), "соседние блоки связаны слабо", f"связь {ci(pairs['R2'], 2)}, нужно было меньше 0,33"),
            ("R3", no(pairs["rules"]["R3"]), "интервал 95 % по пяти соседним блокам верен хотя бы в 90 % случаев", f"верен в {num(100 * pairs['R3']['mean'], 0)} %")]),
        row("Удача перебора", "лучший из 17 вариантов", "10 дней мало", blind["cells"]),
        row("Другие годы", "15 блоков 2021–2025", years["note"], years["cells"]),
        row("Издержки в таблице", "вопрос L", "считать надо, способ не выбран", [
            ("Y1", "weak" if yard["A"]["Y1"] else "no", "после издержек зарабатывают хотя бы три строки с прогнозом", f"{yard['A']['forecast_rows_that_earn']} из {yard['A']['forecast_rows']}, но шесть из них держат биткоин, пока он рос"),
            ("Y2", "weak" if yard["A"]["Y2"] else "no", "Шарп после издержек ставит убыточные строки в порядке потерь", f"не в том порядке {num(100 * yard['A']['wrong_pairs'], 1)} % пар, можно было 5 %"),
            ("Y3", "weak" if yard["A"]["Y3"] else "no", "нынешний порядок хоть как-то связан с деньгами после издержек", f"связь {sg(yard['A']['rank_corr_a_money'], 2)}, может быть случайной; на втором наборе {sg(yard['B']['rank_corr_a_money'], 2)}")]),
        row("Глубина и годы", "восемь лет минут", "помогло только долгое обучение", [
            *[(k, no(W[k]["passes"]), w, d4(W[k])) for k, w in (("W1", "направление: глубокая сеть против линейной"), ("W2", "то же с 2023 года"), ("W3", "размер движения"), ("W4", "то же с 2023 года"))],
            *[(k, no(S[k]["passes"]), w, d4(S[k])) for k, w in (("S1", "направление после долгого обучения"), ("S2", "то же с 2023 года"), ("S3", "долгое обучение против ранней остановки"))]]),
        row("Периоды", "учить или перебирать", "обучение не лучше перебора", [(k, no(lp["tests"][k]), w, ci(lvl[a]["diff"][p]["all"])) for k, a, p, w in (
            ("L1", "dir", "learned - textbook", "направление: обученные против учебных"), ("L2", "dir", "learned - search", "направление: обученные против перебора"),
            ("L3", "var", "learned - textbook", "размер: обученные против учебных"), ("L4", "var", "learned - search", "размер: обученные против перебора"))]),
        row("Периоды, повтор", "равный бюджет", fair_note, fair_cells),
        row("Малая сеть", "раздельные части", "размер лучше, направление нет", [("H1", "weak", "размер движения против нынешней сети", f"по правилу {sg(B['H1']['diff'], 4)} к сети как есть; при равном масштабе, посчитано после результатов, {d4(sn['same_scale']['H1'])}"),
                                              *[(k, no(B[k]["verdict"] != "fails"), w, d4(B[k])) for k, w in (("H2", "направление против нынешней сети"), ("H3", "направление против простой модели"))]]),
        row("Свежие дни", "возраст обучения", "видно на Bitstamp, не на Binance", [("F1", "weak" if fr["ind: refit - layout"]["passes"] else "no", "направление, Bitstamp", d4(fr["ind: refit - layout"]) + "; на Binance не видно"),
                                              ("F2", no(fr["size: refit - layout"]["passes"]), "размер движения", d4(fr["size: refit - layout"]))]),
        row("Минута сделки", "ждать лучшей цены", "с 2023 года экономия не доказана", [("M1", no(tm["M1"]), "любая сделка, с 2023 года", ci(tm["tests"]["sym uninformed late"], 2) + " б.п."),
                                                  ("M2", no(tm["M2"]), "сделки медленных правил, с 2023 года", ci(tm["tests"]["sym rules late"], 2) + " б.п.")]),
        row("Форма разброса", "нормальная или своя", "крупные движения описаны вернее", [
            ("S1", no(sh["S1"]["passed"]), "своя форма против нормальной, Bitstamp", ci(sh["S1"])), ("S2", no(sh["S2"]["passed"]), "тяжёлые хвосты против нормальной, Bitstamp", ci(sh["S2"])),
            ("S3", no(sh["S3"]["passed"]), "своя форма вокруг прогноза нынешней сети, Binance", ci(sh["S3"])),
            ("V1", no(cond["V1"]), "интервал 99 % с тяжёлыми хвостами в тихие и бурные минуты", f"в среднем по блокам держит {held_by('99', 1)}"), ("V2", "weak" if cond["V2"] else "no", "интервал 90 % там же", f"в среднем по блокам держит {held_by('90', 1)}, можно от 87 до 93 %; в отдельных блоках часто мимо")]),
        row("Формула точнее", "размер движения", "на Binance прибавка не доказана", [(k, s if plus[k]["passed"] else "no", w, ci(plus[k]) + more) for k, s, w, more in (
            ("H1", "weak", "все добавки к формуле, Bitstamp", "; едва выше порога +0,002"), ("H2", "ok", "учить её на годе вместо трёх недель, Bitstamp", ""),
            ("H3", "ok", "деревья вместо линейной формулы, Bitstamp", ""), ("H4", "ok", "все добавки к формуле, Binance", ""))]),
        row("Деньги из размера", "доля по прогнозу", "хуже, чем просто держать", [
            ("D1", no(money["D1"]["passed"]), "доля биткоина по прогнозу размера против «просто держать», по Шарпу", ci(money["D1"], 2, "diff")),
            ("D2", no(money["D2"]["passed"]), "хороший прогноз размера против простого среднего за 30 дней, по Шарпу", ci(money["D2"], 2, "diff"))]),
        row("Покупка после обвала", "четыре условия сразу", "прибыль была, теперь около нуля", [("✕4", "weak", "все четыре условия выполнены, последнее только по знаку", "прибыль зависит от цены исполнения")]),
        row("Индикаторы на вход", "в нынешней сети", skip_note, skip_cells),
        row("Память дольше часа", "направление", "помогает мало", memory_cells()),
        row("Один индикатор", "против сети", "RSI без обучения точнее сети", form["cells"]["one"]),
        row("Сверх одного RSI", "состояние рынка", "есть, но немного", form["cells"]["more"]),
        row("Длина истории", "формула направления", "30 дней ей мало", form["cells"]["long"]),
        row("Сделки длиннее", "от 15 минут до суток", "до двух часов нет, дальше неясно", form["cells"]["hold"]),
        row("Подложенный сигнал", "нынешняя сеть", own["note"], own["cells"]),
        row("Формула вместо сети", "вероятность и другие годы", "точнее сети и в другие годы", swap["cells"]),
        row("Рынок в зеркале", "настоящие цены", "связи двух RSI там не видно", turned["cells"]),
        row("Сеть вместо формулы", "на тех же входах", deep["note"], deep["cells"]),
        row("Правила двух условий", "добавка к формуле", "полезных не нашлось", found),
        row("Сигнал с состоянием", "искусственный рынок", turned["state_note"], turned["state"]),
        row("Честная мера", "не льстит развороту", "все шесть выводов устояли", measure["cells"]),
        row("Много монет, дни", "решение раз в день", many["note"]["days"], many["cells"]["days"]),
        row("Много монет, минуты", "и модель сверху", many["note"]["minutes"], many["cells"]["minutes"]),
        row("Много монет", "новые дни", many["note"]["new"], many["cells"]["new"])]


def main():
    uns, pool, har = load("unseen_days_s2/out/report.json"), load("unseen_days_s2/out/pool.json"), load("unseen_days_s2/out/har.json")
    ex, sn = load("deep_history_s1/out/extra.json"), load("seriesnet_s1/out/report.json")
    dh = dict(walk=load("deep_history_s1/out/walk.json"), stop=load("deep_history_s1/out/stop.json"))
    lp, fr, tm = load("learned_periods_s1/out/report.json"), load("freshness_s1/out/report.json"), load("timing_s1/out/report.json")
    fu, first, sl = load("policynet_s1/out/followup.json"), load("policynet_s1/out/result.json"), load("policynet_s1/out/seedluck.json")["tests"]
    curves, fills, over = load("hyp_night_v1/curves.json"), load("tail_reversal_s1/out/fills.json"), load("slow_money_s1/spot_overlay.json")
    exact, shape, extra, need = load("policynet_s1/out/exact.json")["rows"], load("shape_s1/out/report.json"), load("shape_s1/out/extra.json")["Binance, network"], load("hyp_night_v1/power.json")
    sh = dict(S1=shape["bitstamp"]["tests"]["emp - gauss, 15 min"], S2=shape["bitstamp"]["tests"]["t - gauss, 15 min"], S3=shape["binance"]["net"][f"{shape['arm_for_S3']} - gauss, 23 blocks"])
    nul = dict(first=load("timing_null_s1/out/report.json")["tests"], mean=load("timing_null_s1/out/report_mean.json"), search=load("timing_null_s1/out/search_null.json", need=False),
               net=load("timing_null_s1/out/net_null.json", need=False), margin=load("timing_null_s1/out/net_null_margin.json", need=False))
    luck = load("null_size_s1/out/report.json")
    if nul["net"] and nul["net"]["markets"] < 200:                                      # the rule asks for at least 200 markets
        nul["net"] = None
    fair, stage1 = load("learned_fair_s1/out/report.json", need=False), load("ind_skip_s2/out/stage1.json")
    if fair and fair["quarters"] < 26:
        fair = None
    pol = dict(tests=fu["tests"], first=first["tests"])
    yard, rails, seeds, cond = load("yardstick_s1/out/verdicts.json"), load("yardstick_s1/out/rails.json"), load("yardstick_s1/out/seeds.json"), load("shape_s1/out/conditional.json")
    skip, own, years, blind = skip_result(), planted_result(), years_result(), chance()
    form, turned, swap, deep, measure, many = formulas(), mirror(), takeover(), deeper(), fair_measure(), coins()
    own["bars"]["S20"] = state_bars()
    near, wide = load("fold_corr_s1/out/report.json"), load("fold_corr_s1/out/extra.json")      # how far an interval over neighbouring blocks can be trusted
    held, sign = wide["coverage by distance, without the skill itself"], sorted(v[1] for v in wide["a clear result over five folds has the sign of all the other blocks"]["neighbours"]["by_pair"].values())
    cover = [dict(label=w, short=s, v=100 * held[k]["coverage"], far=far) for k, w, s, far in (("5 folds, 1 apart", "5 соседних блоков", "5 соседних", 0), ("9 folds, 1 apart", "9 соседних блоков", "9 соседних", 0),
                                                                                              ("14 folds, 1 apart", "14 соседних блоков", "14 соседних", 0), ("5 folds, 36 apart", "5 блоков, между ними год", "5 через год", 1))]
    assert near["rules"] == dict(R1=True, R2=False, R3=False) and 85 > cover[0]["v"] > cover[1]["v"] > cover[2]["v"] > 70 and cover[3]["v"] > 92 and len(sign) == 11 and sign[0] < .8 and sign[1] > .9, "chapter 9: neighbours below 85 %, a year apart almost as promised, the sign right for ten of eleven comparisons"
    delay, jumps, plus, later = load("delay_s1/out/report.json"), load("delay_s1/out/extra.json"), load("har_plus_s1/out/report.json"), load("later_move_s2/out/report.json", need=False)
    edge, edge2 = load("edge_size_s1/out/report.json"), load("edge_size_s1/out/extra.json")
    acc = edge2["account"]                                                               # what the account does in a year, every trade with all of it
    pays = [dict(c=float(c), n=q["n_year"], net=q["net"], v=acc[c]["since 2019"]["account"], late=acc[c]["since 2022"]["account"], sum=acc[c]["since 2019"]["sum"], bin=acc[c]["Binance"]["account"] if acc[c]["Binance"]["n"] else None)
            for c, q in edge["cost"]["15 min"].items()]
    assert not any(edge["tests"][k]["passes"] for k in ("15 min", "60 min", "240 min")) and edge["tests"]["E4"]["passes"] and pays[0]["v"] > 100 and max(pays[1][k] for k in ("v", "late", "bin")) < 0
    be = load("yardstick_s1/out/breakeven.json")                                         # the cost per side at which every row of the leaderboard comes out at zero
    even = [dict(set=t, name=r["strategy"], v=r["even"], lo=r["lo"], hi=r["hi"], n=round(r["trades"]), few=r["kind"] == "few") for t in "AB" for r in be[t]["rows"] if r["kind"] == "trades" or r["kind"] == "few" and r["trades"] >= 10]
    live, lead = [r for r in even if not r["few"]], [next(r for r in be[t]["rows"] if r["kind"] == "trades") for t in "AB"]
    assert len(live) == be["A"]["trading"] + be["B"]["trading"] and max(r["v"] for r in live) < 1 and sum(r["hi"] > 2.5 for r in live) == 1 and max(r["hi"] for r in live) < 10, "the text says: none is estimated to pay one basis point, one interval reaches far"
    gone = load("bounce_audit_s1/out/losses.json")
    assert gone["A2 learned periods over the textbook"]["to 2020"]["lo"] > 0 > gone["A2 learned periods over the textbook"]["since 2021"]["lo"] and min(gone["A1 by year, later move"].values()) > 0 and len(gone["A1 by year, later move"]) == 8, "chapters 6 and 7"
    assert .6 < gone["S1 depth over linear, new stop rule"]["all"]["loss"] / gone["S1 depth over linear, new stop rule"]["all"]["today"] < .67, "chapter 7: almost two thirds"
    assert all(edge2["binance"][f"{k}, top 1%"]["difference"]["lo"] < 0 < edge2["binance"][f"{k}, top 1%"]["difference"]["hi"] for k in ("this study's model", "the default network")), "the overview says: not seen on Binance"
    old = {c: (sum(v for y, v in r.items() if int(y) < 2022), sum(r.values())) for c, r in edge2["by_year"].items()}
    assert all(a > .8 * b > 0 for c, (a, b) in old.items() if float(c) >= 2), "the text says: the gains on the right were mostly made before 2022"
    audit = load("bounce_audit_s1/out/report.json")
    redo, aside = {k[:2]: v for k, v in audit["tests"].items()}, audit["beside"]              # the night's findings with the move counted from one minute later
    assert [redo[k]["verdict"] for k in ("A1", "A2", "A3")] == ["stands", "falls", "stands"] and aside["S1 sym new - lin new, tl"]["lo"] < 0, "chapters 6, 7 and 10 say: two of three stand, depth does not"
    stored = load("stored_audit_s1/out/report.json")                                     # the project's older findings on the same file, the move counted from one minute later
    assert set(stored["rules"].values()) == {"stands"} and stored["break_even_correlation"]["C3"] > stored["shared_training_bars"]["C3"] and all(
        stored["break_even_correlation"][k] < stored["shared_training_bars"][k] for k in ("C1", "C2")), "the overview says: all three stand, two are fragile"
    money, noise = load("size_money_s1/out/report.json"), load("size_money_s1/out/noise.json")["wildest"]
    grid = tests(uns, sn, pol, sl, lp, dh, fr["tests"], tm, sh, nul, fair, skip, own, luck, yard, cond, money["tests"], delay["tests"], plus["tests"], later, redo, edge, stored["findings"], load("ensemble_s1/out/report.json"), near, years, blind, form, turned, swap, deep, searched(), measure, many)
    count = {s: sum(c["s"] == s for r in grid for c in r["cells"]) for s in ("ok", "weak", "no", "wait")}
    assert count["wait"] == 0, "the lead of chapter 0 does not speak of unfinished studies"

    # 1. the size of the move, block by block (CRPSS at 15 minutes: how much smaller the error is than with a constant spread)
    G = list(har["blocks"])
    size = [dict(block=k, seen=True, net=ex["size"][k]["network, one scale"], har=ex["size"][k]["HAR"], years=ex["size"][k]["pretrained mixer"]) for k in FOLDS]
    size += [dict(block=k, seen=False, net=uns["blocks"][k]["size"]["net"][1], har=har["blocks"][k], years=uns["blocks"][k]["size"]["size"][1]) for k in G]
    hn = har["tests"]["har - net, 23 blocks"]
    assert hn["up"] == hn["n"] == len(size) == sum(r["har"] > r["net"] for r in size)
    assert har["tests"]["size - har"]["lo"] < 0 < har["tests"]["size - har"]["hi"]
    level = dict(served=uns["level"]["size"]["net as served"], net=har["level"]["net"], har=har["level"]["har"], years=har["level"]["size"])
    share = (level["net"] - level["served"]) / (level["har"] - level["served"])
    assert .5 < share < .6
    tails = [dict(label=w, short=s, v=100 * (1 - extra["hold99"][k]), color=c) for k, w, s, c in (
        ("as_served", "Сеть, как сейчас", "Сеть сейчас", "now"), ("crps_scale", "С поправкой масштаба", "С поправкой", "now"), ("t_fixed", "С тяжёлыми хвостами", "С хвостами", "net"))]
    assert tails[1]["v"] > tails[0]["v"] > 2 > tails[2]["v"] and extra["crpss"]["t_fixed"] > extra["crpss"]["crps_scale"] > extra["crpss"]["as_served"]

    # 2. direction
    names = {"both - net": "Лучшая смесь", "deep, seed 0 - net": "Сеть на восьми годах", "refit - net": "Свежие 72 дня", "layout - net": "19 индикаторов"}
    direction = [dict(label=v, seen=dict(trio(pool[k]["seen"]), up=pool[k]["seen"]["up"], n=pool[k]["seen"]["n"]), new=dict(trio(pool[k]["unseen"]), up=pool[k]["unseen"]["up"], n=pool[k]["unseen"]["n"]))
                 for k, v in names.items()]
    if later:                                                                            # 19 indicators in one linear model, eight Bitstamp years, the move from one minute later
        s, u = (later["beside"][f"{on}: linear, later - network"] for on in ("14 older", "9 newer"))
        direction.insert(2, dict(label="Простая модель, восемь лет", seen=dict(trio(s), up=s["up"], n=s["n"]), new=dict(trio(u), up=u["up"], n=u["n"])))
    assert all(r["new"]["lo"] < 0 < r["new"]["hi"] for r in direction)
    calls = [dict(name=k.replace("min, top", "мин, верхние").replace("%", " %"), **{q: v[q] for q in ("n", "gross_bps", "se", "right")}) for k, v in uns["money"].items()]
    cost = 2 * fu["tests"]["F1"]["cost"]
    assert max(c["gross_bps"] for c in calls) < 2 and all(abs(c["gross_bps"]) < 1.96 * c["se"] for c in calls)
    inputs = {k: float(np.mean([stage1[f][k] for f in stage1])) for k in ("default network", "trailing 8 (today)", "trailing 8, scale-free", "indicators 19")}
    # how much of the skill is left when the move is counted from a price one can buy at (delay_s1), and the first years of Bitstamp counted both ways
    left = lambda r: {q: [100.0] + [100 * r[s][k] for s in ("open", "+1", "+2", "+5")] for q, k in (("v", "value"), ("lo", "lo"), ("hi", "hi"))}  # noqa: E731
    old, new = delay["bitstamp"]["2018 to 2020"]["price"], delay["binance"]["network"]
    late = dict(binance=left(new["kept"]), bitstamp=left(old["kept"]), years=[dict(y=int(y), close=r["auc"]["close"], open=r["auc"]["open"], jump=jumps["jump_bps"]["bitstamp"][y]["mean"]) for y, r in delay["years"].items()])
    assert all(delay["tests"][k]["holds"] for k in ("K1", "K2", "K3", "K4")) and late["bitstamp"]["hi"][1] < 70 and late["binance"]["lo"][1] > 99 and late["binance"]["lo"][2] > 90
    assert max(r["mean"] for r in jumps["jump_bps"]["binance"].values()) < .01 and late["years"][0]["open"] > late["years"][-1]["open"] > .5

    # 4. buying after a crash
    ladder = [("open in, open out", "сразу, по открытию минуты"), ("open, one minute late", "на минуту позже"), ("open, three minutes late", "на три минуты позже"),
              ("worst price in, open out", "худшая цена покупки"), ("worst price in and out", "худшие цены обеих минут"), ("worst price in and out, one minute late", "худшие цены, минутой позже")]
    crash = dict(fills=[dict(label=v, **{q: fills[k]["longs"][q] for q in ("n", "net_bps", "t")}) for k, v in ladder], trades=[[d, b] for d, b, _ in curves["trades"]["both"]],
                 binance=fills["open in, open out"]["binance"])
    best, worst = (over[k]["cores"]["manual search, best 5"] for k in ("next open", "worst prices"))
    assert worst["gain"][1] < 0 < worst["gain"][2] and abs(worst["both"]["cagr"] - curves["stats"]["both_worst"]["cagr"]) < 1e-3
    assert all(f["net_bps"] > 0 for f in crash["fills"]) and abs(crash["binance"]["net_bps"]) < 5

    # 5. the network trained on profit
    arm = {"prodf": ("произведения, учебные периоды", 1), "prod": ("произведения, обучаемые периоды", 1), "frozen": ("линейная, учебные периоды", 1), "tanh": ("скрытый слой", 1), "learned": ("линейная, обучаемые периоды", 1),
           "manual search, best 5": ("ручной поиск", 2), "buy and hold": ("купить и держать", 0)}
    policy = dict(arms=[dict(name=v[0], kind=v[1], **{q: exact[k]["cost 10"][q] for q in ("sharpe", "max_dd", "cagr", "turnover")}) for k, v in arm.items()],
                  tests=[dict(id=k, label=w, est=fu["tests"][k]["diff"], lo=fu["tests"][k]["lo"], hi=fu["tests"][k]["hi"], lo2=sl[k]["seeds_and_days"][0], hi2=sl[k]["seeds_and_days"][1]) for k, w in (
                      ("F1", "Против линейной сети"), ("F2", "То же до издержек"), ("F3", "То же, учебные периоды"), ("F4", "Против ручного поиска"))],
                  years=[dict(y=2019 + i, v=v) for i, v in enumerate(sl["F1"]["years"]["by_year"])])
    assert exact["learned"]["cost 10"]["sharpe"] < exact["frozen"]["cost 10"]["sharpe"] and pol["first"]["P2"]["diff"] < 0
    assert not fu["tests"]["F4"]["holds"] and sl["F2"]["seeds_and_days"][0] < 0 and sl["F3"]["seeds_and_days"][0] < 0
    top = max(policy["years"], key=lambda r: r["v"])
    policy["moments"] = [dict(name=arm[k][0], kind=arm[k][1], mean=v["all"]["mean"], lo=v["all"]["null"][0], mid=v["all"]["null"][1], hi=v["all"]["null"][2], p=v["all"]["p"])
                         for k, v in nul["mean"]["rows"].items() if k in arm]
    policy["moments"].sort(key=lambda r: -r["mean"])
    pf = next(r for r in policy["moments"] if r["name"] == arm["prodf"][0])
    assert nul["mean"]["N4"]["passed"] and not nul["search"]["N3"]["passed"] and all(r["mean"] > r["mid"] for r in policy["moments"])

    # 6. indicator periods
    per = lp["kinds"]["dir"]["periods"]
    fam = {"rsi": "RSI", "dist": "отклонение от средней", "boll": "полосы Боллинджера", "stoch": "стохастик", "flow": "поток объёма"}
    periods = dict(families=[dict(name=v, textbook=TEXTBOOK[k], learned=per["learned"]["median"][k], search=per["search"]["median"][k]) for k, v in fam.items()],
                   diffs=[dict(label=w, up=r["up"], n=r["n"], **trio(r)) for w, r in ((w, lp["kinds"]["dir"]["diff"][k]["all"]) for k, w in (
                       ("learned - textbook", "Градиент против учебника"), ("search - textbook", "Перебор против учебника"), ("learned - search", "Градиент против перебора")))],
                   seconds=lp["kinds"]["dir"]["seconds"], fair=None)
    if fair:
        periods["fair"] = [dict(label=w, up=fair["tests"][k]["all"]["up"], n=fair["tests"][k]["all"]["n"], verdict=fair["tests"][k]["verdict"], later=trio(q), **trio(fair["tests"][k]["all"])) for k, w, q in (
            ("multi - search", "Градиент против перебора", aside["P1 multi - search, ll"]), ("multi - textbook", "Градиент против учебника", redo["A2"]), ("polish - search", "Градиент после перебора", aside["P3 polish - search, ll"]))]
    assert not any(lp["tests"].values())

    # 1: can the simple formula be made better? the gain over it, percentage points (har_plus_s1)
    better = [dict(label=w, short=s, tip=t, bitstamp=trio(plus["bitstamp"][k]["against_har"]), binance=trio(plus["binance"][k]["against_har"]), up=[[plus[m][k]["against_har"][q] for q in ("up", "n")] for m in ("bitstamp", "binance")]) for k, w, s, t in (
        ("range", "Размах минуты", "Размах минуты", "разница между верхней и нижней ценой минуты"), ("sign", "Знак прошлых движений", "Знак движений", "падения и рост влияют на размер по-разному"),
        ("all", "Все добавки", "Все добавки", "размах, знак, объём, выходные и короткие окна"), ("all_year", "Все добавки, год обучения", "То же, год", "год минут Bitstamp вместо трёх недель"),
        ("trees_year", "Деревья, год обучения", "Деревья, год", "деревья решений на тех же входах"))]
    assert plus["tests"]["H1"]["passed"] and not any(plus["tests"][k]["passed"] for k in ("H2", "H3", "H4")) and better[-1]["binance"]["lo"] > 0 and better[-1]["binance"]["est"] < plus["tests"]["H4"]["effect"]

    # 1, below: is the size worth money by itself? bitcoin's return on the days after each fifth of the forecast
    fifths, mh, mb = money["fifths"], money["rows"]["har"]["cost 10"], money["rows"]["hold"]["cost 10"]
    assert not money["tests"]["D1"]["passed"] and not money["tests"]["D2"]["passed"] and mh["sharpe"] < mb["sharpe"] and mh["vol"] < mb["vol"] and max(fifths, key=lambda r: r["ret_bps"]) is fifths[-1]
    assert noise["interval_bps"][0] < 0 < noise["diff_bps"], "chapter 1 says that the wildest days cannot be told from the rest"

    # 7. what to train on, and for how long
    lev = fr["levels"]["ind"]
    ages = [(80 / 1440, "fresh"), (10, "gap_10"), (21, "gap_21"), (41.8, "layout"), (90, "gap_90"), (180, "gap_180"), (365, "gap_365")]
    st = dh["stop"]
    train = dict(age=[dict(d=d, v=lev[k]["all"]) for d, k in ages], refit=lev["refit"]["all"], stop=[dict(y=int(y), v=st["by_year"]["sym new"][y] - st["by_year"]["sym old"][y]) for y in st["by_year"]["sym new"]],
                 deep=[dict(label=w, min=r["effect"], later=q and trio(q), **trio(r, "diff")) for w, r, q in (("Направление, 2020–2025", st["tests"]["S1"], aside["S1 sym new - lin new, tl"]),
                                                                                                        ("Направление с 2023 года", st["tests"]["S2"], aside["S2 the same since 2023, tl"]), ("Размер движения", dh["walk"]["tests"]["W3"], None))])
    lost = 1 - train["deep"][0]["later"]["est"] / train["deep"][0]["est"]
    assert .6 < lost < .72, "chapter 7 says: about two thirds"
    f1, b1 = fr["tests"]["ind: refit - layout"], fr["binance"]["ind: refit - layout"]
    assert f1["passes"] and min(f1["by_year"].values()) > 0 and b1[1] < 0 < b1[2] and st["tests"]["S3"]["passes"] and not any(r["est"] >= r["min"] for r in train["deep"])

    # 8. the minute of a trade
    timing = [dict(y=int(y), v=v[0]) for y, v in tm["years"]["sym"].items()]

    lucky = [dict(label=w, short=s, v=100 * r["share"], lo=100 * r["lo"], hi=100 * r["hi"]) for w, s, r in (
        ("По доходу", "По доходу", luck["tests"]["calibrated_quantile, return, 0 bps"]), ("По Шарпу без издержек", "Шарп без издержек", luck["tests"]["calibrated_quantile, Sharpe ratio, 0 bps"]),
        ("По Шарпу после издержек 10 б.п.", "Шарп после издержек", luck["side"]["calibrated_quantile, Sharpe ratio, 10 bps"]))]
    assert lucky[0]["lo"] > 5 and lucky[1]["lo"] < 5 < lucky[1]["hi"] and lucky[2]["lo"] > 50

    # 10. question L: who would win the leaderboard, with its guard-rails, at cost 0 and at 10 bps per side
    # set A has one seed per block (rails.json), set B three, averaged as the leaderboard does (seeds.json)
    W0, B = seeds["winner"], {"B 0": seeds["0"], "B 10": seeds["10"]}
    assert rails["A 0"]["winner"] is rails["A 10"]["winner"] is None and not seeds["10"]["left"] and not seeds["earns_at_10"] and W0["after"] < -10 and W0["rank"] >= 50 and W0["seeds"] == 3
    assert not any(r["beats_holding"] for k in ("A 0", "A 10") for r in rails[k]["rows"]) and not any(r["every"] for r in seeds["10"]["above"]) and yard["A"]["Y2"] is False
    crown = dict(hold={k: rails[k]["holding_percent"] for k in ("A 0", "A 10")} | {k: v["holding"] for k, v in B.items()}, rows={k: len(rails[k]["rows"]) for k in ("A 0", "A 10")} | {k: v["rows"] for k, v in B.items()},
                 name=W0["row"].split()[1], above=len(seeds["10"]["above"]), sharpe=W0["sharpe"], before=W0["total"], after=W0["after"], rank=W0["rank"])

    # 10. the graphics card through the night
    with open(EXP / "hyp_night_v1/queue_log.tsv", encoding="utf-8") as f:
        q = [r for r in csv.DictReader(f, delimiter="\t")]
    jobs = [dict(study=r["study"], a=r["start_local"], b=r["end_local"], ok=r["status"] == "done", id=r["id"]) for r in q]
    hours, lost = (sum((datetime.fromisoformat(r["b"]) - datetime.fromisoformat(r["a"])).total_seconds() for r in jobs if not (only and r["ok"])) / 3600 for only in (False, True))

    # how much new data each lead needs (80% power, the effect as measured tonight)
    leads = {"HAR - default network, size at 15 min": ("Формула HAR вместо прогноза сети", "Формула HAR", "rule"), "size networks - HAR": ("Сети на восьми годах против HAR", "Сети против HAR", "net"),
             "fading formula - default network, direction": ("Формула направления против сети", "Формула направления", "rule"),
             "best blend - default network, direction": ("Лучшая смесь для направления", "Смесь, направление", "net"), "learned products in the network trained on profit": ("Произведения в сети на прибыли", "Произведения", "net"),
             "buying after a crash": ("Покупка после обвала", "После обвала", "rule"), "five slow rules - buy and hold": ("Пять правил против «держать»", "Правила и «держать»", "rule")}
    more = {"fading formula - default network, direction": "чтобы отличить от нуля; выигрыш измерен на блоках, которые уже много раз смотрели",
            "HAR - default network, size at 15 min": "по правилу, которое не выполнила проверка на других годах: нижняя граница от +0,5 п.п., разброс 2021–2025 годов",
            "best blend - default network, direction": "чтобы отличить от нуля; порог, записанный заранее, такой эффект не пройдёт никогда",
            "learned products in the network trained on profit": f"со случайностью старта сети; без неё {span(need['need']['learned products in the network trained on profit']['years_days_only'])}"}
    power = dict(observed=need["years_observed"], observed_text=num(need["years_observed"], 1),
                 rows=sorted((dict(label=a, short=b, color=c, years=need["need"][k]["years"], text=span(need["need"][k]["years"]), more=more.get(k, "")) for k, (a, b, c) in leads.items()), key=lambda r: r["years"]))
    assert set(leads) == set(need["need"]) and power["rows"][0]["years"] < .5 and all(r["years"] > 4 for r in power["rows"][4:]) and unseen_effect_missed(uns)

    data = dict(grid=grid, tails=tails, power=power, count=count, size=size, level=level, direction=direction, cost=cost, inputs=inputs, crash=crash, curves={k: curves["curves"][k] + [curves["stats"][k]["total"] + 1] for k in ("hold", "best5", "both", "both_worst")},
                week=curves["week"] + ["2025-07-20"], policy=policy, periods=periods, train=train, timing=timing, planted=own["bars"], dirlevel=form["level"], horizons=form["money"], history=form["history"], blind=blind["rows"], fifths=fifths, other=years["rows"], luck=lucky, cover=cover, short=measure["rows"], coins={k: many[k] for k in ("gain", "tenth", "days", "lane", "tip")}, crown=crown, jobs=jobs, late=late, better=better, pays=pays, even=even, built=datetime.now().isoformat(timespec="minutes"))
    m1 = tm["tests"]["sym uninformed late"]
    words = dict(
        bounce=f"{100 - late['bitstamp']['v'][1]:.0f}", wait=f"{100 - late['binance']['v'][2]:.0f}", trees=ci({k: 100 * v for k, v in plus["binance"]["trees_year"]["against_har"].items() if k in ("mean", "lo", "hi")}, 2),
        n_tests=str(count["ok"] + count["weak"] + count["no"]), n_no=str(count["no"]), n_weak=str(count["weak"]), n_ok=str(count["ok"]), har_up=f"{hn['up']} из {hn['n']}", har_n=str(hn["n"]),
        cost=str(cost), bin_n=str(crash["binance"]["n"]),
        bin_bps=sg(crash["binance"]["net_bps"], 1), share=f"{100 * share:.0f}", years_har=ci({k: 100 * har["tests"]["size - har"][k] for k in ("mean", "lo", "hi")}, 2) + " п.п.", cagr0=f"{100 * best['core']['cagr']:.0f}", cagr1=f"{100 * best['both']['cagr']:.0f}", dd0=f"{100 * best['core']['max_dd']:.0f}", dd1=f"{100 * best['both']['max_dd']:.0f}",
        hold_dd=f"{100 * curves['stats']['hold']['max_dd']:.0f}", prodf=num(exact["prodf"]["cost 10"]["sharpe"], 2), manual=num(exact["manual search, best 5"]["cost 10"]["sharpe"], 2),
        top_year=str(top["y"]), p2=ci(fair["tests"]["multi - textbook"]["all"]) if fair else "", f1=ci(f1, 4, "diff"),
        e0=f"{pays[0]['v']:.0f}", e0_sum=f"{pays[0]['sum']:.0f}", e1=num(-pays[1]["v"], 0), be_n=str(len(live)), be_hi=num(max(r["hi"] for r in lead), 1), be_far=num(max(r["hi"] for r in live), 0), be_best=" и ".join(num(r["even"], 2) for r in lead), e_n=str(edge["tests"]["15 min"]["n"]), b1_up=f"{b1[3]} из {b1[4]}", s3=ci(st["tests"]["S3"], 4, "diff"), s3_later=ci(redo["A3"]), p2_later=ci(redo["A2"]), m1=ci(m1, 1), early=sg(tm["tests"]["sym uninformed early"]["mean"], 1),
        pf_words="", guard=f"{100 * luck['guard']['calibrated_quantile']['50']:.0f}", guard75=f"{100 * luck['guard']['calibrated_quantile']['75']:.0f}", ms_luck=f"{100 * nul['search']['N3']['p']:.0f}", pf_mean=f"{100 * pf['mean']:.0f}", pf_mid=f"{100 * pf['mid']:.0f}", hours=num(hours, 1), lost=num(lost, 1), cagr2=f"{100 * worst['both']['cagr']:.0f}", dd2=f"{100 * worst['both']['max_dd']:.0f}",
        n_drop=str(len(re.findall(r"^\| T\d \|", (EXP / "deep_history_s1/SPEC.md").read_text(encoding="utf-8"), re.M))), quarters=str(lp["kinds"]["dir"]["diff"]["learned - textbook"]["all"]["n"]),
        frozen=num(exact["frozen"]["cost 10"]["sharpe"], 2), learned=num(exact["learned"]["cost 10"]["sharpe"], 2), firm=str(sum(sl[k]["seeds_and_days"][0] > 0 for k in ("F1", "F2", "F3"))),
        h1_old=sg(sn["tests"]["H1"]["diff"], 4), h1_new=sg(sn["same_scale"]["H1"]["diff"], 4),
        l_now=num(-crown["after"], 0), l_new=num(crown["sharpe"], 1), l_old=num(next(r["sharpe"] for r in rails["B 0"]["rows"] if r["row"] == W0["row"]), 1), sm_har=num(mh["sharpe"], 2), sm_hold=num(mb["sharpe"], 2),
        wild=ci(dict(mean=noise["diff_bps"], lo=noise["interval_bps"][0], hi=noise["interval_bps"][1]), 0))
    got, room = load("binance_history_v1/out/manifest.json"), load("binance_history_v1/out/usable.json")["nothing shared"]          # question B: the history, and its folds that share no minute
    fast = [r for r in jobs if r["id"].startswith("other_years_") and r["id"].endswith("_fast")]                               # fifteen cells of the same network, one after another
    each = (datetime.fromisoformat(fast[-1]["b"]) - datetime.fromisoformat(fast[0]["a"])).total_seconds() / 3600 / len(fast)
    assert len(fast) == 15 and all(r["ok"] for r in fast) and room["not_scored_before"] * each > 3 and got["first"][:7] == "2017-08", "chapter 10 says: more than the limit of three hours"
    words.update(hist_lost=num(100 * got["minutes_missing"] / (got["rows"] + got["minutes_missing"]), 1), hist_new=str(room["not_scored_before"]), hist_hours=num(room["not_scored_before"] * each, 1))

    three = list(nul["margin"]["rows"].values())                       # the real market's figure with three orders of the same arithmetic; the first is the rule's
    assert nul["net"]["N5"]["passed"] and three[0]["markets_at_or_above"] == 0 and all(r["p"] < .025 for r in three) and three[-1]["five_times_p"] > .05, "chapters 5 and 9 say: passed, thinly"
    words.update(pf_best=num(100 * nul["margin"]["best"][0], 2), pf_real=num(100 * three[0]["moments"], 2), pf_worst=num(max(r["p"] for r in three), 3), pf_n=str(nul["net"]["markets"]))
    words["pf_words"] = f"Моменты она выбирает лучше, чем те же позиции в случайные дни: {words['pf_mean']} % в год против {words['pf_mid']} %. " + (
        "Обучаем её заново на рынках без тренда, чтобы исключить удачу." if not nul["net"] else
        f"Обученная заново на {words['pf_n']} рынках без тренда, она ни разу не заработала столько же, но запас мал: лучший из них дал {words['pf_best']} % против {words['pf_real']} %." if nul["net"]["N5"]["passed"] else
        f"Но это может быть удачей: обученная заново на рынках без тренда, она находит не меньше в {100 * nul['net']['N5']['p']:.0f} % случаев.")
    words["pf_tip"] = ("Обучение сети на рынках без тренда ещё идёт." if not nul["net"] else "На рынках, где знак каждого дня случаен, сеть столько не зарабатывает. Её выигрыш опирается на связь дней между собой, вероятнее всего на тренд 2019–2025. Запас мал. Лучше ли это, чем держать, не доказано." if nul["net"]["N5"]["passed"] else
                       "Моменты и у ручного поиска, и у сети могут быть удачей.")

    words["skip_words"], words["skip_tip"] = skip["words"], skip["tip"]
    words["size_head"], words["years_lead"], words["years_words"], words["years_dir"] = years["head"], years["lead"], years["words"], years["direction"]
    words.update(blind["words"])
    words["sign_right"], words["sign_weak"], words["years_tip"] = f"{100 * sign[1]:.0f}", f"{100 * sign[0]:.0f}", years["tip"]
    words.update(form["words"])
    words.update(own["words"])
    words.update(turned["words"])
    words.update(measure["words"])
    words.update(many["words"])
    words["form_tip"] = f"Точнее сети на {words['form_up']} блоков Binance, честной мерой {words['form_net']} AUC. Точнее и RSI 30, в каждом году с 2021. Но эти блоки видели много моделей, а сделку она не окупает. Проверка на новых днях готова."
    Y, N, B = load("other_years_s3/out/report.json")["tests"], swap["read"]["rules"], swap["read"]["beside"]
    better = sum(ex["size"][k]["HAR"] > ex["size"][k]["network as served"] for k in FOLDS) + sum(har["blocks"][k] > uns["blocks"][k]["size"]["net as served"][1] for k in G) + Y["V1"]["up"]
    both = lambda n: "{} из {}".format(*(N[n]["today"][k] + B[f"{n}, 23 Binance"]["today"][k] for k in ("up", "n")))  # noqa: E731
    assert len(FOLDS) + len(G) + Y["V1"]["n"] == 38 and N["N1"]["holds"] and N["N2"]["holds"] and not N["N4"]["holds"] and N["N4"]["nothing_that_matters"], "chapter 2 says: with the network the formula gets no better that one could see"
    gain = sorted(q["scale"] for q in load("other_years_s3/out/after.json")["blocks"].values())      # what one scale alone gives in 2021 to 2025, block by block
    back, two = 100 * Y["scale - none"]["mean"] / Y["V1"]["mean"], sum(gain[-2:]) / sum(gain)
    assert .6 < two < .7 and abs(sum(gain) / len(gain) - Y["scale - none"]["mean"]) < 1e-9 and min(gain) > -.005 and Y["V2"]["up"] == 15, "chapter 1 says: two thirds from two blocks, a little worse on some; chapter 10: the formula beats the scaled head on all 38"
    words.update(scale_back=f"{back:.0f}", scale_down=f"{sum(q < 0 for q in gain)} из {len(gain)}", net_adds=ci(N["N4"]["auc"]))
    words.update(size_up=f"{better} из 38", dir_up=both("N1"), rsi_all=both("N2"), n1_up=f"{N['N1']['today']['up']} из {N['N1']['today']['n']}", v1_time=span(need["need"]["HAR - default network, size at 15 min"]["years"]),
                 v1_blocks=str(need["need"]["HAR - default network, size at 15 min"]["blocks"]))
    frozen = (EXP / "forward_v1/forward.py").read_text(encoding="utf-8")                    # the test of the direction formula on new days: its first minute, the length of a block, the first look
    first, oos, look = (re.search(x, frozen)[1] for x in (r'NEW = minute_of\("([^"]+)"\)', r"OOS, STEP, WARM = F\.DAY, (\d+)", r"LOOKS, TRADES = \((\d+)"))
    due = datetime.fromisoformat(first) + timedelta(minutes=int(oos) * int(look))
    assert first == "2026-10-13T00:00" and int(look) == 10 and .7 < need["formula_chance"][look] < .8, "question B says: in three cases of four"
    words.update(bin_end="12 октября", look_day=f"{due.day} {('января', 'февраля', 'марта')[due.month - 1]}", form_days=f"{round(need['need']['fading formula - default network, direction']['blocks'] * need['block_days'], -1):.0f}")
    gone_old = [100 * (1 - stored["findings"][k][h]["l"]["mean"] / stored["findings"][k][h]["t"]["mean"]) for k in ("network - 0.5", "logistic - 0.5") for h in ("15", "all")]
    words["old_jump"] = f"{int(min(gone_old))}–{int(max(gone_old)) + 1}"                      # what one minute of waiting costs in the project's own cells of early 2023 and the winter of 2023/24: the jump is at most that

    page = (HERE / "template.html").read_text(encoding="utf-8")
    used = set(re.findall(r"\{\{(\w+)\}\}", page))
    if used - set(words):
        raise SystemExit(f"the template asks for unknown numbers: {sorted(used - set(words))}")
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: words[m.group(1)], page)
    style = re.search(r"<style>(.*?)</style>", (HERE.parent / "hub_vision/board.html").read_text(encoding="utf-8"), re.S).group(1)
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    for marker, text in (("/*__STYLE__*/", style), ("/*__VIZ__*/", (REPO / "docs/hub/viz.js").read_text(encoding="utf-8")), ("/*__DATA__*/{}", blob)):
        if page.count(marker) != 1:
            raise SystemExit(f"template.html must contain {marker} exactly once")
        page = page.replace(marker, text)
    OUT.write_text(page, encoding="utf-8", newline="\n")
    print(f"{OUT.relative_to(REPO)}: {OUT.stat().st_size / 1024:.0f} KB; tests {count}; unused numbers {sorted(set(words) - used)}; fair-budget study {'in' if fair else 'pending'}")


if __name__ == "__main__":
    main()
