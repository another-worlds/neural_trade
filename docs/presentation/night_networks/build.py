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
from datetime import datetime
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
                words=f"Внутри нынешней сети этот вход дал {ci(a)} на 14 блоках, по которым вход и выбирали. На других днях прибавки не видно: Bitstamp с 2021 года {ci(many)}, девять блоков Binance {ci(nine)}.",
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
    cells = [("L1", "no", "проверка на удачу честна и для перебора, который учится на своих результатах", f"у RSI она ошибается в {num(100 * r['L1']['ta_rsi'][0], 0)} % случаев вместо 5; у случайного перебора в {num(100 * r['L1 random settings']['ta_rsi'][0], 0)} %"),
             ("L2", "ok", "за 10 дней перебор не отличит умение от удачи", f"раз в двадцать переборов удача даёт Шарп выше {num(min(r['L2']['lines'].values()), 1)}, а рекорд таблицы {num(top['sharpe'], 1)}"),
             ("L3", "ok", "равное число попыток не даёт равной удачи", f"у лучшего варианта правила она больше, чем у сети, на {num(min(q['diff'] for q in diff), 1)}–{num(max(q['diff'] for q in diff), 1)} Шарпа"),
             ("L4", "weak", "три обучения оставляют не меньше половины удачи", f"остаётся {num(100 * again['kept_with_first'], 0)} %, а с тремя совсем новыми обучениями {num(100 * again['kept'], 0)} %"),
             ("L5", "no", "десять дней не выбирают ничего", f"выбирают, но мало: на других днях победитель лучше среднего варианта на {ci(bit, 2)} Шарпа, хотя показывал {num(bit['best'], 1)}"),
             ("L6", "ok", "точность прогноза различает сети там, где Шарп не различает", "да, но только прежнюю сеть от нынешней; варианты нынешней не различает ничто")]
    return dict(rows=rows, cells=cells, words=dict(blind_range=f"{num(min(q['v'] for q in rows), 1)}–{num(max(q['v'] for q in rows), 1)}", record=num(top["sharpe"], 1), record_p=num(top["p"], 2), luck_line=num(int(min(r["L2"]["lines"].values())), 0), rules_win=num(100 * r["cross"]["rules_win"]["any"], 0), rsi_like=num(like["RSI 14, 30 and 70"], 1), boll_like=sg(like["Bollinger bands 20, 2"], 1), see_years=f"{num(min(see), 1)}–{num(max(see), 1)}"))


def later_words(r):
    """The sentence on later_move_s2: the deep direction networks trained on the move from one minute later."""
    if not r:
        return " Глубокие сети заново учим без этого скачка."
    a, b = r["tests"]["L1"], r["tests"]["L2"]
    assert not a["passed"] and not b["passed"] and a["lo"] > 0 > b["lo"], "the sentence below says: a little better, below the rule, and no better than the simple model"
    return f" Сети, обученные без него, на Binance точнее лишь на {ci(a)} AUC, меньше записанного порога. Простую модель они не обгоняют."


def planted_result():
    """planted_indicator_v1: what the default network finds on the markets with a known answer, once enough of its cells are in (SPEC, amendment 2)."""
    r = (load("planted_indicator_v1/results.json", need=False) or {}).get("default", {})
    if not all(len(r.get(m, {}).get("folds", [])) >= n for m, n in (("X20", 3), ("X35", 1), ("R10", 3), ("N0", 2))):
        return None
    s = {"finds the combination": "ok", "partly": "weak", "does not find it": "no", "keeps a plain indicator": "ok", "loses a plain indicator": "no", "invents nothing": "ok", "invents a signal": "no"}
    keep = {m: max(0.0, r[m]["retention"]) for m in ("X20", "X35", "R10")}
    kept = lambda m: f"нашла {num(100 * keep[m], 0)} % сигнала"  # noqa: E731
    return dict(keep=keep, folds={m: len(r[m]["folds"]) for m in r}, verdict={m: r[m]["verdict"] for m in r},
                note={"ok": "связь двух индикаторов видит", "weak": "связь двух индикаторов видит частично", "no": "связи двух индикаторов не видит"}[s[r["X20"]["verdict"]]],
                cells=[(m, s[r[m]["verdict"]], w, kept(m) if m != "N0" else f"AUC {num(r[m]['auc']['net'], 3)}, монета 0,5") for m, w in (
                    ("X20", "слабая связь двух индикаторов"), ("X35", "та же связь, сильнее"), ("R10", "один простой индикатор"), ("N0", "где сигнала нет, ничего не выдумывает"))])


def years_result():
    """other_years_s3: HAR in the place of the network's forecast of the size, and what training adds to the direction, on 15 stretches of 2021 to 2025. The words for every outcome were written before any score was read."""
    w = dict(V1="размер движения: формула против прогноза нынешней сети", V2="формула против прогноза сети с поправкой масштаба", D1="обучение ничего не добавляет к простой формуле направления")
    r = load("other_years_s3/out/report.json", need=False)
    if not r or not r["verdicts"]:
        return dict(note="обучения идут", cells=[(k, "wait", v, "") for k, v in w.items()], tip="Проверка на 15 отрезках 2021–2025 годов идёт.", rows=None, head="простая формула точнее нынешней сети", lead="", words="", direction="")
    T, V = r["tests"], r["verdicts"]
    pp = lambda q: ci({k: 100 * q[k] for k in ("mean", "lo", "hi")}, 2) + " п.п."  # noqa: E731
    v1, v2, both = T["V1"], T["V2"], [T[f"direction, network - its start, {m}"] for m in ("today's move", "the later move")]
    kind = lambda k, q: "ok" if V[k] == "confirmed" else "rail" if q["lo"] >= q["effect"] else "short" if q["lo"] > 0 else "worse" if q["hi"] < 0 else "open"  # noqa: E731
    k1, k2, d = kind("V1", v1), kind("V2", v2), both[0]
    one = dict(ok=f"Формула точнее сети и здесь: {pp(v1)}, лучше на {v1['up']} из {v1['n']}. Порог +0,5 записали до обучения, он пройден.",
               rail=f"На 15 минутах формула точнее и здесь, {pp(v1)}, но на 10 или 20 минутах она может проигрывать. Правило не выполнено.",
               short=f"Формула точнее и здесь, {pp(v1)}, но до порога +0,5, записанного заранее, нижняя граница не дошла.",
               open=f"Здесь преимущество формулы не доказано: {pp(v1)}", worse=f"Здесь точнее была сеть: {pp(v1)}")[k1]
    two = dict(ok=f"С поправкой масштаба сеть всё равно отстаёт: {pp(v2)}", rail=f"С поправкой масштаба сеть отстаёт на {pp(v2)}", short=f"С поправкой масштаба сеть отстаёт меньше, чем требовал порог: {pp(v2)}",
               open=f"Сеть с поправкой масштаба от формулы не отличить: {pp(v2)}", worse=f"Сеть с поправкой масштаба точнее формулы: {pp(v2)}")[k2]
    equal = V["D1"] == "equal"
    start, when = "к простой формуле, с которой сеть начинает", "на 15 отрезках 2021–2025 годов"
    three = (f"Обучение почти ничего не добавляет {start}: {ci(d)} AUC {when}." if equal else f"Обучение немного добавляет {start}: {ci(d)} AUC {when}." if min(q["lo"] for q in both) > 0 else
             f"Обучение ухудшает формулу, с которой сеть начинает: {ci(d)} AUC {when}." if max(q["hi"] for q in both) < 0 else f"Добавляет ли обучение что-то {start}, не ясно: {ci(d)} AUC {when}.")
    S = load("other_years_s3/out/scores.json")
    rows = [dict(day=q["day"], none=q["none"][1], scale=q["scale"][1], har=q["har"][1]) for q in sorted(S.values(), key=lambda q: q["day"])]
    assert len(rows) == 15 and abs(sum(q["har"] - q["none"] for q in rows) / 15 - v1["mean"]) < 1e-9
    yes = lambda k: "ok" if k == "ok" else "no"  # noqa: E731
    return dict(note=dict(ok="формула точнее и в другие годы" if k2 == "ok" else "лучше всех сеть с поправкой" if k2 == "worse" else "формула точнее, поправка близка", rail="на 15 минутах да, правило нет", short="точнее, но меньше порога", open="не подтвердилось", worse="точнее была сеть")[k1],
                cells=[("V1", yes(k1), w["V1"], pp(v1)), ("V2", yes(k2), w["V2"], pp(v2)), ("D1", "ok" if equal else "no", w["D1"], ci(d) + f"; без скачка последней цены {ci(both[1])}")],
                tip=dict(ok=f"На 15 отрезках 2021–2025 годов подтвердилось: {pp(v1)}" + ("" if k2 == "ok" else " Поправка масштаба там лучше формулы." if k2 == "worse" else " Поправка масштаба там почти не хуже."), rail="На 15 отрезках 2021–2025 годов правило не выполнено.", short=f"На 15 отрезках 2021–2025 годов тоже точнее, но меньше порога: {pp(v1)}",
                         open=f"На 15 отрезках 2021–2025 годов не подтвердилось: {pp(v1)}", worse=f"На 15 отрезках 2021–2025 годов точнее была сеть: {pp(v1)}")[k1],
                rows=rows, head="простая формула точнее нынешней сети" if k1 in ("ok", "rail", "short") else "на Binance формула точнее сети, в другие годы это не подтвердилось",
                lead=dict(ok=" На 15 отрезках 2021–2025 годов она тоже точнее.", rail="", short=" На 15 отрезках 2021–2025 годов тоже, но меньше порога.", open=" На 15 отрезках 2021–2025 годов это не подтвердилось.", worse=" На 15 отрезках 2021–2025 годов точнее была сеть.")[k1],
                words=f"{one} {two}", direction=" " + three)


def tests(uns, sn, pol, sl, lp, dh, fr, tm, sh, nul, fair, skip, own, luck, yard, cond, money, delay, plus, later, audit, edge, stored, avg, pairs, years, blind):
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
        assert held == dict(P1=False, P2=True, P3=False) and by["P2"]["years"]["lo"] < 0, "the words of chapter 5 say otherwise"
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
        row("Без скачка цены", "старые выводы проекта", "все три устояли, два хрупки", [(k, s, w, f"{ci(stored[f]['15']['l'])}, было {ci(stored[f]['15']['t'])}" + more) for k, s, f, w, more in (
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
        row("Другие годы", "15 отрезков 2021–2025", years["note"], years["cells"]),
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
        row("Подложенный сигнал", "нынешняя сеть", own["note"], own["cells"]) if own else row("Подложенный сигнал", "нынешняя сеть", "обучения идут", [
            ("X20", "wait", "слабая связь двух индикаторов", ""), ("X35", "wait", "та же связь, сильнее", ""), ("R10", "wait", "один простой индикатор", ""), ("N0", "wait", "где сигнала нет, ничего не выдумывает", "")])]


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
    near, wide = load("fold_corr_s1/out/report.json"), load("fold_corr_s1/out/extra.json")      # how far an interval over neighbouring blocks can be trusted
    held, sign = wide["coverage by distance, without the skill itself"], sorted(v[1] for v in wide["a clear result over five folds has the sign of all the other blocks"]["neighbours"]["by_pair"].values())
    cover = [dict(label=w, short=s, v=100 * held[k]["coverage"], far=far) for k, w, s, far in (("5 folds, 1 apart", "5 соседних блоков", "5 соседних", 0), ("9 folds, 1 apart", "9 соседних блоков", "9 соседних", 0),
                                                                                              ("14 folds, 1 apart", "14 соседних блоков", "14 соседних", 0), ("5 folds, 36 apart", "5 блоков, между ними год", "5 через год", 1))]
    assert near["rules"] == dict(R1=True, R2=False, R3=False) and 85 > cover[0]["v"] > cover[1]["v"] > cover[2]["v"] > 70 and cover[3]["v"] > 92 and len(sign) == 11 and sign[0] < .8 and sign[1] > .9, "chapter 8: neighbours below 85 %, a year apart almost as promised, the sign right for ten of eleven comparisons"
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
    assert gone["A2 learned periods over the textbook"]["to 2020"]["lo"] > 0 > gone["A2 learned periods over the textbook"]["since 2021"]["lo"] and min(gone["A1 by year, later move"].values()) > 0 and len(gone["A1 by year, later move"]) == 8, "chapters 5 and 6"
    assert .6 < gone["S1 depth over linear, new stop rule"]["all"]["loss"] / gone["S1 depth over linear, new stop rule"]["all"]["today"] < .67, "chapter 6: almost two thirds"
    assert all(edge2["binance"][f"{k}, top 1%"]["difference"]["lo"] < 0 < edge2["binance"][f"{k}, top 1%"]["difference"]["hi"] for k in ("this study's model", "the default network")), "the overview says: not seen on Binance"
    old = {c: (sum(v for y, v in r.items() if int(y) < 2022), sum(r.values())) for c, r in edge2["by_year"].items()}
    assert all(a > .8 * b > 0 for c, (a, b) in old.items() if float(c) >= 2), "the text says: the gains on the right were mostly made before 2022"
    audit = load("bounce_audit_s1/out/report.json")
    redo, aside = {k[:2]: v for k, v in audit["tests"].items()}, audit["beside"]              # the night's findings with the move counted from one minute later
    assert [redo[k]["verdict"] for k in ("A1", "A2", "A3")] == ["stands", "falls", "stands"] and aside["S1 sym new - lin new, tl"]["lo"] < 0, "chapters 5, 6 and 9 say: two of three stand, depth does not"
    stored = load("stored_audit_s1/out/report.json")                                     # the project's older findings on the same file, the move counted from one minute later
    assert set(stored["rules"].values()) == {"stands"} and stored["break_even_correlation"]["C3"] > stored["shared_training_bars"]["C3"] and all(
        stored["break_even_correlation"][k] < stored["shared_training_bars"][k] for k in ("C1", "C2")), "the overview says: all three stand, two are fragile"
    money, noise = load("size_money_s1/out/report.json"), load("size_money_s1/out/noise.json")["wildest"]
    grid = tests(uns, sn, pol, sl, lp, dh, fr["tests"], tm, sh, nul, fair, skip, own, luck, yard, cond, money["tests"], delay["tests"], plus["tests"], later, redo, edge, stored["findings"], load("ensemble_s1/out/report.json"), near, years, blind)
    count = {s: sum(c["s"] == s for r in grid for c in r["cells"]) for s in ("ok", "weak", "no", "wait")}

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

    # 3. buying after a crash
    ladder = [("open in, open out", "сразу, по открытию минуты"), ("open, one minute late", "на минуту позже"), ("open, three minutes late", "на три минуты позже"),
              ("worst price in, open out", "худшая цена покупки"), ("worst price in and out", "худшие цены обеих минут"), ("worst price in and out, one minute late", "худшие цены, минутой позже")]
    crash = dict(fills=[dict(label=v, **{q: fills[k]["longs"][q] for q in ("n", "net_bps", "t")}) for k, v in ladder], trades=[[d, b] for d, b, _ in curves["trades"]["both"]],
                 binance=fills["open in, open out"]["binance"])
    best, worst = (over[k]["cores"]["manual search, best 5"] for k in ("next open", "worst prices"))
    assert worst["gain"][1] < 0 < worst["gain"][2] and abs(worst["both"]["cagr"] - curves["stats"]["both_worst"]["cagr"]) < 1e-3
    assert all(f["net_bps"] > 0 for f in crash["fills"]) and abs(crash["binance"]["net_bps"]) < 5

    # 4. the network trained on profit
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

    # 5. indicator periods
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

    # 6. what to train on, and for how long
    lev = fr["levels"]["ind"]
    ages = [(80 / 1440, "fresh"), (10, "gap_10"), (21, "gap_21"), (41.8, "layout"), (90, "gap_90"), (180, "gap_180"), (365, "gap_365")]
    st = dh["stop"]
    train = dict(age=[dict(d=d, v=lev[k]["all"]) for d, k in ages], refit=lev["refit"]["all"], stop=[dict(y=int(y), v=st["by_year"]["sym new"][y] - st["by_year"]["sym old"][y]) for y in st["by_year"]["sym new"]],
                 deep=[dict(label=w, min=r["effect"], later=q and trio(q), **trio(r, "diff")) for w, r, q in (("Направление, 2020–2025", st["tests"]["S1"], aside["S1 sym new - lin new, tl"]),
                                                                                                        ("Направление с 2023 года", st["tests"]["S2"], aside["S2 the same since 2023, tl"]), ("Размер движения", dh["walk"]["tests"]["W3"], None))])
    lost = 1 - train["deep"][0]["later"]["est"] / train["deep"][0]["est"]
    assert .6 < lost < .72, "chapter 6 says: about two thirds"
    f1, b1 = fr["tests"]["ind: refit - layout"], fr["binance"]["ind: refit - layout"]
    assert f1["passes"] and min(f1["by_year"].values()) > 0 and b1[1] < 0 < b1[2] and st["tests"]["S3"]["passes"] and not any(r["est"] >= r["min"] for r in train["deep"])

    # 7. the minute of a trade; 8. planted markets
    timing = [dict(y=int(y), v=v[0]) for y, v in tm["years"]["sym"].items()]
    ret = sn["planted"]["X20"]["retention"]
    planted = [dict(label=w, v=ret[k]) for k, w in (("linear", "Линейная модель"), ("lin_frozen", "Сеть без произведений"), ("boosting", "Бустинг"), ("prod", "Сеть с произведениями"))]
    if own:
        planted.insert(1, dict(label="Нынешняя сеть", v=own["keep"]["X20"]))

    lucky = [dict(label=w, short=s, v=100 * r["share"], lo=100 * r["lo"], hi=100 * r["hi"]) for w, s, r in (
        ("По доходу", "По доходу", luck["tests"]["calibrated_quantile, return, 0 bps"]), ("По Шарпу без издержек", "Шарп без издержек", luck["tests"]["calibrated_quantile, Sharpe ratio, 0 bps"]),
        ("По Шарпу после издержек 10 б.п.", "Шарп после издержек", luck["side"]["calibrated_quantile, Sharpe ratio, 10 bps"]))]
    assert lucky[0]["lo"] > 5 and lucky[1]["lo"] < 5 < lucky[1]["hi"] and lucky[2]["lo"] > 50

    # 9. question L: who would win the leaderboard, with its guard-rails, at cost 0 and at 10 bps per side
    # set A has one seed per block (rails.json), set B three, averaged as the leaderboard does (seeds.json)
    W0, B = seeds["winner"], {"B 0": seeds["0"], "B 10": seeds["10"]}
    assert rails["A 0"]["winner"] is rails["A 10"]["winner"] is None and not seeds["10"]["left"] and not seeds["earns_at_10"] and W0["after"] < -10 and W0["rank"] >= 50 and W0["seeds"] == 3
    assert not any(r["beats_holding"] for k in ("A 0", "A 10") for r in rails[k]["rows"]) and not any(r["every"] for r in seeds["10"]["above"]) and yard["A"]["Y2"] is False
    crown = dict(hold={k: rails[k]["holding_percent"] for k in ("A 0", "A 10")} | {k: v["holding"] for k, v in B.items()}, rows={k: len(rails[k]["rows"]) for k in ("A 0", "A 10")} | {k: v["rows"] for k, v in B.items()},
                 name=W0["row"].split()[1], above=len(seeds["10"]["above"]), sharpe=W0["sharpe"], before=W0["total"], after=W0["after"], rank=W0["rank"])

    # 9. the graphics card through the night
    with open(EXP / "hyp_night_v1/queue_log.tsv", encoding="utf-8") as f:
        q = [r for r in csv.DictReader(f, delimiter="\t")]
    jobs = [dict(study=r["study"], a=r["start_local"], b=r["end_local"], ok=r["status"] == "done", id=r["id"]) for r in q]
    hours, lost = (sum((datetime.fromisoformat(r["b"]) - datetime.fromisoformat(r["a"])).total_seconds() for r in jobs if not (only and r["ok"])) / 3600 for only in (False, True))
    cells = len({r["id"].removesuffix("_r") for r in jobs if r["study"] == "ind_skip_s2" and r["ok"]})

    # how much new data each lead needs (80% power, the effect as measured tonight)
    leads = {"HAR - default network, size at 15 min": ("Формула HAR вместо прогноза сети", "Формула HAR", "rule"), "size networks - HAR": ("Сети на восьми годах против HAR", "Сети против HAR", "net"),
             "best blend - default network, direction": ("Лучшая смесь для направления", "Смесь, направление", "net"), "learned products in the network trained on profit": ("Произведения в сети на прибыли", "Произведения", "net"),
             "buying after a crash": ("Покупка после обвала", "После обвала", "rule"), "five slow rules - buy and hold": ("Пять правил против «держать»", "Правила и «держать»", "rule")}
    more = {"best blend - default network, direction": "чтобы отличить от нуля; порог, записанный заранее, такой эффект не пройдёт никогда",
            "learned products in the network trained on profit": f"со случайностью старта сети; без неё {span(need['need']['learned products in the network trained on profit']['years_days_only'])}"}
    power = dict(observed=need["years_observed"], observed_text=num(need["years_observed"], 1),
                 rows=sorted((dict(label=a, short=b, color=c, years=need["need"][k]["years"], text=span(need["need"][k]["years"]), more=more.get(k, "")) for k, (a, b, c) in leads.items()), key=lambda r: r["years"]))
    assert set(leads) == set(need["need"]) and power["rows"][0]["years"] < .25 and all(r["years"] > 4 for r in power["rows"][3:]) and unseen_effect_missed(uns)

    data = dict(grid=grid, tails=tails, power=power, count=count, size=size, level=level, direction=direction, calls=calls, cost=cost, inputs=inputs, crash=crash, curves={k: curves["curves"][k] + [curves["stats"][k]["total"] + 1] for k in ("hold", "best5", "both", "both_worst")},
                week=curves["week"] + ["2025-07-20"], policy=policy, periods=periods, train=train, timing=timing, planted=planted, blind=blind["rows"], fifths=fifths, other=years["rows"], luck=lucky, cover=cover, crown=crown, jobs=jobs, late=late, better=better, pays=pays, even=even, built=datetime.now().isoformat(timespec="minutes"))
    U1, U4 = uns["tests"]["U1"], uns["tests"]["U4"]
    m1 = tm["tests"]["sym uninformed late"]
    words = dict(
        bounce=f"{100 - late['bitstamp']['v'][1]:.0f}", wait=f"{100 - late['binance']['v'][2]:.0f}", trees=ci({k: 100 * v for k, v in plus["binance"]["trees_year"]["against_har"].items() if k in ("mean", "lo", "hi")}, 2),
        n_tests=str(count["ok"] + count["weak"] + count["no"]), n_no=str(count["no"]), n_weak=str(count["weak"]), n_ok=str(count["ok"]), n_wait=str(count["wait"]), har_up=f"{hn['up']} из {hn['n']}", har_n=str(hn["n"]),
        dir_up=f"{U1['up']} из {U1['n']}", calls=f"{num(min(c['gross_bps'] for c in calls), 1)}–{num(max(c['gross_bps'] for c in calls), 1)}", cost=str(cost), bin_n=str(crash["binance"]["n"]),
        bin_bps=sg(crash["binance"]["net_bps"], 1), share=f"{100 * share:.0f}", years_har=ci({k: 100 * har["tests"]["size - har"][k] for k in ("mean", "lo", "hi")}, 2) + " п.п.", served=num(100 * level["served"], 1), har_level=num(100 * level["har"], 1),
        u1=ci(U1), u4=ci(U4), cells=str(cells), cagr0=f"{100 * best['core']['cagr']:.0f}", cagr1=f"{100 * best['both']['cagr']:.0f}", dd0=f"{100 * best['core']['max_dd']:.0f}", dd1=f"{100 * best['both']['max_dd']:.0f}",
        hold_dd=f"{100 * curves['stats']['hold']['max_dd']:.0f}", trades=str(len(crash["trades"])), prodf=num(exact["prodf"]["cost 10"]["sharpe"], 2), manual=num(exact["manual search, best 5"]["cost 10"]["sharpe"], 2),
        top_year=str(top["y"]), learn_s=f"{periods['seconds']['learned']:.0f}", search_s=f"{periods['seconds']['search']:.0f}", p2=ci(fair["tests"]["multi - textbook"]["all"]) if fair else "", f1=ci(f1, 4, "diff"),
        e0=f"{pays[0]['v']:.0f}", e0_sum=f"{pays[0]['sum']:.0f}", e1=num(-pays[1]["v"], 0), be_n=str(len(live)), be_hi=num(max(r["hi"] for r in lead), 1), be_far=num(max(r["hi"] for r in live), 0), be_best=" и ".join(num(r["even"], 2) for r in lead), e_n=str(edge["tests"]["15 min"]["n"]), b1_up=f"{b1[3]} из {b1[4]}", s3=ci(st["tests"]["S3"], 4, "diff"), s3_later=ci(redo["A3"]), p2_later=ci(redo["A2"]), m1=ci(m1, 1), early=sg(tm["tests"]["sym uninformed early"]["mean"], 1), prod_found=f"{100 * ret['prod']:.0f}", lin_found=f"{100 * ret['linear']:.0f}",
        pf_words="", guard=f"{100 * luck['guard']['calibrated_quantile']['50']:.0f}", guard75=f"{100 * luck['guard']['calibrated_quantile']['75']:.0f}", ms_luck=f"{100 * nul['search']['N3']['p']:.0f}", pf_mean=f"{100 * pf['mean']:.0f}", pf_mid=f"{100 * pf['mid']:.0f}", hours=num(hours, 1), lost=num(lost, 1), cagr2=f"{100 * worst['both']['cagr']:.0f}", dd2=f"{100 * worst['both']['max_dd']:.0f}", first=power["rows"][0]["text"],
        n_drop=str(len(re.findall(r"^\| T\d \|", (EXP / "deep_history_s1/SPEC.md").read_text(encoding="utf-8"), re.M))), thin=f"{100 * extra['k'] / extra['rms'] - 100:.0f}".replace("-", ""), new_n=str(U1["n"]), cells_all=str(len(list((EXP / "ind_skip_s2/cell_specs").glob("*")))), quarters=str(lp["kinds"]["dir"]["diff"]["learned - textbook"]["all"]["n"]),
        frozen=num(exact["frozen"]["cost 10"]["sharpe"], 2), learned=num(exact["learned"]["cost 10"]["sharpe"], 2), firm=str(sum(sl[k]["seeds_and_days"][0] > 0 for k in ("F1", "F2", "F3"))),
        h1_old=sg(sn["tests"]["H1"]["diff"], 4), h1_new=sg(sn["same_scale"]["H1"]["diff"], 4),
        l_now=num(-crown["after"], 0), l_new=num(crown["sharpe"], 1), l_old=num(next(r["sharpe"] for r in rails["B 0"]["rows"] if r["row"] == W0["row"]), 1), sm_har=num(mh["sharpe"], 2), sm_hold=num(mb["sharpe"], 2),
        wild=ci(dict(mean=noise["diff_bps"], lo=noise["interval_bps"][0], hi=noise["interval_bps"][1]), 0),
        closed=str(len(re.findall(r'\("[\d-]+", "[\d-]+"\)', re.search(r"^CLOSED = .*$", (EXP / "unseen_days_s2/plan.py").read_text(encoding="utf-8"), re.M).group(0)))))

    three = list(nul["margin"]["rows"].values())                       # the real market's figure with three orders of the same arithmetic; the first is the rule's
    assert nul["net"]["N5"]["passed"] and three[0]["markets_at_or_above"] == 0 and all(r["p"] < .025 for r in three) and three[-1]["five_times_p"] > .05, "chapters 4 and 8 say: passed, thinly"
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
    words["late_words"], words["sign_right"], words["sign_weak"], words["years_tip"] = later_words(later), f"{100 * sign[1]:.0f}", f"{100 * sign[0]:.0f}", years["tip"]
    simple = next(r for r in direction if r["label"] == "Простая модель, восемь лет")
    words["simple_tip"] = f"19 индикаторов в одной формуле, восемь лет Bitstamp. На виденных блоках точнее нынешней сети на {sg(simple['seen']['est'], 4)}, на новых {sg(simple['new']['est'], 4)}: не доказано. Кандидат на вход нынешней сети."
    gone_old = [100 * (1 - stored["findings"][k][h]["l"]["mean"] / stored["findings"][k][h]["t"]["mean"]) for k in ("network - 0.5", "logistic - 0.5") for h in ("15", "all")]
    words["old_jump"] = f"{int(min(gone_old))}–{int(max(gone_old)) + 1}"                      # what one minute of waiting costs in the project's own cells of early 2023 and the winter of 2023/24: the jump is at most that
    words["own_words"] = f" Нынешняя сеть проекта нашла {num(100 * own['keep']['X20'], 0)} %." if own else ""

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
