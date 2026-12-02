"""Build presentations/6_architecture_paths.html: how to rework or modernise the original network (owner request of
2026-12-01, "формат как в секции №3"). Russian, for the owner.

The page reuses the house style and the chart helpers of ../strategy_vision/template.html (extracted at build time,
so both reports look the same) and the original architecture of ../strategy_vision/build.py. Every claim names its
source; the expected effects are labelled estimates.

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/architecture_paths/build.py
"""
import html
import importlib.util
import json
import math
import re
import subprocess
from datetime import date, datetime
from pathlib import Path

import numpy as np
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from pygments.token import STANDARD_TYPES
from scipy import stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SV = HERE.parent / "strategy_vision"
OUT = REPO / "presentations" / "6_architecture_paths.html"

_spec = importlib.util.spec_from_file_location("sv_build", SV / "build.py")
sv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sv)
_cspec = importlib.util.spec_from_file_location("code_map", HERE / "code_map.py")
cm = importlib.util.module_from_spec(_cspec)
_cspec.loader.exec_module(cm)

# --- measured references (acc_recheck_v1 REPORT 6.2 / REPORT_h.txt; Binance, 9 dev folds) ------------------------
REF = {
    "dir_today": round((0.495 + 0.527 + 0.506) / 3, 3),   # default network, mean AUC h0-h2
    "dir_lr13": round((0.523 + 0.525 + 0.527) / 3, 3),    # 13-feature logistic
    "size_today": 0.291, "size_har": 0.357, "size_varctx": 0.335,  # Spearman of sigma with |move|, h1
}

# --- the night of 2026-12-01/02 (funnel_night_v1, D-072): steps 1 and 2 of the path and the measured price of a check --
NIGHT = REPO / "runs" / "experiments" / "funnel_night_v1"
AS_OF = date(2026, 12, 2)          # the update's date; forward blocks are counted up to it
BLOCK_MIN = 14851                  # minutes in one OOS block of the timed Binance layout (acc_recheck_binance.yaml)
FIT_MIN = 43200 + 30000 + 30000    # train + val + cal minutes before a fold's OOS block (same layout)
N_CHANGES = 25                     # tasks from today's network to level 4 (4.4, an estimate)


def _load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def _driver_hours(path, pattern=r"^(\S+) \S+ (?:launching cell|done)"):
    """GPU hours in a driver log of the night: the first launch to the last line (as night_funnel/build.py)."""
    stamps = re.findall(pattern, path.read_text(encoding="utf-8"), re.M)
    t0, t1 = (datetime.fromisoformat(s) for s in (stamps[0], stamps[-1]))
    return (t1 - t0).total_seconds() / 3600


def sg(v, d=3):
    """+0,055 / −0,012: a signed Russian decimal."""
    return f"{v:+.{d}f}".replace(".", ",").replace("-", "−")


def rn(v, d=1):
    return f"{v:.{d}f}".replace(".", ",")


def night_data():
    """What the night measured (REPORT.md, cpu/REPORT_cpu.md); verdicts under the NT-032 rule (rejudge_nt032.json)."""
    rj = _load(NIGHT / "rejudge_nt032.json")
    base = _load(NIGHT / "baselines_setB.json")
    s2 = _load(NIGHT / "result_stage2.json")
    att = _load(NIGHT / "result_attrib.json")
    fam = _load(NIGHT / "cpu" / "summary_families.json")["drop"]
    drops = {k: att[k]["drop"]["size"]["mean"] for k in ("VC", "TIN", "LET")}
    return {
        "size": rj["gpu"]["size"], "dir": rj["gpu"]["direction"],          # hygiene − control: set B, 5 folds × 3 seeds
        "cpu_h1": rj["cpu"]["H1"], "cpu_h4": rj["cpu"]["H4"],              # range anchor − HAR; indicators + keys over it
        "vs_har": base["paired"]["size_hygiene - size_har"], "vs_lr13": base["paired"]["dir_hygiene - dir_lr13"],
        "means": base["means"],
        "stretch": fam["|stretch|"], "hourwk": fam["hour x weekend"],     # dropped from the full block (9 dev folds)
        "screen_dir": s2["hygiene"]["dir"],                                 # passed the 1-seed screen rule
        "together": s2["hygiene"]["size"]["mean"] - s2["skipfix"]["size"]["mean"],  # three non-skip fixes together
        "drops": drops, "one_by_one": sum(drops.values()),                  # sum of the leave-one-out drops
        "gpu_h": {k: round(_driver_hours(NIGHT / f"driver_{k}.log"), 2) for k in ("stage2", "stage3")}
        | {"attrib": round(_driver_hours(NIGHT / "driver_attrib.log", r"^(\S+) (?:fold \S+ launching|attrib finished)"), 2)},
    }


def path_status(N):
    """Status and the night's result for each step of 4.8 (same order as PATH)."""
    s, d, h1, h4 = N["size"], N["dir"], N["cpu_h1"], N["cpu_h4"]
    vh, vl = N["vs_har"], N["vs_lr13"]
    return [
        dict(status="edge", night=(
            f"размер {sg(s['mean'])} [{sg(s['lo'])}; {sg(s['hi'])}] — подтверждено; знак {sg(d['mean'])} — неопределённо (порог +0,010). "
            f"Против простых моделей: знак {sg(vl['mean'])} к lr13 — догнали; размер {sg(vh['mean'])} к HAR при пороге −0,010, "
            f"интервал [{sg(vh['lo'])}; {sg(vh['hi'])}] — на пороге. Гигиена идёт в умолчания (D-073, NT-323).")),
        dict(status="pass", night=(
            f"CPU, 15 минут: якорь с размахом {sg(h1['mean'])} AUC к касанию ±1σ против HAR по закрытиям; индикаторы и ключи режима "
            f"поверх него {sg(h4['mean'])}; оба подтверждены на 18 нетронутых фолдах. Несут |растяжение| и час × выходные; осцилляторы ≈ 0; "
            "тёплые длинные EMA и знак — ничего (4.9). Сводки 15 мин и 1 ч не проверялись.")),
        dict(status="next", night=(
            "Следующий. Якорь = HAR + Паркинсон, размах, ATR, ширина полос + час × выходные; цель — касание барьера (NT-320); "
            "обучаемые индикаторы с беззнаковым выходом. Сначала нужен код: NT-320 и скелет «якорь + Δ».")),
        dict(status="later", night="Без изменений: только если понадобится скорость шага."),
        dict(status="data", night=(
            "Ждёт данных. На годе Binance все 27 блоков проверки уже оценены, нетронут только сейф. "
            "Нужен вопрос B (Binance 2017–2025) или форвард-месяцы после 12 октября.")),
    ]


def fork_data(N):
    """Section 4.10: from one check to the maximum. Unit costs are the night's GPU hours per cell; folds per
    confirmation follow D-046 (at least 5) and D-070 (3 seeds); the Holm series re-reads the night's size verdict."""
    h_screen = N["gpu_h"]["stage2"] / 27        # a 1-seed screen cell, hours
    h_conf = N["gpu_h"]["stage3"] / 30          # a confirmation cell, hours
    unit = {"screen": 9 * h_screen,             # one arm on 9 used dev folds, 1 seed (control cells reused)
            "confirm": 30 * h_conf,             # 2 arms × 5 fresh folds × 3 seeds, as stage 3
            "final9": 54 * h_conf,              # step 5 of 4.8: 2 arms × 9 fresh folds × 3 seeds
            "lockbox": 6 * h_conf}              # 2 arms × the one lockbox block × 3 seeds
    fwd = int((datetime.combine(AS_OF, datetime.min.time()) - datetime(2026, 10, 13)).total_seconds() / 60 // BLOCK_MIN)
    hist = int(((datetime(2025, 10, 1) - datetime(2017, 8, 17)).total_seconds() / 60 - FIT_MIN) // BLOCK_MIN)
    folds = {"used": 27, "lockbox": 1, "forward": fwd, "question_b": hist,
             "weeks_per_conf": round(5 * BLOCK_MIN / 1440 / 7, 1), "block_days": round(BLOCK_MIN / 1440, 1)}
    # The night's size verdict if it had been one of m hypotheses judged on the same folds (Holm's first step: α/m).
    diffs = np.array(_load(NIGHT / "result_stage3.json")["hygiene"]["size"]["diffs"])
    mean, se, n = float(diffs.mean()), float(diffs.std(ddof=1) / math.sqrt(len(diffs))), len(diffs)
    holm = []
    for m in (1, 2, 3, 4, 5, 10, 25):
        t = float(stats.t.ppf(1 - 0.025 / m, n - 1))
        holm.append({"m": m, "lo": mean - t * se, "hi": mean + t * se})
    qa = _load(HERE / "data" / "qa_fail_rate.json")
    t, o, at = N["together"], N["one_by_one"], N["gpu_h"]["attrib"]

    def bis(k):
        """Screens to find one broken change among k by halving."""
        return math.ceil(math.log2(k))

    def nights(h):
        return math.ceil(h / 12)

    def wait_years(k):
        """Years of forward bars until k fresh blocks exist, counting the ones already there."""
        return rn(max(0, k - fwd) * BLOCK_MIN / 1440 / 365.25, 1)

    def plural_nights(k):
        return f"{k} ноч{'ь' if k % 10 == 1 and k % 100 != 11 else 'и' if k % 10 in (2, 3, 4) and k % 100 not in (12, 13, 14) else 'ей'}"

    ready9 = datetime(2026, 10, 13) + (datetime(2026, 10, 14) - datetime(2026, 10, 13)) * (9 * BLOCK_MIN / 1440)
    months = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"]
    ready9_txt = f"{ready9.day} {months[ready9.month - 1]} {ready9.year}"
    rungs = [
        dict(k=1, opt="c", name="всё сразу", conf=1, screens=0, pack=N_CHANGES, folds=5,
             gpu=unit["confirm"] + unit["lockbox"],
             plan="Собрать все ~25 изменений уровня 4, затем одно подтверждение: новая сеть против сегодняшней и против якоря.",
             learn="Один ответ на всю пачку: лучше или нет.",
             pros=[f"Самая дешёвая проверка: ~{rn(unit['confirm'] + unit['lockbox'])} GPU-ч и 5 свежих фолдов.",
                   f"Видит совместный эффект частей: ночью три исправления гигиены вместе дали {sg(t)} к размеру, а по одному в сумме {sg(o)} (разведка, 1 seed).",
                   "Нет поправки на число гипотез: весь запас точности у одной.",
                   "Самый смелый шаг: архитектура меняется целиком."],
             cons=[f"Не видно, что сработало. Ночью половину прироста гигиены по размеру несло одно исправление из трёх (контекст σ), "
                   f"а выключенный штраф за тренд метрик не менял. Чтобы это узнать, понадобилось ещё {rn(at)} GPU-ч.",
                   f"В пачке почти наверняка есть поломка. В {qa['first_check_found_defect']} из {qa['items_with_qa_verdict']} задач первая "
                   "независимая проверка кода нашла ошибку. Поломки, видные только по результату (необученная skip-ветка, "
                   "vol 0,1 вместо 0), нашли по выходам прогонов, а не по коду.",
                   f"При ответе «нет» или «неопределённо» причину среди 25 изменений ищут делением пополам: ещё около {bis(N_CHANGES)} отсевов.",
                   "Первый ответ — только когда собраны все ~25 изменений.",
                   "Один вердикт на одном наборе фолдов: «неопределённо», как ночью по знаку, нечем уточнить."]),
        dict(k=2, opt="b", name="гигиена + остальное", conf=2, screens=0, pack=N_CHANGES - 6, folds=10,
             gpu=2 * unit["confirm"] + unit["lockbox"],
             plan="Гигиена отдельно (сделано ночью), затем остальные ~19 изменений одной пачкой.",
             learn="Эффект гигиены и один ответ на остальное.",
             pros=[f"Гигиена уже проверена: размер {sg(N['size']['mean'])} подтверждён, идёт в умолчания (D-073).",
                   f"Дёшево: ~{rn(2 * unit['confirm'] + unit['lockbox'])} GPU-ч на обе проверки; 5 из 10 свежих фолдов уже потрачены ночью."],
             cons=["Остальные 19 изменений — та же слепая пачка, что и «всё сразу»: поломка почти наверняка, вклад частей не виден.",
                   f"Поиск причины при «нет» — ещё около {bis(N_CHANGES - 6)} отсевов.",
                   "Итог гигиены «вровень с простыми моделями» не говорит, какие блоки строить дальше."]),
        dict(k=5, opt="a", name="путь 4.8", conf=2, screens=3, pack=6, folds=14,
             gpu=unit["confirm"] + unit["screen"] + unit["final9"] + unit["lockbox"],
             plan="5 ворот: гигиена ✓, CPU-отсев блоков ✓, скелет «якорь + Δ» (отсев на GPU), серийный движок (только ради скорости), "
                  "подтверждение и сейф.",
             learn="Какой шаг даёт прирост; на CPU-отсеве — какой блок.",
             pros=[f"Подтверждений только два. Остальные ворота — дешёвые отсевы на уже использованных фолдах: CPU — минуты, "
                   f"GPU — ~{rn(unit['screen'])} GPU-ч на вариант.",
                   "Шаги 1–2 пройдены: CPU-отсевы за минуты отбросили тёплые длинные EMA (4.9) и осцилляторы и нашли якорь с размахом.",
                   "Между воротами 4–6 изменений: поломка видна рано, искать её недолго."],
             cons=[f"Отсев мягче подтверждения: ночью знак прошёл отсев на 1 seed ({sg(N['screen_dir']['mean'])}), "
                   "а подтверждение на 3 seed назвало его неопределённым.",
                   "«Нет» на воротах может остановить блок, который работает только вместе с более поздним.",
                   f"Шагу 5 нужны 9 свежих фолдов и сейф. На годе Binance свежих фолдов нет. Форвард после 12 октября даёт "
                   f"{fwd} блока сейчас и один каждые {rn(BLOCK_MIN / 1440, 0)} дней: 9 наберутся к {ready9_txt} (их нужно скачать). Или вопрос B.",
                   "Шаги идут по очереди: каждый ждёт свои ворота."]),
        dict(k=10, opt="", name="по блокам", conf=10, screens=0, pack=3, folds=50,
             gpu=10 * unit["confirm"] + unit["lockbox"],
             plan="Отдельное подтверждение для каждого блока: якорь, головы без знака, ключи, сводки, кодировщик, потери, баланс…",
             learn="Вклад каждого блока — если он выше порога.",
             pros=["Видно, какой блок что даёт.", "Поломка не прячется: в каждой проверке 2–3 изменения."],
             cons=[f"~{rn(10 * unit['confirm'] + unit['lockbox'], 0)} GPU-ч — около "
                   f"{plural_nights(nights(10 * unit['confirm'] + unit['lockbox']))} GPU.",
                   f"50 свежих фолдов: на годе Binance их нет; форвард даёт одно подтверждение в ~{rn(folds['weeks_per_conf'], 0)} "
                   f"недель, на все — ~{wait_years(50)} года ожидания. Реально только с вопросом B.",
                   "Если блоки делят одни фолды, работает поправка Холма: уже при 4 гипотезах ночная победа по размеру не проходит порог.",
                   "Многие блоки дают +0,005…+0,01 — ниже минимального эффекта; по одному они выходят «неопределёнными».",
                   f"Блоки влияют друг на друга: ночью три исправления вместе {sg(t)}, а по одному в сумме {sg(o)} (разведка, 1 seed)."]),
        dict(k=25, opt="", name="каждое изменение", conf=25, screens=0, pack=1, folds=125,
             gpu=25 * unit["confirm"] + unit["lockbox"],
             plan="Подтверждение после каждого из ~25 изменений.",
             learn="Вклад каждого изменения — если он выше порога.",
             pros=["Точная атрибуция: каждая часть продукта обоснована.", "Поломку видно сразу."],
             cons=[f"~{rn(25 * unit['confirm'] + unit['lockbox'], 0)} GPU-ч — около "
                   f"{plural_nights(nights(25 * unit['confirm'] + unit['lockbox']))} GPU.",
                   f"125 свежих фолдов: форварда ждать ~{wait_years(125)} года; иначе почти половина всей истории Binance 2017–2025 "
                   f"(вопрос B, ~{hist} блоков), включая старые режимы рынка.",
                   "На общих фолдах при 25 гипотезах интервал ночной победы по размеру захватывает 0.",
                   f"Мелкие изменения по одному почти не проходят: порог +0,010 для знака и +0,020 для размера, а ночью два из трёх "
                   f"исправлений гигиены дали {sg(N['drops']['TIN'])} и {sg(N['drops']['LET'])}. Совместные эффекты теряются.",
                   "Время уходит на проверки, а не на поиск прорыва: экстенсивный путь."]),
    ]
    for r in rungs:
        r["gpu"] = round(r["gpu"], 2)
        r["bisect"] = bis(r["pack"]) if r["pack"] > 1 else 0
        # Rungs 2 and 5 start with tonight's hygiene confirmation: its GPU hours and its 5 folds are already spent.
        done = r["opt"] in ("a", "b")
        r["done_gpu"], r["done_folds"] = (round(unit["confirm"], 2), 5) if done else (0, 0)
    return {"unit": {k: round(v, 3) for k, v in unit.items()}, "cell_min": {"screen": round(60 * h_screen, 1), "confirm": round(60 * h_conf, 1)},
            "folds": folds, "holm": holm, "size_mean": mean, "min_effect": 0.02, "qa": qa, "rungs": rungs,
            "caps": {"study": 3, "night": 12}, "as_of": AS_OF.isoformat()}

# --- the depth levels -----------------------------------------------------------------------------------------------
LEVELS = [
    dict(n=0, name="Уже сделано", short="исходная → сегодня",
         summary="Поломки исполнения исходной сети исправлены: ×20, калибровка без пределов, тест вместо валидации, focal, бэктест с заглядыванием.",
         result="Итог: по знаку сеть = линейная модель (h1 0,527 = lr13), на h0 и h2 ниже; по размеру движения ниже HAR на 0,068.",
         lesson="Исполнение починили, а предел задают цели и информация.",
         adds=[], eff=None, cost=None, risk="—", kill="—", evidence="acc_recheck_v1, часть B; D-005…D-011, D-047, D-057"),
    dict(n=1, name="Гигиена", short="поверхностная",
         summary="Чиним то, из-за чего сеть проигрывает простым моделям. Схема та же, всё делается переключателями.",
         adds=["контекст HAR в голову дисперсии (VARIANCE_CONTEXT, уже есть, NT-306)", "ансамбль из 3 seed при выдаче (NT-315)"],
         eff={"dir": [0.516, 0.526], "size": [0.335, 0.365]}, cost=[6, 6], risk="низкий: всё — переключатели, умолчания не трогаем без A/B",
         kill="сеть не догоняет lr13 (−0,005) и HAR (−0,01) на 3 seed × 9 фолдов → этот ствол дальше не модернизируем",
         evidence="удаление skip после обучения: +0,033 (h0) и +0,019 (h2); без skip с начала (H1): +0,015 / +0,013, незначимо; var_context: 0,335 против 0,291; NT-107 по отчёту: до уровня HAR"),
    dict(n=2, name="Новые входы и цели", short="средняя",
         summary="Ствол тот же. Меняется то, что сеть видит (контекст режима, старшие масштабы) и что она предсказывает (размер движения).",
         adds=["контекст: HAR + час × выходные + растяжение во все головы", "сводки 15 мин и 1 ч", "головы без знака: барьеры и большие движения (NT-320)"],
         eff={"dir": [0.516, 0.528], "size": [0.35, 0.385]}, cost=[11, 12], risk="средний: новые головы обязаны бить HAR-логистику",
         kill="блок на CPU-отсеве добавляет меньше +0,005 сверх HAR → не строим",
         evidence="HAR-логистика: барьеры 0,57–0,61, большие движения 0,70–0,73; ключи режима (H97): +0,012…+0,027; наклоны 15-мин EMA: +0,005…+0,012"),
    dict(n=3, name="Новое ядро", short="глубокая",
         summary="Индикаторы считаются потоком с тёплым состоянием; каждая голова = якорь + поправка сети; эксперты по режиму.",
         adds=["якорь: HAR + ключи режима (линейная модель на train-блоке)", "эксперты по режиму (2–4)"],
         eff={"dir": [0.516, 0.528], "size": [0.357, 0.385]}, cost=[19, 27],
         risk="средне-высокий: долгая сборка; безоконный движок отложен за MVP (D-039)",
         kill="тёплые длинные EMA на CPU добавляют к якорю меньше +0,005 → серийный движок только ради скорости",
         evidence="набор NT-060: новый слой 0,72× времени старого, точность 1e-6; в стеках сеть сегодня добавляет к HAR +0,001 — якорь делает этот вклад явным; NT-321: тёплые длинные EMA сверх HAR ничего не дают"),
    dict(n=4, name="Новая сеть", short="полная переработка",
         summary="Новая модель в реестре из блоков, прошедших воронку: банк индикаторов, якорь, малый кодировщик, головы-поправки, 4–6 членов потерь.",
         adds=["малый кодировщик вместо связки внимание + свёртки + трансформер", "отчёт: вклад индикаторов как Δ над якорем"],
         eff={"dir": [0.516, 0.53], "size": [0.357, 0.39]}, cost=[25, 35],
         risk="высокий при сборке «одним махом», средний при поэтапной",
         kill="Δ над якорем не выше 0 ни для одной цели → индикаторы не несут информации сверх якоря; это и есть ответ на вопрос VISION",
         evidence="глубокая часть без skip = lr13 (+0,005 / 0,000 / −0,002); capacity_v1: gru_small −0,012 при h1 и +0,016 при h0, все ниже логистики 0,552"),
]

# --- component x level map: cells [L0..L4], each [state, text] or None (no change at that level) --------------------
# states: done (fixed earlier), keep, fix, add, replace, check, none (the component does not exist yet)
GRID = [
    dict(name="Вход и единицы", blocks=["in"], cells=[
        ["done", "OHLCV, 5 рядов (D-047)"], ["fix", "окно в единицах своей σ, выход в $ (NT-107, D-022)"], None,
        ["replace", "поток баров вместо окон"], None]),
    dict(name="Обучаемые индикаторы", blocks=["ind"], cells=[
        ["done", "×20 убран; 14 семейств × 3; матричная EMA"], None, ["check", "CPU: что индикаторы дают сверх HAR; тёплые длинные EMA — ничего (NT-321)"],
        ["replace", "серийный движок: тёплое состояние (NT-064…NT-068)"], ["keep", "банк индикаторов — продукт (VISION)"]]),
    dict(name="Мета-ветка периодов", blocks=["meta"], cells=[
        ["keep", "периоды подстраиваются под окно"], None, ["check", "вклад отдельно не измерен"],
        ["replace", "адаптация периода по барам (NT-065)"], None]),
    dict(name="Ствол: Bi-GRU", blocks=["gru"], cells=[
        ["keep", "без нормировки входа: ~92% гейтов насыщены"], ["fix", "нормировка входа (TRUNK_INPUT_NORM, NT-305)"], None, None,
        ["replace", "малый кодировщик: TCN или GRU 32; размер выбирает воронка"]]),
    dict(name="Внимание, свёртки, трансформер", blocks=["mt", "mc", "conv", "pe", "tr", "pool"], cells=[
        ["done", "внимание по каналам и пулинг — переключатели (NT-105)"], None, None, None,
        ["replace", "входят в малый кодировщик: глубокая часть даёт столько же, сколько lr13"]]),
    dict(name="Контекст HAR и режима", blocks=[], cells=[
        ["none", ""], ["add", "7 HAR-признаков в голову дисперсии (NT-306)"], ["add", "HAR + час × выходные + растяжение во все головы"],
        ["keep", "питает якорь"], None]),
    dict(name="Сводки 15 мин и 1 ч", blocks=[], cells=[
        ["none", ""], ["none", ""], ["add", "наклоны 15-мин EMA, часовые RV (тактика F7)"], None, None]),
    dict(name="Якорь: HAR + режим", blocks=[], cells=[
        ["none", ""], ["none", ""], ["none", ""], ["add", "линейные базы на train (HAR, HAR-логистика, lr13); голова = якорь + Δ, Δ стартует с 0"], None]),
    dict(name="Эксперты по режиму", blocks=[], cells=[
        ["none", ""], ["none", ""], ["none", ""], ["check", "2–4 эксперта с воротами по ключам режима (H97)"], ["keep", "если прошли отсев"]]),
    dict(name="Skip-ветка", blocks=["t1", "t5", "t15"], cells=[
        ["done", "линейный логит из 8 признаков (D-006)"], ["fix", "стандартизовать и стартовать из логистики (NT-307)"], None,
        ["replace", "её роль берёт якорь"], None]),
    dict(name="Голова направления", blocks=["t1", "t5", "t15"], cells=[
        ["done", "BCE (D-006)"], None, ["replace", "вспомогательная: в знаке почти нет информации"], ["replace", "lr13-якорь + Δ"], None]),
    dict(name="Голова дисперсии", blocks=["t1", "t5", "t15"], cells=[
        ["done", "гауссово NLL + CRPS"], ["fix", "контекст HAR (NT-306) и безразмерные цели (NT-107)"], None,
        ["replace", "log σ² = HAR + Δ"], None]),
    dict(name="Головы без знака", blocks=["t1", "t5", "t15"], cells=[
        ["none", ""], ["none", ""], ["add", "P(|r| > kσ) и P(движение > 20 б.п.) (NT-320)"], ["replace", "HAR-логистика + Δ"], None]),
    dict(name="Голова цены (β)", blocks=["t1", "t5", "t15"], cells=[
        ["done", "β-сжатие по cal (D-007); в трети прогонов β = 0"], None, None, None, ["check", "μ из головы распределения, выдача в $ (D-022)"]]),
    dict(name="Члены потерь", blocks=["loss"], cells=[
        ["done", "BCE, CRPS, NLL, физика; soft ECE и vol выключены (D-057)"], ["fix", "убрать импульсный приор (NT-311)"],
        ["replace", "4–6 членов по строгим правилам оценки"], None, None]),
    dict(name="Баланс весов", blocks=["cal"], cells=[
        ["done", "калибровка по медианам, пределы 0,1–20"], None, ["replace", "выровнять масштабы → GradNorm или FAMO (NT-039)"], None, None]),
    dict(name="Физические члены", blocks=["loss"], cells=[
        ["done", "шесть членов (D-003)"], None, ["keep", "судит абляция NT-006"], None, ["keep", "по итогу NT-006 (решение владельца, D-003)"]]),
    dict(name="Обучение и воспроизводимость", blocks=["fit"], cells=[
        ["done", "batch 256, до 20 эпох, лучшая эпоха (D-010, D-011)"], ["fix", "детерминизм для вердиктов (NT-312), ансамбль seed (NT-315)"], None, None, None]),
    dict(name="Разбиение и проверка", blocks=["val", "nb"], cells=[
        ["done", "4 блока с зазором (D-005), next-open, случайный ноль"], None,
        ["replace", "воронка: CPU → GPU-отсев → подтверждение → сейф (вопрос C)"], None, None]),
    dict(name="Интервалы", blocks=[], cells=[
        ["done", "конформные по realized vol (D-008)"], ["fix", "масштаб по HAR (NT-319)"], None, None, None]),
    dict(name="Отчёт об индикаторах", blocks=[], cells=[
        ["done", "открытые периоды, HTML-отчёт (NT-048)"], None, None, None,
        ["add", "вклад индикаторов как Δ над якорем: прямая мера «обученные лучше учебника»"]]),
]

# --- the reworked network (level 4) ----------------------------------------------------------------------------------
_V, _B, _P, _T, _A = ("rgba(152,135,239,.22)", "#9887ef"), ("rgba(51,140,237,.20)", "#338ced"), \
    ("rgba(226,77,139,.20)", "#e24d8b"), ("rgba(0,168,136,.20)", "#00a888"), ("rgba(210,142,5,.20)", "#d28e05")
blk = sv.blk
NEW = {
    "legend": [["вход и признаки", "#9887ef"], ["ядро", "#338ced"], ["якорь и режим", "#e24d8b"], ["головы = якорь + Δ", "#00a888"],
               ["обучение и проверка", "#d28e05"]],
    "blocks": [
        blk("ohlcv", 0, 0, _V, "Поток OHLCV", "1 мин, без окон", "серийный режим: состояние индикаторов идёт от бара к бару (D-032, D-037)"),
        blk("time", 0, 1, _P, "Время", "час UTC, выходные", "ключи режима без обучения; в H97 час × выходные дали 62% и 92% эффекта"),
        blk("bank", 1, 0, _V, "Банк индикаторов", "14 семейств, тёплое состояние",
            "обучаемые периоды — продукт VISION; единицы σ; градиент к периодам через рекурсию; слой 0,72× времени (NT-060)"),
        blk("ms", 1, 1, _V, "Сводки 15 мин и 1 ч", "RV и наклоны EMA", "тактика F7: наклоны 15-мин EMA — главные коэффициенты прогноза волатильности"),
        blk("keys", 1, 2, _P, "Ключи режима", "растяжение, RV-режим, час", "12 ключей H97: бустинг по ним прошёл обе цели на двух проверках"),
        blk("enc", 2, 0, _B, "Кодировщик", "малый TCN или GRU 32", "размер выбирает воронка; сегодня глубокая часть даёт столько же, сколько lr13 (C0)"),
        blk("exp", 2, 1, _B, "Эксперты по режиму", "2–4, ворота по ключам", "проверить на CPU, даёт ли смесь что-то сверх якоря"),
        blk("anchor", 2, 2, _P, "Якорь", "линейные базы + ключи режима",
            "по линейной модели на голову: HAR для σ², HAR-логистика для барьеров, lr13 для знака; учатся на train-блоке и задают нижнюю планку: сеть стартует с якоря, поправка Δ = 0"),
        blk("hs", 3, 0, _T, "log σ² = якорь + Δ", "гауссово NLL, CRPS", "якорь — HAR; поправка — от индикаторов и режима"),
        blk("hb", 3, 1, _T, "Барьеры = якорь + Δ", "P(|r| > kσ), BCE", "якорь — HAR-логистика (0,57–0,61 и 0,70–0,73 на Binance)"),
        blk("hd", 3, 2, _T, "P(вверх) = якорь + Δ", "вспомогательная, BCE", "якорь — lr13; в знаке почти нет информации (0,527)"),
        blk("hp", 3, 3, _T, "Δ цены в $", "μ, выдача в $ (D-022)", "выдача VISION сохраняется: Δ цены, P(вверх), σ² на каждом горизонте"),
        blk("loss", 4, 0, _A, "Потери", "4–6 членов, строгие правила", "BCE, гауссово NLL, CRPS; безразмерные; импульсного приора нет (NT-311)"),
        blk("bal", 4, 1, _A, "Баланс", "масштабы → GradNorm/FAMO", "сначала выровнять масштабы, потом автобалансировка (NT-039)"),
        blk("phys", 4, 2, _A, "Физические члены", "по итогу NT-006 (D-003)", "решение владельца: члены остаются, их судит абляция"),
        blk("ens", 4, 3, _A, "Ансамбль и детерминизм", "3 seed; детерминизм в вердиктах", "ансамбль: +0,016 AUC при h1 (часть S); детерминизм: NT-312"),
        blk("rep", 4, 4, _A, "Отчёт", "индикаторы и их вклад Δ", "прямая мера «обученные индикаторы лучше учебника» (VISION, D-020)"),
    ],
    "edges": [["ohlcv", "bank"], ["ohlcv", "ms"], ["ohlcv", "keys"], ["time", "keys"], ["bank", "enc"], ["ms", "enc"], ["enc", "exp"],
              ["keys", "exp"], ["keys", "anchor"], ["exp", "hs"], ["exp", "hb"], ["exp", "hd"], ["exp", "hp"],
              ["anchor", "hs", "dash"], ["anchor", "hb", "dash"], ["anchor", "hd", "dash"],
              ["hs", "loss"], ["hb", "loss"], ["hd", "loss"], ["hp", "loss"], ["loss", "bal"]],
}

GALLERY = [
    dict(tag="брать", name="Головы без знака", text="HAR-логистика на Binance: барьеры 0,57–0,61, большие движения 0,70–0,73. Информация есть."),
    dict(tag="брать", name="Якорь HAR + режим", text="Сеть сегодня ниже HAR на 0,068. С якорем «не хуже базы» на обучении становится свойством конструкции."),
    dict(tag="брать", name="Безразмерные единицы", text="Главная причина недодисперсии головы (NT-107): оракул 3,3 → 1,3."),
    dict(tag="брать", name="Ключи режима", text="H97: бустинг по 12 ключам прошёл обе цели на двух проверках; час × выходные — бóльшая часть эффекта."),
    dict(tag="не брать", name="Тёплые длинные EMA ради информации", text="Проверено (NT-321, 4.9): EMA на 64–3 500 баров, посчитанные заранее, ничего не добавили к HAR ни для размера, ни для знака; тёплые = холодные."),
    dict(tag="проверить", name="Эксперты по режиму", text="Нелинейность по ключам есть (H97). Нужна ли она внутри сети — решит CPU-отсев."),
    dict(tag="проверить", name="Сводки 15 мин и 1 ч", text="Наклоны 15-мин EMA: +0,005…+0,012 к волатильности (F7). Как база 15 мин не лучше минут."),
    dict(tag="проверить", name="Размер кодировщика", text="capacity_v1: gru_small −0,012 при h1 и +0,016 при h0 (1 seed). Решит воронка, а не вкус."),
    dict(tag="не брать", name="Ёмкость для знака", text="capacity_v1: все варианты ниже логистики (0,552). Глубокая часть = lr13."),
    dict(tag="не брать", name="JEPA-предобучение", text="H34–H55 (~20 ч): знак ниже логистики; волатильность — не сверх HAR."),
    dict(tag="не брать", name="Фундаментальные модели", text="H97: Chronos-2, TTM, Kronos, VisionTS +0,002…+0,007; контроль побил их в 35 из 36."),
    dict(tag="не брать", name="Геометрия для знака", text="≤ +0,0001 сверх учебных индикаторов (N1–N7); слой геометрии улучшил только log loss."),
]

PATH = [
    dict(name="Гигиена", what="NT-307, NT-107 + VARIANCE_CONTEXT, NT-311; 3 seed × 9 фолдов Binance", gate="догнали lr13 (−0,005) и HAR (−0,01)?",
         fail="нет → этот ствол дальше не модернизируем, сразу шаг 3", cost="6 задач · ~6 GPU-ч"),
    dict(name="CPU-отсев блоков", what="головы без знака, ключи режима, сводки 15 мин и 1 ч, тёплые длинные EMA — против HAR-якоря на 9 фолдах",
         gate="блок добавляет ≥ +0,005 сверх якоря?", fail="нет → блок не берём", cost="минуты CPU на блок"),
    dict(name="Скелет новой сети", what="модель «якорь + поправка» в реестре: оконные индикаторы, малый кодировщик, головы без знака; 1 seed × 9 фолдов",
         gate="Δ над якорем выше 0 хотя бы для одной цели?", fail="нет → индикаторы не дают информации сверх якоря: это ответ VISION", cost="4–6 задач · ~5 GPU-ч"),
    dict(name="Серийный движок", what="только ради скорости: CPU-отсев NT-321 пользы тёплых длинных EMA не нашёл (4.9)",
         gate="нужен ли выигрыш скорости шага (D-018)?", fail="нет → остаётся окно", cost="6–8 задач · ~12 GPU-ч"),
    dict(name="Подтверждение и сейф", what="3 seed × 9 нетронутых фолдов, число попыток в отчёте; форвард-месяцы Binance", gate="лучше якоря и сегодняшней сети?",
         fail="нет → в продукт идёт якорь, сеть остаётся исследованием", cost="~10 GPU-ч"),
]

DECISION = dict(
    q="D. Какой путь выбрать?",
    options=[
        ["a", "Поэтапно: 5 ворот, из них 2 подтверждения; шаги 1–2 пройдены этой ночью; серийный движок — только если понадобится "
              "скорость (рекомендую)"],
        ["b", "Только гигиена (уровень 1), дальше решать по её итогу. Гигиена проверена ночью и принята (D-073), её итог — вровень "
              "с простыми моделями"],
        ["c", "Сразу полная переработка (уровень 4): одна проверка в конце, без промежуточных ворот"],
    ],
    note="После ночи вопрос сузился до шагов 3–5: сколько ворот поставить между скелетом и финалом (вилка 4.10). При любом ответе "
         "финальному подтверждению нужны свежие фолды, а на годе Binance их не осталось: нужен вопрос B или загрузка форвард-месяцев. CPU-отсев вашей идеи (4.9) "
         "не нашёл пользы тёплых длинных EMA, поэтому шаг 4 нужен только ради скорости, и решение D-039 трогать не нужно. "
         "Выдача VISION не меняется: Δ цены в $, P(вверх) и σ² на каждом горизонте; головы без знака добавляются.",
)


def apply_night(N):
    """Bring the static parts (4.1 levels, 4.5 anchor, 4.7 cards) up to date with the night; numbers come from N."""
    s, d, h1, h4 = N["size"]["mean"], N["dir"]["mean"], N["cpu_h1"]["mean"], N["cpu_h4"]["mean"]
    LEVELS[1]["evidence"] = (f"ночь 1–2 декабря (funnel_night_v1): размер {sg(s)} подтверждён, знак {sg(d)} неопределённо, "
                             "против простых моделей вровень; " + LEVELS[1]["evidence"])
    LEVELS[2]["evidence"] = (f"ночь (CPU, 18 фолдов): индикаторы и ключи режима поверх якоря с размахом {sg(h4)} к касанию ±1σ, "
                             "подтверждено; " + LEVELS[2]["evidence"])
    LEVELS[3]["evidence"] = (f"ночь (CPU, 18 фолдов): якорь с размахом {sg(h1)} к касанию ±1σ против HAR по закрытиям, "
                             "подтверждено; " + LEVELS[3]["evidence"])
    anchor = next(b for b in NEW["blocks"] if b["id"] == "anchor")
    anchor["shape"] = "база с размахом + час × выходные"
    anchor["detail"] = (f"HAR + Паркинсон, размах 15/60, ATR, ширина полос: {sg(h1)} AUC к касанию ±1σ против HAR по закрытиям "
                        "(ночь, 18 фолдов, подтверждено); по линейной модели на голову, учатся на train-блоке и задают нижнюю планку: "
                        "сеть стартует с якоря, поправка Δ = 0")
    cards = {g["name"]: g for g in GALLERY}
    cards["Головы без знака"]["text"] = (f"Касание ±1σ за 15 мин: индикаторы и ключи режима дают {sg(h4)} AUC поверх якоря "
                                         "с размахом (ночь, 18 фолдов, подтверждено). Знаку — ничего.")
    cards["Якорь HAR + режим"].update(name="Якорь с размахом + режим", text=(
        f"HAR + Паркинсон, размах, ATR, ширина полос: {sg(h1)} AUC к касанию против HAR по закрытиям (ночь, 18 из 18 фолдов, "
        "подтверждено). С якорем «не хуже базы» — свойство конструкции."))
    cards["Ключи режима"]["text"] = (f"Без часа × выходных касание теряет {rn(N['hourwk']['mean'], 3)} AUC "
                                     "(ночь, разведка). H97: бустинг по 12 ключам прошёл обе цели.")
    new = [dict(tag="брать", name="Гигиена сети", text=(f"Размер {sg(s)} подтверждён на 5 нетронутых фолдах × 3 seed; знак {sg(d)} — "
                                                         "неопределённо. Вровень с простыми моделями. В умолчания (D-073).")),
           dict(tag="брать", name="|Растяжение| с обучаемым периодом", text=(
               f"|log close − log EMA_p| / σ√p: без него касание теряет {rn(N['stretch']['mean'], 3)} AUC (9 из 9 фолдов, ночь, разведка). "
               "Беззнаковый выход — цель для обучаемого периода (VISION)."))]
    i = max(i for i, g in enumerate(GALLERY) if g["tag"] == "брать") + 1
    GALLERY[i:i] = new
    j = next(i for i, g in enumerate(GALLERY) if g["name"].startswith("Тёплые длинные EMA")) + 1
    GALLERY.insert(j, dict(tag="не брать", name="Осцилляторы поверх якоря", text=(
        "RSI, Stochastic, Williams %R, MACD, CCI, %b, MFI: ≈ 0 каждый поверх якоря с размахом (ночь, разведка). "
        "Работают |растяжение| и сезонность.")))


def bank_data():
    """NT-321: the bank's precision (data/ema_bank_check.log) and the CPU screen (runs/experiments/nt321_bank_screen)."""
    prec = []
    for line in (HERE / "data" / "ema_bank_check.log").read_text(encoding="utf-8").splitlines():
        m = re.search(r"ratio ([\d.]+):\s+(\d+) bank periods.*median ([\d.]+), p95 ([\d.]+), max ([\d.]+)", line)
        if m:
            prec.append({"ratio": float(m.group(1)), "n": int(m.group(2)), "median": float(m.group(3)),
                         "p95": float(m.group(4)), "max": float(m.group(5))})
    exp = REPO / "runs" / "experiments" / "nt321_bank_screen"
    screen = json.loads((exp / "summary.json").read_text(encoding="utf-8"))
    gbm = json.loads((exp / "summary_gbm.json").read_text(encoding="utf-8"))
    paired = {tn: {k: v for k, v in d.items() if k in ("base_mean", "SW", "LW", "LC", "VW", "NOISE", "LW_minus_LC")}
              for tn, d in screen["paired"].items()}
    return {"precision": prec, "paired": paired, "gbm": gbm["paired"], "tries": screen["tries"], "grid": screen["grid"]}


# --- 4.1 code panel: snippets by anchor, highlighted at build time (code_map.py) ------------------------------------
MAX_SNIPPET_LINES = 40
_SOURCES = {}


def _source(ref, path):
    """A file's text at a git revision (``git show``) or in the working tree; cached."""
    if (ref, path) not in _SOURCES:
        if ref:
            out = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=REPO, capture_output=True, check=True)
            _SOURCES[(ref, path)] = out.stdout.decode("utf-8")
        else:
            _SOURCES[(ref, path)] = (REPO / path).read_text(encoding="utf-8")
    return _SOURCES[(ref, path)]


def _token_class(tt):
    while tt not in STANDARD_TYPES and tt.parent is not None:
        tt = tt.parent
    return STANDARD_TYPES.get(tt, "")


def highlight_lines(lines):
    """Python lines -> one HTML string per line (pygments tokens; a token that spans lines is split per line)."""
    out, cur = [], []
    for tt, val in PythonLexer(stripnl=False, ensurenl=True).get_tokens("\n".join(lines) + "\n"):
        for j, part in enumerate(val.split("\n")):
            if j:
                out.append("".join(cur))
                cur = []
            if part:
                c = _token_class(tt)
                esc = html.escape(part, quote=False)
                cur.append(f'<span class="{c}">{esc}</span>' if c else esc)
    if cur:
        out.append("".join(cur))
    return out[:len(lines)]


_PS_KW = re.compile(r"\b(for|in|if|else|return|while|yield|and|or|not|range)\b")
_PS_NUM = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)(?![\w])")


def highlight_pseudo(text):
    """Pseudocode -> HTML lines: comments grey, a few keywords and numbers coloured."""
    out = []
    for line in text.split("\n"):
        code, _, comment = line.partition("#")
        code = _PS_NUM.sub(r'<span class="m">\1</span>', _PS_KW.sub(r'<span class="k">\1</span>', html.escape(code, quote=False)))
        out.append(code + (f'<span class="c">#{html.escape(comment, quote=False)}</span>' if _ or comment else ""))
    return out


def extract_snippet(key, spec):
    """One SNIPS entry -> label, source, line range and highlighted, dedented lines. Stops the build when an anchor
    is missing or the snippet is too long, so the page never quotes code that is gone."""
    text = _source(spec["ref"], spec["path"])
    where = None
    if spec["cell"]:
        cells = json.loads(text)["cells"]
        idx = next((i for i, c in enumerate(cells) if c.get("cell_type") == "code"
                    and re.search(spec["cell"], "".join(c.get("source", [])))), None)
        if idx is None:
            raise SystemExit(f"code_map {key}: no code cell matches {spec['cell']!r} in {spec['path']}")
        lines, where = "".join(cells[idx]["source"]).splitlines(), f"ячейка {idx}"
    else:
        lines = text.splitlines()
    a = next((i for i, ln in enumerate(lines) if re.search(spec["start"], ln)), None)
    if a is None:
        raise SystemExit(f"code_map {key}: start {spec['start']!r} not found in {spec['path']}@{spec['ref'] or 'working tree'}")
    if spec["n"]:
        b = a + int(spec["n"]) - 1
    else:
        b = next((i for i in range(a, len(lines)) if re.search(spec["end"], lines[i])), None)
        if b is None:
            raise SystemExit(f"code_map {key}: end {spec['end']!r} not found after line {a + 1} of {spec['path']}")
    if b - a + 1 > MAX_SNIPPET_LINES:
        raise SystemExit(f"code_map {key}: {b - a + 1} lines is over {MAX_SNIPPET_LINES}")
    chunk = lines[a:b + 1]
    indent = min((len(ln) - len(ln.lstrip()) for ln in chunk if ln.strip()), default=0)
    chunk = [ln[indent:] for ln in chunk]
    marks = [any(re.search(m, lines[a + k]) for m in spec["mark"]) for k in range(len(chunk))]
    for m in spec["mark"]:
        if not any(re.search(m, ln) for ln in lines[a:b + 1]):
            raise SystemExit(f"code_map {key}: mark {m!r} matches no line of the snippet")
    return {"label": spec["label"], "path": spec["path"], "ref": spec["ref"], "where": where, "a": a + 1, "b": b + 1,
            "lines": highlight_lines(chunk), "marks": marks}


STATUS = {"src": "в пакете", "part": "частично в пакете", "proto": "прототип или CPU-скрипт", "none": "кода нет"}


def code_data():
    """Snippets, per-block level entries, the side panel's new components and a per-level readiness summary."""
    snips = {k: extract_snippet(k, s) for k, s in cm.SNIPS.items()}

    def entry(e):
        missing = [k for k in e["snips"] if k not in snips]
        if missing:
            raise SystemExit(f"code_map: entry {e['title']!r} names unknown snippets {missing}")
        return {**e, "pseudo": highlight_pseudo(e["pseudo"]), "note": e.get("note", "")}

    blocks = {b: [entry(e) for e in es] for b, es in cm.ENTRIES.items()}
    adds = {f"{lv},{i}": entry(e) for (lv, i), e in cm.ADDS.items()}
    names = {b["id"]: b["name"] for b in sv.ARCH["blocks"]}
    names["tower"] = "Башни 1, 5 и 15 мин"
    for (lv, i) in cm.ADDS:                       # every new component of the side panel has an entry
        if i >= len(LEVELS[lv]["adds"]):
            raise SystemExit(f"code_map: ADDS ({lv}, {i}) has no matching component in LEVELS[{lv}]['adds']")
    for lv in range(1, 5):
        if len(LEVELS[lv]["adds"]) != sum(1 for (x, _) in cm.ADDS if x == lv):
            raise SystemExit(f"code_map: level {lv} lists {len(LEVELS[lv]['adds'])} new components; ADDS covers a different number")
    # readiness: distinct changes per level (a shared entry such as the small encoder counts once)
    summary = []
    for lv in range(5):
        seen, items = set(), []
        for b, es in cm.ENTRIES.items():
            if b in ("t1", "t5", "t15"):
                continue
            for e in es:
                key = b if lv == 0 else e["title"]          # level 0 counts blocks; later levels count changes
                if e["lv"] == lv and key not in seen:
                    seen.add(key)
                    items.append({"name": names.get(b, b) if lv == 0 else e["title"], "code": e["code"]})
        for (x, _), e in cm.ADDS.items():
            if x == lv and e["title"] not in seen:
                seen.add(e["title"])
                items.append({"name": e["title"], "code": e["code"]})
        summary.append({"lv": lv, "items": items})
    css = "\n".join(line for line in HtmlFormatter(style="github-dark").get_style_defs(".cd").splitlines()
                    if line.startswith(".cd .") and not line.startswith(".cd .hll"))
    return {"snips": snips, "blocks": blocks, "adds": adds, "names": names, "summary": summary, "status": STATUS,
            "css": css, "orig": cm.ORIG}


def extract_house_style():
    """The <style> body and the chart helpers of the strategy page, so every report shares one look."""
    page = (SV / "template.html").read_text(encoding="utf-8")
    style = re.search(r"<style>(.*?)</style>", page, re.S).group(1)
    start, end = page.index('const NS = "http://www.w3.org/2000/svg";'), page.index("const RENDER = {};")
    return style, page[start:end]


def main():
    style, helpers = extract_house_style()
    night = night_data()
    apply_night(night)
    path = [p | st for p, st in zip(PATH, path_status(night), strict=True)]
    fork = fork_data(night)
    code = code_data()
    data = {"ref": REF, "levels": LEVELS, "grid": GRID, "orig": sv.ARCH, "neu": NEW, "gallery": GALLERY, "path": path,
            "decision": DECISION, "bank": bank_data(), "night": night, "fork": fork, "code": code}
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for marker in ("/*__STYLE__*/", "/*__HELPERS__*/", "/*__DATA__*/{}"):
        if page.count(marker) != 1:
            raise SystemExit(f"template.html must contain {marker} exactly once")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("/*__STYLE__*/", style).replace("/*__HELPERS__*/", helpers).replace("/*__DATA__*/{}", blob)
    OUT.write_text(page, encoding="utf-8")
    print(f"{OUT.relative_to(REPO)}: {OUT.stat().st_size / 1024:.0f} KB; {len(LEVELS)} levels, {len(GRID)} components, "
          f"{len(NEW['blocks'])} new blocks, {len(GALLERY)} cards, {len(PATH)} steps, {len(fork['rungs'])} rungs")
    print("fork:", "; ".join(f"{r['k']}: {r['gpu']} GPU-h, {r['folds']} folds" for r in fork["rungs"]),
          "| unit", fork["unit"], "| folds", fork["folds"])
    print(f"code: {len(code['snips'])} snippets, {len(cm.ENTRIES)} blocks, {len(code['adds'])} new components;",
          "; ".join(f"level {s['lv']}: " + ", ".join(f"{k} {sum(1 for i in s['items'] if i['code'] == k)}" for k in STATUS)
                    for s in code["summary"]))


if __name__ == "__main__":
    main()
