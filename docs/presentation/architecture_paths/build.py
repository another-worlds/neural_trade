"""Build presentations/6_architecture_paths.html: how to rework or modernise the original network (owner request of
2026-12-01, "формат как в секции №3"). Russian, for the owner.

The page reuses the house style and the chart helpers of ../strategy_vision/template.html (extracted at build time,
so both reports look the same) and the original architecture of ../strategy_vision/build.py. Every claim names its
source; the expected effects are labelled estimates.

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/architecture_paths/build.py
"""
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SV = HERE.parent / "strategy_vision"
OUT = REPO / "presentations" / "6_architecture_paths.html"

_spec = importlib.util.spec_from_file_location("sv_build", SV / "build.py")
sv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sv)

# --- measured references (acc_recheck_v1 REPORT 6.2 / REPORT_h.txt; Binance, 9 dev folds) ------------------------
REF = {
    "dir_today": round((0.495 + 0.527 + 0.506) / 3, 3),   # default network, mean AUC h0-h2
    "dir_lr13": round((0.523 + 0.525 + 0.527) / 3, 3),    # 13-feature logistic
    "size_today": 0.291, "size_har": 0.357, "size_varctx": 0.335,  # Spearman of sigma with |move|, h1
}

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
        ["a", "Поэтапно: шаги 1–5 с воротами; серийный движок — только если понадобится скорость (рекомендую)"],
        ["b", "Только гигиена (уровень 1), дальше решать по её итогу"],
        ["c", "Сразу полная переработка (уровень 4), без промежуточных ворот"],
    ],
    note="CPU-отсев вашей идеи (4.9) не нашёл пользы тёплых длинных EMA. Поэтому шаг 4 нужен только ради скорости, и решение D-039 (безоконная работа после MVP) трогать не нужно. Выдача VISION не меняется: Δ цены в $, P(вверх) и σ² на каждом горизонте; головы без знака добавляются.",
)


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


def extract_house_style():
    """The <style> body and the chart helpers of the strategy page, so every report shares one look."""
    page = (SV / "template.html").read_text(encoding="utf-8")
    style = re.search(r"<style>(.*?)</style>", page, re.S).group(1)
    start, end = page.index('const NS = "http://www.w3.org/2000/svg";'), page.index("const RENDER = {};")
    return style, page[start:end]


def main():
    style, helpers = extract_house_style()
    data = {"ref": REF, "levels": LEVELS, "grid": GRID, "orig": sv.ARCH, "neu": NEW, "gallery": GALLERY, "path": PATH,
            "decision": DECISION, "bank": bank_data()}
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for marker in ("/*__STYLE__*/", "/*__HELPERS__*/", "/*__DATA__*/{}"):
        if page.count(marker) != 1:
            raise SystemExit(f"template.html must contain {marker} exactly once")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("/*__STYLE__*/", style).replace("/*__HELPERS__*/", helpers).replace("/*__DATA__*/{}", blob)
    OUT.write_text(page, encoding="utf-8")
    print(f"{OUT.relative_to(REPO)}: {OUT.stat().st_size / 1024:.0f} KB; {len(LEVELS)} levels, {len(GRID)} components, "
          f"{len(NEW['blocks'])} new blocks, {len(GALLERY)} cards, {len(PATH)} steps")


if __name__ == "__main__":
    main()
