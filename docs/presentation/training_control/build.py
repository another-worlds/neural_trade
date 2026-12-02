"""Build presentations/8_training_control.html: how popular systems control training, and what our harness takes from
them (owner requests of 2026-12-02: "Проанализируй системы контроля обучения … вдохновиться их метриками и
системами", and the controlling harness of D-074 round 3). Russian, for the owner.

The content is curated research: every system, number and cell names its source (SOURCES, cited by key). What we log
today is checked against the code (src/neural_trade/training/custom_model.py NT-037 counters, callbacks.py,
stability_guard.py), and named by file in OURS. Style and chart helpers come from ../strategy_vision/template.html.

    C:/Users/Step/miniforge3/envs/nt/python docs/presentation/training_control/build.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SV = HERE.parent / "strategy_vision"
OUT = REPO / "presentations" / "8_training_control.html"

SOURCES = {
    "sm": ("Amazon SageMaker Debugger, список встроенных правил", "https://docs.aws.amazon.com/sagemaker/latest/dg/debugger-built-in-rules.html"),
    "cockpit": ("Schneider, Dangel, Hennig. Cockpit: A Practical Debugging Tool for the Training of Deep Neural Networks. NeurIPS 2021",
                "https://arxiv.org/abs/2102.06604"),
    "cockpit_docs": ("Cockpit: приборы и величины (документация)", "https://cockpit.readthedocs.io/en/stable/api/instruments.html"),
    "traincheck": ("Jiang et al. Training with Confidence: Catching Silent Errors in Deep Learning Training with Automated Proactive Checks. OSDI 2025",
                   "https://arxiv.org/abs/2506.14813"),
    "autotrainer": ("Zhang, Zhai, Ma, Shen. AutoTrainer: An Automatic DNN Training Problem Detection and Repair System. ICSE 2021",
                    "https://people.cs.umass.edu/~shiqingma/papers/2021/Zhang2021ICSE.pdf"),
    "palm": ("Chowdhery et al. PaLM: Scaling Language Modeling with Pathways (2022)", "https://arxiv.org/abs/2204.02311"),
    "instab": ("ML Engineering: Avoiding, Recovering From and Understanding Instabilities (сводка практик PaLM, OPT)",
               "https://saforem2.github.io/ml-engineering/qmd/training/instabilities"),
    "k2v2": ("K2-V2: A 360-Open, Reasoning-Enhanced LLM (2025)", "https://arxiv.org/abs/2512.06201"),
    "k2h": ("K2-Horizon: A Frontier Fleet of Open Source Language Models (2026)", "https://arxiv.org/abs/2611.21003"),
    "spectral": ("Спектральное выравнивание как ранний сигнал взрыва потерь (2025)", "https://arxiv.org/abs/2510.04202"),
    "wandb": ("Weights & Biases: оповещения run.alert()", "https://docs.wandb.ai/models/runs/alert"),
    "tbdbg": ("TensorBoard Debugger V2 (TF 2.3+): числовые проблемы", "https://www.tensorflow.org/tensorboard/debugger_v2"),
    "ww": ("Martin, Peng, Mahoney. Predicting trends in the quality of state-of-the-art neural networks without access to training or testing data. Nat. Commun. 2021",
           "https://arxiv.org/abs/2002.06716"),
    "karpathy": ("Karpathy, Building makemore Part 3: Activations & Gradients, BatchNorm (конспект лекции)",
                 "https://sam-watts.github.io/blog/notes/karpathy-zero-to-hero/makemore_3_act_init_bn.html"),
    "playbook": ("Google Deep Learning Tuning Playbook: научный подход (scientific / nuisance / fixed)",
                 "https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific"),
    "pbt": ("Jaderberg et al. Population Based Training of Neural Networks (2017)", "https://arxiv.org/abs/1711.09846"),
}

# The systems: what each watches, what it does when something is wrong, its published evidence, what we take.
# level: the highest action it takes on its own: 0 records, 1 alerts, 2 stops, 3 rolls back and goes on, 4 repairs.
SYSTEMS = [
    dict(id="trk", name="Трекеры: W&B, TensorBoard", level=1, src=["wandb"],
         watch="кривые, гистограммы весов и градиентов", act="оповещение по условию (run.alert, Slack или почта)",
         ev="Сам ничего не диагностирует: правила пишет пользователь.", take="оповещения на наши детекторы", verdict="частично"),
    dict(id="tbd", name="TensorBoard Debugger V2", level=1, src=["tbdbg"],
         watch="здоровье каждого тензора: NaN, ±∞ (режим FULL_HEALTH)", act="тревога и переход к первой операции, давшей NaN",
         ev="Есть в TF 2.3+, значит и в нашем TF 2.10.", take="при NaN — автоматический дамп шага и поиск первой плохой операции",
         verdict="берём"),
    dict(id="sm", name="SageMaker Debugger", level=2, src=["sm"],
         watch="правила: взрыв тензора, потеря не падает, мёртвые ReLU, насыщение tanh и сигмоиды, отношение шага к весам, переобучение",
         act="статус «IssueFound», остановка задания, уведомление; до 20 правил на задание",
         ev="Новых клиентов AWS в 2026 году перестал подключать (по документации).",
         take="формат правила: сигнал + порог + терпение + действие; правило отношения шага к весам", verdict="берём"),
    dict(id="cockpit", name="Cockpit", level=0, src=["cockpit", "cockpit_docs"],
         watch="шаг относительно кривизны (α), расстояние от старта, норма градиента, тесты градиента (норма, скалярное произведение, ортогональность), "
               "максимум и след гессиана, TIC, отношение сигнал/шум градиента (GSNR)",
         act="только показывает: приборная панель внутри обучения", ev="Накладные расходы — меньше 2× (по статье).",
         take="α как датчик «шаг слишком велик или мал»; GSNR; кривизну — по требованию", verdict="частично"),
    dict(id="karpathy", name="Диагностика Карпати", level=0, src=["karpathy"],
         watch="гистограммы активаций, доля насыщенных (|tanh| > 0,97), отношение шага к весам ≈ 1e-3 по слоям",
         act="человек смотрит графики", ev="Эвристики из лекций, не стандарт.",
         take="отношение шага к весам по группам слоёв; насыщение гейтов GRU", verdict="берём"),
    dict(id="tc", name="TrainCheck", level=2, src=["traincheck"],
         watch="инварианты обучения, выведенные автоматически из правильных прогонов", act="нарушение инварианта — отчёт с местом в коде",
         ev="Поймал 18 из 20 тихих ошибок за одну итерацию; детекторы по сигналам (потери, градиенты) — 2 из 20.",
         take="инварианты, выученные на наших здоровых прогонах, а не только пороги вручную", verdict="берём"),
    dict(id="at", name="AutoTrainer", level=4, src=["autotrainer"],
         watch="исчезающий и взрывной градиент, умирающие ReLU, колебания потерь, медленная сходимость",
         act="сам чинит: перебирает исправления по порядку и проверяет результат",
         ev="Починил 97,33% проблемных моделей, точность в среднем +47,08% (495 моделей).",
         take="книга исправлений: проблема → исправления по порядку → проверка", verdict="частично"),
    dict(id="llm", name="Обучение больших моделей: PaLM, OPT, K2", level=3, src=["palm", "instab", "k2v2", "k2h", "spectral"],
         watch="всплески потерь (K2: устойчивый z-score от скользящей медианы, порог 5)",
         act="откат к последней стабильной точке, пропуск батчей, перезапуск; в OPT — со снижением LR",
         ev="У PaLM-540B около 20 всплесков даже с клипом. В K2 норма градиента предупреждает лишь за ~10 шагов.",
         take="откат и снижение LR как автоматические средства; правило всплеска по z-score", verdict="берём"),
    dict(id="ww", name="WeightWatcher", level=0, src=["ww"],
         watch="спектр собственных чисел матриц весов: показатель α степенного хвоста",
         act="только оценивает", ev="Средний α ниже 2 — признак переобучения (эвристика). Нужно ≥ 50 собственных чисел на матрицу.",
         take="почти неприменим: наши матрицы малы (Dense 16, GRU 64)", verdict="не берём"),
    dict(id="hpo", name="Подбор гиперпараметров: Hyperband, PBT, Optuna", level=4, src=["pbt", "wandb"],
         watch="метрику на проверочных данных", act="останавливает слабые испытания; PBT копирует веса лучших и сдвигает гиперпараметры",
         ev="Оптимизирует проверочную метрику, поэтому подгоняет под неё.",
         take="только в отсеве воронки, с подсчётом попыток; вердикт — на свежих фолдах", verdict="частично"),
]

# Signals x systems. Cell: 2 acts on it, 1 shows or logs it, 0 nothing. "us": what our code does today (2 a rule acts,
# 1 logged without a rule, 0 not logged), with the evidence.
SIGNALS = [
    ("Потери: кривая и члены", {"trk": 1, "sm": 2, "cockpit": 1, "karpathy": 1, "at": 2, "llm": 2, "hpo": 2},
     (1, "пишем каждый член (contrib_*, NT-037); правил нет")),
    ("NaN и ±∞", {"tbd": 2, "sm": 2, "llm": 2}, (2, "StabilityGuard останавливает прогон (NT-038, строгий режим)")),
    ("Всплеск потерь", {"llm": 2}, (0, "не отслеживаем")),
    ("Потеря не падает, застой", {"sm": 2, "at": 2, "hpo": 2}, (2, "ReduceLROnPlateau и EarlyStopping по val_loss")),
    ("Норма градиента по группам", {"trk": 1, "cockpit": 1, "karpathy": 1, "at": 2, "llm": 1},
     (1, "grad_norm_max_main и _indicator за эпоху (NT-037)")),
    ("Доля клипа", {"llm": 1}, (1, "счётчики клипа (NT-037)")),
    ("Доли градиента по членам потерь", {}, (1, "зонд за флагом PROBE_GRADIENTS (NT-037)")),
    ("Отношение шага к весам", {"sm": 2, "karpathy": 1}, (0, "не пишем")),
    ("Насыщение и мёртвые узлы", {"sm": 2, "karpathy": 1, "at": 2}, (1, "только «мёртвые зоны» головы σ")),
    ("Шаг относительно кривизны (α), гессиан", {"cockpit": 1}, (0, "не пишем")),
    ("Шум градиента (GSNR, тесты батча)", {"cockpit": 1}, (0, "не пишем")),
    ("Инварианты здоровых прогонов", {"tc": 2, "sm": 1}, (1, "инварианты в CI и эталонный прогон — до обучения, не во время")),
    ("Разрыв обучение — проверка", {"trk": 1, "sm": 2, "hpo": 2}, (2, "EarlyStopping отдаёт лучшую эпоху (D-011)")),
    ("Спектр весов", {"ww": 1}, (0, "не пишем")),
]

LEVELS = ["записывает", "предупреждает", "останавливает", "откатывает и продолжает", "чинит сам"]

HARNESS = {
    "tiers": [
        ("уже пишем, бесплатно", ["потери по членам", "норма градиента по группам", "доля клипа", "NaN по членам", "LR", "метрики проверки",
                                 "периоды индикаторов", "веса калибровки"]),
        ("дёшево, ≤ 2% шага", ["отношение шага к весам по группам", "насыщение гейтов GRU и выходов", "всплеск потерь: z-score от медианы",
                              "распределения σ и P(вверх)", "разрыв обучение — проверка"]),
        ("по требованию или по тревоге", ["доли градиента по членам", "шум градиента (GSNR)", "шаг относительно кривизны (α)",
                                          "дамп TensorBoard Debugger при NaN"]),
        ("инварианты", ["выведены из здоровых сохранённых прогонов", "веса меняются каждый шаг", "доли членов в границах",
                        "LR = расписание", "фактические настройки = заказанные"]),
    ],
    "playbook": [
        ("похоже на ошибку в коде", "NaN, член с нулевым градиентом, вес на ограничении, нарушен инвариант",
         "стоп → указать член и место → авто-диагностика (контракт, дамп) → задача исполнителю", "харнесс; задачу заводит лид"),
        ("динамика оптимизатора", "всплеск потерь, расхождение, колебания с высокой долей клипа",
         "откат к последней хорошей точке (+ пропуск батча) и LR × 0,5; не больше 2 раз, потом стоп", "харнесс, всё в журнале"),
        ("слишком медленно", "потеря стоит с первых шагов", "стоп: «LR мал или путь мёртв» → тест диапазона LR", "харнесс → лид"),
        ("качество прогноза", "сеть хуже простых моделей, нет прироста",
         "никакой автоподгонки на данных вердиктов: новые варианты — только в отсеве воронки, попытки считаются", "лид и экспериментатор"),
    ],
}

QUESTION = dict(
    q="F. Что автопилот харнесса может делать сам?",
    options=[["a", "Только останавливать и диагностировать"],
             ["b", "Ещё откатывать к последней хорошей точке и снижать LR (не больше 2 раз за прогон), всё в журнале — рекомендую"],
             ["c", "Ещё менять архитектуру и гиперпараметры — только в отсеве воронки и на уровне прогонов, через лида"]],
    note="Граница одна при любом варианте: здоровье обучения харнесс чинит сам, а к качеству прогноза на данных вердиктов не подгоняет "
         "ничего — иначе мы обманем себя. Свежих фолдов Binance не осталось (страница 6, 4.10), поэтому это сейчас особенно важно.",
)


def main():
    page_sv = (SV / "template.html").read_text(encoding="utf-8")
    style = re.search(r"<style>(.*?)</style>", page_sv, re.S).group(1)
    helpers = page_sv[page_sv.index('const NS = "http://www.w3.org/2000/svg";'):page_sv.index("const RENDER = {};")]
    for s in SYSTEMS:
        missing = [k for k in s["src"] if k not in SOURCES]
        if missing:
            raise SystemExit(f"system {s['id']} cites unknown sources {missing}")
    ids = {s["id"] for s in SYSTEMS}
    for name, cells, _ in SIGNALS:
        bad = [k for k in cells if k not in ids]
        if bad:
            raise SystemExit(f"signal {name!r} names unknown systems {bad}")
    data = {"systems": SYSTEMS, "signals": SIGNALS, "levels": LEVELS, "harness": HARNESS, "question": QUESTION,
            "sources": SOURCES}
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for marker in ("/*__STYLE__*/", "/*__HELPERS__*/", "/*__DATA__*/{}"):
        if page.count(marker) != 1:
            raise SystemExit(f"template.html must contain {marker} exactly once")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    OUT.write_text(page.replace("/*__STYLE__*/", style).replace("/*__HELPERS__*/", helpers).replace("/*__DATA__*/{}", blob),
                   encoding="utf-8")
    print(f"{OUT.relative_to(REPO)}: {OUT.stat().st_size / 1024:.0f} KB; {len(SYSTEMS)} systems, {len(SIGNALS)} signals, "
          f"{len(SOURCES)} sources")


if __name__ == "__main__":
    main()
