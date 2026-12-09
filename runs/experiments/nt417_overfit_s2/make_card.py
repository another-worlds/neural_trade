"""nt417_overfit_s2: write card.json (the hub's experiment card, NT-389; SPEC "The material line") and check it with the
hub's own loader (docs/hub/cards.py load_card: the schema, the key paths, the arm and cost of every path, the interval,
the numbers in REPORT.md, no digit in the Russian texts).

The card holds key paths only (D-074): the card arm's default-strategy line against buy-and-hold on the same folds, at 0
and 10 bps per side, from results.json "material". The card arm and its verdict are results.json "card_arm" and
"card_verdict" (SPEC "The pass rule": the passing arm with the largest mean d, else train90). The Russian texts are
chosen by that arm and verdict and hold no digit. `seq` 6: the fifth card of the D-084 loop is NT-408's, which ran
before this screen (STATUS "Next", the lead's item).
Run: PYTHONIOENCODING=utf-8 python make_card.py [REPORT text path]   (after analyze.py, figure.py and REPORT.md)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
RES = json.load(open(HERE / "results.json", encoding="utf-8"))
verdict = RES["card_verdict"]
arm = RES["card_arm"]
TITLE = "Больше данных и меньшая сеть: отбор"
ARM_RU = {"train90": "сеть, обученная на втрое более длинном отрезке истории",
          "train60": "сеть, обученная на вдвое более длинном отрезке истории",
          "compact": "сеть без весов, привязанных к позиции в окне"}
LEAD = {"train90": "Втрое больше данных для обучения улучшили прогноз разброса сверх порога отбора. Это зацепка, не "
                   "победа: для проверки нужны новые данные.",
        "train60": "Вдвое больше данных для обучения улучшили прогноз разброса сверх порога отбора. Это зацепка, не "
                   "победа: для проверки нужны новые данные.",
        "compact": "Сеть без весов, привязанных к позиции в окне, улучшила прогноз разброса сверх порога отбора. Это "
                   "зацепка, не победа."}
REASON = {"lead": LEAD[arm],
          "stopped": "Ни больше данных, ни меньшая сеть не улучшили прогноз разброса заметно сверх шума. Настройки "
                     "сети не меняются.",
          "reversed": "Отбор показал, что изменение делает прогноз разброса хуже. Настройки сети не меняются."}


def line(cost):
    def paths(who, metric):
        k = f"sharpe_c{cost}" if metric == "sharpe" else f"pnl_block_c{cost}"
        mid = "point" if metric == "sharpe" else "mean"
        return [f"material.{who}.{k}.{mid}", f"material.{who}.{k}.lo", f"material.{who}.{k}.hi"]
    return {"cost_bps": cost,
            "arm": {"sharpe": paths(arm, "sharpe"), "pnl": paths(arm, "pnl")},
            "benchmark": {"sharpe": paths(f"BH_{arm}", "sharpe"), "pnl": paths(f"BH_{arm}", "pnl")}}


card = {
    "study": "nt417_overfit_s2",
    "item": "NT-417",
    "seq": 6,
    "stage": 2,
    "verdict": verdict,
    "title": TITLE,
    "reason": REASON[verdict],
    "report": "REPORT.md",
    "results": "results.json",
    "figure": "nt417_overfit_s2.png",
    "arm": {"name": arm, "ru": ARM_RU[arm]},
    "benchmark": {"name": f"BH_{arm}", "ru": "покупка и держание"},
    "lines": [line(0), line(10)],
}
with open(HERE / "card.json", "w", encoding="utf-8", newline="\n") as fh:
    json.dump(card, fh, ensure_ascii=False, indent=1)
    fh.write("\n")
sys.path.insert(0, str(WT / "docs" / "hub"))
import cards  # noqa: E402

# The check needs REPORT.md beside the card. When it is not in the study folder yet (the harness refuses a subagent's
# report file; the lead writes it from the returned text), pass the REPORT text's path as the first argument: the card,
# the results, the figure and that text are mirrored into a temporary root and checked there, with the same loader.
root, card_path = WT, HERE / "card.json"
if len(sys.argv) > 1 and not (HERE / "REPORT.md").exists():
    import shutil
    import tempfile
    root = Path(tempfile.mkdtemp(prefix="nt417_card_"))
    mirror = root / "runs" / "experiments" / HERE.name
    mirror.mkdir(parents=True)
    for name in ("card.json", "results.json", "nt417_overfit_s2.png"):
        shutil.copy2(HERE / name, mirror / name)
    shutil.copy2(sys.argv[1], mirror / "REPORT.md")
    card_path = mirror / "card.json"
    print("checked against the REPORT text at", sys.argv[1])
rec = cards.load_card(root, card_path)
print("card OK:", rec["verdict"], rec["title"])
for ln in rec["lines"]:
    print(ln["cost_bps"], {w: {m: (round(v["est"], 4), round(v["lo"], 4), round(v["hi"], 4)) for m, v in ln[w].items()}
                           for w in ("arm", "benchmark")})
