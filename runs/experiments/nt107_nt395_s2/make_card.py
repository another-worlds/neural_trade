"""nt107_nt395_s2: write card.json (the hub's experiment card, NT-389; SPEC "The material line") and check it with the
hub's own loader (docs/hub/cards.py load_card: the schema, the key paths, the arm and cost of every path, the interval,
the numbers in REPORT.md, no digit in the Russian texts).

The card holds key paths only (D-074): window_sigma's default-strategy line against buy-and-hold, at 0 and 10 bps per
side, from results.json "material". Its verdict is results.json "card_verdict" (SPEC "Pass rule"). The Russian texts
are chosen by that verdict and hold no digit.
Run: PYTHONIOENCODING=utf-8 python make_card.py   (after analyze.py and REPORT.md)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
RES = json.load(open(HERE / "results.json", encoding="utf-8"))
verdict = RES["card_verdict"]
TEXT = {
    "lead": ("Масштаб окна и пол индикаторов: отбор",
             "Масштаб окна улучшил прогноз разброса ровно на пороге отбора, пол индикаторов прогноз не испортил. "
             "На сделках выигрыша нет: при издержках все теряют. Это зацепка, не победа."),
    "stopped": ("Масштаб окна и пол индикаторов: отбор",
                "Ни одно из двух переключений не прошло отбор. Прогноз размаха и направления не стал лучше заметно "
                "сверх шума. Переключения остаются выключенными. Дальше не идём."),
    "reversed": ("Масштаб окна и пол индикаторов: отбор",
                 "Отбор показал, что переключение делает прогноз хуже. Переключения остаются выключенными. Дальше не "
                 "идём."),
}
title, reason = TEXT[verdict]


def line(cost):
    def paths(who, metric):
        k = f"sharpe_c{cost}" if metric == "sharpe" else f"pnl_block_c{cost}"
        mid = "point" if metric == "sharpe" else "mean"
        return [f"material.{who}.{k}.{mid}", f"material.{who}.{k}.lo", f"material.{who}.{k}.hi"]
    return {"cost_bps": cost,
            "arm": {"sharpe": paths("window_sigma", "sharpe"), "pnl": paths("window_sigma", "pnl")},
            "benchmark": {"sharpe": paths("BH1", "sharpe"), "pnl": paths("BH1", "pnl")}}


card = {
    "study": "nt107_nt395_s2",
    "item": "NT-107",
    "seq": 4,
    "stage": 2,
    "verdict": verdict,
    "title": title,
    "reason": reason,
    "report": "REPORT.md",
    "results": "results.json",
    "figure": "nt107_nt395_s2.png",
    "arm": {"name": "window_sigma", "ru": "сеть, где каждое окно делится на свой масштаб"},
    "benchmark": {"name": "BH1", "ru": "покупка и держание"},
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
    root = Path(tempfile.mkdtemp(prefix="nt107_card_"))
    mirror = root / "runs" / "experiments" / HERE.name
    mirror.mkdir(parents=True)
    for name in ("card.json", "results.json", "nt107_nt395_s2.png"):
        shutil.copy2(HERE / name, mirror / name)
    shutil.copy2(sys.argv[1], mirror / "REPORT.md")
    card_path = mirror / "card.json"
    print("checked against the REPORT text at", sys.argv[1])
rec = cards.load_card(root, card_path)
print("card OK:", rec["verdict"], rec["title"])
for ln in rec["lines"]:
    print(ln["cost_bps"], {w: {m: (round(v["est"], 4), round(v["lo"], 4), round(v["hi"], 4)) for m, v in ln[w].items()}
                           for w in ("arm", "benchmark")})
