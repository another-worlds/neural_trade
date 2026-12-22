"""nt408_arm_lr_s2: write card_results.json and card.json (the hub's experiment card, NT-389, D-084 reading 2), then
check the card with the hub's own loader (docs/hub/cards.py). Written by the lead on 2026-12-23, after the study closed.

results.json keeps the buy-and-hold numbers inside every arm (`bh_sharpe_c0`, `bh_pnl_block_c0`, ...). The loader wants
every path to name its own arm, so card_results.json holds the two rows of the card, copied from results.json without a
new computation: the candidate with the largest mean gain (window_sigma at LR 5e-4, which did not qualify) and buy-and-hold
on the same five folds. results.json and REPORT.md are not touched.
Run: PYTHONIOENCODING=utf-8 python make_card.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RES = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
rules = RES["rules"]
gains = {(a, lr): rules[a][lr]["crpss"]["mean"] for a in ("control", "window_sigma") for lr in ("5e-4", "2.5e-4")}
arm, lr = max(gains, key=gains.get)
assert (arm, lr) == ("window_sigma", "5e-4") and not any(rules[a][x]["qualifies"] for a, x in gains)
NAME = f"{arm}@{lr}"
src = RES["material"][NAME]
# buy-and-hold depends on the folds only: every arm must carry the same numbers
for who, m in RES["material"].items():
    if isinstance(m, dict):
        assert all(m[k] == src[k] for k in src if k.startswith("bh_")), who


def row(prefix):
    out = {}
    for cost in (0, 10):
        s, p = src[f"{prefix}sharpe_c{cost}"], src[f"{prefix}pnl_block_c{cost}"]
        out[f"sharpe_c{cost}"] = {"point": s["mean"], "lo": s["lo"], "hi": s["hi"]}
        out[f"pnl_block_c{cost}"] = {"mean": p["mean"], "lo": p["lo"], "hi": p["hi"]}
    return out


def line(cost):
    def paths(who, metric):
        k, mid = (f"sharpe_c{cost}", "point") if metric == "sharpe" else (f"pnl_block_c{cost}", "mean")
        return [f"arms.{who}.{k}.{x}" for x in (mid, "lo", "hi")]
    return {"cost_bps": cost, **{w: {m: paths(n, m) for m in ("sharpe", "pnl")}
                                 for w, n in (("arm", NAME), ("benchmark", "BH1"))}}


card = {
    "study": HERE.name, "item": "NT-408", "seq": 5, "stage": 2, "verdict": "stopped",
    "title": "Скорость обучения двух сетей: отбор",
    "reason": "Меньшая скорость обучения не улучшила прогноз разброса заметно сверх шума. Похоже, сеть переобучается "
              "с первых проходов по данным. Настройки не меняются.",
    "report": "REPORT.md", "results": "card_results.json", "figure": "nt408_arm_lr_s2.png",
    "arm": {"name": NAME, "ru": "сеть с масштабом окна при вдвое меньшей скорости обучения"},
    "benchmark": {"name": "BH1", "ru": "покупка и держание"},
    "lines": [line(0), line(10)],
}
for name, obj in (("card_results.json", {"source": f"results.json, material['{NAME}'] (make_card.py)",
                                         "arms": {NAME: row(""), "BH1": row("bh_")}}), ("card.json", card)):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
sys.path.insert(0, str(ROOT / "docs" / "hub"))
import cards  # noqa: E402

rec = cards.load_card(ROOT, HERE / "card.json")
print("card OK:", rec["verdict"], rec["title"])
for ln in rec["lines"]:
    print(ln["cost_bps"], {w: {m: (round(v["est"], 4), round(v["lo"], 4), round(v["hi"], 4)) for m, v in ln[w].items()}
                           for w in ("arm", "benchmark")})
