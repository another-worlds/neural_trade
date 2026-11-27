"""Which folds fall in which clock regime of the long file, and which test blocks contain a DST seam."""
import json
import pandas as pd

OUT = "D:/Разобрать/nt/acc_scratch/provenance/"
lay = json.load(open(OUT + "layouts.json"))
SPLICE = pd.Timestamp("2024-09-13 08:00")
TICK = pd.Timestamp("2022-08-10 12:00")
PROTECT = pd.Timestamp("2025-07-20 23:59")
seams = []
for yy in range(2017, 2025):
    mar = pd.Timestamp(f"{yy}-03-01")
    s = mar + pd.Timedelta(days=(6 - mar.dayofweek) % 7 + 7) + pd.Timedelta(hours=8)
    nov = pd.Timestamp(f"{yy}-11-01")
    e = nov + pd.Timedelta(days=(6 - nov.dayofweek) % 7) + pd.Timedelta(hours=6, minutes=30)
    seams += [s, e]
seams = [s for s in seams if s < SPLICE] + [SPLICE]


def regime(a, b):
    if b < SPLICE:
        return "shifted (UTC+4 DST / UTC+5 STD)"
    if a >= SPLICE:
        return "UTC"
    return "straddles splice"


out = {}
for scen, d in lay.items():
    rows = []
    for f in d["folds"]:
        tf, tl = pd.Timestamp(f["test_first"][:19]), pd.Timestamp(f["test_last"][:19])
        rf, rl = pd.Timestamp(f["train_first"][:19]), pd.Timestamp(f["train_last"][:19])
        rows.append({"fold": f["fold_index"], "test": f"{tf:%Y-%m-%d}..{tl:%Y-%m-%d}", "test_regime": regime(tf, tl),
                     "train_regime": regime(rf, rl), "test_after_protect_start": bool(tl > pd.Timestamp('2025-07-20')),
                     "seams_in_test": [str(s) for s in seams if tf <= s <= tl],
                     "seams_in_train": len([s for s in seams if rf <= s <= rl]),
                     "test_tick": "$1" if tf > TICK else ("$0.01" if tl < TICK else "mixed")})
    summ = {}
    for r in rows:
        key = f"test {r['test_regime']} | train {r['train_regime']}"
        summ.setdefault(key, []).append(r["fold"])
    out[scen] = {"summary": {k: f"{len(v)} folds: {min(v)}..{max(v)}" for k, v in summ.items()},
                 "folds_with_seam_in_test": [(r["fold"], r["seams_in_test"]) for r in rows if r["seams_in_test"]],
                 "folds_test_after_2025-07-20": [r["fold"] for r in rows if r["test_after_protect_start"]],
                 "rows": rows}
    print(scen, json.dumps(out[scen]["summary"]), out[scen]["folds_with_seam_in_test"],
          "after 07-20:", out[scen]["folds_test_after_2025-07-20"])
json.dump(out, open(OUT + "regimes.json", "w"), indent=1)
