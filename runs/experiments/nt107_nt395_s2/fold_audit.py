"""nt107_nt395_s2: which OOS blocks of the Binance forward file every earlier study scored, and which stay never scored
for a forecast choice (CPU, reads only light files). Computed before any GPU time.

The timed layout (data/splits.py make_timed_splits; FOLD_LAYOUT timed, TRAIN 43,200, VAL 30,000, CAL 30,000, TEST
14,851 minutes, gap 80 bars): on this gap-free minute file a fold whose training block starts at S has its OOS anchors
at S + 103,437 .. S + 118,287 minutes (each later block starts 80 bars after the last anchor of the one before, so
three gaps add 3 x 79 minutes). The grids:
  B   acc_recheck_binance's starts S_B(k) = 2025-10-17T09:15 + k x 44,553 min, k = 0..9 (fold -10+k; k = 9 is the
      engine's test fold, the lockbox, never run)
  A   S_B(k) + 14,851 (funnel_night_v1 set A, k = 0..8)
  B'  S_B(k) + 29,702 (funnel_night_v1 set B, k = 0..8; and k = -1, the slot before grid B's first block)
  H1  S_B(k) + 7,426, H2 S_B(k) + 22,277 (monitor_oos_v1, k = 0..8)
The OOS blocks of B, A and B' tile the year without gaps: B(k), A(k), B'(k), B(k+1), ...

Run: PYTHONIOENCODING=utf-8 python fold_audit.py   (no neural_trade import needed)
Writes fold_audit.json and fold_audit.txt next to this file.
"""
import glob
import json
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = Path("D:/Разобрать/nt/neural_trade")
DATA_FIRST_ANCHOR = datetime(2025, 10, 1, 0, 59)   # sequence 0: the 60-bar window's decision bar
DATA_LAST_BAR = datetime(2026, 10, 12, 23, 59)
SB0 = datetime(2025, 10, 17, 9, 15)
STEP = 44_553
OFF = {"B": 0, "A": 14_851, "B'": 29_702, "H1": 7_426, "H2": 22_277}
OOS0, OOSLEN = 103_437, 14_851
# monitor_oos_v1's grid-H2 cells that finished (cells_wall.tsv, status done): folds -10, -9, -8, -6, -5, -4, -2
H2_RAN = {0, 1, 2, 4, 5, 6, 8}


def start(grid, k):
    return SB0 + timedelta(minutes=k * STEP + OFF[grid])


def oos(grid, k):
    s = start(grid, k) + timedelta(minutes=OOS0)
    return s, s + timedelta(minutes=OOSLEN - 1)


def fmt(t):
    return t.strftime("%Y-%m-%dT%H:%M")


# 1. Check the arithmetic against every stored cell's meta.json blocks that exists in the main checkout.
checks = []
for scen, grid in (("acc_recheck_binance", "B"), ("funnel_night_v1_screen", "A"), ("funnel_night_v1_attrib", "A"),
                   ("funnel_night_v1_confirm", "B'")):
    for m in glob.glob(str(MAIN / "runs/scenarios" / scen / "*" / "meta.json")):
        b = json.load(open(m, encoding="utf-8")).get("blocks") or {}
        if "test" not in b:
            continue
        k = b["fold"] + 10
        lo, hi = oos(grid, k)
        ok = (b["test"]["first_timestamp"][:16] == fmt(lo) and b["test"]["last_timestamp"][:16] == fmt(hi)
              and b["train"]["first_timestamp"][:16] == fmt(start(grid, k)))
        checks.append({"scenario": scen, "fold": b["fold"], "ok": ok})
assert checks and all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]

# 2. Who scored which OOS block (from the studies' specs and reports; light files only).
def used_by(grid, k):
    if grid == "B":
        u = ["acc_recheck_v1 part B (descriptive) and parts H1/H2 (pre-registered verdicts that fed D-073): forecast "
             "choice", "monitor_v2 (NT-333, monitor thresholds v2): monitor",
             "nt321_bank_screen and the funnel's CPU screens (price-only, stage 1): price-only choice"]
        if k == 0:
            u.append("nt312_determinism (determinism measurement)")
        return u
    if grid == "A":
        return ["funnel_night_v1 stage 2 and attribution screens (the finalist of D-073): forecast choice",
                "vol_sizing_s1, nt388_big_moves_s1, nt398_hour_holds_s1 (stage-1 trading screens on stored "
                "predictions): trading choice",
                "funnel_night_v1 CPU confirmation (price-only logistic, stage 3): price-only judgement"]
    if grid == "B'":
        return ["funnel_night_v1 stage 3 (the verdict behind D-073): forecast choice",
                "vol_sizing_s1, nt388_big_moves_s1, nt398_hour_holds_s1: trading choice",
                "funnel_night_v1 CPU confirmation (price-only logistic, stage 3): price-only judgement"]
    raise ValueError(grid)


slots = []
for k in range(-1, 10):
    for grid in ("B", "A", "B'"):
        if grid != "B'" and k < 0:
            continue
        if grid in ("A", "B'") and k == 9:
            continue
        lo, hi = oos(grid, k)
        if start(grid, k) < DATA_FIRST_ANCHOR or hi > DATA_LAST_BAR:
            continue
        fold = k - 10
        if grid == "B" and k == 9:
            used = ["the engine's test fold of every grid (the lockbox): never run, never read"]
            status = "lockbox"
        elif grid == "B'" and k == -1:
            used = []
            status = "never scored"
        elif grid == "B'" and k >= 5:
            used = ["funnel_night_v1 CPU confirmation (price-only logistic, stage 3): a judgement, no network choice"]
            if k in H2_RAN:
                used.append("monitor_oos_v1 H2 cell (monitor only) on its first 7,426 anchors")
            status = "never scored for a forecast choice"
        else:
            used = used_by(grid, k)
            status = "used"
        slots.append({"grid": grid, "k": k, "fold_in_grid": fold if k >= 0 else None,
                      "train_start": fmt(start(grid, k)), "oos_first": fmt(lo), "oos_last": fmt(hi),
                      "status": status, "used_by": used})
slots.sort(key=lambda s: s["oos_first"])
fresh = [s for s in slots if s["status"] in ("never scored", "never scored for a forecast choice")]
h = {g: [{"k": k, "oos_first": fmt(oos(g, k)[0]), "oos_last": fmt(oos(g, k)[1])} for k in range(0, 9)]
     for g in ("H1", "H2")}
out = {"checks": {"cells_checked": len(checks), "all_ok": True}, "slots": slots, "h_grids": h,
       "fresh": fresh, "n_fresh": len(fresh),
       "this_screen": [s for s in slots if s["grid"] == "A"]}
json.dump(out, open(HERE / "fold_audit.json", "w", encoding="utf-8"), indent=1)
L = [f"# OOS blocks of the Binance forward file ({len(checks)} stored cells agree with the arithmetic)", "",
     "slot | train start | OOS first .. last anchor | status | scored by"]
for s in slots:
    tag = f"{s['grid']}({s['k']})" + (f" fold {s['fold_in_grid']}" if s["fold_in_grid"] is not None else "")
    L.append(f"{tag:16s} | {s['train_start']} | {s['oos_first']} .. {s['oos_last']} | {s['status']} | "
             + "; ".join(s["used_by"]))
L += ["", f"Never scored for a forecast choice: {len(fresh)} blocks: "
      + ", ".join(f"{s['grid']}({s['k']}) {s['oos_first'][:10]}..{s['oos_last'][:10]}" for s in fresh),
      "H1 and H2 (monitor only) each straddle two tiles: H1(k) the second half of B(k) and the first half of A(k);"
      " H2(k) the second half of A(k) and the first half of B'(k)."]
open(HERE / "fold_audit.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
