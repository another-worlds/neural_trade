"""funnel_night_v1 analysis (CPU only). Usage:
  CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=D:/Разобрать/nt/nt_exp_funnel_night/src python analyze.py stage2|stage3 [finalist]
Writes cells_<stage>.json and tables_<stage>.txt next to this file.
Per cell: dir = mean over h0-h2 of the stored direction AUC (5 bps mask); size = Spearman(sigma_h1, |y_h1|) recomputed
from predictions_oos.npz (acc_recheck_v1 part B: sp_absmove); crpss = stored h1/variance/crpss (guard-rail).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

import neural_trade  # noqa: F401
from neural_trade.experiments.scorer import load_block

HERE = Path(__file__).resolve().parent
MAIN = Path("D:/Разобрать/nt/neural_trade")
STAGE = "attrib"
SEEDS = [0]
FOLDS = [-10, -9, -8, -7, -6, -5, -4, -3, -2]
MIN = {"dir": 0.010, "size": 0.020}


def cell(arm, fold, seed, SCEN="funnel_night_v1_screen"):
    d = [x for x in glob.glob(str(MAIN / "runs/scenarios" / SCEN / f"*-{arm}__f{fold}__s{seed}-*"))
         if (Path(x) / "result.json").exists()]
    if len(d) != 1:
        return None if not d else sorted(d)[-1]
    return d[0]


def score(d):
    S = json.load(open(Path(d) / "result.json"))["scores"]
    f, _, _ = load_block(Path(d) / "predictions_oos.npz")
    y = f.y[:, 1]
    sig = np.asarray(f.sigma("h1"), float)
    aucs = [S[f"h{i}/direction/auc"] for i in range(3)]
    return {"auc_h0": aucs[0], "auc_h1": aucs[1], "auc_h2": aucs[2], "dir": float(np.mean(aucs)),
            "size": float(stats.spearmanr(sig, np.abs(y)).correlation), "crpss": S["h1/variance/crpss"],
            "run": Path(d).name}


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    p = 2 * stats.t.sf(abs(m / se), n - 1) if se > 0 else float("nan")
    return float(m), float(m - t * se), float(m + t * se), float(p)



NEW = {"VC": "hyg_noVC", "TIN": "hyg_noTIN", "LET": "hyg_noLET"}
cells = {}
for arm, scen in [("control", "funnel_night_v1_screen"), ("hygiene", "funnel_night_v1_screen")] + [(a, "funnel_night_v1_attrib") for a in NEW.values()]:
    for fo in FOLDS:
        d = cell(arm, fo, 0, scen)
        if d:
            cells[f"{arm}|{fo}|0"] = score(d)
json.dump(cells, open(HERE / "cells_attrib.json", "w"), indent=1)


def vec(arm, m):
    return np.array([cells[f"{arm}|{fo}|0"][m] if f"{arm}|{fo}|0" in cells else np.nan for fo in FOLDS])


def ci(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    mean, lo, hi, p = tci(d)
    return {"mean": mean, "lo": lo, "hi": hi, "p": p, "n": int(len(d)), "pos": int((d > 0).sum())}


L = [f"# attribution screen; set A folds {FOLDS}; seed 0; cells found "
     f"{sum(1 for k in cells if k.split('|')[0] in NEW.values())} of 27 new; paired with stage-2 hygiene and control", ""]
L.append("Per-fold values (new arms, with stage-2 hygiene and control)")
for a in ["control", "hygiene"] + list(NEW.values()):
    for m in ("dir", "size", "crpss"):
        v = vec(a, m)
        L.append(f"  {a:9s} {m:6s} " + " ".join(f"{x:+.4f}" for x in v) + f"   mean {np.nanmean(v):+.4f}")
L.append("")
res = {}
for X, arm in NEW.items():
    r = {"drop": {}, "vs_control": {}}
    for m in ("dir", "size", "crpss"):
        dd = vec("hygiene", m) - vec(arm, m)
        r["drop"][m] = ci(dd)
        r["drop"][m]["diffs"] = [None if np.isnan(x) else float(x) for x in dd]
        r["vs_control"][m] = ci(vec(arm, m) - vec("control", m))
    r["needed_size"] = bool(r["drop"]["size"]["mean"] >= 0.010 and r["drop"]["size"]["lo"] > 0)
    r["needed_dir"] = bool(r["drop"]["dir"]["mean"] >= 0.005 and r["drop"]["dir"]["lo"] > 0)
    r["reading"] = ("needed for size" if r["needed_size"] else "") + (" / " if r["needed_size"] and r["needed_dir"] else "") +         ("needed for direction" if r["needed_dir"] else "")
    if not r["reading"]:
        r["reading"] = "not shown needed"
    res[X] = r
    L.append(f"## component {X} (arm {arm}); n folds {r['drop']['size']['n']}")
    for m in ("dir", "size", "crpss"):
        x = r["drop"][m]
        L.append(f"  drop (hygiene - {arm}) {m:6s} mean {x['mean']:+.4f}  95% t [{x['lo']:+.4f}, {x['hi']:+.4f}]  p {x['p']:.3f}  folds positive {x['pos']}/{x['n']}")
    for m in ("dir", "size", "crpss"):
        x = r["vs_control"][m]
        L.append(f"  {arm} - control {m:6s} mean {x['mean']:+.4f}  95% t [{x['lo']:+.4f}, {x['hi']:+.4f}]  p {x['p']:.3f}  folds positive {x['pos']}/{x['n']}")
    L.append("  drop diffs size: " + " ".join("nan" if x is None else f"{x:+.4f}" for x in r["drop"]["size"]["diffs"]))
    L.append("  drop diffs dir : " + " ".join("nan" if x is None else f"{x:+.4f}" for x in r["drop"]["dir"]["diffs"]))
    L.append(f"  READING: {r['reading']}")
    L.append("")
json.dump(res, open(HERE / "result_attrib.json", "w"), indent=1)
open(HERE / "tables_attrib.txt", "w", encoding="utf-8").write(chr(10).join(L) + chr(10))
print(chr(10).join(L))
