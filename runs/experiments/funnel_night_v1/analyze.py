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
STAGE = sys.argv[1]
SCEN = {"stage2": "funnel_night_v1_screen", "stage3": "funnel_night_v1_confirm"}[STAGE]
FOLDS = [-10, -9, -8, -7, -6, -5, -4, -3, -2] if STAGE == "stage2" else [-10, -9, -8, -7, -6]
SEEDS = [0] if STAGE == "stage2" else [0, 1, 2]
ARMS = ["control", "skipfix", "hygiene"] if STAGE == "stage2" else ["control", sys.argv[2]]
MIN = {"dir": 0.010, "size": 0.020}


def cell(arm, fold, seed):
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


cells = {}
for a in ARMS:
    for fo in FOLDS:
        for s in SEEDS:
            d = cell(a, fo, s)
            if d:
                cells[f"{a}|{fo}|{s}"] = score(d)
json.dump(cells, open(HERE / f"cells_{STAGE}.json", "w"), indent=1)


def fold_vec(arm, metric):
    v = []
    for fo in FOLDS:
        xs = [cells[f"{arm}|{fo}|{s}"][metric] for s in SEEDS if f"{arm}|{fo}|{s}" in cells]
        v.append(np.mean(xs) if len(xs) == len(SEEDS) else np.nan)
    return np.array(v)


L = [f"# {STAGE}: {SCEN}; folds {FOLDS}; seeds {SEEDS}; cells found {len(cells)} of {len(ARMS) * len(FOLDS) * len(SEEDS)}", ""]
L.append("Per-fold seed-mean values (arm: dir | size | crpss_h1)")
for a in ARMS:
    for m in ("dir", "size", "crpss"):
        L.append(f"  {a:9s} {m:6s} " + " ".join(f"{x:+.4f}" for x in fold_vec(a, m)) + f"   mean {np.nanmean(fold_vec(a, m)):+.4f}")
L.append("")
res = {}
for a in ARMS[1:]:
    ok = ~np.isnan(fold_vec(a, "dir") - fold_vec("control", "dir"))
    r = {}
    for m in ("dir", "size", "crpss"):
        d = (fold_vec(a, m) - fold_vec("control", m))[ok]
        mean, lo, hi, p = tci(d)
        r[m] = {"mean": mean, "lo": lo, "hi": hi, "p": p, "n": int(ok.sum()), "pos": int((d > 0).sum()), "diffs": d.tolist()}
    r["pass_dir"] = bool(r["dir"]["mean"] >= MIN["dir"] and r["dir"]["lo"] > 0)
    r["pass_size"] = bool(r["size"]["mean"] >= MIN["size"] and r["size"]["lo"] > 0)
    r["guard_fail"] = bool(r["crpss"]["hi"] < -0.005)
    r["arm_pass"] = bool((r["pass_dir"] or r["pass_size"]) and not r["guard_fail"])
    r["n_primaries"] = int(r["pass_dir"]) + int(r["pass_size"])
    res[a] = r
    L.append(f"## {a} minus control (n folds {int(ok.sum())})")
    for m in ("dir", "size", "crpss"):
        x = r[m]
        L.append(f"  {m:6s} mean {x['mean']:+.4f}  95% t [{x['lo']:+.4f}, {x['hi']:+.4f}]  p {x['p']:.3f}  folds positive {x['pos']}/{x['n']}")
    L.append(f"  pass_dir {r['pass_dir']}  pass_size {r['pass_size']}  guard_fail {r['guard_fail']}  ARM PASS {r['arm_pass']}")
    L.append("")

if STAGE == "stage2":
    passing = [a for a in res if res[a]["arm_pass"]]
    if passing:
        fin = sorted(passing, key=lambda a: (res[a]["n_primaries"], res[a]["size"]["mean"], res[a]["dir"]["mean"]), reverse=True)[0]
        L.append(f"FINALIST: {fin}")
    else:
        fin = None
        L.append("FINALIST: none (negative screen; stage 3 does not run)")
    res["finalist"] = fin
else:
    fin = ARMS[1]
    prim = [m for m in ("dir", "size") if res[fin][m]["mean"] is not None]
    # hypotheses: those passed in stage 2 (given on the command line as argv[3:])
    hyp = sys.argv[3:] or ["dir", "size"]
    ps = sorted([(res[fin][m]["p"], m) for m in hyp])
    k = len(ps)
    holm = {}
    run_max = 0.0
    for i, (p, m) in enumerate(ps):
        run_max = max(run_max, min(1.0, (k - i) * p))
        holm[m] = run_max
    for m in hyp:
        x = res[fin][m]
        # NOTE (lead, 2026-12-02): this is stage 2's pass rule plus Holm, NOT the NT-032 rule the SPEC names
        # (lower bound >= min effect); rejudge_nt032.py gives the verdicts that count. Kept as run.
        # confirmed: Holm-adjusted p < 0.05 and mean >= min effect and lower bound > 0;
        # refuted: the whole interval below the minimum effect; else inconclusive
        if holm[m] < 0.05 and x["mean"] >= MIN[m] and x["lo"] > 0:
            v = "CONFIRMED"
        elif x["hi"] < MIN[m]:
            v = "REFUTED (interval upper bound below the minimum effect)"
        else:
            v = "INCONCLUSIVE"
        L.append(f"VERDICT {m}: {v}  (mean {x['mean']:+.4f}, 95% t [{x['lo']:+.4f}, {x['hi']:+.4f}], raw p {x['p']:.3f}, Holm p {holm[m]:.3f}, min effect {MIN[m]})")
        res[fin][f"verdict_{m}"] = v
    L.append(f"guard-rail CRPSS h1: mean {res[fin]['crpss']['mean']:+.4f} [{res[fin]['crpss']['lo']:+.4f}, {res[fin]['crpss']['hi']:+.4f}]  fail={res[fin]['guard_fail']}")
json.dump(res, open(HERE / f"result_{STAGE}.json", "w"), indent=1)
open(HERE / f"tables_{STAGE}.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
