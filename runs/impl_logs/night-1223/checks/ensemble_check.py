"""The lead's own recomputation of ensemble_s1's E1 and E2 and of the seed noise, from the runs' stored predictions
(2026-12-23). Nothing of the study's code is used: AUC by sklearn, the Gaussian CRPS and the scale fit written here."""
import glob
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erf
from scipy.stats import chi2, t as tdist
from sklearn.metrics import roc_auc_score

BASE = "D:/\u0420\u0430\u0437\u043e\u0431\u0440\u0430\u0442\u044c/nt"
G = BASE + "/nt_exp_333/runs/scenarios/monitor_v2_noprobe/*-noprobe__f{f}__s{s}-*"
B = BASE + "/neural_trade/runs/scenarios/funnel_night_v1_confirm/*-{arm}__f{f}__s{s}-*"
STUDY = BASE + "/nt_hyp_night/runs/experiments/ensemble_s1/out/scores.json"
J, DEAD = 1, 5e-4   # 15 minutes; the study's dead band for direction


def load(pattern):
    d = [p for p in glob.glob(pattern) if os.path.exists(p + "/result.json")]
    assert len(d) == 1, (pattern, d)
    return {q: dict(np.load(f"{d[0]}/predictions_{q}.npz", allow_pickle=True)) for q in ("oos", "cal")}


def crps(y, s):
    """CRPS of N(0, s^2) at y."""
    w = y / s
    return s * (w * erf(w / np.sqrt(2)) + np.sqrt(2 / np.pi) * np.exp(-w * w / 2) - 1 / np.sqrt(np.pi))


def direction(ms):
    o = ms[0]["oos"]
    r = o["y"][:, J] / o["last_close"]
    keep = np.abs(r) > DEAD
    z = np.mean([np.log(np.clip(m["oos"][f"direction_prob__h{J}"].astype(float), 1e-7, 1 - 1e-7)
                        / (1 - np.clip(m["oos"][f"direction_prob__h{J}"].astype(float), 1e-7, 1 - 1e-7))) for m in ms], 0)
    return roc_auc_score(r[keep] > 0, z[keep])


def sigma(ms, q):
    v = np.mean([m[q][f"variance_scaled__h{J}"].astype(float) * float(m[q]["pred_scale"]) ** 2 for m in ms], 0)
    return np.sqrt(v + np.var([m[q][f"delta__h{J}"].astype(float) for m in ms], 0))


def size(ms):
    """Mean CRPS over the scored rows, in dollars, with one scale fitted on the calibration rows in return units."""
    o, c = ms[0]["oos"], ms[0]["cal"]
    yc, sc = c["y"][:, J] / c["last_close"], sigma(ms, "cal") / c["last_close"]
    k = np.exp(minimize_scalar(lambda a: crps(yc, np.exp(a) * sc).mean(), bounds=(-3, 3), method="bounded",
                               options={"xatol": 1e-9}).x)
    return float(crps(o["y"][:, J].astype(float), k * sigma(ms, "oos")).mean())


def ci(x):
    x = np.asarray(x)
    h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():+.4f} [{x.mean() - h:+.4f}, {x.mean() + h:+.4f}] up {int((x > 0).sum())}/{len(x)}"


def pooled(groups):
    ss = sum(((np.asarray(g) - np.mean(g)) ** 2).sum() for g in groups)
    df = sum(len(g) - 1 for g in groups)
    return f"{np.sqrt(ss / df):.4f} [{np.sqrt(ss / chi2.ppf(0.975, df)):.4f}, {np.sqrt(ss / chi2.ppf(0.025, df)):.4f}], df {df}"


study = json.load(open(STUDY, encoding="utf-8"))
res, worst = {}, dict(auc=0.0, crpss=0.0)
for key, s in study.items():
    f = key[1:]
    fams = {"today": [G.format(f=f, s=i) for i in (0, 1)]} if key[0] == "G" else \
        {"today": [B.format(arm="hygiene", f=f, s=i) for i in range(3)],
         "before D-073": [B.format(arm="control", f=f, s=i) for i in range(3)]}
    for name, pats in fams.items():
        ms = [load(p) for p in pats]
        a1, aa = [direction([m]) for m in ms], direction(ms)
        c1, ca = [size([m]) for m in ms], size(ms)
        # the study's base, from its own first number: only a unit here
        base = c1[0] / (1 - s[name]["single"][0]["crpss"][J])
        worst["auc"] = max(worst["auc"], abs(aa - s[name]["average"]["auc"][J]))
        worst["crpss"] = max(worst["crpss"], abs((1 - ca / base) - s[name]["average"]["crpss"][J]))
        res[key, name] = dict(a1=a1, aa=aa, dc=(np.mean(c1) - ca) / base, k1=[1 - c / base for c in c1],
                              har=s["har"][J], ka=1 - ca / base)
T = [k for k in study]
today = [res[k, "today"] for k in T]
five = [k for k in T if (k, "before D-073") in res]
print("largest difference from the study's own numbers:", worst)
print("E1 direction, today, 14 blocks: ", ci([r["aa"] - np.mean(r["a1"]) for r in today]))
print("   before D-073, five blocks:   ", ci([res[k, "before D-073"]["aa"] - np.mean(res[k, "before D-073"]["a1"]) for k in five]))
print("   today, the same five:        ", ci([res[k, "today"]["aa"] - np.mean(res[k, "today"]["a1"]) for k in five]))
print("E2 size, today, 14 blocks:      ", ci([r["dc"] for r in today]))
print("E3 HAR (the stored one) - average, size:", ci([r["har"] - r["ka"] for r in today]))
print("seed sd of AUC, today:          ", pooled([r["a1"] for r in today]))
print("seed sd of AUC, before D-073:   ", pooled([res[k, "before D-073"]["a1"] for k in five]))
print("sd between blocks of the mean AUC, today:", round(float(np.std([np.mean(r["a1"]) for r in today], ddof=1)), 4))
sys.exit(0)
