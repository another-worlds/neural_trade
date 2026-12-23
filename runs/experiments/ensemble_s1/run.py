"""ensemble_s1: see SPEC.md. python run.py -> out/scores.json; prints how far the single scores are from the stored ones, no other score."""
import glob
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
G = "D:/Разобрать/nt/nt_exp_333/runs/scenarios/monitor_v2_noprobe/*-noprobe__f{f}__s{s}-*"
B = "D:/Разобрать/nt/neural_trade/runs/scenarios/funnel_night_v1_confirm/*-{arm}__f{f}__s{s}-*"
DB, H, LAY, TRAIN = 5e-4, (10, 15, 20), 103437, 43200


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def auc(ret, s):
    m = np.abs(ret) > DB
    r, up = rankdata(s[m]), ret[m] > 0
    n1, n0 = up.sum(), (~up).sum()
    return float((r[up].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def member(pattern, start):
    d = [p for p in glob.glob(pattern) if os.path.exists(p + "/result.json")]
    assert len(d) == 1, (pattern, d)
    o, c = ({k: v for k, v in np.load(f"{d[0]}/predictions_{k}.npz", allow_pickle=True).items()} for k in ("oos", "cal"))
    assert int(o["extra__anchor_bar"][0]) == start, (pattern, start)
    res = json.load(open(d[0] + "/result.json", encoding="utf-8"))["scores"]
    y = o["y"] / o["last_close"][:, None]
    off = max(abs(auc(y[:, j], o[f"direction_prob_calibrated__h{j}"]) - res[f"h{j}/direction/auc"]) for j in range(3))
    return dict(o=o, c=c, off=off, name=os.path.basename(d[0]))


def heads(q, ms):
    """The average of the members on the rows ``q`` ("o" scored, "c" calibration): logits and sigma in dollars per horizon."""
    z, s = [], []
    for j in range(3):
        p = np.clip([m[q][f"direction_prob__h{j}"].astype(float) for m in ms], 1e-7, 1 - 1e-7)
        z.append((np.log(p) - np.log1p(-p)).mean(0))
        v = np.mean([m[q][f"variance_scaled__h{j}"] * float(m[q]["pred_scale"]) ** 2 for m in ms], 0) + np.var([m[q][f"delta__h{j}"] for m in ms], 0)
        s.append(np.sqrt(v))
    return z, s


def scores(ms, C, base):
    """AUC and CRPSS (one scale from the calibration minutes) of the average of ``ms``."""
    o, c = ms[0]["o"], ms[0]["c"]
    (z, so), (_, sc) = heads("o", ms), heads("c", ms)
    last, y = o["last_close"], o["y"] / o["last_close"][:, None]
    crps = [1 - float(np.mean(C.crps(y[:, j] * last, C.fit_k(c["y"][:, j] / c["last_close"], sc[j] / c["last_close"]) * so[j]))) / base[j] for j in range(3)]
    return dict(auc=[auc(y[:, j], z[j]) for j in range(3)], crpss=crps), z


def block(key, start, C, close):
    f = key[1:]
    fam = {"today": [member(G.format(f=f, s=s), start) for s in (0, 1)]} if key[0] == "G" else {
        "today": [member(B.format(arm="hygiene", f=f, s=s), start) for s in range(3)], "before D-073": [member(B.format(arm="control", f=f, s=s), start) for s in range(3)]}
    o = fam["today"][0]["o"]
    tr, base = np.arange(start - LAY, start - LAY + TRAIN), []
    for j, h in enumerate(H):
        d = close[tr + h] - close[tr]
        base.append(float(np.mean(C.crps(o["y"][:, j] - d.mean(), np.full(len(o["y"]), d.std())))))
    out = {}
    for name, ms in fam.items():
        single = [scores([m], C, base) for m in ms]
        out[name] = dict(single=[s for s, _ in single], average=scores(ms, C, base)[0], cells=[m["name"] for m in ms],
                         alike=[float(np.mean([spearmanr(single[a][1][j], single[b][1][j])[0] for a in range(len(ms)) for b in range(a)])) for j in range(3)])
        if len(ms) == 3:
            out[name]["pairs"] = [scores([ms[a], ms[b]], C, base)[0] for a in range(3) for b in range(a)]
    return out, max(m["off"] for ms in fam.values() for m in ms)


def main():
    t0 = time.time()
    sys.path[:0] = [str(EXP / "deep_history_s1"), str(EXP / "seriesnet_s1")]
    C = module(EXP / "har_plus_s1/run.py", "har_plus_run")
    J, old = C.blocks()                                                                    # the 23 blocks that may be scored, HAR's stored CRPSS at 15 minutes
    close = np.asarray(C.load("binance")["close"], float)
    U, S = json.load(open(EXP / "unseen_days_s2/out/report.json", encoding="utf-8"))["blocks"], json.load(open(EXP / "deep_history_s1/out/extra.json", encoding="utf-8"))["size"]
    R, off = {}, dict(auc=0.0, net=0.0, har=0.0)
    for key, start in J:
        if key[0] == "A":
            continue
        out, d = block(key, start, C, close)
        har = C.binance((key, start), ("served",))[1]["arms"]["served"]["crpss"]
        mine, stored = np.mean([s["crpss"][1] for s in out["today"]["single"]]), U[key]["size"]["net"][1] if key[0] == "G" else S[key]["network, one scale"]
        off = dict(auc=max(off["auc"], d), net=max(off["net"], abs(mine - stored)), har=max(off["har"], abs(har[1] - old[key])))
        R[key] = dict(start=start, har=har, indicators=U[key]["auc"]["layout"] if key[0] == "G" else None, **out)
    json.dump(R, open(HERE / "out/scores.json", "w"), indent=0)
    print(f"{len(R)} blocks, {time.time() - t0:.0f} s; largest differences from the stored numbers: AUC of a single cell {off['auc']:.1e}, CRPSS of the network {off['net']:.1e}, of HAR {off['har']:.1e}")
    return 0 if off["auc"] < 1e-9 and off["net"] < 1e-6 and off["har"] < 1e-6 else 1


if __name__ == "__main__":
    sys.exit(main())
