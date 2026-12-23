"""ind_skip_s2: the tests of SPEC.md. python report.py <checkout with funnel_night_v1's cells> -> out/report.json
Written before the first cell of the study finished. S1 and S2 are judged only when all 14 cells are there; until then the rows are printed.
python report.py <checkout> check: only which cells are there and what is wrong with them, no score, nothing written.
Changed at 11:13, before any score was read: a start that the memory guard stopped is a problem only while its cell has not finished, and
the re-run controls may be A-6 alone (SPEC, note of 08:03)."""
import glob
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "seriesnet_s1"))
from run_s1 import auc, crps, fit_k  # noqa: E402

CSV = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"


def score(d, train, close):
    """AUC of the moves beyond 5 bps and the CRPSS (as served, and with one sigma scale per horizon from the calibration block)."""
    cal, oos = np.load(d / "predictions_cal.npz"), np.load(d / "predictions_oos.npz")
    tr = np.arange(train[0], train[0] + train[1])
    out = dict(auc=[], served=[], scaled=[])
    for i, h in enumerate(cal["horizon_steps"]):
        h, y = int(h), oos["y"][:, i]
        out["auc"].append(auc(y / oos["last_close"], oos[f"direction_prob__h{i}"]))          # counts the moves beyond 5 bps itself
        dtr = close[tr + h] - close[tr]
        c0 = float(np.mean(crps(y - dtr.mean(), np.full(len(y), dtr.std()))))
        s, sc = (np.sqrt(q[f"variance_scaled__h{i}"]) * float(cal["pred_scale"]) for q in (oos, cal))
        k = fit_k(cal["y"][:, i] / cal["last_close"], sc / cal["last_close"])
        out["served"].append(1 - float(np.mean(crps(y, s))) / c0)
        out["scaled"].append(1 - float(np.mean(crps(y, k * s))) / c0)
    out["bars"] = [int(oos["extra__anchor_bar"][0]), len(oos["y"])]
    return out


def skip_inputs(d):
    """How many features the trained network's direction skip reads: the kernel's shape in the weights file."""
    n = []
    with h5py.File(d / "weights.h5", "r") as f:
        f.visititems(lambda k, v: n.append(v.shape) if isinstance(v, h5py.Dataset) and "direction_h0_skip" in k and k.endswith("kernel:0") else None)
    return n[0][0] if n else None


def ci(d):
    d = np.asarray(d, float)
    q = student.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return dict(mean=float(d.mean()), lo=float(d.mean() - q), hi=float(d.mean() + q), above=int((d > 0).sum()), n=len(d), sd=float(d.std(ddof=1)))


def even(c, effect=0.0):
    """The largest common correlation of the fold differences at which the lower bound still reaches ``effect`` (D-090)."""
    q = (c["mean"] - effect) / (c["mean"] - c["lo"])
    return float((q * q - 1) / (q * q + c["n"] - 1)) if q > 1 else None


if __name__ == "__main__":
    main = Path(sys.argv[1])
    close = pd.read_csv(CSV, usecols=["close"])["close"].to_numpy(float)
    F = json.load(open(HERE.parent / "seriesnet_s1/folds.json", encoding="utf-8"))
    st1 = json.load(open(HERE / "out/stage1.json", encoding="utf-8"))
    ctl, new, again, problems, stopped = {}, {}, {}, [], []
    for tag, study in (("A", "funnel_night_v1_screen"), ("B", "funnel_night_v1_confirm")):
        for d in sorted(glob.glob(str(main / "runs/scenarios" / study / "*-hygiene__*"))):
            fold = Path(d).name.split("hygiene__f")[1].split("__")[0]
            ctl.setdefault(tag + fold, []).append(score(Path(d), F[tag][fold]["train"], close))
    for d in sorted(glob.glob(str(WT / "runs/scenarios/ind_skip_s2/*__f*"))):
        d = Path(d)
        plug = "-ind_skip_" in d.name
        tag = d.name.split("-ind_skip_" if plug else "-control_")[1][:1]
        fold = d.name.split("__f")[1].split("__")[0]
        if not (d / "result.json").exists() or json.load(open(d / "result.json", encoding="utf-8")).get("status") != "done":
            stopped.append((plug, tag + fold, d.name))
            continue
        r = score(d, F[tag][fold]["train"], close)
        r.update(run=d.name, skip_inputs=skip_inputs(d))
        if r["skip_inputs"] != (19 if plug else 8):
            problems.append(f"{d.name}: the skip reads {r['skip_inputs']} features")
        if r["bars"] != ctl[tag + fold][0]["bars"]:
            problems.append(f"{d.name}: other bars than the control, {r['bars']} against {ctl[tag + fold][0]['bars']}")
        if tag + fold in (new if plug else again):
            problems.append(f"{d.name}: a second finished run of this cell")
        (new if plug else again)[tag + fold] = r
    problems += [f"{name}: not finished" for plug, k, name in stopped if k not in (new if plug else again)]
    keys = [k for k in ctl if k in new]
    mean = lambda k, w: np.mean([c[w] for c in ctl[k]], axis=0)  # noqa: E731
    out = dict(cells=len(keys), problems=problems, stopped_starts=len(stopped), rows={}, tests={}, reruns={})
    print(f"{len(keys)} of 14 cells, {len(again)} of 2 re-run controls, {len(stopped)} starts stopped; problems: {problems or 'none'}")
    if sys.argv[2:] == ["check"]:
        sys.exit()
    for k in keys:
        out["rows"][k] = dict(ind_skip=new[k], control={w: mean(k, w).tolist() for w in ("auc", "served", "scaled")}, start=st1[k]["indicators 19"], seeds=len(ctl[k]))
        print(f"{k:5s} AUC {np.mean(new[k]['auc']):.4f} (start {np.mean(st1[k]['indicators 19']):.4f}, control {mean(k, 'auc').mean():.4f})  CRPSS 15 min {new[k]['served'][1]:.4f} (control {mean(k, 'served')[1]:.4f})")
    for k, r in again.items():
        s0 = ctl[k][0]
        out["reruns"][k] = dict(run=r["run"], auc=r["auc"], stored=s0["auc"], difference=float(np.mean(r["auc"]) - np.mean(s0["auc"])))
        print(f"control {k} again: AUC {np.mean(r['auc']):.4f}, stored {np.mean(s0['auc']):.4f}")
    if len(keys) > 2:
        D = lambda w, i=None, ks=keys: np.array([np.mean(np.array(new[k][w]) - mean(k, w)) if i is None else new[k][w][i] - mean(k, w)[i] for k in ks])  # noqa: E731
        T = {"S1: AUC, mean of the horizons": D("auc"), "S2: CRPSS 15 min, as served": D("served", 1), "CRPSS 15 min, both with the scale": D("scaled", 1),
             "AUC 10 min": D("auc", 0), "AUC 15 min": D("auc", 1), "AUC 20 min": D("auc", 2),
             "AUC, set A": D("auc", ks=[k for k in keys if k[0] == "A"]), "AUC, set B": D("auc", ks=[k for k in keys if k[0] == "B"]),
             "AUC against its own start": np.array([np.mean(new[k]["auc"]) - np.mean(st1[k]["indicators 19"]) for k in keys])}
        for n, d in T.items():
            if len(d) > 2:
                c = ci(d)
                c["break_even_correlation"] = even(c)
                out["tests"][n] = c
                print(f"{n:36s} {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] {c['above']}/{c['n']}  break-even correlation {c['break_even_correlation']}")
    if len(keys) == 14 and not problems:
        s1, s2 = out["tests"]["S1: AUC, mean of the horizons"], out["tests"]["S2: CRPSS 15 min, as served"]
        moved = float(np.mean([abs(r["difference"]) for r in out["reruns"].values()])) if "A-6" in out["reruns"] else None
        a, b = s1["mean"] >= 0.005 and s1["lo"] > 0, s2["mean"] >= -0.005
        out["verdict"] = "undecided: the re-run controls are missing or moved" if moved is None or moved > 0.01 else "a lead" if a and b else "does not pass"
        out["controls_moved"] = moved
        print("S1", a, "S2", b, "controls moved", moved, "->", out["verdict"])
    json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
