"""acc_recheck_v1 part S analysis (R1-R4). CPU only. Usage:
PYTHONPATH=D:/Разобрать/nt/nt_exp_acc_seeds/src CUDA_VISIBLE_DEVICES=-1 python analyze_seeds.py [--selftest]
Writes summary_seeds.json next to this file."""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from neural_trade.experiments.scorer import load_block
from neural_trade.evaluation.report import gaussian_crps
from neural_trade.metrics.direction_labels import direction_labels_np

HERE = Path(__file__).resolve().parent
MAIN = Path("D:/Разобрать/nt/neural_trade")
STORED = Path("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1")
FOLDS = [-96, -95, -94, -93, -92]
H = ["h0", "h1", "h2"]
STEPS = {"h0": 10, "h1": 15, "h2": 20}
DEADBAND = 5.0  # DIR_DEADBAND_BPS in config.yaml of every cell (checked below)
STORED_R1 = "20261006T082900Z-61014d0-5eb30e65-control__f-92__s0"


def cell_dir(fold, seed):
    if seed == 0:
        d = glob.glob(str(STORED / f"*control__f{fold}__s0"))
    else:
        d = glob.glob(str(MAIN / "runs/scenarios/acc_recheck_seeds" / f"*control__f{fold}__s{seed}*"))
    d = [x for x in d if (Path(x) / 'result.json').exists()]
    return Path(d[0]) if d else None


def load_cell(d):
    f, bars, extra = load_block(d / "predictions_oos.npz")
    res = json.load(open(d / "result.json"))
    cfg = open(d / "config.yaml", encoding="utf-8").read()
    assert f"DIR_DEADBAND_BPS: {DEADBAND}" in cfg, d
    return f, res


def lab_mask(f, i, h):
    lab, mask = direction_labels_np(f.y, f.last_close, DEADBAND)[h]
    return lab, mask


def auc(lab, mask, p):
    return float(roc_auc_score(lab[mask] > 0.5, p[mask]))


def brier(lab, mask, p):
    return float(np.mean((p[mask] - lab[mask]) ** 2))


def bce(lab, mask, p):
    p = np.clip(p[mask], 1e-7, 1 - 1e-7)
    t = lab[mask]
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))


def auc_se(n_masked, n, h, a):
    """Approximate SE of an AUC with effective sample size: null SE (n1=n2=n_eff_masked/2), D-012."""
    n_eff = max(2, int(n_masked * (n // STEPS[h]) / n))
    n1 = n2 = n_eff / 2
    return math.sqrt((n1 + n2 + 1) / (12 * n1 * n2))


def single_metrics(f, res, serve_delta=True):
    out = {}
    for i, h in enumerate(H):
        lab, mask = lab_mask(f, i, h)
        raw = f.direction_prob[h]
        cal = f.direction_prob_calibrated[h] if f.direction_prob_calibrated else None
        y = f.y[:, i]
        sig = f.sigma(h)
        crps = float(np.mean(gaussian_crps(y, f.delta[h], sig)))
        base = res["scores"].get(f"baseline/const_var/{h}/variance/crps")
        m = {"auc_raw": auc(lab, mask, raw), "auc_cal": auc(lab, mask, cal) if cal is not None else None,
             "brier_raw": brier(lab, mask, raw), "brier_cal": brier(lab, mask, cal) if cal is not None else None,
             "bce_raw": bce(lab, mask, raw), "crps": crps, "crpss": 1 - crps / base,
             "n": int(len(y)), "n_masked": int(mask.sum()), "n_eff": int(len(y) // STEPS[h])}
        m["auc_se"] = auc_se(m["n_masked"], m["n"], h, m["auc_raw"])
        out[h] = m
    return out


def agree(m, res):
    """max abs diff of my recomputed numbers vs result.json (cal AUC, cal Brier, CRPS, CRPSS)."""
    diffs = {}
    for h in H:
        s = res["scores"]
        for mine, key in (("auc_cal", f"{h}/direction/auc"), ("brier_cal", f"{h}/direction/brier"),
                          ("crps", f"{h}/variance/crps"), ("crpss", f"{h}/variance/crpss")):
            if key in s and s[key] is not None and m[h][mine] is not None:
                diffs[f"{h}/{mine}"] = abs(m[h][mine] - s[key])
    return diffs


def ensemble(frames):
    """frames: list of PredictionFrame (same anchors). Returns per-h dict of arrays."""
    for f in frames[1:]:
        assert np.array_equal(f.y, frames[0].y) and np.array_equal(f.last_close, frames[0].last_close)
    out = {}
    for h in H:
        raw = np.stack([f.direction_prob[h] for f in frames])
        eps = 1e-7
        lg = np.mean(logit(np.clip(raw, eps, 1 - eps)), axis=0)
        cal = np.stack([f.direction_prob_calibrated[h] for f in frames])
        out[h] = {"p_logit": expit(lg), "logit": lg, "p_mean": raw.mean(0), "cal_mean": cal.mean(0),
                  "delta": np.mean([f.delta[h] for f in frames], axis=0),
                  "var": np.mean([f.variance_scaled[h] for f in frames], axis=0)}
    return out


def ens_metrics(frames, ress):
    E = ensemble(frames)
    f0 = frames[0]
    out = {}
    for i, h in enumerate(H):
        lab, mask = lab_mask(f0, i, h)
        y = f0.y[:, i]
        sig = np.sqrt(np.maximum(E[h]["var"], 0)) * f0.pred_scale
        crps = float(np.mean(gaussian_crps(y, E[h]["delta"], sig)))
        base = ress[0]["scores"][f"baseline/const_var/{h}/variance/crps"]
        out[h] = {"auc_logit": auc(lab, mask, E[h]["p_logit"]), "auc_pmean": auc(lab, mask, E[h]["p_mean"]),
                  "auc_calmean": auc(lab, mask, E[h]["cal_mean"]),
                  "brier_logit": brier(lab, mask, E[h]["p_logit"]), "brier_pmean": brier(lab, mask, E[h]["p_mean"]),
                  "brier_calmean": brier(lab, mask, E[h]["cal_mean"]),
                  "bce_logit": bce(lab, mask, E[h]["p_logit"]), "crps": crps, "crpss": 1 - crps / base}
    return out


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m, sd = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return {"mean": float(m), "sd": float(sd), "lo": float(m - half), "hi": float(m + half), "n": n}


def r1(summary):
    new_dir = None
    d = glob.glob(str(MAIN / "runs/scenarios/acc_recheck_repro/*control__f-92__s0*"))
    if not d:
        summary["R1"] = "no repro cell"
        return
    new, old = Path(d[0]), STORED / STORED_R1
    mn, mo = json.load(open(new / "meta.json")), json.load(open(old / "meta.json"))
    rn, ro = json.load(open(new / "result.json")), json.load(open(old / "result.json"))
    out = {"new_run_id": rn["run_id"], "old_run_id": ro["run_id"], "status_new": rn.get("status"),
           "dataset_sha_new": mn["dataset"]["sha256"], "dataset_sha_old": mo["dataset"]["sha256"],
           "dataset_equal": mn["dataset"]["sha256"] == mo["dataset"]["sha256"],
           "commit_new": mn["engine"]["commit"], "commit_old": mo["engine"]["commit"],
           "config_hash_new": mn["engine"]["config_hash"], "config_hash_old": mo["engine"]["config_hash"],
           "train_s_new": rn.get("train_s"), "train_s_old": ro.get("train_s"),
           "score_s_new": rn.get("score_s"), "score_s_old": ro.get("score_s")}
    sn, so = rn["scores"], ro["scores"]
    keys = sorted(set(sn) | set(so))
    diff, maxd, n_cmp, n_eq = {}, 0.0, 0, 0
    for k in keys:
        a, b = sn.get(k), so.get(k)
        if a is None and b is None:
            continue
        n_cmp += 1
        if a is None or b is None:
            diff[k] = [a, b]
            continue
        dd = abs(a - b)
        if dd == 0:
            n_eq += 1
        else:
            diff[k] = [a, b, dd]
            maxd = max(maxd, dd)
    out.update({"n_scores_compared": n_cmp, "n_scores_identical": n_eq, "max_abs_diff_scores": maxd,
                "scores_that_differ": diff})
    an, ao = np.load(new / "predictions_oos.npz", allow_pickle=False), np.load(old / "predictions_oos.npz", allow_pickle=False)
    arr = {}
    for k in sorted(set(an.files) | set(ao.files)):
        if k not in an.files or k not in ao.files:
            arr[k] = "missing in one"
            continue
        a, b = an[k], ao[k]
        if a.shape != b.shape:
            arr[k] = {"shape": [list(a.shape), list(b.shape)]}
            continue
        eq = bool(np.array_equal(a, b))
        md = None
        if not eq and a.dtype.kind in "fiu":
            md = float(np.max(np.abs(a.astype(float) - b.astype(float))))
        arr[k] = {"equal": eq, "max_abs_diff": md}
    out["arrays"] = arr
    out["n_arrays"] = len(arr)
    out["n_arrays_equal"] = sum(1 for v in arr.values() if isinstance(v, dict) and v.get("equal"))
    out["arrays_differ"] = {k: v for k, v in arr.items() if not (isinstance(v, dict) and v.get("equal"))}
    summary["R1"] = out


def main():
    summary = {}
    r1(summary)
    cells, seen = {}, {}
    for fo in FOLDS:
        for s in (0, 1, 2):
            d = cell_dir(fo, s)
            if d is None or not (d / "result.json").exists():
                continue
            f, res = load_cell(d)
            cells[(fo, s)] = (f, res, d)
    summary["cells"] = {f"f{fo}_s{s}": c[1]["run_id"] for (fo, s), c in cells.items()}
    # single-cell metrics and agreement with result.json
    single, allagree = {}, 0.0
    for (fo, s), (f, res, d) in cells.items():
        m = single_metrics(f, res)
        ag = agree(m, res)
        allagree = max(allagree, max(ag.values()))
        single[(fo, s)] = m
    summary["agreement_max_abs_diff_vs_result_json"] = allagree
    summary["per_cell"] = {f"f{fo}_s{s}": m for (fo, s), m in single.items()}
    full = [fo for fo in FOLDS if all((fo, s) in cells for s in (0, 1, 2))]
    summary["folds_with_3_seeds"] = full
    # R2
    r2 = {"per_fold_sd": {}, "pooled_within_sd": {}, "fold_sd_seed0": {}, "fold_sd_seedmean": {},
          "mean5_by_seed": {}, "mean_seedmean": {}}
    metrics = ["auc_raw", "auc_cal", "brier_cal", "brier_raw", "crps", "crpss"]
    for h in H:
        for mt in metrics:
            sds = {}
            for fo in full:
                v = [single[(fo, s)][h][mt] for s in (0, 1, 2)]
                sds[fo] = float(np.std(v, ddof=1))
            r2["per_fold_sd"][f"{h}/{mt}"] = sds
            if sds:
                r2["pooled_within_sd"][f"{h}/{mt}"] = float(math.sqrt(np.mean([x * x for x in sds.values()])))
            seed0 = [single[(fo, 0)][h][mt] for fo in FOLDS if (fo, 0) in single]
            if len(seed0) > 1:
                r2["fold_sd_seed0"][f"{h}/{mt}"] = float(np.std(seed0, ddof=1))
            if full:
                sm = [np.mean([single[(fo, s)][h][mt] for s in (0, 1, 2)]) for fo in full]
                r2["fold_sd_seedmean"][f"{h}/{mt}"] = float(np.std(sm, ddof=1))
                r2["mean_seedmean"][f"{h}/{mt}"] = float(np.mean(sm))
                for s in (0, 1, 2):
                    r2["mean5_by_seed"][f"{h}/{mt}/s{s}"] = float(np.mean([single[(fo, s)][h][mt] for fo in full]))
    summary["R2"] = r2
    # R3
    ens, r3 = {}, {"per_fold": {}, "paired": {}}
    for fo in full:
        frames = [cells[(fo, s)][0] for s in (0, 1, 2)]
        ress = [cells[(fo, s)][1] for s in (0, 1, 2)]
        ens[fo] = ens_metrics(frames, ress)
    r3["per_fold"] = {f"f{fo}": e for fo, e in ens.items()}
    pairs = [("auc_logit", "auc_raw"), ("auc_pmean", "auc_raw"), ("auc_calmean", "auc_cal"),
             ("brier_logit", "brier_raw"), ("brier_pmean", "brier_raw"), ("brier_calmean", "brier_cal"),
             ("crps", "crps"), ("crpss", "crpss")]
    for h in H:
        for em, sm in pairs:
            d = [ens[fo][h][em] - np.mean([single[(fo, s)][h][sm] for s in (0, 1, 2)]) for fo in full]
            if len(d) >= 2:
                r3["paired"][f"{h}/{em} minus mean single {sm}"] = tci(d)
                r3["paired"][f"{h}/{em} minus mean single {sm}"]["per_fold"] = [float(x) for x in d]
        for em in ("auc_logit", "auc_pmean", "auc_calmean", "brier_logit", "brier_calmean", "crps", "crpss"):
            v = [ens[fo][h][em] for fo in full]
            r3.setdefault("mean5_ensemble", {})[f"{h}/{em}"] = float(np.mean(v)) if v else None
    summary["R3"] = r3
    # R4
    r4 = {"logreg_lags_h1_auc": {}, "class_prior_h1_auc": {}}
    for fo in FOLDS:
        if (fo, 0) in cells:
            sc = cells[(fo, 0)][1]["scores"]
            r4["logreg_lags_h1_auc"][fo] = {h: sc.get(f"baseline/logreg_lags/{h}/direction/auc") for h in H}
    for h in H:
        v = [r4["logreg_lags_h1_auc"][fo][h] for fo in r4["logreg_lags_h1_auc"]]
        r4.setdefault("logreg_lags_mean5", {})[h] = float(np.mean(v)) if v else None
        for mt, key in (("seed0", None),):
            pass
    r4["single_seed_mean5_auc_cal"] = {f"{h}/s{s}": r2["mean5_by_seed"].get(f"{h}/auc_cal/s{s}") for h in H for s in (0, 1, 2)}
    r4["single_seed_mean5_auc_raw"] = {f"{h}/s{s}": r2["mean5_by_seed"].get(f"{h}/auc_raw/s{s}") for h in H for s in (0, 1, 2)}
    summary["R4"] = r4
    json.dump(summary, open(HERE / "summary_seeds.json", "w"), indent=1, default=str)
    print("written", HERE / "summary_seeds.json", "cells:", len(cells), "full folds:", full)
    print("agreement max abs diff vs result.json:", allagree)


if __name__ == "__main__":
    main()
