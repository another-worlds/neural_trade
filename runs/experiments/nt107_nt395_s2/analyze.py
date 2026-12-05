"""nt107_nt395_s2 analysis (CPU only): the SPEC's metrics, paired differences, pass rule and material line.

Run: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONPATH=<worktree>/src python analyze.py
Reads the screen's cells (<worktree>/runs/scenarios/nt107_nt395_s2/) and the newest rescore of
configs/strategy_studies/nt107_nt395_s2_cost.yaml (the material line). Writes results.json and tables.txt next to this
file.

Per cell (SPEC "Metrics"):
  crpss  the scorer's stored h1/variance/crpss
  size   Spearman(sigma_h1, |y_h1|), sigma = sqrt(variance_scaled_h1) x pred_scale (predictions_oos.npz)
  dir    mean over h0-h2 of the stored h*/direction/auc (5 bps mask)
  ldisp  ln(E[(y_h1 - delta_raw_h1)^2] / E[sigma_h1^2]); adisp = |ldisp|   (registered secondaries)
Paired differences arm - control over the folds where both are done; 95% two-sided t-intervals.
"""
import csv
import glob
import json
import statistics
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
CELLS = WT / "runs/scenarios/nt107_nt395_s2"
FOLDS = [-10, -6, -2, -8, -4, -9, -5, -3, -7]
ARMS = ("control", "window_sigma", "ratio_floor")
PRIMARY = ("crpss", "size", "dir")
SECONDARY = ("ldisp", "adisp", "crpss_h0", "crpss_h2", "size_h0", "size_h2", "cov90_h1",
             "ref_rv_gauss_crpss_h1", "ref_har_crpss_h1", "val_hd_loss", "hd_loss", "hd_share_val")
WS = {"crpss": 0.010, "size": 0.020}          # window_sigma: superiority effects
WS_GUARD = -0.005                              # a guard-rail fails if its upper bound is below this
RF = {"crpss": 0.010, "dir": 0.005}            # ratio_floor: non-inferiority margins


def cell_dir(arm, fold):
    done = []
    for p in glob.glob(str(CELLS / f"*-{arm}__f{fold}__s0-*" / "result.json")):
        r = json.load(open(p, encoding="utf-8"))
        if r.get("status") == "done":
            done.append(Path(p).parent)
    if len(done) > 1:
        raise SystemExit(f"{arm} fold {fold}: {len(done)} done cells: {done}")
    return done[0] if done else None


def failed_cells():
    out = []
    for p in glob.glob(str(CELLS / "*" / "result.json")):
        r = json.load(open(p, encoding="utf-8"))
        if r.get("status") != "done":
            out.append({"run": Path(p).parent.name, "status": r.get("status"), "error": str(r.get("error"))[:400]})
    return out


def spearman_size(z, i):
    y = np.asarray(z["y"], float)[:, i]
    sig = np.sqrt(np.maximum(np.asarray(z[f"variance_scaled__h{i}"], float), 0.0)) * float(z["pred_scale"])
    return float(stats.spearmanr(sig, np.abs(y)).correlation), y, sig


def score(d):
    res = json.load(open(d / "result.json", encoding="utf-8"))
    s = res["scores"]
    z = np.load(d / "predictions_oos.npz", allow_pickle=True)
    size1, y1, sig1 = spearman_size(z, 1)
    r2 = (y1 - np.asarray(z["delta_raw__h1"], float)) ** 2
    ld = float(np.log(r2.mean() / (sig1 ** 2).mean()))
    out = {"run": d.name, "crpss": float(s["h1/variance/crpss"]), "size": size1,
           "dir": float(np.mean([s[f"h{i}/direction/auc"] for i in range(3)])),
           "ldisp": ld, "adisp": abs(ld),
           "crpss_h0": float(s["h0/variance/crpss"]), "crpss_h2": float(s["h2/variance/crpss"]),
           "size_h0": spearman_size(z, 0)[0], "size_h2": spearman_size(z, 2)[0],
           "cov90_h1": float(s.get("h1/variance/coverage90", float("nan"))),
           "ref_rv_gauss_crpss_h1": float(s.get("baseline/rv_gauss/h1/variance/crpss", float("nan"))),
           "ref_har_crpss_h1": float(s.get("baseline/har/h1/variance/crpss", float("nan"))),
           "auc_h0": float(s["h0/direction/auc"]), "auc_h1": float(s["h1/direction/auc"]),
           "auc_h2": float(s["h2/direction/auc"]),
           "epochs_run": s.get("train/epochs_run"), "weights_epoch": s.get("train/weights_epoch"),
           "wall_s": res.get("wall_s"), "train_s": res.get("train_s"), "score_s": res.get("score_s")}
    # the HD term and the step time from the epoch log (descriptive)
    ep = [json.loads(x) for x in open(d / "metrics.jsonl", encoding="utf-8") if x.strip()]
    ep = [e for e in ep if "epoch" in e and "val_loss" in e]
    we = out["weights_epoch"]
    row = next((e for e in ep if we is not None and int(e["epoch"]) == int(we)), ep[-1] if ep else {})
    out["hd_loss"] = float(row.get("hd_loss", float("nan")))
    out["val_hd_loss"] = float(row.get("val_hd_loss", float("nan")))
    vl, vc = row.get("val_loss"), row.get("val_contrib_hd")
    out["hd_share_val"] = float(vc / vl) if vl and vc is not None else float("nan")
    sps = [float(e["sec_per_step"]) for e in ep if e.get("sec_per_step") is not None and int(e["epoch"]) >= 2]
    out["sec_per_step_med"] = float(statistics.median(sps)) if sps else float("nan")
    am = d / "artifacts" / "meta.json"
    if am.exists():
        ws = (json.load(open(am, encoding="utf-8")).get("normalizer") or {}).get("window_sigma")
        if ws:
            out["window_sigma_n_floored"] = ws.get("n_floored")
            out["window_sigma_floor"] = ws.get("floor")
    pf = d / "preflight.json"
    if pf.exists():
        p = json.load(open(pf, encoding="utf-8"))
        out["preflight_passed"] = p.get("passed")
        out["preflight_mode"] = p.get("mode")
    return out


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    if n < 2:
        return {"mean": m, "lo": float("nan"), "hi": float("nan"), "sd": float("nan"), "n": n, "pos": int((x > 0).sum()),
                "p": float("nan")}
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    t = float(stats.t.ppf(0.975, n - 1))
    p = float(2 * stats.t.sf(abs(m / se), n - 1)) if se > 0 else float("nan")
    return {"mean": m, "lo": m - t * se, "hi": m + t * se, "sd": sd, "n": n, "pos": int((x > 0).sum()), "p": p}


cells = {a: {} for a in ARMS}
for a in ARMS:
    for f in FOLDS:
        d = cell_dir(a, f)
        if d is not None:
            cells[a][f] = score(d)
complete = [f for f in FOLDS if all(f in cells[a] for a in ARMS)]

pairs, rules = {}, {}
for a in ARMS[1:]:
    fs = [f for f in FOLDS if f in cells[a] and f in cells["control"]]
    pairs[a] = {"folds": fs}
    for m in PRIMARY + SECONDARY:
        d = [cells[a][f][m] - cells["control"][f][m] for f in fs]
        if not d or not np.all(np.isfinite(d)):
            continue
        rec = tci(d)
        rec["diffs"] = [float(x) for x in d]
        pairs[a][m] = rec

# the SPEC's pass rule
ws = pairs.get("window_sigma", {})
r = {"n_folds": len(ws.get("folds", []))}
for m, eff in WS.items():
    x = ws.get(m)
    r[f"WS-{m}"] = bool(x and x["n"] >= 5 and x["mean"] >= eff and x["lo"] > 0)
r["guard_dir_fails"] = bool(ws.get("dir") and ws["dir"]["hi"] < WS_GUARD)
r["guard_crpss_fails"] = bool(not r["WS-crpss"] and ws.get("crpss") and ws["crpss"]["hi"] < WS_GUARD)
r["arm_pass"] = bool((r["WS-crpss"] or r["WS-size"]) and not r["guard_dir_fails"] and not r["guard_crpss_fails"]
                     and r["n_folds"] >= 5)
r["primary_upper_below_0"] = bool(any(ws.get(m) and ws[m]["hi"] < 0 for m in WS))
rules["window_sigma"] = r
rf = pairs.get("ratio_floor", {})
r = {"n_folds": len(rf.get("folds", []))}
for m, mar in RF.items():
    x = rf.get(m)
    if not x or x["n"] < 5:
        r[f"RF-{m}"] = "incomplete"
    elif x["lo"] > -mar:
        r[f"RF-{m}"] = "pass"
    elif x["hi"] < -mar:
        r[f"RF-{m}"] = "harm"
    else:
        r[f"RF-{m}"] = "undecided"
outs = [r[f"RF-{m}"] for m in RF]
r["arm"] = ("incomplete" if "incomplete" in outs else "harm" if "harm" in outs
            else "pass" if all(o == "pass" for o in outs) else "undecided")
rules["ratio_floor"] = r
if rules["window_sigma"]["arm_pass"] or rules["ratio_floor"]["arm"] == "pass":
    card_verdict = "lead"
elif (rules["window_sigma"]["primary_upper_below_0"] and not rules["window_sigma"]["arm_pass"]) \
        or rules["ratio_floor"]["arm"] == "harm":
    card_verdict = "reversed"
else:
    card_verdict = "stopped"


# the material line (rescore cells.csv, newest)
def material():
    dirs = sorted(glob.glob(str(CELLS / "rescore" / "nt107_nt395_s2_cost-*" / "cells.csv")))
    if not dirs:
        return None, None
    rows = list(csv.DictReader(open(dirs[-1], encoding="utf-8")))
    per = {}      # (config_id, arm, fold) -> row
    for row in rows:
        arm = row["cell_key"].split("__f")[0]
        per[(row["config_id"], arm, int(row["fold"]))] = row
    # check: at fee 0 the rescore reproduces every cell's stored backtest (RUNBOOK "Strategy studies")
    worst = 0.0
    for (cid, arm, f), row in per.items():
        if cid != "cq_c0" or f not in cells[arm]:
            continue
        s = json.load(open(CELLS / cells[arm][f]["run"] / "result.json", encoding="utf-8"))["scores"]
        for k in ("sharpe_net", "total_return", "n_trades"):
            worst = max(worst, abs(float(row[k]) - float(s[f"backtest/{k}"])))
    out = {"check_c0_reproduces_stored_backtest_max_abs_diff": worst}
    fs = complete

    def summ(vals):
        x = tci(vals)
        return x

    for cost, cid in ((0, "cq_c0"), (10, "cq_c10")):
        for a in ARMS:
            got = [per.get((cid, a, f)) for f in fs]
            if any(g is None for g in got):
                continue
            sh = summ([float(g["sharpe_net"]) for g in got])
            pl = summ([float(g["total_return"]) for g in got])
            nt = summ([float(g["n_trades"]) for g in got])
            ge = summ([float(g["gross_edge_per_trade_bps"]) for g in got])
            rs = summ([float(g["random_same_freq/random_mean_sharpe_net"]) for g in got])
            rp = summ([float(g["random_same_freq/random_mean_total_return"]) for g in got])
            pc = summ([float(g["random_same_freq/percentile_sharpe_net"]) for g in got])
            out.setdefault(a, {})
            out[a][f"sharpe_c{cost}"] = {"point": sh["mean"], "lo": sh["lo"], "hi": sh["hi"],
                                         "per_fold": [float(g["sharpe_net"]) for g in got]}
            out[a][f"pnl_block_c{cost}"] = {"mean": pl["mean"], "lo": pl["lo"], "hi": pl["hi"],
                                            "per_fold": [float(g["total_return"]) for g in got]}
            out[a][f"trades_block_c{cost}"] = nt["mean"]
            out[a][f"gross_edge_bps_c{cost}"] = {"mean": ge["mean"], "lo": ge["lo"], "hi": ge["hi"]}
            out.setdefault(f"random_{a}", {})
            out[f"random_{a}"][f"sharpe_c{cost}"] = {"point": rs["mean"], "lo": rs["lo"], "hi": rs["hi"]}
            out[f"random_{a}"][f"pnl_block_c{cost}"] = {"mean": rp["mean"], "lo": rp["lo"], "hi": rp["hi"]}
            out[a][f"random_pctile_sharpe_c{cost}"] = pc["mean"]
        # buy-and-hold: the same bars in every arm; read from control's rows, check the other arms agree
        got = [per[(cid, "control", f)] for f in fs if (cid, "control", f) in per]
        if len(got) == len(fs) and fs:
            for a in ARMS[1:]:
                for f in fs:
                    o = per.get((cid, a, f))
                    if o is not None:
                        assert abs(float(o["buy_and_hold/total_return"]) - float(per[(cid, "control", f)]
                                                                               ["buy_and_hold/total_return"])) < 1e-9
            sh = summ([float(g["buy_and_hold/sharpe_net"]) for g in got])
            pl = summ([float(g["buy_and_hold/total_return"]) for g in got])
            out.setdefault("BH1", {})
            out["BH1"][f"sharpe_c{cost}"] = {"point": sh["mean"], "lo": sh["lo"], "hi": sh["hi"],
                                                      "per_fold": [float(g["buy_and_hold/sharpe_net"]) for g in got]}
            out["BH1"][f"pnl_block_c{cost}"] = {"mean": pl["mean"], "lo": pl["lo"], "hi": pl["hi"],
                                                         "per_fold": [float(g["buy_and_hold/total_return"])
                                                                      for g in got]}
    return out, Path(dirs[-1]).parent.name


mat, rescore_dir = material()

res = {"study": "nt107_nt395_s2", "spec": "SPEC.md (d02eca6d, committed alone)",
       "folds_order": FOLDS, "folds_complete": complete, "n_complete": len(complete),
       "cells": {a: {str(f): v for f, v in cells[a].items()} for a in ARMS},
       "failed_cells": failed_cells(), "pairs": pairs, "rules": rules, "card_verdict": card_verdict,
       "material": mat, "material_source": rescore_dir,
       "thresholds": {"window_sigma_effects": WS, "window_sigma_guard": WS_GUARD, "ratio_floor_margins": RF}}
json.dump(res, open(HERE / "results.json", "w", encoding="utf-8"), indent=1, default=float)

L = [f"# nt107_nt395_s2: {len(complete)} complete folds {complete} (order {FOLDS})", ""]
L.append("Per-cell values (arm: fold -> crpss | size | dir | ldisp)")
for a in ARMS:
    for f in FOLDS:
        if f in cells[a]:
            c = cells[a][f]
            L.append(f"  {a:12s} {f:4d}  {c['crpss']:+.4f} | {c['size']:+.4f} | {c['dir']:.4f} | {c['ldisp']:+.3f}"
                     f"  epochs {c['epochs_run']} served {c['weights_epoch']}  {c['run']}")
L.append("")
L.append("Arm means over the complete folds")
for a in ARMS:
    if complete:
        L.append(f"  {a:12s} " + "  ".join(f"{m} {np.mean([cells[a][f][m] for f in complete]):+.4f}"
                                           for m in PRIMARY + SECONDARY))
L.append("")
for a in ARMS[1:]:
    L.append(f"## {a} - control (folds {pairs[a]['folds']})")
    for m in PRIMARY + SECONDARY:
        x = pairs[a].get(m)
        if x:
            L.append(f"  {m:22s} mean {x['mean']:+.4f}  95% t [{x['lo']:+.4f}, {x['hi']:+.4f}]  sd {x['sd']:.4f}  "
                     f"folds > 0 {x['pos']}/{x['n']}  p {x['p']:.3f}")
    L.append("")
L.append(f"RULES: {json.dumps(rules)}")
L.append(f"CARD VERDICT: {card_verdict}")
if mat:
    L.append("")
    L.append(f"Material line ({rescore_dir}), mean over the complete folds [95% t]:")
    for who in list(ARMS) + ["BH1"] + [f"random_{a}" for a in ARMS]:
        if who not in mat:
            continue
        for c in (0, 10):
            s, p = mat[who].get(f"sharpe_c{c}"), mat[who].get(f"pnl_block_c{c}")
            if s and p:
                L.append(f"  {who:20s} {c:2d} bps  net Sharpe {s['point']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]  "
                         f"P&L per block {100 * p['mean']:+.2f}% [{100 * p['lo']:+.2f}%, {100 * p['hi']:+.2f}%]"
                         + (f"  trades/block {mat[who].get(f'trades_block_c{c}', float('nan')):.0f}"
                            if who in ARMS else ""))
open(HERE / "tables.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
