"""NT-315 CPU runs: seed ensembles scored from stored predictions (no training), against the mean single seed.

    python cpu_runs.py <out dir> [a] [b]          (PYTHONPATH picks the source; the member stores are only read)

(a) capacity_v1 control, folds -96..-92: seed 0 from nt_wt_104ab (capacity_v1, code 61014d0), seeds 1-2 from the main
    checkout's acc_recheck_seeds (code 034e70ee): explicit members (score_members). Compared with
    acc_recheck_v1/REPORT_seeds.txt R3 (h1 AUC, logit mean: +0.0161 [+0.0064, +0.0258]); R3's own formula is
    recomputed from the members' stored predictions to explain any difference.
(b) funnel_night_v1_confirm hygiene, its 5 folds x seeds 0-2, through the scenario option (score_ensembles).

Per horizon: ensemble minus the mean of its members' stored scores, for h*/direction/auc, h*/variance/crpss and
backtest/sharpe_net; 5-fold mean with a 95% t interval over the folds (4 df). DESCRIPTIVE: the folds of (a) are the
ones capacity_v1's verdict used, and those of (b) the ones funnel_night_v1's stage 3 used; no verdict.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

import neural_trade  # noqa: F401
from neural_trade.evaluation.frame import PredictionFrame
from neural_trade.experiments.ensemble import score_ensembles, score_members
from neural_trade.experiments.scenario import Scenario
from neural_trade.experiments.store import RunStore
from neural_trade.metrics.direction_labels import direction_labels_np

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
WHICH = [a for a in sys.argv[2:] if a in ("a", "b")] or ["a", "b"]
H = ("h0", "h1", "h2")
KEYS = [f"{h}/direction/auc" for h in H] + [f"{h}/variance/crpss" for h in H] + ["backtest/sharpe_net"]
CAP = Path("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1")
SEEDS = Path("D:/Разобрать/nt/neural_trade/runs/scenarios/acc_recheck_seeds")
MAIN_RUNS = Path("D:/Разобрать/nt/neural_trade/runs")
FUNNEL_SPEC = Path("D:/Разобрать/nt/nt_scratch_1223/nt315/pre_merge/configs/scenarios/funnel_night_v1_confirm.yaml")


def done_dir(parent: Path, pattern: str) -> Path:
    found = [d for d in sorted(parent.glob(pattern)) if (d / "result.json").is_file()
             and json.loads((d / "result.json").read_text(encoding="utf-8")).get("status") == "done"]
    assert len(found) == 1, (pattern, found)
    return found[0]


def scores_of(d: Path) -> dict:
    return json.loads((Path(d) / "result.json").read_text(encoding="utf-8"))["scores"]


def tci(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2:
        return {"n": n, "mean": float(d.mean()) if n else None}
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))
    t = float(stats.t.ppf(0.975, n - 1))
    return {"n": n, "mean": m, "lo": m - t * se, "hi": m + t * se, "per_fold": [float(x) for x in d]}


def paired(rows):
    out = {}
    for k in KEYS:
        d = [r["ensemble"][k] - np.mean([m[k] for m in r["members"]]) for r in rows
             if r["ensemble"].get(k) is not None and all(m.get(k) is not None for m in r["members"])]
        out[k] = tci(d)
    return out


def r3_logit_auc(member_dirs, h):
    """acc_recheck_v1 analyze_seeds.py's 'AUC, logit mean (raw)': deadband 5 bps labels, sklearn AUC."""
    frames = [PredictionFrame.load_npz(Path(d) / "predictions_oos.npz") for d in member_dirs]
    f0 = frames[0]
    lab, mask = direction_labels_np(f0.y, f0.last_close, 5.0)[h]
    raw = np.stack([f.direction_prob[h] for f in frames])
    lg = np.mean(logit(np.clip(raw, 1e-7, 1 - 1e-7)), axis=0)
    return float(roc_auc_score(lab[mask] > 0.5, expit(lg)[mask]))


def sklearn_auc_of(npz: Path, h: str, calibrated: bool):
    f = PredictionFrame.load_npz(npz)
    lab, mask = direction_labels_np(f.y, f.last_close, 5.0)[h]
    p = f.direction_prob_calibrated[h] if calibrated else f.direction_prob[h]
    return float(roc_auc_score(lab[mask] > 0.5, np.asarray(p)[mask]))


def fmt(s):
    if s.get("lo") is None:
        return f"{s.get('mean')}"
    return f"{s['mean']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


summary = {}
lines = []
if "a" in WHICH:
    t0 = time.perf_counter()
    rows = []
    for fold in (-96, -95, -94, -93, -92):
        members = [done_dir(CAP, f"*-control__f{fold}__s0"), done_dir(SEEDS, f"*-control__f{fold}__s1-*"),
                   done_dir(SEEDS, f"*-control__f{fold}__s2-*")]
        res = score_members(members, out_store=OUT / "store_a", scenario="capacity_v1", configuration="control")
        assert res.status == "done", (fold, res.error)
        r3 = {h: r3_logit_auc(members, h) for h in H}
        own = {h: sklearn_auc_of(res.directory / "predictions_oos.npz", h, calibrated=True) for h in H}
        rows.append({"fold": fold, "ensemble_id": res.ensemble_id, "dir": str(res.directory),
                     "members": [scores_of(m) for m in members], "member_dirs": [str(m) for m in members],
                     "ensemble": res.scores, "r3_logit_auc": r3, "sklearn_auc_of_ensemble_npz": own})
        print(f"(a) fold {fold}: {res.ensemble_id} h1 AUC {res.scores.get('h1/direction/auc')!r} "
              f"(R3 formula {r3['h1']!r}; sklearn on the ensemble's npz {own['h1']!r})", flush=True)
    pa = paired(rows)
    r3d = {h: tci([r["r3_logit_auc"][h] - np.mean([m[f"{h}/direction/auc"] for m in r["members"]]) for r in rows])
           for h in H}
    gap = {h: max((abs(r["ensemble"][f"{h}/direction/auc"] - r["r3_logit_auc"][h]) for r in rows
                   if r["ensemble"].get(f"{h}/direction/auc") is not None), default=float("nan")) for h in H}
    summary["a"] = {"rows": rows, "paired": pa, "r3_formula_paired": r3d, "engine_vs_r3_formula_max_abs": gap,
                    "wall_s": time.perf_counter() - t0}
    lines += ["(a) capacity_v1 control, folds -96..-92, seeds {0 (capacity_v1, 61014d0), 1, 2 (acc_recheck_seeds, "
              "034e70ee)}: ensemble minus mean single seed, 5-fold mean [95% t, 4 df]. DESCRIPTIVE."]
    lines += [f"  {k:24s} {fmt(pa[k])}" for k in KEYS]
    lines += ["  R3's formula (raw logit mean, deadband 5 bps, sklearn) recomputed from the members' npz, minus the "
              "same single-seed means:"]
    lines += [f"  {h}/direction/auc (R3 formula) {fmt(r3d[h])}" for h in H]
    lines += [f"  max |engine ensemble AUC - R3 formula AUC| over the folds: "
              + ", ".join(f"{h} {gap[h]:.2e}" for h in H)]
    lines += [f"  REPORT_seeds.txt R3: h1 AUC, logit mean (raw) +0.0161 [+0.0064, +0.0258]; wall {summary['a']['wall_s']:.0f} s"]
if "b" in WHICH:
    t0 = time.perf_counter()
    sc = Scenario.from_yaml(FUNNEL_SPEC)
    rep = score_ensembles(sc, RunStore(MAIN_RUNS), out_store=OUT / "store_b",
                          option={"seeds": [0, 1, 2], "configurations": ["hygiene"]})
    assert not rep.failed and not rep.pending, rep.to_dict()
    rows = []
    for s in rep.scored:
        rec = json.loads((Path(s["dir"]) / "ensemble.json").read_text(encoding="utf-8"))
        mdirs = [Path(rec["member_store"]) / m["run_dir"] for m in rec["members"]]
        rows.append({"fold": rec["fold"], "ensemble_id": s["ensemble_id"], "dir": s["dir"],
                     "members": [scores_of(m) for m in mdirs], "member_dirs": [str(m) for m in mdirs],
                     "ensemble": scores_of(Path(s["dir"]))})
        print(f"(b) fold {rec['fold']}: {s['ensemble_id']} {s['status']}", flush=True)
    pb = paired(rows)
    summary["b"] = {"report": rep.to_dict(), "rows": rows, "paired": pb, "wall_s": time.perf_counter() - t0}
    lines += [f"(b) funnel_night_v1_confirm hygiene, folds {sorted(r['fold'] for r in rows)}, seeds 0-2: ensemble "
              "minus mean single seed, 5-fold mean [95% t, 4 df]. DESCRIPTIVE."]
    lines += [f"  {k:24s} {fmt(pb[k])}" for k in KEYS]
    lines += [f"  wall {summary['b']['wall_s']:.0f} s"]
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
