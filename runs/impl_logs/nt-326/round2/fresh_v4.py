"""NT-326 repair round 2: the target, fixed by the lead before calibration. On at least 100 FRESH healthy draws (census
seeds k >= 61, never used before), the default plus five other configurations, each at N = 3 and N = 4: at most 1 false
block under the thresholds the preflight reads.

    --measure: every (configuration, N, k) not yet measured, in --workers subprocesses (scripts/calibrate_preflight.py
               --one: the full measurement, spec 3, calibrated as the default training path);
    --judge:   every stored measurement judged against preflight_maths.load_thresholds(); writes table.md and
               fresh.json (every violation, and each draw's closest share margin) and prints the count.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python fresh_v4.py <worktree> <out dir> --measure --workers 4
    ... --judge
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

K_FIRST, K_LAST = 61, 69         # 9 fresh seeds per (configuration, N): 6 x 2 x 9 = 108 draws
SEED_STEP = 7919
CONFIGS = [("default", "configs/default.yaml", None),
           ("capacity_v1:control", "configs/scenarios/capacity_v1.yaml", "control"),
           ("capacity_v1:linear_indicators", "configs/scenarios/capacity_v1.yaml", "linear_indicators"),
           ("capacity_v1:gru_small", "configs/scenarios/capacity_v1.yaml", "gru_small"),
           ("acc_recheck_h1:no_skip", "configs/scenarios/acc_recheck_h1.yaml", "no_skip"),
           ("nt033_frozen_twin:default", "configs/scenarios/nt033_frozen_twin.yaml", "default")]

ap = argparse.ArgumentParser()
ap.add_argument("worktree")
ap.add_argument("out")
ap.add_argument("--measure", action="store_true")
ap.add_argument("--judge", action="store_true")
ap.add_argument("--workers", type=int, default=4)
args = ap.parse_args()
WT, OUT = Path(args.worktree), Path(args.out)
(OUT / "cfg").mkdir(parents=True, exist_ok=True)
(OUT / "measurements").mkdir(parents=True, exist_ok=True)


def configs():
    """(label, N, Config) for the six configurations at N = 3 and N = 4 (a fourth horizon at 1.5 x the last)."""
    from neural_trade.core.config import Config
    from neural_trade.experiments.scenario import Scenario
    out = []
    for label, path, name in CONFIGS:
        if name is None:
            cfg = Config.from_yaml(WT / path)
        else:
            cfg = next(c.config for c in Scenario.from_yaml(WT / path).configurations() if c.name == name)
        hz = list(cfg.HORIZON_STEPS)
        out.append((label, 3, cfg))
        hz4 = hz + [int(round(hz[-1] * 1.5))]
        out.append((label, 4, cfg.copy(HORIZON_STEPS=hz4, EXTENDED_TREND_PERIODS=hz4)))
    return out


def stem(label, n, k):
    return f"{label.replace(':', '__')}_N{n}_k{k}"


if args.measure:
    import neural_trade  # noqa: F401
    from neural_trade.training.preflight import CENSUS_SEED
    pending = []
    for label, n, cfg in configs():
        cfg_path = OUT / "cfg" / f"{stem(label, n, 0)[:-3]}.json"
        cfg_path.write_text(json.dumps(cfg.to_dict(), default=str), encoding="utf-8")
        for k in range(K_FIRST, K_LAST + 1):
            if not (OUT / "measurements" / f"{stem(label, n, k)}.json").exists():
                pending.append((label, n, k, cfg_path))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8",
               PYTHONPATH=str(WT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    script = WT / "scripts" / "calibrate_preflight.py"
    running, t0 = [], time.time()
    print(f"{len(pending)} fresh draws to measure, {args.workers} workers", flush=True)
    while pending or running:
        while pending and len(running) < args.workers:
            label, n, k, cfg_path = pending.pop(0)
            out = OUT / "measurements" / f"{stem(label, n, k)}.json"
            cmd = [sys.executable, str(script), "--one", str(cfg_path), str(out), "--steps", "10",
                   "--seed", str(CENSUS_SEED + SEED_STEP * k)]
            running.append((stem(label, n, k), subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL,
                                                                stderr=subprocess.DEVNULL)))
        time.sleep(3.0)
        for item in list(running):
            if item[1].poll() is not None:
                running.remove(item)
                print(f"done {item[0]} rc={item[1].returncode} ({len(pending)} pending, {time.time() - t0:.0f} s)",
                      flush=True)

if args.judge:
    import neural_trade  # noqa: F401
    from neural_trade.core.config import Config
    from neural_trade.training import preflight_maths as pm
    thr = pm.load_thresholds()
    rows, lines = [], []
    for label, n, _cfg in configs():
        cfg = Config.from_dict(json.loads((OUT / "cfg" / f"{stem(label, n, 0)[:-3]}.json").read_text(encoding="utf-8")))
        for k in range(K_FIRST, K_LAST + 1):
            p = OUT / "measurements" / f"{stem(label, n, k)}.json"
            if not p.exists():
                rows.append({"config": label, "N": n, "k": k, "missing": True})
                continue
            meas = json.loads(p.read_text(encoding="utf-8"))
            if "error" in meas:
                rows.append({"config": label, "N": n, "k": k, "error": meas["error"]})
                continue
            findings = pm.judge(meas, thr, cfg)
            viol = [f for f in findings if f.level == "violation"]
            closest = []
            for term, chk in meas["gradient"]["checks"].items():
                for grp, st in (chk.get("groups") or {}).items():
                    b, s = st.get("bounds"), st.get("share", 0.0)
                    if b and s > 0:
                        lo_m = s / b[0] if b[0] > 0 else math.inf
                        closest.append((min(lo_m, b[1] / s), f"{term}/{grp}"))
            closest.sort()
            rows.append({"config": label, "N": n, "k": k, "seed": meas["seed"],
                         "violations": [{"kind": f.kind, "field": f.field, "detail": f.detail,
                                         "message": f.message} for f in viol],
                         "notes": sorted({f.kind for f in findings if f.level == "note"}),
                         "closest_share_margin": closest[:2]})
    measured = [r for r in rows if "violations" in r]
    blocked = [r for r in measured if r["violations"]]
    lines = [f"# NT-326 round 2: fresh draws against {pm.THRESHOLDS_PATH.name} (sha256 {thr['sha256']})", "",
             f"Configurations: {', '.join(c[0] for c in CONFIGS)}, each at N = 3 and 4; census seeds k = {K_FIRST}"
             f"..{K_LAST} (never used before this round). Target: at most 1 false block in at least 100 draws.", "",
             f"**{len(measured)} draws measured, {len(blocked)} blocked**; {len(rows) - len(measured)} missing or "
             f"failed to run.", "", "| configuration | N | k | violations | closest share margin |", "|---|---|---|---|---|"]
    for r in rows:
        if "violations" not in r:
            lines.append(f"| {r['config']} | {r['N']} | {r['k']} | {r.get('error', 'missing')} | - |")
            continue
        v = "; ".join(f"{x['kind']} {x['field']} {x['detail'].get('group', '')}" for x in r["violations"]) or "none"
        c = ", ".join(f"x{m:.2f} {name}" for m, name in r["closest_share_margin"])
        lines.append(f"| {r['config']} | {r['N']} | {r['k']} | {v} | {c} |")
    (OUT / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "fresh.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    print(f"{len(measured)} draws measured, {len(blocked)} blocked; missing or failed: {len(rows) - len(measured)}")
    for r in blocked:
        print(f"  BLOCKED {r['config']} N={r['N']} k={r['k']}: " + "; ".join(x["message"][:160] for x in r["violations"]))
