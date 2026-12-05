"""nt408_arm_lr_s2: the training preflight's census and maths for the four new configurations, on the CPU, before any
GPU time (SPEC "Preflight and monitor").

The same call the trainer's gate makes (preflight.gate -> run_census(Config.from_dict(requested), calibrated=True)), on
one cell per configuration of configs/scenarios/nt408_arm_lr_s2.yaml (fold -10, seed 0; neither is in the cache key).
It warms this worktree's preflight cache (runs/preflight_cache, git-ignored), which the GPU cells then read. Nothing is
trained; nothing is bypassed: the real cells run the same gate under PREFLIGHT: block.

The SPEC's rule per configuration:
- no blocking finding (level 'violation'): pass; warnings (the advisory share check) are recorded;
- the one-batch overfit check (kind 'overfit') as its only blocking finding: the exception, the variant runs with
  PREFLIGHT: warn (the scenario is edited before the first launch, and the REPORT says so);
- any other blocking finding: the screen stops before any GPU time;
- a census the machine failed (kind 'infrastructure_error', after run_census's own retry): tried once more after the
  machine gate; a second one stops the check.

One census at a time, each after the machine gate (commit under 45 GB and C: at least 10 GB, twice 60 s apart). A
watchdog kills the census subprocesses and exits (code 4) if C: falls below 5 GB.

Run (Git Bash): CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONPATH=<worktree>/src python preflight_check.py
Writes preflight_check.json and preflight_check.txt next to this file. Exit 0: every configuration passes; 5: the
overfit exception applies to at least one; 1: a blocking finding stops the screen; 2: the machine; 4: C: below 5 GB.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import psutil  # noqa: E402

from nt408_machine import STOP_C_GB, MachineStop, c_free_gb, commit_gb, wait_tf_gate  # noqa: E402

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
TXT = []


def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    TXT.append(line)


def write(out):
    json.dump(out, open(HERE / "preflight_check.json", "w", encoding="utf-8"), indent=1, default=str)
    (HERE / "preflight_check.txt").write_text("\n".join(TXT) + "\n", encoding="utf-8", newline="\n")


def watchdog(out):
    while True:
        time.sleep(15)
        try:
            cf = c_free_gb()
        except Exception:      # noqa: BLE001
            continue
        if cf < STOP_C_GB:
            me = psutil.Process()
            for p in me.children(recursive=True):
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            log(f"STOP: C: has {cf:.2f} GB free; the census subprocesses were killed")
            out["verdict"] = f"stopped: C: {cf:.2f} GB free"
            write(out)
            os._exit(4)


def main():
    import neural_trade
    from neural_trade.core.config import Config
    from neural_trade.experiments.scenario import Scenario
    from neural_trade.training import preflight

    src = Path(neural_trade.__file__).resolve().parents[1]
    assert src == (WT / "src").resolve(), f"neural_trade imported from {src}, not {WT / 'src'}: set PYTHONPATH"
    out = {"spec": "runs/experiments/nt408_arm_lr_s2/SPEC.md", "src": str(src),
           "cache": str(preflight._cache_dir()), "configurations": {}}
    threading.Thread(target=watchdog, args=(out,), daemon=True).start()
    spec = Scenario.from_yaml(WT / "configs/scenarios/nt408_arm_lr_s2.yaml")
    code = 0
    try:
        for cell, cfg in spec.validate():
            if cell.fold != -10:
                continue
            name = cell.configuration.name
            rec = {"cell": cell.key, "LR": cfg.LR, "INDICATOR_LR_MULT": cfg.INDICATOR_LR_MULT,
                   "WINDOW_NORMALIZER": cfg.WINDOW_NORMALIZER, "PREFLIGHT": cfg.PREFLIGHT, "runs": []}
            for attempt in (1, 2):
                gate = wait_tf_gate(log)
                t0 = time.time()
                requested = preflight.requested_of(cfg)
                res = preflight.run_census(Config.from_dict(requested), calibrated=True)
                findings = res.get("findings") or []
                viol = [f for f in findings if f.get("level", "violation") == "violation"]
                warn = [f for f in findings if f.get("level") == "warning"]
                maths = res.get("maths") or {}
                overfit = maths.get("overfit") if isinstance(maths, dict) else None
                run = {"attempt": attempt, "gate": gate, "wall_s": round(time.time() - t0, 1),
                       "status": res.get("status"), "cached": res.get("cached"),
                       "cached_parts": res.get("cached_parts"), "key": res.get("key"),
                       "exact_key": res.get("exact_key"), "maths_key": res.get("maths_key"),
                       "n_violations": len(viol), "n_warnings": len(warn), "violations": viol,
                       "warnings": [{k: f.get(k) for k in ("kind", "field", "message")} for f in warn],
                       "overfit_reduction": (overfit or {}).get("reduction"),
                       "overfit_loss": (overfit or {}).get("loss"),
                       "commit_gb_after": round(commit_gb(), 1), "c_free_gb_after": round(c_free_gb(), 1)}
                rec["runs"].append(run)
                machine = [f for f in viol if f.get("kind") == preflight.INFRA_KIND]
                log(f"{name}: attempt {attempt} status {run['status']} in {run['wall_s']} s; violations "
                    f"{[f.get('kind') for f in viol]}, warnings {len(warn)}, overfit reduction "
                    f"{run['overfit_reduction']}")
                for f in viol + warn:
                    log(f"   [{f.get('level', 'violation')}] [{f.get('kind')}] {f.get('field')}: "
                        f"{str(f.get('message'))[:300]}")
                if machine and attempt == 1:
                    log(f"{name}: the machine failed the census; once more after the gate")
                    continue
                break
            last = rec["runs"][-1]
            kinds = {f.get("kind") for f in last["violations"]}
            if preflight.INFRA_KIND in kinds:
                rec["decision"] = "machine"
            elif not kinds:
                rec["decision"] = "pass"
            elif kinds == {"overfit"} and cfg.LR < 1e-3:
                rec["decision"] = "overfit_exception: PREFLIGHT warn"
            else:
                rec["decision"] = "stop: blocking finding"
            log(f"{name}: decision {rec['decision']}")
            out["configurations"][name] = rec
            write(out)
    except MachineStop as e:
        log(f"STOP: {e}")
        out["verdict"] = f"stopped: {e}"
        return out, 4
    decisions = [r["decision"] for r in out["configurations"].values()]
    if len(decisions) != 4:
        code = 1
    elif "machine" in decisions:
        code = 2
    elif any(d.startswith("stop") for d in decisions):
        code = 1
    elif any(d.startswith("overfit_exception") for d in decisions):
        code = 5
    out["verdict"] = {0: "every configuration passes", 5: "the overfit exception applies",
                      1: "a blocking finding stops the screen (or a configuration is missing)",
                      2: "the machine failed a census"}[code]
    log(out["verdict"])
    return out, code


if __name__ == "__main__":
    result, rc = main()
    write(result)
    sys.exit(rc)
