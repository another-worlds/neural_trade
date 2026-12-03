"""Calibrate the training preflight's thresholds on healthy configurations (NT-326, D-074; D-064's rule: calibrate once,
freeze, commit the thresholds file alone before any code blocks on it).

The calibration set is the distinct configurations of

* every HEALTHY stored run (``scripts/calibrate_monitor.py`` ``is_healthy``: NT-037's health fields present, every
  logged loss finite, no non-finite step and no masked term ever counted), read through ``Config.from_stored_yaml``;
* every shipped configuration: ``configs/default.yaml``, ``configs/ci.yaml`` and every configuration of every scenario
  (the list of ``tests/test_preflight_configs.py``).

Two configurations that agree on every census-relevant value are one (``preflight.census_key`` without its code part:
the Config values outside ``preflight._NO_KEY`` and the paths). Each configuration runs ``preflight_maths.measure`` on
the CPU (the census batch, nothing is trained), in ``--workers`` subprocesses, and the raw measurements go to
``--out/measurements/<key>.json`` (resumable: an existing file is not recomputed). ``--derive`` then reads them and writes

* ``--out/table.md``: one row per configuration and per statistic, the worst margin of every check;
* ``--out/thresholds_derived.json`` and, with ``--write-yaml``, ``configs/preflight_thresholds_v1.yaml``,

by the rules fixed here, before any value was seen (``RULES``). A configuration that cannot run (a stored config of a
removed model, say) is listed with its error and left out; a configuration the derived thresholds then fail is a
FINDING, not a reason to loosen a rule: the table says which check and by how much.

    PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 python scripts/calibrate_preflight.py --runs runs --out <dir> --workers 3
    ... --derive --out <dir> --write-yaml configs/preflight_thresholds_v1.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent

#: The derivation rules, fixed in advance (they are also written into the thresholds file).
RULES = {
    "loss_rel_tol": "the larger of 1e-3 and 10 x the worst relative error over the calibration set",
    "loss_abs_tol": "the larger of 1e-5 and 10 x the worst absolute error over the calibration set",
    "direction_ln2_band": "FIXED at 0.25, a prior and not calibrated: the healthy stored runs of the pre-D-073 default "
                          "start up to 1.2 away from ln 2 (the untrained direction skip, NT-307); it writes a note only",
    "units_rel_tol": "the larger of 1e-3 and 10 x the worst relative change under x10 prices",
    "units_abs_tol": "the larger of 1e-5 and 10 x the worst absolute change under x10 prices",
    "gradient_floor": "a thousandth of the smallest norm of that (term, group) over the configurations where it is "
                      "required (declared-zero cases excluded; declared_zero in preflight_maths). Absolute norms "
                      "differ 20-fold between healthy models (one instance per family against the 14-family "
                      "catalogue: the out-of-sample check of the first draft, which used a tenth, failed a healthy "
                      "close-only model), so the floor only separates a dead gradient from a live one; a relative "
                      "collapse is judged by the shares below",
    "group_share": "[a tenth of the smallest share of the group in the whole loss's gradient norm, min(1, 1.5 x the "
                   "largest)] per group (a third failed a healthy close-only model whose indicator group has 6 "
                   "variables against 54, the first out-of-sample check)",
    "indicator_output": "no constant channel (std below 1e-6 over the batch and the window) beyond the most any "
                        "healthy configuration has, and a smallest channel std of a tenth of the smallest healthy one",
    "gradient_share": "[a third of the smallest share, min(1, 1.5 x the largest share)] per (term, group); [0, 1] when "
                      "fewer than 5 configurations have the term active (too few to bound)",
    "family_floor": "a thousandth of the smallest norm of the family over the set",
    "overfit_steps": "K = 10 (the cost: one eager train_step is about 2 s on the CPU)",
    "overfit_min_reduction": "half of the smallest reduction over the set, rounded down to 0.01",
}
K_STEPS = 10
DIRECTION_BAND = 0.25


def census_values_key(cfg) -> str:
    from neural_trade.core.config import Config
    from neural_trade.training import preflight as pf
    specs = Config.field_specs()
    values = {k: v for k, v in cfg.to_dict().items()
              if k not in pf._NO_KEY and (specs[k].group != "paths" or k == "PLUGINS_DIR")}
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:16]


def shipped_configs() -> List[Tuple[str, Any]]:
    from neural_trade.core.config import Config
    from neural_trade.experiments.scenario import Scenario
    configs = ROOT / "configs"
    found: List[Tuple[str, Any]] = []
    for path in (configs / "default.yaml", configs / "ci.yaml"):
        found.append((f"configs/{path.name}", Config.from_yaml(path)))
    for path in sorted((configs / "scenarios").glob("*.yaml")):
        for conf in Scenario.from_yaml(path).configurations():
            found.append((f"scenarios/{path.name}:{conf.name}", conf.config))
    return found


def stored_configs(runs_root: Path) -> List[Tuple[str, Any]]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import calibrate_monitor as cm
    from neural_trade.core.config import Config
    found: List[Tuple[str, Any]] = []
    for path in sorted(runs_root.rglob("metrics.jsonl")):
        if not cm.is_healthy(cm.read_rows(path)):
            continue
        cfg_path = path.parent / "config.yaml"
        if not cfg_path.exists():
            continue
        try:
            found.append((f"run:{path.parent.relative_to(runs_root).as_posix()}", Config.from_stored_yaml(cfg_path)))
        except Exception as exc:  # a stored config the current code cannot read
            print(f"skip {path.parent}: {exc!r}", file=sys.stderr)
    return found


def collect(runs_root: Path) -> Dict[str, Dict[str, Any]]:
    """key -> {"labels": [...], "config": Config}, shipped configurations first."""
    out: Dict[str, Dict[str, Any]] = {}
    for label, cfg in shipped_configs() + stored_configs(runs_root):
        key = census_values_key(cfg)
        out.setdefault(key, {"labels": [], "config": cfg})["labels"].append(label)
    return out


# ------------------------------------------------------------------------------------------------ measuring
def measure_one(config_json: str, out_path: str, steps: int, parts=None) -> int:
    import neural_trade  # noqa: F401  (CUDA DLL path before tensorflow)
    from neural_trade.core.config import Config
    from neural_trade.registries import load_all
    from neural_trade.training import preflight_maths as pm
    cfg = Config.from_dict(json.loads(Path(config_json).read_text(encoding="utf-8")))
    load_all(cfg, strict=False)
    t0 = time.perf_counter()
    try:
        res = pm.measure(cfg, steps=steps, parts=tuple(parts or pm.PARTS))
    except Exception as exc:
        res = {"error": f"{type(exc).__name__}: {exc}"}
    res["wall_seconds"] = round(time.perf_counter() - t0, 2)
    old = Path(out_path)
    if parts and old.exists() and "error" not in res:   # re-measured parts replace their keys in the stored result
        stored = json.loads(old.read_text(encoding="utf-8"))
        stored.update({k: v for k, v in res.items() if k in parts})
        stored["timings"] = {**stored.get("timings", {}), **res.get("timings", {})}
        res = stored
    Path(out_path).write_text(json.dumps(res, default=str), encoding="utf-8")
    return 0


def run_all(runs_root: Path, out: Path, workers: int, limit: int, parts=None) -> None:
    import os
    configs = collect(runs_root)
    meas = out / "measurements"
    meas.mkdir(parents=True, exist_ok=True)
    index = {k: v["labels"] for k, v in configs.items()}
    (out / "configs.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    pending = []
    for key, rec in configs.items():
        if parts or not (meas / f"{key}.json").exists():
            cfg_path = out / "cfg" / f"{key}.json"
            cfg_path.parent.mkdir(exist_ok=True)
            cfg_path.write_text(json.dumps(rec["config"].to_dict(), default=str), encoding="utf-8")
            pending.append(key)
    if limit:
        pending = pending[:limit]
    print(f"{len(configs)} distinct configurations, {len(pending)} to measure, {workers} workers")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8",
               PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    running: List[Tuple[str, subprocess.Popen]] = []
    while pending or running:
        while pending and len(running) < workers:
            key = pending.pop(0)
            cmd = [sys.executable, str(Path(__file__).resolve()), "--one", str(out / "cfg" / f"{key}.json"),
                   str(meas / f"{key}.json"), "--steps", str(K_STEPS)] + (["--parts", *parts] if parts else [])
            running.append((key, subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
        time.sleep(2.0)
        for item in list(running):
            if item[1].poll() is not None:
                running.remove(item)
                print(f"done {item[0]} rc={item[1].returncode} ({len(pending)} pending)", flush=True)


# ------------------------------------------------------------------------------------------------ deriving
def _family(name: str) -> str:
    head, _, tail = name.rpartition("_")
    return head if head and tail.startswith("h") and tail[1:].isdigit() else name


def _ceil(x: float, step: float) -> float:
    return math.ceil(x / step - 1e-9) * step


def _floor(x: float, step: float) -> float:
    return math.floor(x / step + 1e-9) * step


def derive(out: Path) -> Dict[str, Any]:
    from neural_trade.core.config import Config
    from neural_trade.training import preflight_maths as pm
    index = json.loads((out / "configs.json").read_text(encoding="utf-8"))
    runs: Dict[str, Dict[str, Any]] = {}
    failed: Dict[str, str] = {}
    for key in index:
        p = out / "measurements" / f"{key}.json"
        if not p.exists():
            failed[key] = "not measured"
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if "error" in r:
            failed[key] = r["error"]
        else:
            r["_cfg"] = Config.from_dict(json.loads((out / "cfg" / f"{key}.json").read_text(encoding="utf-8")))
            runs[key] = r
    stats: Dict[str, Any] = {"n_configs": len(runs), "failed": failed}
    # 1. loss at initialisation
    worst_rel = worst_abs = 0.0
    ln2 = math.log(2.0)
    dir_dev = 0.0
    for r in runs.values():
        for name, row in r["terms"].items():
            if not row.get("active") or row.get("kind") == "structural":
                continue
            if name == "total" and r.get("objective") != "custom_loss":
                continue
            err = abs(row["measured"] - row["expected"])
            scale = max(abs(row["measured"]), abs(row["expected"]))
            worst_abs = max(worst_abs, err)
            if scale > 1e-3:
                worst_rel = max(worst_rel, err / scale)
            if name.startswith("dir_h"):
                dir_dev = max(dir_dev, abs(row["measured"] - ln2))
    rel_tol = max(1e-3, 10 * worst_rel)
    abs_tol = max(1e-5, 10 * worst_abs)
    # 2. units
    u_rel = u_abs = 0.0
    for r in runs.values():
        for name, base in r["components"].items():
            other = r["units"]["components"].get(name)
            if other is None:
                continue
            err = abs(base - other)
            u_abs = max(u_abs, err)
            if max(abs(base), abs(other)) > 1e-3:
                u_rel = max(u_rel, err / max(abs(base), abs(other)))
    # 3. gradient
    norms: Dict[Tuple[str, str], List[float]] = {}
    shares: Dict[Tuple[str, str], List[float]] = {}
    zeros: Dict[Tuple[str, str], int] = {}
    fam: Dict[str, List[float]] = {}
    for r in runs.values():
        cfg = r["_cfg"]
        for term, by_group in r["gradient"]["terms"].items():
            for grp, rec in by_group.items():
                if pm.declared_zero(cfg, term, grp):
                    continue
                if rec["norm"] == 0.0:
                    zeros[(term, grp)] = zeros.get((term, grp), 0) + 1
                else:
                    norms.setdefault((term, grp), []).append(rec["norm"])
                    shares.setdefault((term, grp), []).append(rec["share"])
        for f, rec in r["gradient"]["families"].items():
            fam.setdefault(f, []).append(rec["min_norm"])
    floor: Dict[str, Dict[str, float]] = {}
    share: Dict[str, Dict[str, List[float]]] = {}
    for (term, grp), v in sorted(norms.items()):
        if term in pm.GRADIENT_OPTIONAL or zeros.get((term, grp)):
            continue
        floor.setdefault(term, {})[grp] = float(f"{min(v) / 1000:.3g}")
    for (term, grp), v in sorted(shares.items()):
        if term in pm.GRADIENT_OPTIONAL:
            continue
        if len(v) < 5:
            share.setdefault(term, {})[grp] = [0.0, 1.0]
        else:
            share.setdefault(term, {})[grp] = [float(f"{min(v) / 3:.3g}"), float(f"{min(1.0, 1.5 * max(v)):.3g}")]
    family_floor = {f: float(f"{min(v) / 1000:.3g}") for f, v in fam.items()}
    gshare: Dict[str, List[float]] = {}
    for r in runs.values():
        for grp, v in r["gradient"].get("group_share", {}).items():
            gshare.setdefault(grp, []).append(v)
    ios = [r["gradient"]["indicator_output"] for r in runs.values() if r["gradient"].get("indicator_output")]
    indicator_output = {"max_constant_channels": max(i["constant_channels"] for i in ios) if ios else 0,
                        "min_std_floor": float(f"{min(i['min_std'] for i in ios) / 10:.3g}") if ios else 0.0}
    group_share = {g: [float(f"{min(v) / 10:.3g}"), float(f"{min(1.0, 1.5 * max(v)):.3g}")] for g, v in sorted(gshare.items())}
    # 4. overfit
    reds = [pm.reduction(r["overfit"]["loss"], K_STEPS) for r in runs.values() if "overfit" in r]
    min_red = _floor(min(reds) / 2.0, 0.01) if reds else 0.0
    thresholds = {
        "version": 1,
        "rules": RULES,
        "calibration": {"n_configurations": len(runs), "n_failed_to_run": len(failed)},
        "loss_at_init": {"rel_tol": rel_tol, "abs_tol": abs_tol,
                         "direction_ln2_band": DIRECTION_BAND},
        "units": {"price_mult": pm.UNITS_MULT, "rel_tol": max(1e-3, 10 * u_rel), "abs_tol": max(1e-5, 10 * u_abs)},
        "gradient": {"floor": floor, "share": share, "group_share": group_share, "family_floor": family_floor,
                     "indicator_output": indicator_output},
        "overfit": {"steps": K_STEPS, "min_reduction": min_red},
    }
    stats.update({"worst_rel_loss_err": worst_rel, "worst_abs_loss_err": worst_abs, "worst_dir_dev_from_ln2": dir_dev,
                  "worst_units_rel": u_rel, "worst_units_abs": u_abs,
                  "min_overfit_reduction": min(reds) if reds else None,
                  "exact_zero_gradients": {f"{t}:{g}": n for (t, g), n in sorted(zeros.items())},
                  "smallest_gradient_norm": {f"{t}:{g}": min(v) for (t, g), v in sorted(norms.items())}})
    # the table
    lines = ["# NT-326 calibration table", "",
             f"{len(runs)} configurations measured, {len(failed)} could not run.", "",
             "| check | worst value over the set | threshold | margin |", "|---|---|---|---|",
             f"| loss at init, relative error | {worst_rel:.3g} | {rel_tol:.3g} | x{rel_tol / max(worst_rel, 1e-12):.3g} |",
             f"| loss at init, absolute error | {worst_abs:.3g} | {abs_tol:.3g} | x{abs_tol / max(worst_abs, 1e-12):.3g} |",
             f"| direction BCE vs ln 2 | {dir_dev:.4f} | {thresholds['loss_at_init']['direction_ln2_band']:.2f} | "
             f"x{thresholds['loss_at_init']['direction_ln2_band'] / max(dir_dev, 1e-12):.3g} |",
             f"| units, relative change | {u_rel:.3g} | {thresholds['units']['rel_tol']:.3g} | "
             f"x{thresholds['units']['rel_tol'] / max(u_rel, 1e-12):.3g} |",
             f"| overfit reduction (K={K_STEPS}) | {min(reds) if reds else float('nan'):.4f} (smallest) | "
             f"{min_red:.2f} | x{(min(reds) / min_red) if reds and min_red else float('nan'):.3g} |", ""]
    lines += ["Group share of the whole loss's gradient norm (smallest, largest, bounds): "
              + json.dumps({g: [min(v), max(v), group_share[g]] for g, v in sorted(gshare.items())}), ""]
    lines += ["| term | group | smallest norm | floor | smallest share | largest share | share bounds |",
              "|---|---|---|---|---|---|---|"]
    for (term, grp), v in sorted(norms.items()):
        if term in pm.GRADIENT_OPTIONAL:
            continue
        fl = floor.get(term, {}).get(grp)
        sb = share.get(term, {}).get(grp)
        lines.append(f"| {term} | {grp} | {min(v):.3g} | {fl if fl is not None else 'none (exact zero seen)'} | "
                     f"{min(shares[(term, grp)]):.3g} | {max(shares[(term, grp)]):.3g} | {sb} |")
    lines += ["", "Exact zeros (term, group): " + (json.dumps(stats["exact_zero_gradients"]) or "none"), "",
              "Families: " + json.dumps({f: {"smallest": min(v), "floor": family_floor[f]} for f, v in fam.items()}),
              "", "Failed to run:", ""] + [f"- {k} {index[k][:2]}: {e[:200]}" for k, e in failed.items()]
    hinge: Dict[str, Dict[str, int]] = {}
    for r in runs.values():
        if "overfit" not in r:
            continue
        for name in pm.HINGES + ("vac_overflow_val",):
            row = r["terms"].get(name)
            if not row or not row.get("active"):
                continue
            h = hinge.setdefault(name, {"active_configs": 0, "zero_at_init": 0, "nonzero_after_overfit": 0,
                                        "zero_at_init_and_nonzero_after": 0})
            h["active_configs"] += 1
            at0 = abs(row["measured"]) <= 1e-9
            after = abs(r["overfit"]["after"].get(name, 0.0)) > 1e-9
            h["zero_at_init"] += int(at0)
            h["nonzero_after_overfit"] += int(after)
            h["zero_at_init_and_nonzero_after"] += int(at0 and after)
            h["changed_by_overfit"] = h.get("changed_by_overfit", 0) + int(
                abs(r["overfit"]["after"].get(name, 0.0) - row["measured"]) > 1e-6 * max(1.0, abs(row["measured"])))
    stats["hinges_after_overfit"] = hinge
    lines += ["", "Hinge terms (active weight) at initialisation and after the %d-step overfit:" % K_STEPS, "",
              "| term | active configs | 0 at init | non-zero after | 0 at init and non-zero after | value changed |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {h['active_configs']} | {h['zero_at_init']} | {h['nonzero_after_overfit']} | "
              f"{h['zero_at_init_and_nonzero_after']} | {h.get('changed_by_overfit', 0)} |" for n, h in hinge.items()]
    far = sorted(index[k][0] for k, r in runs.items()
                 if any(n.startswith("dir_h") and row.get("active") and abs(row["measured"] - math.log(2)) > DIRECTION_BAND
                        for n, row in r["terms"].items()))
    stats["direction_band_exceeded_by"] = far
    lines += ["", f"Configurations whose direction BCE at initialisation is more than {DIRECTION_BAND} from ln 2 "
              f"({len(far)} of {len(runs)}; a note, never a block):", ""] + [f"- {x}" for x in far]
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # the replay: every measured configuration judged against the derived thresholds. A violation here would mean a
    # healthy configuration fails: the thresholds are wrong, or the check found a real defect (reported either way)
    replay = []
    for key, r in runs.items():
        for f in pm.judge(r, thresholds, r["_cfg"]):
            replay.append({"config": index[key][:2], "kind": f.kind, "level": f.level, "field": f.field,
                           "message": f.message[:300]})
    stats["replay_violations"] = [x for x in replay if x["level"] == "violation"]
    stats["replay_notes"] = len([x for x in replay if x["level"] == "note"])
    (out / "replay.json").write_text(json.dumps(replay, indent=1), encoding="utf-8")
    (out / "thresholds_derived.json").write_text(json.dumps({"thresholds": thresholds, "stats": stats}, indent=1),
                                                 encoding="utf-8")
    print(f"{len(runs)} configurations, {len(failed)} failed to run, {len(stats['replay_violations'])} replay "
          f"violations, {stats['replay_notes']} notes")
    return {"thresholds": thresholds, "stats": stats}


def write_yaml(thresholds: Dict[str, Any], path: Path, out: Path) -> None:
    import yaml
    head = ("# Pre-registered thresholds of the training preflight's mathematics checks (NT-326, D-074).\n"
            "# Derived by scripts/calibrate_preflight.py from the healthy configurations listed in\n"
            f"# {out.as_posix()}/table.md (committed under runs/impl_logs/nt-326/calibration/), by the rules below.\n"
            "# Committed alone, before any code blocks on it (D-064). Never edited: a change is a new file (v2) named\n"
            "# in the item that needs it.\n")
    path.write_text(head + yaml.safe_dump(thresholds, sort_keys=False, width=110), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="measure at most this many configurations (smoke)")
    ap.add_argument("--derive", action="store_true")
    ap.add_argument("--write-yaml", default=None)
    ap.add_argument("--parts", nargs="*", default=None, help="re-measure only these parts (terms units gradient overfit) "
                    "into the stored measurements")
    ap.add_argument("--one", nargs=2, metavar=("CONFIG_JSON", "OUT_JSON"), help="(internal) measure one configuration")
    ap.add_argument("--steps", type=int, default=K_STEPS)
    args = ap.parse_args()
    if args.one:
        return measure_one(args.one[0], args.one[1], args.steps, args.parts)
    if not args.out:
        ap.error("--out is required")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.derive:
        res = derive(out)
        if args.write_yaml:
            write_yaml(res["thresholds"], Path(args.write_yaml), out)
        return 0
    run_all(Path(args.runs), out, args.workers, args.limit, args.parts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
