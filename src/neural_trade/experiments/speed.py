"""The paired per-fold speed ratio of two arms of one scenario (NT-324, D-018).

sec_per_step is bimodal with machine load (about 0.43 s on a quiet machine, 0.46-0.66 s under contention: qa-deep
on funnel_night_v1), so two arms trained hours apart compare times of day, not code. The runner therefore trains
the arms of each (fold, seed) next to each other (experiments.runner.run_order, ABBA), and this module pairs them:

    from neural_trade.experiments.speed import paired_speed
    out = paired_speed(store, scenario, "control", "hygiene")
    # or: neural-trade scenario speed SPEC --arms control hygiene

For every (fold, seed) that both arms trained (status done, a recorded sec_per_step), the pair's ratio is
``sec_per_step(B) / sec_per_step(A)``. A pair counts only when its two runs are **adjacent**: no other run of the
scenario started between them (run directories ordered by ``created_utc``, then name; a cap extension, NT-063,
which trains right after its own cell, is left out of that sequence). Each fold's ratio is the geometric mean of
its adjacent pairs (its seeds); the summary is the geometric mean over folds with a t interval on the log ratios
over folds (the fold is the unit, D-046). Pairs that are not adjacent, or lack a time, are listed with the reason
and left out. It reads only the run directories' light files (meta.json, result.json) and writes nothing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from neural_trade.experiments.store import RESULT_FILE, RunStore


def _read(path: Path) -> Dict[str, Any]:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _sortable(text: Any) -> Optional[str]:
    """``YYYYMMDDTHHMMSS.ffffff`` from an ISO time (``2026-12-23T06:59:01.123456+00:00``) or the store's compact
    stamp (``20261223T065901Z``), so the two sort together; None when ``text`` is neither."""
    import re

    m = re.match(r"^(\d{4})-?(\d{2})-?(\d{2})T(\d{2}):?(\d{2}):?(\d{2})(?:\.(\d{1,6}))?", str(text or ""))
    if not m:
        return None
    g = m.groups()
    return f"{g[0]}{g[1]}{g[2]}T{g[3]}{g[4]}{g[5]}.{(g[6] or '0').ljust(6, '0')}"


def _runs(store: RunStore, scenario: str) -> List[Dict[str, Any]]:
    out = []
    for d in store.run_dirs(scenario):
        meta = _read(d / "meta.json")
        eng = meta.get("engine") or {}
        result = _read(d / RESULT_FILE)
        sps = result.get("sec_per_step")
        # the cell's start to the microsecond (NT-324, engine.started_utc); older runs: created_utc (whole seconds)
        start = _sortable(eng.get("started_utc")) or _sortable(meta.get("created_utc")) or ""
        out.append({"run_id": str(meta.get("run_id") or d.name), "run_dir": d, "created_utc": start,
                    "configuration": eng.get("configuration"), "fold": eng.get("fold"), "seed": eng.get("seed"),
                    "status": result.get("status") or "incomplete",
                    "extension": bool(eng.get("cap_extension")),
                    "sec_per_step": float(sps) if isinstance(sps, (int, float)) and math.isfinite(sps) and sps > 0
                    else None})
    return out


def _t_quantile(df: int, q: float = 0.975) -> float:
    from scipy import stats

    return float(stats.t.ppf(q, df))


def paired_speed(store, scenario, arm_a: str, arm_b: str) -> Dict[str, Any]:
    """The paired sec_per_step ratio ``arm_b / arm_a`` per fold, from adjacent cells (see the module docstring).
    ``scenario``: a Scenario or its name; ``arm_a`` / ``arm_b``: configuration names."""
    store = store if isinstance(store, RunStore) else RunStore(store)
    name = scenario if isinstance(scenario, str) else scenario.name
    runs = _runs(store, name)
    seq = sorted((r for r in runs if not r["extension"]), key=lambda r: (r["created_utc"], r["run_dir"].name))
    position = {r["run_id"]: i for i, r in enumerate(seq)}
    done = {(r["configuration"], r["fold"], r["seed"]): r for r in seq if r["status"] == "done"}
    pairs: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    keys = sorted({(f, s) for (c, f, s) in done if c == arm_a} & {(f, s) for (c, f, s) in done if c == arm_b},
                  key=lambda k: (int(k[0]), int(k[1])))
    for fold, seed in keys:
        a, b = done[(arm_a, fold, seed)], done[(arm_b, fold, seed)]
        entry = {"fold": fold, "seed": seed, "run_a": a["run_id"], "run_b": b["run_id"],
                 "sec_per_step_a": a["sec_per_step"], "sec_per_step_b": b["sec_per_step"]}
        if a["sec_per_step"] is None or b["sec_per_step"] is None:
            excluded.append({**entry, "reason": "no recorded sec_per_step"})
            continue
        if abs(position[a["run_id"]] - position[b["run_id"]]) != 1:
            excluded.append({**entry, "reason": "not adjacent: another run of the scenario started between them"})
            continue
        pairs.append({**entry, "ratio": b["sec_per_step"] / a["sec_per_step"]})
    folds: List[Dict[str, Any]] = []
    for fold in sorted({p["fold"] for p in pairs}, key=int):
        logs = [math.log(p["ratio"]) for p in pairs if p["fold"] == fold]
        folds.append({"fold": fold, "n_pairs": len(logs), "ratio": math.exp(sum(logs) / len(logs))})
    summary: Dict[str, Any] = {"n_folds": len(folds), "ratio": None, "ci95": None}
    if folds:
        lf = [math.log(f["ratio"]) for f in folds]
        mean = sum(lf) / len(lf)
        summary["ratio"] = math.exp(mean)
        if len(lf) >= 2:
            sd = math.sqrt(sum((x - mean) ** 2 for x in lf) / (len(lf) - 1))
            half = _t_quantile(len(lf) - 1) * sd / math.sqrt(len(lf))
            summary["ci95"] = [math.exp(mean - half), math.exp(mean + half)]
    return {"scenario": name, "arm_a": arm_a, "arm_b": arm_b, "ratio": f"sec_per_step({arm_b}) / sec_per_step({arm_a})",
            "pairs": pairs, "folds": folds, "summary": summary, "excluded": excluded}


def speed_markdown(out: Dict[str, Any]) -> str:
    """The result of :func:`paired_speed` as a short markdown report."""
    def num(v: Optional[float]) -> str:
        return "n/a" if v is None else f"{v:.4f}"

    s = out["summary"]
    ci = s.get("ci95")
    lines = [f"# Paired speed: {out['arm_b']} / {out['arm_a']} ({out['scenario']})", "",
             f"Ratio of sec_per_step, {out['arm_b']} over {out['arm_a']}, from adjacent cells of each fold and seed "
             "(NT-324). Folds are the unit; each fold's ratio is the geometric mean over its seeds.", "",
             f"**Over {s['n_folds']} fold(s): {num(s['ratio'])}**"
             + (f", 95% t interval [{num(ci[0])}, {num(ci[1])}]" if ci else ""), "",
             "| fold | pairs | ratio |", "|---|---|---|"]
    lines += [f"| {f['fold']} | {f['n_pairs']} | {num(f['ratio'])} |" for f in out["folds"]]
    if out["excluded"]:
        lines += ["", "Left out:"] + [f"- fold {e['fold']} seed {e['seed']}: {e['reason']} ({e['run_a']}, {e['run_b']})"
                                      for e in out["excluded"]]
    return "\n".join(lines) + "\n"


__all__ = ["paired_speed", "speed_markdown"]
