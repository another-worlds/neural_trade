"""NT-426: the LR-clock gate ``min_lr_sum`` of the ``grad_share_low`` and ``grad_share_high`` detectors.

The rule is NT-421's SPEC (``runs/experiments/monitor_v6/SPEC.md`` on ``nt-421``, b9e799e8, "The gate item"). Pinned
here: with the param absent, v1-v5 replayed on NT-356's 19 done cells give the values and alarms they gave before the
change (``tests/fixtures/nt426_replay_before.json.gz``, written by this module's own replay on f400f53e's
``training/monitor.py``, by ``runs/impl_logs/nt-426/write_replay_fixture.py``), and the replay itself reproduces the
cells' live ``alarms.jsonl``.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from neural_trade.telemetry.alarms import AlarmLog, read_alarms
from neural_trade.training.monitor import EPOCH_DETECTORS, MonitorCore, Skip, Thresholds, load_thresholds

REPO = Path(__file__).resolve().parents[1]
SCENARIOS = REPO / "runs" / "scenarios"
#: NT-356's cell table: one row per launched cell, its scenario, its directory and its status
CELLS_TSV = REPO / "runs" / "experiments" / "monitor_v5" / "cells_wall.tsv"
FIXTURE = REPO / "tests" / "fixtures" / "nt426_replay_before.json.gz"
GRAD_SHARE = ("grad_share_low", "grad_share_high")
#: the frozen thresholds files replayed: v1-v3 by version, v4 and v5 by path (frozen files, not registered versions)
REPLAY_FILES = {"v1": "v1", "v2": "v2", "v3": "v3",
                "v4": "configs/monitor_thresholds_v4.yaml", "v5": "configs/monitor_thresholds_v5.yaml"}
#: a float replayed elsewhere (another libm) may differ in its last bits; nothing else may differ
REL_TOL = 1e-12


# ------------------------------------------------------------------------------- the replay of NT-356's cells
def _calibrate_monitor():
    """scripts/calibrate_monitor.py as a module: ``run_context`` gives a stored run's bounds and layout as the live
    callback finds them."""
    spec = importlib.util.spec_from_file_location("calibrate_monitor", REPO / "scripts" / "calibrate_monitor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def nt356_cells() -> List[Path]:
    """NT-356's done cells, in the order they ran (``cells_wall.tsv``, status ``done``): 19."""
    lines = CELLS_TSV.read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    rows = [dict(zip(head, ln.split("\t"))) for ln in lines[1:] if ln.strip()]
    return [SCENARIOS / r["scenario"] / r["cell_dir"] for r in rows if r.get("status") == "done"]


def cell_name(cell: Path) -> str:
    return f"{cell.parent.name}/{cell.name}"


def canon(x):
    """JSON-ready: a Skip as {"skip": text}, a tuple as a list, a non-finite float as its text."""
    if isinstance(x, Skip):
        return {"skip": str(x)}
    if isinstance(x, float):
        return x if math.isfinite(x) else repr(x)
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in x.items()}
    return x


def replay_cell(cell: Path, th: Thresholds, cm=None, log: AlarmLog = None) -> Dict[str, Any]:
    """One stored cell through ``MonitorCore`` as its live callback fed it: per epoch, the step windows of
    ``steps.jsonl`` (``observe_window_loss``), then the epoch row of ``metrics.jsonl`` with that epoch's output-probe
    statistics from ``probe.jsonl``, the core's step set to the optimizer steps so far (``TrainingMonitor``'s
    ``on_epoch_end``). Mode ``soft``, as NT-356's cells ran, so a hard alarm is recorded and the replay goes on. Besides
    the core's state: each gradient-share detector's raw result at every epoch."""
    cm = cm or _calibrate_monitor()
    rows = _jsonl(cell / "metrics.jsonl")
    stats = {int(r["epoch"]): dict(r.get("stats") or {}) for r in _jsonl(cell / "probe.jsonl")}
    windows: Dict[int, list] = {}
    if th.every_steps == 10:                  # steps.jsonl holds the windows of every_steps 10, the cells' cadence
        for w in _jsonl(cell / "steps.jsonl"):
            windows.setdefault(int(w["epoch"]), []).append(w)
    ctx = cm.run_context(cell, thresholds=th)
    core = MonitorCore(th, ctx, log=log, mode="soft")
    per_epoch: Dict[str, list] = {n: [] for n in GRAD_SHARE}
    step = 0
    for row in rows:
        e = int(row["epoch"])
        for w in windows.get(e, []):
            loss = w.get("loss")
            core.observe_window_loss(int(w["step"]), float("nan") if loss is None else float(loss))
        step += int(row.get("n_steps") or 0)
        core.step = step
        core.observe_epoch({**row, **stats.get(e, {})})
        for n in GRAD_SHARE:
            params = th.spec(n, layout=core.layout).get("params") or {}
            per_epoch[n].append(canon(EPOCH_DETECTORS[n].fn(core.history, params, core.ctx)))
    return canon({"layout": core.layout, "epochs": len(rows), "values": core.values, "step_values": core.step_values,
                  "fired": core.fired, "grad_share_per_epoch": per_epoch,
                  "alarms": [{k: v for k, v in asdict(a).items() if k != "time"} for a in core.log.alarms]})


def replay_all() -> Dict[str, Any]:
    """v1-v5 on each of NT-356's 19 done cells, with the inputs' checksums (LF-normalised bytes)."""
    cm = _calibrate_monitor()
    cells = nt356_cells()
    files = {v: load_thresholds(spec) for v, spec in REPLAY_FILES.items()}
    out: Dict[str, Any] = {
        "files": {v: {"spec": REPLAY_FILES[v], "sha256": th.sha256} for v, th in files.items()},
        "inputs": {cell_name(c): {f: _sha256_lf(c / f) for f in ("config.yaml", "metrics.jsonl", "probe.jsonl",
                                                                  "steps.jsonl")} for c in cells},
        "replays": {}}
    for c in cells:
        for v, th in files.items():
            out["replays"][f"{cell_name(c)}|{v}"] = replay_cell(c, th, cm)
    return out


def differences(a, b, path: str = "") -> List[str]:
    """Where ``b`` differs from ``a``: floats beyond REL_TOL, anything else at all."""
    if isinstance(a, float) and isinstance(b, float):
        return [] if math.isclose(a, b, rel_tol=REL_TOL, abs_tol=0.0) else [f"{path}: {a!r} -> {b!r}"]
    if type(a) is not type(b):
        return [f"{path}: {a!r} -> {b!r}"]
    if isinstance(a, dict):
        out = [f"{path}/{k}: only {'before' if k in a else 'after'}" for k in sorted(set(a) ^ set(b))]
        for k in sorted(set(a) & set(b)):
            out += differences(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: {len(a)} items -> {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += differences(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [f"{path}: {a!r} -> {b!r}"]


def read_fixture() -> Dict[str, Any]:
    return json.loads(gzip.decompress(FIXTURE.read_bytes()).decode("utf-8"))


def write_fixture(path: Path = FIXTURE) -> str:
    """Write :func:`replay_all`'s output (sorted keys, gzip without a timestamp); returns the sha256 of the JSON."""
    raw = json.dumps(replay_all(), sort_keys=True, allow_nan=False).encode("utf-8")
    path.write_bytes(gzip.compress(raw, mtime=0))
    return hashlib.sha256(raw).hexdigest()


def test_nt356_has_19_done_cells_with_their_light_files():
    cells = nt356_cells()
    assert len(cells) == 19
    for c in cells:
        for f in ("config.yaml", "metrics.jsonl", "probe.jsonl", "steps.jsonl", "monitor.json"):
            assert (c / f).is_file(), c / f


def test_v1_to_v5_replayed_on_nt356s_cells_give_the_values_and_alarms_recorded_before_the_gate():
    """Criterion 3: no file v1-v5 sets ``min_lr_sum``, so every detector's values, the step detectors' values, every
    alarm (skipped lines included) and each gradient-share detector's result at every epoch equal the fixture's,
    which this replay wrote on f400f53e's monitor (before NT-426)."""
    want = read_fixture()
    for v, spec in REPLAY_FILES.items():
        th = load_thresholds(spec)
        assert th.sha256 == want["files"][v]["sha256"], f"{v} is not the file the fixture replayed"
        for n in GRAD_SHARE:
            assert "min_lr_sum" not in (th.spec(n).get("params") or {}), f"{v} sets min_lr_sum on {n}"
    cells = nt356_cells()
    assert sorted(cell_name(c) for c in cells) == sorted(want["inputs"])
    for c in cells:
        got = {f: _sha256_lf(c / f) for f in want["inputs"][cell_name(c)]}
        assert got == want["inputs"][cell_name(c)], f"{cell_name(c)}: the stored cell's files changed"
    now = replay_all()
    assert sorted(now["replays"]) == sorted(want["replays"]) and len(now["replays"]) == 19 * len(REPLAY_FILES)
    diff = differences(want["replays"], now["replays"])
    assert not diff, "\n".join(diff[:40])
    # the replay is not empty: the probe-on cells evaluate both detectors, and v5's layout values fire on the injected
    # dead dir term (dir_x0001) and the dominating nll (nll_x1000)
    n_eval = sum(len(r["values"].get(n, [])) for r in now["replays"].values() for n in GRAD_SHARE)
    assert n_eval > 19 * len(REPLAY_FILES)
    fired_v5 = {k.split("|")[0].split("/")[0] + ":" + d for k, r in now["replays"].items() if k.endswith("|v5")
                for d in r["fired"] if d in GRAD_SHARE}
    assert {"monitor_v5_inject:grad_share_low", "monitor_v5_inject:grad_share_high"} <= fired_v5


def test_the_replay_reproduces_each_cells_live_alarms_file(tmp_path):
    """The replay is the live callback's: v2 (the file NT-356's cells ran with, mode soft) replayed into a fresh
    alarms.jsonl writes every cell's stored lines, every field but the time (15 cells wrote none)."""
    cm = _calibrate_monitor()
    th = load_thresholds("v2")
    n_lines = 0
    for c in nt356_cells():
        meta = json.loads((c / "monitor.json").read_text(encoding="utf-8"))
        assert (meta["thresholds"], meta["mode"], meta["every_steps"]) == ("v2", "soft", 10)
        out = tmp_path / c.name
        replay_cell(c, th, cm, log=AlarmLog(out))
        got = [{k: v for k, v in r.items() if k != "time"} for r in read_alarms(out)]
        want = [{k: v for k, v in r.items() if k != "time"} for r in read_alarms(c)]
        diff = differences(want, got)
        assert not diff, cell_name(c) + "\n" + "\n".join(diff[:20])
        n_lines += len(want)
    assert n_lines > 0
