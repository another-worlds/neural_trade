"""NT-426: the LR-clock gate ``min_lr_sum`` of the ``grad_share_low`` and ``grad_share_high`` detectors.

The rule is NT-421's SPEC (``runs/experiments/monitor_v6/SPEC.md`` on ``nt-421``, b9e799e8, "The gate item"): with the
param above 0, the epoch row ``h[-1]`` is judged only when its clock c_e, the sum over the earlier rows of ``lr_used`` x
``n_steps``, is at least the param; the existing checks run first; an earlier row without a finite key gives a Skip
that names the param and the key. Pinned here:

- the param absent or 0: both detectors as before. v1-v5 replayed on NT-356's 19 done cells give the values and alarms
  they gave before the change (``tests/fixtures/nt426_replay_before.json.gz``, written by this module's own replay on
  f400f53e's ``training/monitor.py`` by ``runs/impl_logs/nt-426/write_replay_fixture.py``), and that replay reproduces
  the cells' live ``alarms.jsonl``;
- the rule: the boundary to one float, the order of the checks, one "skipped" line for a missing key, an LR halving
  that moves the first judged epoch as the sum says, both detectors; on NT-356's cells, the SPEC's expected values;
- live: the epoch row the monitor evaluates in a real training carries ``lr_used`` and ``n_steps``, and the gate
  judges exactly the epochs the optimizer's own summed learning rate says.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import importlib.util
import json
import math
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from neural_trade.telemetry.alarms import AlarmLog, read_alarms
from neural_trade.training.monitor import (
    EPOCH_DETECTORS, MonitorCore, Skip, Thresholds, TrainingMonitor, load_thresholds,
)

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


# ------------------------------------------------------------------------------- the rule on synthetic rows
#: float32's 1e-3, as a stored or live ``lr_used`` reads it
LR = float(np.float32(1e-3))
STEPS = 43                     # NT-356's steps per epoch on the Binance timed layout
GATE = 0.125                   # the SPEC's gate value
SHARES = {"point": 0.30, "dir": 0.02, "crps": 0.25, "nll": 0.33, "coherence": 0.10}
WEIGHTS = {"lambda_point": 1.5, "lambda_dir": 1.0, "lambda_crps": 0.9, "lambda_nll_outer": 1.0}
V5_PARAMS = {"grad_share_low": {"group": "trunk", "core_terms": ["point", "dir", "crps", "nll"]},
             "grad_share_high": {"group": "trunk"}}
CTX = {"period_lo": 2.0, "period_hi": 60.0, "lam_lo": 0.1, "lam_hi": 20.0}


def _row(epoch: int, lr=LR, n_steps=STEPS, shares=None, **kw) -> Dict[str, Any]:
    """An epoch row as the monitor sees it: the trunk group's probe shares, the core weights, lr_used and n_steps
    (``...`` for either drops the key)."""
    r: Dict[str, Any] = {"epoch": epoch, **WEIGHTS}
    r.update({f"probe_grad_share_{t}_trunk": s for t, s in (SHARES if shares is None else shares).items()})
    if lr is not ...:
        r["lr_used"] = lr
    if n_steps is not ...:
        r["n_steps"] = n_steps
    r.update(kw)
    return r


def _params(name: str, gate=...) -> Dict[str, Any]:
    p = copy.deepcopy(V5_PARAMS[name])
    if gate is not ...:
        p["min_lr_sum"] = gate
    return p


def _results(name: str, rows, gate=...) -> list:
    """The detector's raw result at each epoch, as MonitorCore calls it on its growing history."""
    fn = EPOCH_DETECTORS[name].fn
    return [fn(rows[:i + 1], _params(name, gate), CTX) for i in range(len(rows))]


def _judged(results) -> List[int]:
    return [i for i, r in enumerate(results) if isinstance(r, tuple)]


def _clocks(rows) -> List[float]:
    """c_e for each row, summed left to right as the SPEC (and nt356_shares.py) does."""
    out, c = [], 0.0
    for r in rows:
        out.append(c)
        c += r["lr_used"] * r["n_steps"]
    return out


def _thresholds(gate=..., low=0.01, high=0.5) -> Thresholds:
    det = {"grad_share_low": {"severity": "soft", "op": "lt", "threshold": low, "params": _params("grad_share_low", gate)},
           "grad_share_high": {"severity": "soft", "op": "gt", "threshold": high,
                               "params": _params("grad_share_high", gate)}}
    return Thresholds(data={"enabled": True, "detectors": det}, sha256="nt426-test")


@pytest.mark.parametrize("name", GRAD_SHARE)
def test_the_param_absent_or_zero_is_todays_detector_whatever_the_rows_hold(name):
    """Criterion 1: absent, 0, 0.0 or null, the gate is off. The clock keys are not even read: rows without
    ``lr_used`` or ``n_steps``, and an unprobed epoch, give what they gave before."""
    rows = [_row(0), _row(1, lr=...), _row(2, n_steps=float("nan")),
            _row(3, shares={t: 0.0 for t in SHARES}), _row(4, shares={"dir": 0.001, "nll": 0.999}),
            _row(5, lr="x"), _row(6)]
    absent = _results(name, rows)
    assert _judged(absent) == [0, 1, 2, 4, 5, 6] and absent[3] is None     # epoch 3 has no probe step
    for gate in (0, 0.0, None):
        assert _results(name, rows, gate) == absent
    no_probe = [{k: v for k, v in r.items() if not k.startswith("probe_")} for r in rows]
    for gate in (..., 0, 0.125):                                       # the probe check comes first, gate or not
        assert all(r == "no probe_grad_share_* in the logs (PROBE_GRADIENTS is off)" and isinstance(r, Skip)
                   for r in _results(name, no_probe, gate))


@pytest.mark.parametrize("name", GRAD_SHARE)
def test_the_boundary_a_clock_equal_to_the_param_is_judged_and_the_next_float_below_is_not(name):
    """Criterion 2: c_e >= min_lr_sum is judged, c_e < min_lr_sum is not, to one float. Two ways: a clock equal to the
    param, then the param moved one float up; and one earlier row whose lr_used x 1 step is exactly the clock."""
    rows = [_row(e) for e in range(4)]
    c3 = _clocks(rows)[3]
    assert c3 == pytest.approx(0.129, rel=1e-6)
    for gate, judged in ((c3, [3]), (math.nextafter(c3, math.inf), []), (math.nextafter(c3, 0.0), [3])):
        assert _judged(_results(name, rows, gate)) == judged, gate
    x = 0.125
    for lr, judged in ((x, [1]), (math.nextafter(x, 0.0), [])):
        res = _results(name, [_row(0, lr=lr, n_steps=1), _row(1)], x)
        assert res[0] is None and _judged(res) == judged, lr
    # judged means today's value and text: the gate only decides whether
    open_ = _results(name, rows, c3)[3]
    assert open_ == _results(name, rows)[3]


@pytest.mark.parametrize("name", GRAD_SHARE)
def test_the_existing_checks_run_before_the_gate(name):
    """Criterion 2's order: no probe_grad_share_* gives the probe's Skip and shares summing below 0.5 give None, both
    before the clock is read (an earlier row without lr_used changes neither); only then the clock's Skip or None."""
    rows = [_row(0, lr=...), _row(1, lr=...), _row(2)]
    unprobed = _row(3, shares={t: 0.0 for t in SHARES})
    assert _results(name, rows + [unprobed], 0.05)[3] is None
    off = {k: v for k, v in _row(3).items() if not k.startswith("probe_")}
    assert _results(name, rows + [off], 0.05)[3] == "no probe_grad_share_* in the logs (PROBE_GRADIENTS is off)"
    gated = _results(name, rows + [_row(3)], 0.05)
    assert gated[0] is None                                            # the first epoch: c_0 = 0, no key read
    assert all(isinstance(r, Skip) and "min_lr_sum" in r for r in gated[1:])


def test_grad_share_low_reads_the_clock_before_its_core_terms():
    """The SPEC's order, as nt356_shares.py has it: on an epoch with no core term weighted, a missing key still gives
    the clock's Skip, and a closed gate None."""
    no_core = {k: 0.0 for k in WEIGHTS}
    rows = [_row(0, lr=...), _row(1, **no_core)]
    assert _results("grad_share_low", rows)[1] is None                       # today: no core term, no evaluation
    assert isinstance(_results("grad_share_low", rows, 0.05)[1], Skip)
    assert _results("grad_share_low", [_row(0), _row(1, **no_core)], 0.05)[1] is None


@pytest.mark.parametrize("name", GRAD_SHARE)
@pytest.mark.parametrize("key", ["lr_used", "n_steps"])
@pytest.mark.parametrize("bad", [..., None, float("nan"), float("inf"), "x"], ids=["missing", "null", "nan", "inf", "text"])
def test_an_earlier_row_without_a_finite_key_gives_one_skipped_line_naming_the_param_and_the_key(name, key, bad):
    """Criterion 2: a Skip whose text names ``min_lr_sum`` and the key; MonitorCore records it once (one "skipped"
    line), evaluates nothing after it, and the other gradient-share detector is not disturbed."""
    rows = [_row(e) for e in range(5)]
    if bad is ...:
        del rows[1][key]
    else:
        rows[1][key] = bad
    core = MonitorCore(_thresholds(gate=0.05, low=2.0, high=-1.0), dict(CTX))     # every judged epoch would fire
    for r in rows:
        core.observe_epoch(r)
    lines = [a for a in core.log.alarms if a.detector == name]
    assert len(lines) == 1 and lines[0].severity == "skipped" and lines[0].epoch == 3, lines
    assert lines[0].detail.startswith("min_lr_sum needs the LR clock")
    assert lines[0].detail.endswith(f"epoch row 1 (0-based) has no finite {key}")
    assert name not in core.values
    # until the bad row is an EARLIER row, the clock does not read it: epoch 1's c_1 = 0.043 < 0.05 gives None
    assert _results(name, rows[:2], 0.05) == [None, None]


@pytest.mark.parametrize("name", GRAD_SHARE)
def test_both_keys_missing_are_both_named(name):
    rows = [_row(0, lr=..., n_steps=...), _row(1)]
    assert _results(name, rows, 0.05)[1].endswith("epoch row 0 (0-based) has no finite lr_used and n_steps")


@pytest.mark.parametrize("name", GRAD_SHARE)
def test_an_lr_halving_moves_the_first_judged_epoch_as_the_sum_says(name):
    """Criterion 3: ReduceLROnPlateau halves the rate at the end of epoch 1, so epoch 2 on trains at 5e-4. The clock
    then reaches 0.125 one epoch later: c_3 = 0.1075, c_4 = 0.129, so the first judged epoch moves from 3 to 4. A
    halving at the end of epoch 4 (NT-356's cells halve at 5 or 6) moves nothing: the gate is open by then."""
    plain = [_row(e) for e in range(8)]
    early = [_row(e, lr=LR if e < 2 else LR / 2) for e in range(8)]
    late = [_row(e, lr=LR if e < 5 else LR / 2) for e in range(8)]
    for rows, first in ((plain, 3), (early, 4), (late, 3)):
        want = [e for e, c in enumerate(_clocks(rows)) if c >= GATE]
        assert want[0] == first and _judged(_results(name, rows, GATE)) == want
    c = _clocks(early)
    assert c[3] == pytest.approx(0.1075, rel=1e-6) and c[4] == pytest.approx(0.129, rel=1e-6)


@pytest.mark.parametrize("name", GRAD_SHARE)
@pytest.mark.parametrize("lr, first", [(1e-3, 3), (5e-4, 6), (2.5e-4, 12)])
def test_where_the_gate_opens_at_43_steps_per_epoch(name, lr, first):
    """The SPEC's "Where the gate opens": at 0.125 and 43 steps per epoch, epoch index 3 at LR 1e-3, 6 at 5e-4 and
    12 at 2.5e-4 (each at a clock of 0.129)."""
    lr32 = float(np.float32(lr))
    rows = [_row(e, lr=lr32) for e in range(first + 2)]
    assert _judged(_results(name, rows, GATE)) == [first, first + 1]
    assert _clocks(rows)[first] == pytest.approx(0.129, rel=1e-6)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), True, "a", [0.125]])
def test_a_malformed_gate_raises_where_it_is_read(bad):
    """A thresholds file is frozen: a gate that is not a finite number >= 0 is a defect, so it raises when an epoch
    reaches the gate (after the existing checks), naming the param. A numeric text is read as its number."""
    rows = [_row(0), _row(1)]
    for name in GRAD_SHARE:
        with pytest.raises(ValueError, match="min_lr_sum"):
            _results(name, rows, bad)
        assert _results(name, [_row(0, shares={t: 0.0 for t in SHARES})], bad) == [None]   # never reached
    assert _results("grad_share_high", rows, "0.125") == _results("grad_share_high", rows, 0.125)


# ------------------------------------------------------------------------------- the SPEC's numbers on NT-356's cells
#: NT-356's 15 healthy probe-on cells, the SPEC's calibration set: scenario -> grid
CAL_GRIDS = {"monitor_v5_cal_b": "B", "monitor_v5_cal_a": "A", "monitor_v5_ho_h1": "H1", "monitor_v5_ho_h2": "H2"}


def test_the_gate_on_nt356s_cells_gives_the_specs_expected_values():
    """The SPEC's "Expected values" (computed there by nt356_shares.py, the JSON code), here from the monitor's own
    detectors with v5's params and min_lr_sum 0.125, on the stored rows of NT-356's 15 healthy probe-on cells: every
    cell is first judged at epoch index 3; 4-5 judged epochs per cell; grad_share_low's worst 0.04978 (A:-10, index 3,
    dir), second 0.05005 (H1:-10), median 0.0802, least extreme 0.1272 (A:-3, index 5, crps); grad_share_high's worst
    0.4738 (A:-8, index 6, dir), second 0.4265 (B:-2), median 0.3665, least extreme 0.2998 (H2:-8). So R_W gives the
    bounds 0.01 and 0.5, both binding. Values to the decimals nt356_shares.txt prints (5 for the two lowest, else 4)."""
    th5 = load_thresholds(REPLAY_FILES["v5"])
    cells = [c for c in nt356_cells() if c.parent.name in CAL_GRIDS]
    assert len(cells) == 15
    stats: Dict[str, Dict[str, tuple]] = {n: {} for n in GRAD_SHARE}
    for c in cells:
        window = f"{CAL_GRIDS[c.parent.name]}:{c.name.split('__f')[1].split('__')[0]}"
        rows = _jsonl(c / "metrics.jsonl")
        judged = {}
        for n in GRAD_SHARE:
            params = {**(th5.spec(n).get("params") or {}), "min_lr_sum": GATE}
            res = [EPOCH_DETECTORS[n].fn(rows[:i + 1], params, {}) for i in range(len(rows))]
            judged[n] = [(r[0], i, r[1].split("'")[1]) for i, r in enumerate(res) if isinstance(r, tuple)]
            assert not any(isinstance(r, Skip) for r in res)
            stats[n][window] = (min if n == "grad_share_low" else max)(judged[n])
        assert [i for _, i, _ in judged["grad_share_low"]] == [i for _, i, _ in judged["grad_share_high"]]
        assert judged["grad_share_low"][0][1] == 3 and 4 <= len(judged["grad_share_low"]) <= 5, window

    def near(x, want, decimals=4):           # as printed: rounded to `decimals` places
        return abs(x - want) <= 0.5 * 10 ** -decimals + 1e-12

    low = sorted((v, w) for w, v in stats["grad_share_low"].items())
    high = sorted(((v, w) for w, v in stats["grad_share_high"].items()), reverse=True)
    assert near(low[0][0][0], 0.04978, 5) and low[0][1] == "A:-10" and low[0][0][1:] == (3, "dir")
    assert near(low[1][0][0], 0.05005, 5) and low[1][1] == "H1:-10"
    assert near(statistics.median(v[0] for v, _ in low), 0.0802)
    assert near(low[-1][0][0], 0.1272) and low[-1][1] == "A:-3" and low[-1][0][1:] == (5, "crps")
    assert near(high[0][0][0], 0.4738) and high[0][1] == "A:-8" and high[0][0][1:] == (6, "dir")
    assert near(high[1][0][0], 0.4265) and high[1][1] == "B:-2"
    assert near(statistics.median(v[0] for v, _ in high), 0.3665)
    assert near(high[-1][0][0], 0.2998) and high[-1][1] == "H2:-8"
    assert min(low[0][0][0], 0.01) == 0.01 and max(high[0][0][0], 0.5) == 0.5          # R_W: both bounds bind


# ------------------------------------------------------------------------------- live: a real tiny training
class _LrRecorder(__import__("tensorflow").keras.callbacks.Callback):
    """Beside the monitor and independent of it: the main optimizer's learning rate at every training batch, so the
    test knows the summed rate the optimizer applied. At train begin, before any epoch, it sets each detector's gate to
    ``k`` epochs' worth of the starting rate (``ks[i]`` for ``gates[i]``), from the steps per epoch Keras reports; at
    the end of epoch ``halve_after`` it halves the rate, as ReduceLROnPlateau does."""

    def __init__(self, gates, ks, halve_after: int):
        super().__init__()
        self.gates, self.ks, self.halve_after = gates, ks, halve_after
        self.lr: List[List[float]] = []
        self.steps = None

    def _rate(self) -> float:
        import tensorflow as tf

        return float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))

    def on_train_begin(self, logs=None):
        self.steps = int(self.params["steps"])
        for p, k in zip(self.gates, self.ks):
            p["min_lr_sum"] = k * self.steps * self._rate()

    def on_epoch_begin(self, epoch, logs=None):
        self.lr.append([])

    def on_train_batch_begin(self, batch, logs=None):
        self.lr[-1].append(self._rate())

    def on_epoch_end(self, epoch, logs=None):
        if epoch == self.halve_after:
            import tensorflow as tf

            tf.keras.backend.set_value(self.model.optimizer.learning_rate, self._rate() / 2)


def test_the_live_row_carries_lr_used_and_n_steps_and_the_gate_judges_what_the_optimizers_clock_says(
        tiny_close_only_config, tmp_path, synthetic_bars, monkeypatch, run_eagerly):
    """Criterion 3, live: in a real training through ``train_and_evaluate`` (the trainer's LearningRateInEffect first,
    the monitor last) every epoch row the monitor evaluates carries ``lr_used``, the rate the optimizer applied at each
    of the epoch's batches, and ``n_steps``, their count (2 here: 42 training windows at batch 32).

    The rate is halved at the end of epoch 0, so the clock at epoch 2 is 1.5 epochs' worth of the starting rate, where
    a constant rate would give 2.0. The two detectors' gates bracket it: grad_share_low's at 1.4 (it fires at epoch 2,
    the one epoch whose clock reaches it), grad_share_high's at 1.6 (it never fires; at a constant rate it would have
    fired at epoch 2). Both thresholds fire on any value, and epoch 2 is probed (PROBE_EVERY 6: the probe runs when
    the optimizer's iteration count after a step is a multiple of 6, here after the last step of epoch 2; each probe
    costs seconds when eager, so epochs 0 and 1 have none and their zero shares give None before the gate is read).
    At epoch 2 the gate alone decides: what the recorder's own sum over the optimizer's rates says."""
    import neural_trade.training.trainer as trainer_mod
    from neural_trade.experiments.run_context import RunContext

    th = _thresholds(gate=None, low=2.0, high=-1.0)
    gates = [th.data["detectors"][n]["params"] for n in GRAD_SHARE]
    ks = {"grad_share_low": 1.4, "grad_share_high": 1.6}
    holder: list = []

    def build(cfg, run_dir=None, *, val_x=None, val_y=None, run_id=None, thresholds_path=None):
        holder.append(TrainingMonitor(run_dir, thresholds=th, run_id=run_id))
        return holder[-1]

    monkeypatch.setattr(trainer_mod, "build_monitor", build)
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    cfg = tiny_close_only_config
    cfg.CSV_PATH = str(csv)
    cfg.MAX_SEQUENCE_COUNT, cfg.BATCH_SIZE = 400, 32     # 42 training windows: 2 steps per epoch
    cfg.EARLY = cfg.PATIENCE = 50
    cfg.CALLBACKS = ["early_stopping", "model_checkpoint"]
    cfg.PROBE_GRADIENTS, cfg.PROBE_EVERY = True, 6
    rec = _LrRecorder(gates, [ks[n] for n in GRAD_SHARE], halve_after=0)
    ctx = RunContext.create(cfg, root=tmp_path / "runs")
    trainer_mod.train_and_evaluate(config=ctx.config, run_context=ctx, epochs=3, force=True, calibrate=False,
                                   fit_calibration=False, extra_callbacks=[rec])
    core = holder[0].core
    rows = core.history
    assert len(rows) == len(rec.lr) == 3 and rec.steps == 2, (len(rows), rec.steps)
    lr0 = rec.lr[0][0]
    for e, (row, rates) in enumerate(zip(rows, rec.lr)):
        assert row["n_steps"] == len(rates) == rec.steps, e
        assert set(rates) == {row["lr_used"]}, e                         # one rate per epoch, the one lr_used names
        assert row["lr_used"] == (lr0 if e < 1 else lr0 / 2), e
    clock = [sum(sum(r) for r in rec.lr[:e]) for e in range(3)]          # the optimizer's own summed rate
    assert clock == [0.0, 2 * lr0, 3 * lr0]                              # 0, 1.0 and 1.5 epochs' worth
    probed = [e for e, r in enumerate(rows) if sum(v for k, v in r.items() if k.startswith("probe_grad_share_")
                                                   and k.endswith("_trunk")) >= 0.5]
    assert probed == [2]                                                 # epochs 0-1: no probe step, all shares 0
    for n, p in zip(GRAD_SHARE, gates):
        assert p["min_lr_sum"] == ks[n] * rec.steps * lr0
        want = [e for e in probed if clock[e] >= p["min_lr_sum"]]
        constant = [e for e in probed if e * rec.steps * lr0 >= p["min_lr_sum"]]   # had the rate stayed lr0
        assert (want, constant) == ({"grad_share_low": [2], "grad_share_high": []}[n], [2]), n
        fired = [a.epoch - 1 for a in core.log.alarms if a.detector == n]   # an alarm's epoch is 1-based
        assert fired == want and len(core.values.get(n, [])) == len(want), (n, fired)
        assert not [a for a in core.log.alarms if a.detector == n and a.severity == "skipped"]
