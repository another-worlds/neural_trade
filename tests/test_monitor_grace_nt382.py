"""NT-382: the overfitting detectors may leave out the early-stopping patience epochs (``grace_epochs``).

``gap_growth`` and ``val_far_below_baseline`` fired in the patience epochs of healthy runs, whose weights are never
served (NT-370, D-083). With the param ``grace_epochs`` in a thresholds file, a run's judged epochs are every epoch up
to the epoch it serves (the best ``val_loss`` epoch today, D-011; ``monitor.served_epoch_rule``), none of the next
``grace_epochs``, and every later epoch (they exist only when early stopping waits longer, as in NT-357's overfit).
Live, an epoch is judged when it is known to be one of these: at once when it is the best so far or more than
``grace_epochs`` after the best so far, else when a later epoch becomes the best. Pinned here:

- the param absent (v1-v6): every detector as before. v1-v6 replayed on the development cells of the monitor studies
  (NT-333, NT-370, NT-356, NT-421, NT-357) give the values and alarms they gave on the code before NT-382
  (``tests/fixtures/nt382_replay_before.json.gz``, written by this module's own replay on 68bfe934's ``training/``
  and ``scripts/calibrate_monitor.py`` by ``runs/impl_logs/nt-382/write_replay_fixture.py``);
- the rule on synthetic rows: the judged set, the delayed judgement, ties, non-finite values, a run without a
  restoring stopper, a missing served metric, ``grace_epochs`` 0, malformed values;
- where the served epoch's rule comes from (one place), and that the live callback and the replay put it in the
  context.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from neural_trade.telemetry.alarms import AlarmLog
from neural_trade.training.monitor import EPOCH_DETECTORS, MonitorCore, Skip, Thresholds, load_thresholds

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
FIXTURE = REPO / "tests" / "fixtures" / "nt382_replay_before.json.gz"
GRACE = ("gap_growth", "val_far_below_baseline")
#: the frozen files replayed: v1-v3 by version, v4-v6 by path (frozen files, not registered versions)
REPLAY_FILES = {"v1": "v1", "v2": "v2", "v3": "v3", "v4": "configs/monitor_thresholds_v4.yaml",
                "v5": "configs/monitor_thresholds_v5.yaml", "v6": "configs/monitor_thresholds_v6.yaml"}
INPUTS = ("config.yaml", "metrics.jsonl", "probe.jsonl", "steps.jsonl")
#: a float replayed elsewhere (another libm) may differ in its last bits; nothing else may differ
REL_TOL = 1e-12


# ------------------------------------------------------------------------------- the development cells
def development_cells(runs: Path = RUNS) -> List[Path]:
    """The stored cells whose detector values the monitor studies already read (development data for NT-382), with
    their light files in git: NT-333's 18 (``monitor_v2_noprobe``) and funnel_night_v1's 24 hygiene cells (v4's 42
    calibration cells, NT-370), NT-370's held-out cells (``monitor_oos_v1_*``), NT-356's (``monitor_v5_*``),
    NT-421's (``monitor_v6_*``) and NT-357's full-block overfit run. Sorted by their path under ``runs``."""
    pats = ["scenarios/monitor_v2_noprobe/*", "scenarios/funnel_night_v1_screen/*-hygiene__f-*",
            "scenarios/funnel_night_v1_confirm/*-hygiene__f-*", "scenarios/monitor_oos_v1_*/*",
            "scenarios/monitor_v5_*/*", "scenarios/monitor_v6_*/*", "experiments/nt357_full_overfit/runs/*"]
    out = {d for p in pats for d in runs.glob(p)
           if (d / "metrics.jsonl").is_file() and (d / "config.yaml").is_file()}
    return sorted(out, key=lambda d: d.relative_to(runs).as_posix())


def cell_name(cell: Path, runs: Path = RUNS) -> str:
    return cell.relative_to(runs).as_posix()


def _calibrate_monitor(path: Optional[Path] = None):
    """scripts/calibrate_monitor.py as a module (``run_context``: a stored run's bounds, layout and served rule)."""
    spec = importlib.util.spec_from_file_location("calibrate_monitor_nt382",
                                                  path or REPO / "scripts" / "calibrate_monitor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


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
    """One stored cell through ``MonitorCore`` as its live callback fed it (NT-426's replay): per epoch, the step
    windows of ``steps.jsonl``, then the epoch row of ``metrics.jsonl`` with that epoch's ``probe.jsonl`` statistics,
    the core's step set to the optimizer steps so far. Mode ``soft``: every alarm is recorded and the replay goes on."""
    cm = cm or _calibrate_monitor()
    rows = _jsonl(cell / "metrics.jsonl")
    stats = {int(r["epoch"]): dict(r.get("stats") or {}) for r in _jsonl(cell / "probe.jsonl")}
    windows: Dict[int, list] = {}
    if th.every_steps == 10:                  # steps.jsonl holds the windows of every_steps 10, the cells' cadence
        for w in _jsonl(cell / "steps.jsonl"):
            windows.setdefault(int(w["epoch"]), []).append(w)
    core = MonitorCore(th, cm.run_context(cell, thresholds=th), log=log, mode="soft")
    step = 0
    for row in rows:
        e = int(row["epoch"])
        for w in windows.get(e, []):
            loss = w.get("loss")
            core.observe_window_loss(int(w["step"]), float("nan") if loss is None else float(loss))
        step += int(row.get("n_steps") or 0)
        core.step = step
        core.observe_epoch({**row, **stats.get(e, {})})
    return canon({"layout": core.layout, "epochs": len(rows), "values": core.values, "fired": core.fired,
                  "alarms": [{k: v for k, v in asdict(a).items() if k != "time"} for a in core.log.alarms]})


def replay_all(cm=None, runs: Path = RUNS) -> Dict[str, Any]:
    """v1-v6 on every development cell, with the inputs' checksums (LF-normalised bytes)."""
    cm = cm or _calibrate_monitor()
    cells = development_cells(runs)
    files = {v: load_thresholds(spec) for v, spec in REPLAY_FILES.items()}
    out: Dict[str, Any] = {
        "files": {v: {"spec": REPLAY_FILES[v], "sha256": th.sha256} for v, th in files.items()},
        "inputs": {cell_name(c, runs): {f: _sha256_lf(c / f) for f in INPUTS if (c / f).is_file()} for c in cells},
        "replays": {}}
    for c in cells:
        for v, th in files.items():
            out["replays"][f"{cell_name(c, runs)}|{v}"] = replay_cell(c, th, cm)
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


def write_fixture(path: Path = FIXTURE, cm=None, runs: Path = RUNS) -> str:
    """Write :func:`replay_all`'s output (sorted keys, gzip without a timestamp); returns the sha256 of the JSON."""
    raw = json.dumps(replay_all(cm, runs), sort_keys=True, allow_nan=False).encode("utf-8")
    path.write_bytes(gzip.compress(raw, mtime=0))
    return hashlib.sha256(raw).hexdigest()


# ------------------------------------------------------------------------------- v1-v6: today's behaviour exactly
#: one cell of each study, for the fast suite (the slow test replays all of them)
SAMPLE = ("scenarios/monitor_v2_noprobe/20261203T153645Z-31e4106a-f4bc6c8b-noprobe__f-10__s0-97af37",
          "scenarios/funnel_night_v1_confirm/20261201T200823Z-006d0d20-3884bc80-hygiene__f-10__s0-ea9dd3",
          "experiments/nt357_full_overfit/runs/20261203T232547Z-62c32ca7-c309b1e6-full40r")


def test_no_frozen_file_sets_grace_epochs():
    for v, spec in REPLAY_FILES.items():
        th = load_thresholds(spec)
        for name in EPOCH_DETECTORS:
            assert "grace_epochs" not in (th.spec(name).get("params") or {}), f"{v} sets grace_epochs on {name}"


def _check_against_fixture(names: Optional[List[str]] = None):
    want = read_fixture()
    for v, spec in REPLAY_FILES.items():
        assert load_thresholds(spec).sha256 == want["files"][v]["sha256"], f"{v} is not the file the fixture replayed"
    cells = development_cells()
    assert sorted(cell_name(c) for c in cells) == sorted(want["inputs"]), "the development cells changed"
    if names is not None:
        cells = [c for c in cells if cell_name(c) in names]
        assert len(cells) == len(names)
    cm = _calibrate_monitor()
    files = {v: load_thresholds(spec) for v, spec in REPLAY_FILES.items()}
    n = 0
    for c in cells:
        name = cell_name(c)
        got = {f: _sha256_lf(c / f) for f in want["inputs"][name]}
        assert got == want["inputs"][name], f"{name}: the stored cell's files changed"
        for v, th in files.items():
            diff = differences(want["replays"][f"{name}|{v}"], replay_cell(c, th, cm))
            assert not diff, f"{name} under {v}:\n" + "\n".join(diff[:30])
            n += 1
    return want, n


def test_v1_to_v6_replay_as_before_on_a_sample_of_cells():
    """Criterion 1's equality, on one cell per study (the slow test below replays all 102)."""
    want, n = _check_against_fixture(list(SAMPLE))
    assert n == len(SAMPLE) * len(REPLAY_FILES)


@pytest.mark.slow
def test_v1_to_v6_replay_as_before_on_every_development_cell():
    """Criterion 1 (the lead's amendment): with ``grace_epochs`` absent, v1-v6 give, on every development cell, every
    epoch detector's value at every epoch, the step detectors' values, the layout, the worst severity per detector and
    every alarm line (skipped lines included, all fields but the time) that the code before NT-382 gave."""
    want, n = _check_against_fixture()
    assert n == len(want["replays"]) == 102 * len(REPLAY_FILES)
    fired = sum(1 for r in want["replays"].values() if set(r["fired"]) & set(GRACE))
    assert fired > 0, "the fixture must hold alarms of the two detectors, or the equality proves little"


# ------------------------------------------------------------------------------- the rule on synthetic rows
from neural_trade.training import monitor as mon  # noqa: E402
from neural_trade.training.monitor import DEFAULT_SERVED, judged_epochs, served_epoch_rule  # noqa: E402

ENT = mon._entropy(0.5)


def _rows(val_loss, far=None, *, loss=None, extra=None):
    """Epoch rows: ``val_loss`` per epoch (None drops the key); ``far`` the per-epoch excess of the validation
    direction BCE over the base rate's (``val_far_below_baseline``'s statistic, one horizon at rate 0.5); ``loss`` the
    training loss (``gap_growth`` reads ``(val_loss - loss) / loss``)."""
    rows = []
    for i, vl in enumerate(val_loss):
        r: Dict[str, Any] = {"epoch": i, "n_steps": 40}
        if vl is not None:
            r["val_loss"] = vl
        r["loss"] = 1.0 if loss is None else loss[i]
        f = 0.1 * i if far is None else far[i]
        r.update({"val_dir_loss_h0": ENT + f, "val_true_up_rate_h0": 0.5})
        r.update((extra or {}).get(i, {}))
        rows.append(r)
    return rows


def _ref_best(vals, mode="min"):
    """The first strict optimum among the finite values, per prefix (1-based), as Keras's EarlyStopping keeps it."""
    out, best, at = [], None, None
    for i, v in enumerate(vals):
        if v is not None and math.isfinite(v) and (best is None or (v < best if mode == "min" else v > best)):
            best, at = v, i + 1
        out.append(at)
    return out


def _ref_judged(vals, grace, mode="min"):
    """The retrospective rule over a whole run: every epoch up to the served one B, none of the next ``grace``, every
    later one."""
    b = _ref_best(vals, mode)[-1] or 0
    return {j for j in range(1, len(vals) + 1) if j <= b or j > b + grace}


def _seq(seed, n):
    rng = __import__("random").Random(seed)
    v, out = 5.0, []
    for _ in range(n):
        v += rng.choice([-0.4, -0.2, -0.1, 0.05, 0.1, 0.3])
        out.append(round(v, 2))
    return out


def test_absent_or_null_grace_is_todays_function():
    rows = _rows(_seq(1, 15), loss=[1.0 - 0.03 * i for i in range(15)])
    for ctx in ({}, {"served": DEFAULT_SERVED}, {"served": None}):
        for params in ({}, {"grace_epochs": None}, {"epochs": 3, "grace_epochs": None}):
            for j in range(1, len(rows) + 1):
                assert mon._gap_growth(rows[:j], params, ctx) == mon._gap_growth_at(rows[:j], params, ctx)
                assert mon._val_far_below_baseline(rows[:j], params, ctx) == mon._val_far_at(rows[:j], params, ctx)


def test_grace_zero_judges_every_epoch_with_todays_values():
    rows = _rows(_seq(2, 14), loss=[1.0 - 0.02 * i for i in range(14)])
    for fn, at in ((mon._gap_growth, mon._gap_growth_at), (mon._val_far_below_baseline, mon._val_far_at)):
        for j in range(1, len(rows) + 1):
            today, judged = at(rows[:j], {}, {}), fn(rows[:j], {"grace_epochs": 0}, {})
            assert (today is None) == (judged is None), j
            if today is not None:
                assert judged[0] == today[0] and judged[1].startswith(today[1] + " [judged: "), j


@pytest.mark.parametrize("grace", [0, 1, 2, 6])
@pytest.mark.parametrize("seed", range(12))
def test_the_judged_epochs_are_the_served_one_and_before_and_the_late_ones(seed, grace):
    vals = _seq(seed, 20)
    rows = _rows(vals)
    final = judged_epochs(rows, grace, DEFAULT_SERVED)
    assert final == _ref_judged(vals, grace)
    seen: set = set()
    for j in range(1, len(rows) + 1):                 # live: grows by disjoint steps, never forgets an epoch
        now = judged_epochs(rows[:j], grace, DEFAULT_SERVED)
        assert seen <= now and now <= set(range(1, j + 1))
        seen = now
    assert seen == final
    assert judged_epochs(rows, grace, None) == set(range(1, 21))


@pytest.mark.parametrize("grace", [0, 2, 6])
@pytest.mark.parametrize("seed", range(8))
def test_a_runs_worst_value_is_the_worst_over_its_judged_epochs(seed, grace):
    """MonitorCore records, per epoch, the worst of the epochs judged then; over the run that is the worst of the
    per-epoch statistic over the judged epochs, and every judged epoch is seen exactly once."""
    import random

    rng = random.Random(100 + seed)
    vals = _seq(seed, 18)
    far = [rng.uniform(-0.1, 0.6) for _ in vals]
    rows = _rows(vals, far)
    det = {"val_far_below_baseline": {"severity": "soft", "threshold": 0.0, "params": {"grace_epochs": grace}}}
    core = MonitorCore(Thresholds(data={"detectors": det}, sha256="test"), {"served": DEFAULT_SERVED})
    for r in rows:
        core.observe_epoch(r)
    judged = _ref_judged(vals, grace)
    per_epoch = {j: mon._val_far_at(rows[:j], {}, {}) for j in judged}
    want = max(v[0] for v in per_epoch.values() if v is not None)
    assert max(core.values["val_far_below_baseline"]) == want
    assert len(core.values["val_far_below_baseline"]) <= len(judged)


def test_epochs_before_a_later_best_are_judged_when_it_comes():
    """Epochs 2 and 3 are worse than epoch 1: not judged yet (they may be patience epochs). Epoch 4 is the new best, so
    they come before the served epoch: judged at epoch 4, which reports the worst of epochs 2-4 and names it."""
    rows = _rows([3.0, 3.1, 3.2, 2.5], [0.0, 0.2, 0.5, 0.1])
    p = {"grace_epochs": 6}
    got = [mon._val_far_below_baseline(rows[:j], p, {"served": DEFAULT_SERVED}) for j in range(1, 5)]
    assert got[0] is None                              # min_epoch 2: epoch 1 is judged but not evaluable
    assert got[1] is None and got[2] is None
    value, detail = got[3]
    assert value == mon._val_far_at(rows[:3], {}, {})[0]
    assert detail.endswith("[judged: epoch 3 comes before epoch 4, the best val_loss epoch so far]")


def test_patience_epochs_are_left_out_and_later_ones_judged_again():
    """Best at epoch 3, then 12 worse epochs (early stopping waiting longer than ``grace_epochs``, NT-357's overfit):
    epochs 4-9 are the patience, never judged; epoch 10 on are judged at their own time."""
    vals = [3.0, 2.5, 2.0] + [2.0 + 0.1 * k for k in range(1, 13)]
    rows = _rows(vals, [0.05 * k for k in range(15)])
    p = {"grace_epochs": 6}
    got = {j: mon._val_far_below_baseline(rows[:j], p, {"served": DEFAULT_SERVED}) for j in range(1, 16)}
    assert [j for j in range(4, 10) if got[j] is not None] == []
    for j in range(10, 16):
        value, detail = got[j]
        assert value == mon._val_far_at(rows[:j], {}, {})[0]
        assert detail.endswith(f"[judged: epoch {j} is {j - 3} epochs after epoch 3, the best val_loss epoch at the "
                               "time (beyond grace_epochs 6)]")
    assert got[3][1].endswith("[judged: epoch 3 is the best val_loss epoch so far]")
    assert judged_epochs(rows, 6, DEFAULT_SERVED) == {1, 2, 3, 10, 11, 12, 13, 14, 15}


def test_a_tie_or_a_non_finite_value_is_never_a_new_best():
    nan, inf = float("nan"), float("inf")
    rows = _rows([3.0, 3.0, nan, inf, 3.0, None, 2.9])
    assert mon._best_by_epoch(rows, "val_loss", "min") == [1, 1, 1, 1, 1, 1, 7]
    assert judged_epochs(rows[:6], 6, DEFAULT_SERVED) == {1}
    assert judged_epochs(rows, 6, DEFAULT_SERVED) == set(range(1, 8))
    assert mon._best_by_epoch(_rows([None, nan, 4.0]), "val_loss", "min") == [None, None, 3]
    assert judged_epochs(_rows([None, nan]), 0, DEFAULT_SERVED) == set()


def test_a_run_without_a_restoring_stopper_judges_every_epoch():
    rows = _rows([3.0, 3.1, 3.2, 3.3], [0.0, 0.1, 0.4, 0.2])
    for j in range(2, 5):
        value, detail = mon._val_far_below_baseline(rows[:j], {"grace_epochs": 6}, {"served": None})
        assert value == mon._val_far_at(rows[:j], {}, {})[0]
        assert detail.endswith("[judged: the run serves its last epoch (no restoring early stopper), so every epoch "
                               "is judged]")


def test_a_missing_served_metric_is_a_skip_that_names_it():
    rows = _rows([None, None, None])
    for ctx in ({}, {"served": DEFAULT_SERVED}):
        res = mon._val_far_below_baseline(rows, {"grace_epochs": 6}, ctx)
        assert isinstance(res, Skip) and "'val_loss'" in res and "grace_epochs" in res
    assert not isinstance(mon._val_far_below_baseline(rows, {}, {}), Skip)     # without the param: as today
    assert mon._val_far_below_baseline(rows, {"grace_epochs": 6}, {"served": None}) is not None


def test_the_served_rule_comes_from_the_context():
    """A run that serves by another metric (NT-103's ``EPOCH_SELECT_METRIC``): the best epoch is by that key."""
    rows = _rows([3.0, 2.0, 1.0, 0.5], [0.0, 0.3, 0.2, 0.1], extra={0: {"val_auc": 0.52}, 1: {"val_auc": 0.60},
                                                                    2: {"val_auc": 0.55}, 3: {"val_auc": 0.54}})
    served = ("val_auc", "max")
    assert judged_epochs(rows, 6, served) == {1, 2}
    assert judged_epochs(rows, 6, DEFAULT_SERVED) == {1, 2, 3, 4}
    assert mon._val_far_below_baseline(rows[:3], {"grace_epochs": 6}, {"served": served}) is None


@pytest.mark.parametrize("bad", [-1, 1.5, True, "6", float("nan"), float("inf"), [6]], ids=repr)
def test_a_malformed_grace_raises_when_read(bad):
    rows = _rows([3.0, 2.0, 1.0])
    for fn in (mon._gap_growth, mon._val_far_below_baseline):
        with pytest.raises(ValueError, match="grace_epochs must be a whole number of epochs >= 0"):
            fn(rows, {"grace_epochs": bad}, {})


def test_monitor_core_fires_on_the_judged_value_and_says_which_epoch():
    det = {"val_far_below_baseline": {"severity": "soft", "threshold": 0.3, "params": {"grace_epochs": 2}}}
    core = MonitorCore(Thresholds(data={"detectors": det}, sha256="test"), {"served": DEFAULT_SERVED}, mode="soft")
    rows = _rows([3.0, 2.0, 2.1, 2.2, 2.3, 2.4], [0.0, 0.1, 0.9, 0.9, 0.5, 0.2])
    fired_at = []
    for r in rows:
        if core.observe_epoch(r):
            fired_at.append(core.epoch)
    assert fired_at == [5]                             # epochs 3-4 are the patience; epoch 5 is 3 after the best (2)
    a = [x for x in core.log.alarms if x.detector == "val_far_below_baseline"][0]
    assert a.epoch == 5 and a.value == pytest.approx(0.5)
    assert "[judged: epoch 5 is 3 epochs after epoch 2" in a.detail


# ------------------------------------------------------------------------------- where the served rule comes from
def test_served_epoch_rule_reads_the_runs_callbacks():
    from neural_trade.core.config import Config

    assert DEFAULT_SERVED == ("val_loss", "min")
    assert served_epoch_rule() == served_epoch_rule(None) == DEFAULT_SERVED
    assert served_epoch_rule(Config()) == DEFAULT_SERVED and "early_stopping" in Config().CALLBACKS
    without = [n for n in Config().CALLBACKS if n != "early_stopping"]
    assert served_epoch_rule(Config(CALLBACKS=without)) is None
    assert served_epoch_rule({}) == DEFAULT_SERVED                     # a stored dict without the key: the defaults
    assert served_epoch_rule({"CALLBACKS": without}) is None
    assert served_epoch_rule({"CALLBACKS": ["early_stopping"]}) == DEFAULT_SERVED
    assert served_epoch_rule(object()) == DEFAULT_SERVED                # no CALLBACKS attribute


def test_served_epoch_rule_follows_the_runs_selection_metric():
    """NT-103: the restoring stopper watches ``core.config.epoch_select_key``, so the detectors' grace epochs count from
    the same epoch. A run stored before NT-103 has no EPOCH_SELECT_METRIC and was selected on val_loss."""
    from types import MappingProxyType

    from neural_trade.core.config import Config

    want = ("val_proper_scores", "min")
    assert served_epoch_rule(Config(EPOCH_SELECT_METRIC="proper_scores")) == want
    assert served_epoch_rule({"EPOCH_SELECT_METRIC": "proper_scores"}) == want
    assert served_epoch_rule(MappingProxyType({"EPOCH_SELECT_METRIC": "proper_scores"})) == want
    assert served_epoch_rule({"EPOCH_SELECT_METRIC": "val_loss"}) == DEFAULT_SERVED
    without = [c for c in Config().CALLBACKS if c != "early_stopping"]
    assert served_epoch_rule(Config(EPOCH_SELECT_METRIC="proper_scores", CALLBACKS=without)) is None
    # and the detectors judge by it: the best epoch by the scores (2), not by val_loss (4), starts the grace
    rows = [{"epoch": e, "val_loss": v, "val_proper_scores": s}
            for e, (v, s) in enumerate(zip([5.0, 4.0, 3.0, 2.0, 2.5, 2.6], [1.0, 0.8, 0.9, 0.9, 0.9, 0.9]), start=1)]
    assert set(judged_epochs(rows, 2, want)) != set(judged_epochs(rows, 2, DEFAULT_SERVED))


def test_the_live_callback_and_the_replay_put_the_rule_in_the_context(tmp_path):
    from neural_trade.core.config import Config
    from neural_trade.training.monitor import TrainingMonitor

    class _Model:
        def __init__(self, config):
            self.config = config

    for config, want in ((Config(), DEFAULT_SERVED),
                         (Config(CALLBACKS=[n for n in Config().CALLBACKS if n != "early_stopping"]), None),
                         (None, DEFAULT_SERVED)):
        m = TrainingMonitor(None, thresholds_path="v2")
        m.set_model(_Model(config))
        m.on_train_begin()
        assert m.core.ctx["served"] == want
    cm = _calibrate_monitor()
    cell = RUNS / SAMPLE[0]
    if not cell.is_dir():
        pytest.skip("the stored cell is not in this checkout")
    assert cm.run_context(cell)["served"] == DEFAULT_SERVED
    assert cm.run_context(tmp_path)["served"] == DEFAULT_SERVED        # no config.yaml: the trainer's default


class _RecordingConfig:
    """A model Config that has no field and records the names read from it."""

    def __init__(self):
        self.read: List[str] = []

    def __getattr__(self, name):
        self.read.append(name)
        raise AttributeError(name)


class _ModelWith:
    def __init__(self, config):
        self.config = config


def test_the_trainers_monitor_takes_the_rule_from_the_runs_config_before_fit():
    """``build_monitor`` (the trainer's constructor) reads the rule from the run's Config when it builds the monitor,
    before ``fit``: the monitor then reads no Config field for it when training begins, so the fields ``fit`` reads
    stay the ones the preflight's rows cover (NT-325). A monitor built otherwise reads the model's Config then."""
    from neural_trade.core.config import Config
    from neural_trade.training.monitor import TrainingMonitor, build_monitor

    without = Config(CALLBACKS=[n for n in Config().CALLBACKS if n != "early_stopping"])
    for config, want in ((Config(), DEFAULT_SERVED), (without, None)):
        model_cfg = _RecordingConfig()
        m = build_monitor(config, thresholds_path="v2")
        m.set_model(_ModelWith(model_cfg))
        m.on_train_begin()
        assert m.core.ctx["served"] == want
        assert "CALLBACKS" not in model_cfg.read
    model_cfg = _RecordingConfig()
    m = TrainingMonitor(None, thresholds_path="v2")
    m.set_model(_ModelWith(model_cfg))
    m.on_train_begin()
    assert "CALLBACKS" in model_cfg.read and m.core.ctx["served"] == DEFAULT_SERVED
    m = build_monitor(None, thresholds_path="v2")                    # no run Config: the model's, when training begins
    m.set_model(_ModelWith(without))
    m.on_train_begin()
    assert m.core.ctx["served"] is None


@pytest.mark.parametrize("bad", [("val_loss",), ("val_loss", "down"), (1, "min"), "val_loss", 3, ("a", "min", 1)],
                         ids=repr)
def test_a_malformed_served_rule_is_refused(bad):
    from neural_trade.training.monitor import TrainingMonitor

    with pytest.raises(ValueError, match="served must be None or"):
        TrainingMonitor(None, thresholds_path="v2", served=bad)


def test_a_given_served_rule_is_kept():
    from neural_trade.training.monitor import TrainingMonitor

    assert TrainingMonitor(None, thresholds_path="v2", served=["val_auc", "max"])._served == ("val_auc", "max")
    m = TrainingMonitor(None, thresholds_path="v2", served=None)
    m.set_model(_ModelWith(_RecordingConfig()))
    m.on_train_begin()
    assert m.core.ctx["served"] is None


# ------------------------------------------------------------------------------- development cells, under grace
# After the SPEC (runs/experiments/monitor_v7/SPEC.md, committed alone in 436bb250): the statistic on the stored runs
# NT-357 and NT-370 already read. v4 with grace_epochs 6 on the two detectors stands in for a file with the grace; its
# values are v4's, not v7's (v7's are set later by R_W, by the SPEC's rule).
NT357_FULL = RUNS / "experiments" / "nt357_full_overfit" / "runs" / "20261203T232547Z-62c32ca7-c309b1e6-full40r"


def _v4_with_grace(tmp_path: Path, grace: int = 6) -> Thresholds:
    import yaml
    data = yaml.safe_load((REPO / REPLAY_FILES["v4"]).read_text(encoding="utf-8"))
    for name in GRACE:
        data["detectors"][name]["params"] = {**data["detectors"][name]["params"], "grace_epochs": grace}
    path = tmp_path / f"v4_grace{grace}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_thresholds(path)


def _fired(rep: Dict[str, Any], name: str) -> List[tuple]:
    return [(a["epoch"], a["value"]) for a in rep["alarms"] if a["detector"] == name and a["severity"] != "skipped"]


def test_nt357s_full_block_overfit_still_fires_with_the_grace(tmp_path):
    """NT-357's positive control (best epoch 3, early stopping's patience 40): with grace 6 the epochs after 9 are
    judged again, so both detectors fire at the epochs and values they fire at under v4 (none fired in epochs 4-9)."""
    cm = _calibrate_monitor()
    plain = replay_cell(NT357_FULL, load_thresholds(REPO / REPLAY_FILES["v4"]), cm)
    grace = replay_cell(NT357_FULL, _v4_with_grace(tmp_path), cm)
    assert grace["layout"] == plain["layout"] == "reference"
    for name in GRACE:
        assert _fired(plain, name), name
        assert _fired(grace, name) == _fired(plain, name), name
        assert min(e for e, _ in _fired(grace, name)) > 3 + 6
    details = [a["detail"] for a in grace["alarms"] if a["detector"] in GRACE and a["severity"] != "skipped"]
    assert all("[judged: epoch" in d and "after epoch 3, the best val_loss epoch" in d for d in details), details


def test_nt370s_reference_alarms_were_all_in_the_patience_epochs(tmp_path):
    """NT-370's 6 held-out reference cells (D-083): under v4 (v3's reference values) gap_growth fires on 4 and
    val_far_below_baseline on 2, every alarm in the early-stopping patience epochs; with grace 6 neither fires."""
    cm = _calibrate_monitor()
    cells = sorted(d for d in RUNS.glob("scenarios/monitor_oos_v1_ref_s1[12]/*") if (d / "metrics.jsonl").is_file())
    assert len(cells) == 6                             # folds -2, -3, -4 x seeds 11, 12 (each scenario's specs/ aside)
    plain_th, grace_th = load_thresholds(REPO / REPLAY_FILES["v4"]), _v4_with_grace(tmp_path)
    plain_cells = {name: 0 for name in GRACE}
    for c in cells:
        plain, grace = replay_cell(c, plain_th, cm), replay_cell(c, grace_th, cm)
        assert plain["layout"] == "reference"
        for name in GRACE:
            plain_cells[name] += bool(_fired(plain, name))
            assert _fired(grace, name) == [], (cell_name(c), name, _fired(grace, name))
    assert plain_cells == {"gap_growth": 4, "val_far_below_baseline": 2}
