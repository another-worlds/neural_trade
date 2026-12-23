"""NT-425: the sweep baselines after NT-424's QA: a resumed pre-NT-424 sweep's old trials count as parallel, cells a
study driver trains side by side carry a mark in their run record, baselines follow the GPU regime's link state, and a
categorical BATCH_SIZE plans.

No test touches a GPU: the card, the cells' readings and the step-rate monitor are stubbed."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from neural_trade.core.config import Config
from neural_trade.experiments import sweep as SW
from neural_trade.experiments.run_context import PARALLEL_ENV, RunContext, parallel_mark
from neural_trade.experiments.runner import Runner
from neural_trade.experiments.scenario import Scenario
from neural_trade.experiments.store import RunStore
from neural_trade.experiments.sweep import (
    SWEEP_DIR, lone_runs, lone_sec_per_step, parallel_cells, pick_lone, regime_link, run_link, run_parallel_cells)
from tests.test_parallel_gpu_nt424 import TimedTrainer, _layout_record, _prepare, _sweep
from tests.test_sweep import FakeTrainer, scenario_dict


@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("nt425_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


def _sweep_json(root, sid, launches, trials):
    d = Path(root) / SWEEP_DIR / sid
    d.mkdir(parents=True, exist_ok=True)
    (d / "sweep.json").write_text(json.dumps({"sweep_id": sid, "launches": [{"options": {"parallel": n}}
                                                                              for n in launches],
                                              "trials": trials}), encoding="utf-8")


def _regime(gen, width, status="ok"):
    return {"schema": 1, "status": status,
            "pcie": {"status": status, "gpus": [{"link_gen": gen, "link_width": width, "link_gen_max": 4,
                                                   "link_width_max": 16}]}}


def _set_env(run_dir, **entries):
    p = Path(run_dir) / "env.json"
    env = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    env.update(entries)
    p.write_text(json.dumps(env), encoding="utf-8")


def _lone(store, csv, name, sps, *, env=None, monkeypatch=None):
    """A plain scenario run of the base setup (one cell, 3 epochs at ``sps``); ``env``: entries put into its env.json
    afterwards (as a GPU run would have recorded them)."""
    if monkeypatch is not None:
        monkeypatch.setenv(PARALLEL_ENV, "2")
    Runner(Scenario.from_dict(scenario_dict(csv, name=name, search={}, folds=[-2])), store,
           trainer=TimedTrainer(sps=sps)).run()
    if monkeypatch is not None:
        monkeypatch.delenv(PARALLEL_ENV)
    (row,) = [r for r in store.index.rows(status="done") if r.get("scenario") == name]
    if env:
        _set_env(store.root / row["run_dir"], **env)
    while datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") <= row["created_utc"]:
        time.sleep(0.05)                 # created_utc counts whole seconds: the next run must be newer, not equal
    return row


# ------------------------------------------------------------------ (1) unknown trials of a parallel sweep
def test_a_resumed_pre_nt424_sweeps_old_trials_count_as_parallel_per_trial(tmp_path):
    """QA's mixed_sweep.py: launched at --parallel 3 before NT-424 (no parallel_runs), resumed under NT-424."""
    old = [{"number": i, "variant": f"t{i}"} for i in range(3)]
    new = [{"number": 3, "variant": "t3", "parallel_runs": 3}, {"number": 4, "variant": "t4", "parallel_runs": 3}]
    _sweep_json(tmp_path, "sw1", [3, 3], old + new)
    isp = parallel_cells(tmp_path)
    assert [isp("sw1", f"t{i}") for i in range(5)] == [True] * 5
    # resumed at --parallel 1 (what the refusal advises): the new trials record 1 and are lone, the old stay parallel
    _sweep_json(tmp_path, "sw1", [3, 1], old + [{**t, "parallel_runs": 1} for t in new])
    isp = parallel_cells(tmp_path)
    assert {f"t{i}": isp("sw1", f"t{i}") for i in range(5)} == {"t0": True, "t1": True, "t2": True, "t3": False,
                                                                 "t4": False}
    # the same through the live trial log of a running sweep (``own``)
    live = {i: t for i, t in enumerate(old + [{**new[0], "parallel_runs": 1}])}
    isp = parallel_cells(tmp_path, own=("sw1", live))
    assert [isp("sw1", f"t{i}") for i in range(4)] == [True, True, True, False]
    # a sweep whose launches were all at 1: only a trial recording more than 1 is parallel; other sweeps are untouched
    _sweep_json(tmp_path, "sw2", [1], [{"variant": "a"}, {"variant": "b", "parallel_runs": 2},
                                       {"variant": "c", "parallel_runs": 1}])
    isp = parallel_cells(tmp_path)
    assert (isp("sw2", "a"), isp("sw2", "b"), isp("sw2", "c")) == (False, True, False)
    assert not isp("sw1x", "t0") and not isp("lone", "t0")
    assert isp("sw1", "t9") and not isp("sw2", "t9")          # a variant the log does not list: as its sweep's launches


def test_a_trial_after_a_collapse_records_1_and_is_lone_but_its_earlier_unknown_siblings_are_not(tmp_path):
    _sweep_json(tmp_path, "sw", [2], [{"variant": "t0"}, {"variant": "t1", "parallel_runs": 2},
                                      {"variant": "t2", "parallel_runs": 1}, {"variant": "t3", "parallel_runs": None}])
    isp = parallel_cells(tmp_path)
    assert [isp("sw", f"t{i}") for i in range(4)] == [True, True, False, True]


def test_a_resumed_sweep_never_writes_1_over_an_unmarked_parallel_trial(tmp_path, bars_csv):
    """QA's rerun_path.py on the real code path: a sweep launched at --parallel 2 whose trials carry no
    ``parallel_runs`` (as before NT-424), resumed at --parallel 1 with more trials and its top-1 re-run. The old
    trials' mark is raised to the earlier launch's N, never set to 1, so they stay parallel (no lone baseline)."""
    rec = _layout_record(tmp_path)
    sw = _sweep(tmp_path, bars_csv, FakeTrainer(), record=rec, n_trials=2, parallel=2)
    sw.run()
    path = sw.summary_path
    doc = json.loads(path.read_text(encoding="utf-8"))
    for t in doc["trials"]:
        t.pop("parallel_runs", None)                        # a sweep written before NT-424
    path.write_text(json.dumps(doc), encoding="utf-8")
    old = {t["variant"] for t in doc["trials"]}
    sw2 = _sweep(tmp_path, bars_csv, FakeTrainer(), record=rec, n_trials=3, parallel=1, resume=True)
    sw2.run()
    doc = json.loads(path.read_text(encoding="utf-8"))
    runs = {t["variant"]: t.get("parallel_runs") for t in doc["trials"]}
    assert all(runs[v] is None or runs[v] >= 2 for v in old), runs     # never 1 for an unmarked parallel trial
    isp = parallel_cells(sw2.store.root)
    assert all(isp(sw2.sweep_id, v) for v in old)
    new = set(runs) - old
    assert new and all(runs[v] == 1 and not isp(sw2.sweep_id, v) for v in new)   # the N = 1 trial is lone
    # the rule itself: marked trials keep their mark, unknown ones take the largest earlier launch, new ones 1
    sw2._launches = [{"options": {"parallel": 3}}, {"options": {"parallel": 2}}, {"options": {"parallel": 1}}]
    assert sw2._prior_runs({"variant": "t0"}) == 3
    assert sw2._prior_runs({"variant": "t0", "parallel_runs": 1}) == 1 and sw2._prior_runs(None) == 1
    sw2._launches = [{"options": {"parallel": 1}}, {"options": {"parallel": 1}}]
    assert sw2._prior_runs({"variant": "t0"}) == 1


# ------------------------------------------------------------------ (2) the run record's parallel mark
def test_the_parallel_mark_comes_from_the_environment_and_unknown_is_none(monkeypatch):
    monkeypatch.delenv(PARALLEL_ENV, raising=False)
    assert parallel_mark()["cells"] is None
    monkeypatch.setenv(PARALLEL_ENV, "2")
    assert parallel_mark() == {"cells": 2, "source": PARALLEL_ENV}
    for bad in ("x", "0", "-1", " "):
        monkeypatch.setenv(PARALLEL_ENV, bad)
        assert parallel_mark()["cells"] is None


def test_run_context_writes_the_mark_into_env_json(tmp_path, monkeypatch):
    monkeypatch.setenv("NT_GPU_REGIME", "off")
    monkeypatch.setenv(PARALLEL_ENV, "2")
    ctx = RunContext.create(Config(), root=tmp_path, name="pair")
    env = json.loads((ctx.run_dir / "env.json").read_text(encoding="utf-8"))
    assert env["parallel"] == {"cells": 2, "source": PARALLEL_ENV} and run_parallel_cells(ctx.run_dir) == 2
    monkeypatch.delenv(PARALLEL_ENV)
    ctx = RunContext.create(Config(), root=tmp_path, name="plain")
    assert run_parallel_cells(ctx.run_dir) is None
    assert run_parallel_cells(tmp_path / "missing") is None


def test_a_driver_marked_parallel_cell_is_never_a_baseline_and_unmarked_counts_as_lone(tmp_path, bars_csv,
                                                                                    monkeypatch):
    monkeypatch.setenv("NT_GPU_REGIME", "off")
    store = RunStore(tmp_path / "runs")
    sw = _prepare(_sweep(tmp_path, bars_csv, FakeTrainer(), record=_layout_record(tmp_path)))
    cfg, sha = sw.base_config, sw.dataset_sha
    pair = _lone(store, bars_csv, "pair", 0.5, monkeypatch=monkeypatch)       # a study driver's pair, marked 2
    assert run_parallel_cells(store.root / pair["run_dir"]) == 2
    assert lone_sec_per_step(store, cfg, sha, "cpu") is None
    plain = _lone(store, bars_csv, "plain", 0.1)                                # unmarked: lone (see lone_runs)
    assert run_parallel_cells(store.root / plain["run_dir"]) is None
    assert lone_sec_per_step(store, cfg, sha, "cpu")["run_id"] == plain["run_id"]
    # the mark wins over the newest run: a newer marked pair is still skipped
    newer_pair = _lone(store, bars_csv, "pair2", 0.6, monkeypatch=monkeypatch)
    assert newer_pair["run_id"] not in {c["run_id"] for c in lone_runs(store, cfg, sha, "cpu")}


def test_the_sweeps_launcher_tells_each_trial_process_how_many_run_at_once(tmp_path, bars_csv, monkeypatch):
    sw = _sweep(tmp_path, bars_csv, FakeTrainer(), record=_layout_record(tmp_path))
    seen = []

    class Proc:
        def __init__(self, cmd, stdout=None, stderr=None, env=None):
            seen.append(env)

        def wait(self):
            return 0

    monkeypatch.setattr(SW.subprocess, "Popen", Proc)
    monkeypatch.setenv(PARALLEL_ENV, "7")                       # the caller's own value never reaches a trial
    paths = [tmp_path / f"t{i}.yaml" for i in range(3)]
    assert sw._subprocess_launcher(paths, sw.store) == [0, 0, 0]
    assert [e[PARALLEL_ENV] for e in seen] == ["3", "3", "3"]
    seen.clear()
    sw._subprocess_launcher(paths[:1], sw.store)
    assert seen[0][PARALLEL_ENV] == "1"
    import os
    assert os.environ[PARALLEL_ENV] == "7"                      # set only in the children's environment, never here
    monkeypatch.delenv(PARALLEL_ENV)
    sw._subprocess_launcher(paths, sw.store)
    assert PARALLEL_ENV not in os.environ


# ------------------------------------------------------------------ (3) baselines by the GPU regime's link state
def test_regime_link_reads_the_link_state_or_none():
    assert regime_link(_regime(4, 16)) == (4, 16)
    assert regime_link(_regime(1, 8)) == (1, 8)
    assert regime_link(_regime(4, 16, status="failed")) is None
    assert regime_link({"status": "no_gpu"}) is None and regime_link(None) is None
    assert regime_link({"pcie": {"status": "ok", "gpus": [{"link_gen": None, "link_width": 16}]}}) is None


def test_a_link_read_while_the_card_idled_matches_no_regime():
    """NT-419: ``loaded: false`` (the final sample at P5 or deeper) gives no link; ``loaded`` missing or null, as in
    records before NT-419, keeps the link."""
    idle = dict(_regime(1, 8), loaded=False, status="partial", reason="idle (P8)")
    assert regime_link(idle) is None
    assert regime_link(dict(_regime(1, 8), loaded=None)) == (1, 8)
    assert regime_link(_regime(1, 8)) == (1, 8)                          # no `loaded` field: an old record
    assert regime_link(dict(_regime(4, 16), loaded=True)) == (4, 16)
    # so pick_lone treats the idle reading's run as a run of unknown regime, never as "same" as a slow-regime cell
    cands = [{"sec_per_step": 0.3, "run_id": "idle", "run_dir": "a", "link": regime_link(idle)},
             {"sec_per_step": 0.2, "run_id": "fast", "run_dir": "b", "link": regime_link(_regime(4, 16))}]
    got = pick_lone(cands, (1, 8))
    assert got["run_id"] == "idle" and got["regime"] == "unknown" and got["baseline_link"] is None


def test_run_link_of_a_stored_idle_reading_is_none(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    _set_env(d, gpu_regime=dict(_regime(1, 8), loaded=False, status="partial"))
    assert run_link(d) is None
    _set_env(d, gpu_regime=_regime(1, 8))
    assert run_link(d) == (1, 8)


def test_pick_lone_prefers_the_same_link_state_else_says_unknown():
    cands = [{"sec_per_step": 0.3, "run_id": "new", "run_dir": "a", "link": (1, 8)},
             {"sec_per_step": 0.2, "run_id": "old", "run_dir": "b", "link": (4, 16)},
             {"sec_per_step": 0.25, "run_id": "older", "run_dir": "c", "link": None}]
    got = pick_lone(cands, (4, 16))
    assert got["run_id"] == "old" and got["regime"] == "same" and "regime_note" not in got
    got = pick_lone(cands, (1, 8))
    assert got["run_id"] == "new" and got["regime"] == "same"
    got = pick_lone(cands, (2, 16))                            # no run of that state: the newest, unknown
    assert got["run_id"] == "new" and got["regime"] == "unknown"
    assert got["regime_note"] == ("no lone run of this setup at PCIe gen 2 x16: the baseline's GPU regime may differ "
                                  "from theirs (NT-415)")
    got = pick_lone(cands, None)                               # the judged cell's state unknown
    assert got["run_id"] == "new" and got["regime"] == "unknown" and "not known" in got["regime_note"]
    assert pick_lone([], (4, 16)) is None


def test_lone_sec_per_step_takes_a_lone_run_of_the_same_regime(tmp_path, bars_csv, monkeypatch):
    monkeypatch.setenv("NT_GPU_REGIME", "off")
    store = RunStore(tmp_path / "runs")
    sw = _prepare(_sweep(tmp_path, bars_csv, FakeTrainer(), record=_layout_record(tmp_path)))
    cfg, sha = sw.base_config, sw.dataset_sha
    fast = _lone(store, bars_csv, "fast", 0.1, env={"gpu_regime": _regime(4, 16)})
    slow = _lone(store, bars_csv, "slow", 0.16, env={"gpu_regime": _regime(1, 8)})   # newer, the slow regime
    assert run_link(store.root / fast["run_dir"]) == (4, 16)
    got = lone_sec_per_step(store, cfg, sha, "cpu", link=(4, 16))
    assert got["run_id"] == fast["run_id"] and got["sec_per_step"] == 0.1 and got["regime"] == "same"
    got = lone_sec_per_step(store, cfg, sha, "cpu", link=(1, 8))
    assert got["run_id"] == slow["run_id"] and got["regime"] == "same"
    got = lone_sec_per_step(store, cfg, sha, "cpu")                                     # NT-424's call: the newest
    assert got["run_id"] == slow["run_id"] and got["regime"] == "unknown"


def test_each_watched_cell_is_judged_against_its_own_regime_and_the_event_says_so(tmp_path, bars_csv, monkeypatch):
    monkeypatch.setenv("NT_GPU_REGIME", "off")
    sw = _prepare(_sweep(tmp_path, bars_csv, FakeTrainer(), record=_layout_record(tmp_path)))
    store = sw.store
    _lone(store, bars_csv, "fast", 0.1, env={"gpu_regime": _regime(4, 16)})
    _lone(store, bars_csv, "slow", 0.16, env={"gpu_regime": _regime(1, 8)})
    sw._n = 2
    sw.rate_monitor_factory = lambda variants, since: type("M", (), {"start": lambda self: self})()
    sw._start_rate_watch([("t0000", {}), ("t0001", {})])
    mon = sw._rate_monitor(["t0000", "t0001"], 0.0)
    scen = store.scenario_dir(sw.sweep_id)
    cells = {"x-t0000__f-2__s0": _regime(1, 8), "x-t0001__f-2__s0": _regime(4, 16), "x-t0000__f-3__s0": None}
    for cell, reg in cells.items():
        (scen / cell).mkdir(parents=True, exist_ok=True)
        _set_env(scen / cell, **({"gpu_regime": reg} if reg else {}))
    lone_for = mon.watch.lone_for
    assert lone_for("x-t0000__f-2__s0") == 0.16          # slow-regime cell: the slow-regime lone run
    assert lone_for("x-t0001__f-2__s0") == 0.1           # fast-regime cell: the fast one
    assert lone_for("x-t0000__f-3__s0") == 0.16          # no link recorded: the newest, regime unknown
    assert sw._cell_baselines["x-t0000__f-3__s0"]["regime"] == "unknown"
    sw.summary_path.parent.mkdir(parents=True, exist_ok=True)
    sw._on_collapse({"cell": "x-t0001__f-2__s0", "sec_per_step": 0.2, "lone_sec_per_step": 0.1})
    ev = sw.record["parallel_events"][-1]
    assert ev["regime"] == "same" and ev["baseline"]["sec_per_step"] == 0.1 and "regime_note" not in ev
    sw._on_collapse({"cell": "x-t0000__f-3__s0", "sec_per_step": 0.3, "lone_sec_per_step": 0.16})
    ev = sw.record["parallel_events"][-1]
    assert ev["regime"] == "unknown" and "may differ" in ev["regime_note"]


def test_sec_per_step_fallback_and_scaled_estimates_carry_the_regime(tmp_path, bars_csv):
    sw = _prepare(_sweep(tmp_path, bars_csv, FakeTrainer(), record=_layout_record(tmp_path), sec_per_step=0.05))
    is_par = parallel_cells(sw.store.root)
    got = sw._baseline({"LR": 1e-3}, is_par, link=(4, 16))
    assert got["source"] == "--sec-per-step" and got["regime"] == "unknown" and "--sec-per-step" in got["regime_note"]
    est = sw._baseline({"BATCH_SIZE": 64}, is_par, link=(4, 16))
    assert est["sec_per_step"] == pytest.approx(0.1) and est["regime"] == "unknown"


# ------------------------------------------------------------------ (4) a categorical BATCH_SIZE
def test_a_categorical_batch_size_plans_with_its_smallest_choice(tmp_path, bars_csv):
    sw = _prepare(_sweep(tmp_path, bars_csv, FakeTrainer(), record=_layout_record(tmp_path),
                         search={"BATCH_SIZE": {"choices": [64, 16]}}))
    assert sw.space.params[0].kind == "cat"
    f = sw.dev_folds[0]
    assert sw.dev_steps[f] == SW.steps_per_epoch(sw.train_n[f], 16)          # the upper bound: the smallest batch
    lo, hi = SW.steps_per_epoch(sw.train_n[f], 64), SW.steps_per_epoch(sw.train_n[f], 16)
    assert lo <= sw.expected_steps[f] <= hi


def test_the_docs_say_the_incident_ratio_is_epoch_0():
    from neural_trade.experiments import gpu_parallel as GP

    doc = GP.__doc__
    assert "EPOCH-0 ratio" in doc and "232.4 s against 125.4 s" in doc and "inferred" in doc
    runbook = (Path(__file__).resolve().parents[1] / "docs" / "RUNBOOK.md").read_text(encoding="utf-8")
    assert "**epoch-0 ratio**" in runbook and "NT_PARALLEL_CELLS=<cells at once>" in runbook
