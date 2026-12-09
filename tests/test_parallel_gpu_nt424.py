"""NT-424: the parallel-cell guards under a real default sweep (NT-422's QA): the lone-cell baseline, a searched
BATCH_SIZE, the record's history, the 1.5x collapse line, finished cells, a flat record's desktop, and a resumed sweep
launched under the old global record.

No test touches a GPU: the card, the cells' readings and the step-rate monitor are stubbed."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_trade.experiments import gpu_parallel as GP
from neural_trade.experiments.runner import Runner
from neural_trade.experiments.scenario import Scenario
from neural_trade.experiments.store import RunStore
from neural_trade.experiments.sweep import (
    SearchSpace, Sweep, SweepError, SweepOptions, latest_sec_per_step, lone_sec_per_step, parallel_cells)
from tests.test_sweep import FakeTrainer, Launcher, Monitor, free_gpu, scenario_dict, write_real_telemetry

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "runs" / "experiments" / "gpu_measurements_v1" / "parallel_by_layout.json"
CARD = {"status": "ok", "total_mib": 12282.0, "used_mib": 1050.0, "name": "NVIDIA GeForce RTX 4070 Ti"}


@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("nt424_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


class TimedTrainer(FakeTrainer):
    """A healthy fake cell with ``epochs`` epochs whose status.json reads ``sps`` seconds per step (the runner copies
    it into result.json and the index)."""

    def __init__(self, sps=0.1, epochs=3, **kw):
        super().__init__(**kw)
        self.sps, self.epochs = sps, epochs

    def telemetry(self, run_dir, eng):
        write_real_telemetry(run_dir, epochs=((1.0, 0.9),) * self.epochs)
        st = Path(run_dir) / "status.json"
        doc = json.loads(st.read_text(encoding="utf-8"))
        doc["sec_per_step"] = self.sps
        st.write_text(json.dumps(doc), encoding="utf-8")


def _layout_record(tmp_path, *, per_cell=2000, allowed=2, batch=None, keys=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "by_layout.json"
    entry = {"keys": keys or {"CSV_PATH": "bars.csv"}, "allowed_n": allowed, "per_cell_gpu_mib": per_cell,
             "per_cell_source": "stub"}
    if batch is not None:
        entry["per_cell_batch_size"] = batch
    p.write_text(json.dumps({"card_mib": 12282, "layouts": {"tiny": entry}}), encoding="utf-8")
    return p


def _sweep(tmp_path, csv, trainer, *, record, n_trials=4, parallel=2, rates=None, resume=False, search=None,
           sec_per_step=0.01):
    changes = {} if search is None else {"search": search}
    sw = Sweep(Scenario.from_dict(scenario_dict(csv, **changes)), RunStore(tmp_path / "runs"),
               SweepOptions(n_trials=n_trials, parallel=parallel, parallel_record=str(record),
                            sec_per_step=sec_per_step, overhead_s=1.0, top_k=1, rerun_seeds=1, resume=resume,
                            device="cpu"),
               trainer=trainer, gpu_check=free_gpu, monitor_factory=Monitor(), sleep=lambda s: None,
               announce=lambda t: None, card_memory=lambda: dict(CARD), rate_monitor_factory=rates)
    sw.launcher = Launcher(trainer, {"running": False})
    return sw


class Capture:
    """A stub step-rate monitor factory: records the sweep's baselines at each watched batch, never fires."""

    def __init__(self, sweep_ref):
        self.sweep_ref, self.seen = sweep_ref, []

    def __call__(self, variants, since):
        self.seen.append({v: self.sweep_ref[0]._baselines.get(v) for v in variants})

        class Mon:
            def start(self):
                return self

            def stop(self):
                return None
        return Mon()


def _prepare(sw):
    """What Sweep.run does before its first trial: the checks, the space and the probe."""
    sw._check_scenario()
    sw.space = SearchSpace.from_scenario(sw.scenario)
    sw._probe()
    return sw


# ------------------------------------------------------------------ (1) the baseline is a lone cell of the setup
def test_the_baseline_skips_the_sweeps_own_parallel_cells_and_epoch0_runs_also_on_resume(tmp_path, bars_csv):
    pytest.importorskip("optuna")
    rec = _layout_record(tmp_path)
    slow = TimedTrainer(sps=0.5)                                    # the sweep's own cells, slowed by running in pairs
    sw = _sweep(tmp_path, bars_csv, slow, record=rec, rates=Capture([None]))
    sw.rate_monitor_factory.sweep_ref[0] = sw
    sw.run()
    doc = json.loads(sw.summary_path.read_text(encoding="utf-8"))
    assert [t["parallel_runs"] for t in doc["trials"]] == [2, 2, 2, 2]
    store, cfg, sha = sw.store, sw.base_config, sw.dataset_sha
    assert latest_sec_per_step(store, cfg, sha, "cpu")[0]["sec_per_step"] == 0.5     # the old lookup: a slowed cell
    assert lone_sec_per_step(store, cfg, sha, "cpu") is None                          # NT-424: never one
    # a lone cell of the same setup (a plain scenario run), then a newer run whose last epoch is epoch 0
    lone_sc = Scenario.from_dict(scenario_dict(bars_csv, name="lone", search={}, folds=[-2]))
    Runner(lone_sc, store, trainer=TimedTrainer(sps=0.1)).run()
    ep0_sc = Scenario.from_dict(scenario_dict(bars_csv, name="ep0", search={}, folds=[-2]))
    Runner(ep0_sc, store, trainer=TimedTrainer(sps=0.9, epochs=1)).run()
    got = lone_sec_per_step(store, cfg, sha, "cpu")
    assert got["sec_per_step"] == 0.1 and "lone" in got["run_dir"]
    # the resumed sweep watches its pairs against that lone cell, not against its own slowed cells or --sec-per-step
    ref = [None]
    sw2 = _sweep(tmp_path, bars_csv, slow, record=rec, n_trials=6, resume=True, rates=Capture(ref))
    ref[0] = sw2
    sw2.run()
    (batch,) = sw2.rate_monitor_factory.seen
    assert all(b["sec_per_step"] == 0.1 and b["source"] == "a lone run of the trial's own setup" for b in batch.values())


def test_a_searched_batch_gets_its_own_lone_cell_else_a_scaled_estimate(tmp_path, bars_csv):
    rec = _layout_record(tmp_path)
    store = RunStore(tmp_path / "runs")
    Runner(Scenario.from_dict(scenario_dict(bars_csv, name="lone", search={}, folds=[-2])), store,
           trainer=TimedTrainer(sps=0.1)).run()                                       # BATCH_SIZE 32, the base
    sw = _prepare(_sweep(tmp_path, bars_csv, FakeTrainer(), record=rec))
    is_par = parallel_cells(store.root)
    assert sw._baseline({"LR": 1e-3}, is_par)["sec_per_step"] == 0.1                  # the base batch: its lone cell
    est = sw._baseline({"BATCH_SIZE": 64}, is_par)
    assert est["sec_per_step"] == pytest.approx(0.2) and est["source"].startswith("estimate")
    assert sw._baseline({"BATCH_SIZE": 16}, is_par)["sec_per_step"] == 0.1             # smaller: the base value
    assert int(sw.base_config.BATCH_SIZE) == 32                                          # the base is never changed
    over = dict(scenario_dict(bars_csv, name="lone64", search={}, folds=[-2]))
    over["overrides"] = {**over["overrides"], "BATCH_SIZE": 64}
    Runner(Scenario.from_dict(over), store, trainer=TimedTrainer(sps=0.13)).run()
    exact = sw._baseline({"BATCH_SIZE": 64}, parallel_cells(store.root))
    assert exact["sec_per_step"] == 0.13 and exact["source"] == "a lone run of the trial's own setup"
    # no lone run and no --sec-per-step: no baseline, the cells are not watched
    sw2 = _prepare(_sweep(tmp_path / "b", bars_csv, FakeTrainer(), record=_layout_record(tmp_path / "b")))
    sw2.options.sec_per_step = None
    assert sw2._baseline({"LR": 1e-3}, parallel_cells(sw2.store.root)) is None
    sw2._n = 2
    assert sw2._start_rate_watch([("t0000", {}), ("t0001", {})]) is None


def test_a_sweep_written_before_nt424_counts_as_parallel_throughout(tmp_path):
    d = tmp_path / "sweeps" / "old-optuna"
    d.mkdir(parents=True)
    d.joinpath("sweep.json").write_text(json.dumps({"sweep_id": "old-optuna", "trials": [{"variant": "t0000"}],
                                                    "launches": [{"options": {"parallel": 3}}]}), encoding="utf-8")
    serial = tmp_path / "sweeps" / "ser-optuna"
    serial.mkdir(parents=True)
    serial.joinpath("sweep.json").write_text(json.dumps({"sweep_id": "ser-optuna", "trials": [{"variant": "t0000"}],
                                                         "launches": [{"options": {"parallel": 1}}]}), encoding="utf-8")
    is_par = parallel_cells(tmp_path)
    assert is_par("old-optuna", "t0007") and not is_par("ser-optuna", "t0000") and not is_par("reference", "default")
    own = parallel_cells(tmp_path, own=("ser-optuna", {0: {"variant": "t0000", "parallel_runs": 2},
                                                      1: {"variant": "t0001", "parallel_runs": 1}}))
    assert own("ser-optuna", "t0000") and not own("ser-optuna", "t0001")


# ------------------------------------------------------------------ (2) the memory rule covers a searched batch
def test_per_cell_need_scales_with_a_larger_batch_as_an_upper_bound_estimate():
    rec = {"per_cell_gpu_mib": 2731.0, "per_cell_batch_size": 256, "per_cell_source": "NT-035"}
    big = GP.scale_for_batch(rec, 1024)
    assert big["per_cell_gpu_mib"] == pytest.approx(4 * 2731) and "estimate" in big["per_cell_source"]
    assert GP.scale_for_batch(rec, 128)["per_cell_gpu_mib"] == 2731.0
    assert GP.scale_for_batch({"per_cell_gpu_mib": 100.0}, 64, measured_batch=32)["per_cell_gpu_mib"] == 200.0
    assert GP.scale_for_batch({"per_cell_gpu_mib": 100.0}, 64)["per_cell_gpu_mib"] == 100.0   # batch unknown
    # the default space's largest batch (1024) on the reference record: three cells do not fit, one does
    ref = GP.load_parallel_record(RECORD, Scenario.from_yaml(REPO / "configs" / "scenarios" / "reference.yaml").base())
    assert ref["per_cell_batch_size"] == 256
    assert not GP.memory_check(3, GP.scale_for_batch(ref, 1024), CARD)["ok"]
    assert GP.memory_check(3, GP.scale_for_batch(ref, 256), CARD)["ok"]


def test_a_batch_of_trials_is_split_to_what_fits_with_its_largest_batch(tmp_path, bars_csv):
    sw = _prepare(_sweep(tmp_path, bars_csv, FakeTrainer(), record=_layout_record(tmp_path, per_cell=2000, batch=32)))
    assert sw._fitting_prefix([{"BATCH_SIZE": 32}, {"BATCH_SIZE": 64}]) == 2            # 2 x 4000 + 1100 fits
    assert sw._fitting_prefix([{"BATCH_SIZE": 32}, {"BATCH_SIZE": 128}]) == 1           # 2 x 8000 + 1100 does not
    (ev,) = sw.record["parallel_events"]
    assert ev["kind"] == "memory_split" and ev["launched_together"] == 1 and ev["batch_sizes"] == [32, 128]
    assert "estimate" in ev["check"]["per_cell_source"]


def test_a_sweep_searching_a_batch_too_large_for_two_cells_launches_them_one_at_a_time(tmp_path, bars_csv):
    pytest.importorskip("optuna")
    sw = _sweep(tmp_path, bars_csv, FakeTrainer(), record=_layout_record(tmp_path, per_cell=2000, batch=32),
                search={"BATCH_SIZE": {"low": 200, "high": 256}, "LR": {"low": 1e-4, "high": 1e-2, "log": True}})
    res = sw.run()
    assert res.state == "complete" and sw.launcher.batches and all(len(b) == 1 for b in sw.launcher.batches)
    doc = json.loads(sw.summary_path.read_text(encoding="utf-8"))
    assert {e["kind"] for e in doc["parallel_events"]} == {"memory_split"}


# ------------------------------------------------------------------ (3, the record's part) its history
def test_the_layout_record_carries_its_history_with_the_current_value_marked():
    doc = json.loads(RECORD.read_text(encoding="utf-8"))
    assert "history_rule" in doc
    for name, entry in doc["layouts"].items():
        cur = [h for h in entry["history"] if h.get("current")]
        assert len(cur) == 1, name
        for k in ("per_cell_gpu_mib", "per_cell_batch_size", "allowed_n"):
            assert cur[0][k] == entry[k], (name, k)
    assert doc["layouts"]["reference"]["per_cell_gpu_mib"] == 3282                    # NT-424 c3, today's cell
    assert [h["per_cell_gpu_mib"] for h in doc["layouts"]["reference"]["history"]] == [2731, 3282]
    assert GP.load_parallel_record(RECORD, Scenario.from_yaml(REPO / "configs" / "scenarios" / "reference.yaml")
                                   .base())["history"][0]["source"].startswith("NT-035")


# ------------------------------------------------------------------ (4) the line catches NT-356's 1.85x
def _r(epoch, sps, t, secs, done=False):
    return {"epoch": epoch, "sec_per_step": sps, "time": t, "epoch_seconds": secs, "done": done}


def test_the_line_fires_at_nt356s_slowdown_and_not_at_nt035s_healthy_pairs():
    w = GP.StepRateWatch(0.01, 2)
    ev = None
    for k in range(1, 20):                                  # QA's watch_edges case 2: 1.85x lone, both cells
        t = 1000.0 + 40 * k
        ev = w.observe({"a": _r(k, 0.0185, t, 40.0), "b": _r(k, 0.0185, t, 40.0)}, t)
        if ev:
            break
    assert ev and ev["slow_for_s"] >= 120.0 and ev["slowdown_line"] == 1.5
    for factor, n in ((0.95, 2), (1.06, 3), (1.3, 2), (1.45, 3)):      # NT-035's pairs and triples, with margin
        w = GP.StepRateWatch(0.01, n)
        assert all(w.observe({"a": _r(k, 0.01 * factor, 1000.0 + 40 * k, 40.0)}, 1000.0 + 40 * k) is None
                   for k in range(1, 30)), factor


# ------------------------------------------------------------------ (5) finished cells, a flat record, a resume
def test_a_finished_cell_stops_counting_toward_the_hold():
    w = GP.StepRateWatch(0.01, 2)
    cells = {"a": _r(3, 0.025, 1000.0, 40.0, done=True), "b": _r(1, 0.012, 1000.0, 40.0)}
    for now in (1000.0, 1015.0, 1030.0, 1060.0, 1090.0, 1100.0, 1200.0):    # QA's watch_edges case 1
        cells["b"] = _r(1 + int((now - 1000) // 40), 0.012, now, 40.0)
        assert w.observe(cells, now) is None
    # the same slow last epoch while the cell still runs does count
    w = GP.StepRateWatch(0.01, 2)
    assert w.observe({"a": _r(3, 0.025, 1000.0, 40.0)}, 1100.0) is not None
    # a cell that is no longer read drops out
    w = GP.StepRateWatch(0.01, 2)
    w.observe({"a": _r(3, 0.025, 1000.0, 40.0)}, 1000.0)
    w.observe({}, 1050.0)
    assert w.observe({"a": _r(4, 0.025, 1090.0, 40.0)}, 1100.0) is None and w._slow_since["a"] == 1050.0


def test_read_cell_epochs_marks_a_finished_cell(tmp_path):
    for name, finished in (("x-t0001__f-2__s0-a", True), ("x-t0001__f-1__s0-a", False)):
        d = tmp_path / name
        d.mkdir()
        (d / "metrics.jsonl").write_text(json.dumps(_r(1, 0.1, 100.0, 10.0)) + "\n", encoding="utf-8")
        if finished:
            (d / "result.json").write_text("{}", encoding="utf-8")
    got = GP.read_cell_epochs(tmp_path, ["t0001"], since=0.0)
    assert got["x-t0001__f-2__s0-a"]["done"] is True and got["x-t0001__f-1__s0-a"]["done"] is False


def test_a_flat_records_peak_is_not_charged_the_desktop_twice(tmp_path):
    old = REPO / "runs" / "experiments" / "gpu_measurements_v1" / "parallel_n.json"
    rec = GP.load_parallel_record(old)
    assert rec["per_cell_gpu_mib"] == 3731 - GP.DESKTOP_IDLE_MIB and rec["per_cell_batch_size"] == 256
    res = GP.memory_check(3, rec, CARD)                     # QA: 3 x 3,731 + 1,100 > 12,282 was a false refusal
    assert res["ok"] and res["need_mib"] == 3 * 2731 + 1100


def test_a_resume_under_a_record_that_no_longer_allows_n_says_why(tmp_path, bars_csv):
    pytest.importorskip("optuna")
    flat = tmp_path / "parallel_n.json"
    flat.write_text(json.dumps({"allowed_n": 2, "utilization": {"1": {"peak_fb_mb": 3000}}}), encoding="utf-8")
    sw = _sweep(tmp_path, bars_csv, FakeTrainer(), record=flat, n_trials=2)
    sw.run()
    nomatch = _layout_record(tmp_path / "new", keys={"CSV_PATH": "other.csv"})
    sw2 = _sweep(tmp_path, bars_csv, FakeTrainer(), record=nomatch, n_trials=4, resume=True)
    with pytest.raises(SweepError) as exc:
        sw2.run()
    msg = str(exc.value)
    assert "allows N = 1" in msg and "This sweep was launched on" in msg and str(flat) in msg
    assert "--parallel 1" in msg and "since NT-422" in msg
    # without --resume there is no note
    assert _sweep(tmp_path / "c", bars_csv, FakeTrainer(), record=nomatch)._resume_note({}) == ""
