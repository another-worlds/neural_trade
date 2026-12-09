"""NT-422: parallel GPU cells: the allowed N per layout, the card-memory rule, and the step-rate collapse watch.

No test touches a GPU: nvidia-smi, the card and the cells' readings are stubbed (the suite runs with
CUDA_VISIBLE_DEVICES=-1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from neural_trade.core.config import Config
from neural_trade.experiments import gpu_parallel as GP
from neural_trade.experiments.scenario import Scenario
from neural_trade.experiments.sweep import (
    DEFAULT_PARALLEL_RECORD, GpuStatus, Sweep, SweepError, SweepOptions, load_parallel_record)
from neural_trade.experiments.store import RunStore
from tests.test_sweep import FakeTrainer, Launcher, Monitor, free_gpu, scenario_dict

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "runs" / "experiments" / "gpu_measurements_v1" / "parallel_by_layout.json"
CARD = {"status": "ok", "total_mib": 12282.0, "used_mib": 1050.0, "name": "NVIDIA GeForce RTX 4070 Ti"}


@pytest.fixture(scope="module")
def bars_csv(tmp_path_factory, synthetic_bars):
    path = tmp_path_factory.mktemp("nt422_data") / "bars.csv"
    synthetic_bars.to_csv(path, index=False)
    return path


def binance_timed_config() -> Config:
    """The config of NT-356's cells (runs/experiments/monitor_v5/cell_specs), on today's defaults."""
    import yaml

    spec = yaml.safe_load((REPO / "runs" / "experiments" / "monitor_v5" / "cell_specs"
                           / "monitor_v5_cal_a__probe__f-2__s0.yaml").read_text(encoding="utf-8"))
    return Config.from_yaml(REPO / "configs" / "default.yaml").override(**spec["overrides"])


# ------------------------------------------------------------------ (3) the allowed N per layout
def test_the_allowed_n_is_recorded_per_layout_and_the_reference_keeps_nt035s_levels():
    assert Path(DEFAULT_PARALLEL_RECORD).name == RECORD.name and RECORD.is_file()
    ref = load_parallel_record(RECORD, Scenario.from_yaml(REPO / "configs" / "scenarios" / "reference.yaml").base())
    old = json.loads((RECORD.parent / "parallel_n.json").read_text(encoding="utf-8"))
    assert ref["found"] and ref["layout"] == "reference" and old["allowed_n"] == 3
    assert ref["allowed_n"] == 1 and ref["per_cell_gpu_mib"] == 3282                       # NT-424 c3: N = 2 gains 1.06x
    assert ref["utilization"] == old["utilization"]                                         # NT-035's levels, kept
    timed = load_parallel_record(RECORD, binance_timed_config())
    assert timed["layout"] == "binance_timed" and timed["allowed_n"] == 1                   # NT-356's evidence
    assert timed["per_cell_gpu_mib"] == 9435 and timed["utilization"] == {}


def test_a_layout_without_an_entry_or_without_a_config_gets_n1_and_a_flat_record_reads_as_before(tmp_path):
    other = load_parallel_record(RECORD, binance_timed_config().override(BATCH_SIZE=512))
    assert other["allowed_n"] == 1 and not other["found"] and other["layout"] is None and "matches none" in other["note"]
    assert load_parallel_record(RECORD)["allowed_n"] == 1                                    # no config: unknown layout
    assert load_parallel_record(tmp_path / "missing.json", Config())["allowed_n"] == 1
    flat = tmp_path / "flat.json"
    flat.write_text(json.dumps({"allowed_n": 3, "utilization": {"1": {"peak_fb_mb": 3731}}}), encoding="utf-8")
    rec = load_parallel_record(flat, Config())
    assert rec["allowed_n"] == 3 and rec["found"] and rec["per_cell_gpu_mib"] == 2731        # one global record (NT-424: less the desktop)


# ------------------------------------------------------------------ (1) the card-memory rule
def test_two_binance_timed_cells_are_refused_on_the_card_and_three_reference_cells_fit():
    timed = load_parallel_record(RECORD, binance_timed_config())
    two = GP.memory_check(2, timed, CARD)
    assert not two["ok"] and two["need_mib"] == 2 * 9435 + 1100 and two["max_n"] == 1
    assert "over the card's 12282 MiB" in two["reason"] and "at most N = 1" in two["reason"]
    assert GP.memory_check(1, timed, CARD)["ok"]                                              # one cell: no rule
    ref = load_parallel_record(RECORD, Config())
    three = GP.memory_check(3, ref, CARD)
    assert three["ok"] and three["need_mib"] == 3 * 3282 + 1100 and three["max_n"] == 3
    busy = GP.memory_check(3, ref, {**CARD, "used_mib": 4500.0})                              # memory already in use
    assert not busy["ok"] and busy["reserve_mib"] == 4500.0


def test_without_a_measured_per_cell_need_a_cell_counts_as_tensorflows_pool_so_n2_is_refused():
    rec = {"allowed_n": 3, "per_cell_gpu_mib": None, "per_cell_source": None}
    res = GP.memory_check(2, rec, CARD)
    assert not res["ok"] and "TensorFlow's pool" in res["per_cell_source"] and res["max_n"] == 1


def test_the_card_comes_from_nvidia_smi_else_the_records_card_and_a_cpu_run_skips_the_rule():
    timed = load_parallel_record(RECORD, binance_timed_config())
    assert GP.memory_check(2, timed, {"status": "cpu"})["ok"]
    failed = {"status": "failed", "error": "boom"}
    res = GP.memory_check(2, timed, failed)
    assert not res["ok"] and res["total_mib"] == 12282 and "card_mib" in res["total_source"]
    res = GP.memory_check(2, {"per_cell_gpu_mib": 100.0}, failed)
    assert not res["ok"] and "the card's memory is unknown" in res["reason"]


def _stub_smi(tmp_path, line):
    script = tmp_path / "smi_stub.py"
    script.write_text("import sys, pathlib\n"
                      f"pathlib.Path({str(tmp_path / 'called.txt')!r}).write_text(' '.join(sys.argv[1:]))\n"
                      f"print({line!r})\n", encoding="utf-8")
    return [sys.executable, str(script)]


def test_read_card_memory_reads_total_and_used_through_gpu_regimes_query(tmp_path, monkeypatch):
    assert GP.read_card_memory()["status"] == "cpu"                       # the suite: CUDA_VISIBLE_DEVICES=-1
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    card = GP.read_card_memory(smi_cmd=_stub_smi(tmp_path, "12282, 1050, NVIDIA GeForce RTX 4070 Ti"))
    assert card == {"status": "ok", "total_mib": 12282.0, "used_mib": 1050.0, "name": "NVIDIA GeForce RTX 4070 Ti"}
    assert "--query-gpu=memory.total,memory.used,name" in (tmp_path / "called.txt").read_text()
    bad = GP.read_card_memory(smi_cmd=[str(tmp_path / "no_such_smi")])
    assert bad["status"] == "failed" and bad["error"]


# ------------------------------------------------------------------ the sweep refuses before anything trains
def _layout_record(tmp_path, *, per_cell, allowed=2, card=12282):
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / "by_layout.json"
    p.write_text(json.dumps({"card_mib": card, "layouts": {"tiny": {
        "keys": {"CSV_PATH": "bars.csv", "BATCH_SIZE": 32}, "allowed_n": allowed, "per_cell_gpu_mib": per_cell,
        "per_cell_source": "stub"}}}), encoding="utf-8")
    return p


def _sweep(tmp_path, csv, *, record, card=None, n_trials=4, parallel=2, rate_monitor_factory=None, resume=False):
    trainer = FakeTrainer()
    state = {"running": False}
    sw = Sweep(Scenario.from_dict(scenario_dict(csv)), RunStore(tmp_path / "runs"),
               SweepOptions(n_trials=n_trials, parallel=parallel, parallel_record=str(record), sec_per_step=0.01,
                            overhead_s=1.0, top_k=1, rerun_seeds=1, resume=resume),
               trainer=trainer, gpu_check=free_gpu, monitor_factory=Monitor(), sleep=lambda s: None,
               announce=lambda t: None, card_memory=lambda: dict(card or CARD),
               rate_monitor_factory=rate_monitor_factory)
    sw.launcher = Launcher(trainer, state)
    return sw, trainer


def test_a_sweep_refuses_n_cells_that_do_not_fit_the_card_before_anything_trains(tmp_path, bars_csv):
    pytest.importorskip("optuna")
    sw, trainer = _sweep(tmp_path, bars_csv, record=_layout_record(tmp_path, per_cell=9435))
    with pytest.raises(SweepError, match="refused: 2 cells need 2 x 9435 MiB"):
        sw.run()
    assert trainer.calls == [] and sw.launcher.batches == [] and not (tmp_path / "runs" / "sweeps").exists()
    sw2, _ = _sweep(tmp_path / "b", bars_csv, record=_layout_record(tmp_path / "b", per_cell=9435, allowed=1))
    with pytest.raises(SweepError, match="layout 'tiny'.*allows N = 1"):
        sw2.run()


def test_a_sweep_whose_cells_fit_records_the_check_and_runs_in_parallel(tmp_path, bars_csv):
    pytest.importorskip("optuna")
    sw, trainer = _sweep(tmp_path, bars_csv, record=_layout_record(tmp_path, per_cell=2000))
    res = sw.run()
    assert res.state == "complete" and len([b for b in sw.launcher.batches if len(b) == 2]) == 2
    mem = sw.record["memory_check"]
    assert mem["ok"] and mem["need_mib"] == 2 * 2000 + 1100 and sw.record["layout"] == "tiny"


# ------------------------------------------------------------------ (2) the step-rate collapse watch
def _r(epoch, sps, t, secs):
    return {"epoch": epoch, "sec_per_step": sps, "time": t, "epoch_seconds": secs}


def test_the_watch_skips_the_first_epoch_and_names_a_collapse_held_for_the_set_time():
    w = GP.StepRateWatch(0.1, 2, hold_s=120.0)                     # the line (NT-424): 1.5 x 0.1 s/step
    assert w.line_sec_per_step == pytest.approx(0.15)
    assert w.observe({"a": _r(0, 0.9, 1000.0, 500.0)}, 1000.0) is None          # epoch 0 (graph build): not judged
    assert w.observe({"a": _r(1, 0.25, 1060.0, 60.0)}, 1060.0) is None          # slow for 60 s of the 120
    assert w.observe({"a": _r(1, 0.25, 1060.0, 60.0)}, 1100.0) is None          # 100 s
    ev = w.observe({"a": _r(1, 0.25, 1060.0, 60.0), "b": _r(1, 0.14, 1090.0, 40.0)}, 1125.0)
    assert ev and ev["kind"] == GP.COLLAPSE and ev["cell"] == "a" and ev["slow_for_s"] == 125.0
    assert ev["rate_ratio"] == pytest.approx(0.4) and set(ev["readings"]) == {"a", "b"}
    assert w.observe({"a": _r(2, 0.1, 1200.0, 30.0)}, 1200.0) is ev              # the first event is kept


def test_a_fast_epoch_ends_a_slow_stretch_and_the_line_does_not_depend_on_n():
    w = GP.StepRateWatch(0.1, 2, hold_s=120.0)
    w.observe({"a": _r(1, 0.25, 1060.0, 60.0)}, 1060.0)
    w.observe({"a": _r(2, 0.12, 1090.0, 30.0)}, 1090.0)                         # back under the line
    assert w.observe({"a": _r(3, 0.25, 1150.0, 60.0)}, 1170.0) is None           # a new stretch: 80 s
    assert GP.StepRateWatch(0.1, 3).line_sec_per_step == pytest.approx(0.15)       # NT-424: the same line at any N
    # one epoch that itself took longer than the hold time at a collapsed rate is a collapse at once
    assert GP.StepRateWatch(0.1, 2).observe({"a": _r(1, 0.5, 2000.0, 300.0)}, 2000.0)["slow_for_s"] == 300.0


def test_the_monitor_polls_stubbed_readings_on_a_thread_and_reports_at_stop():
    readings = iter([{}, {"a": _r(1, 0.5, 2000.0, 300.0)}])
    mon = GP.StepRateMonitor(GP.StepRateWatch(0.1, 2), lambda: next(readings, {}), poll_s=0.01, clock=lambda: 2000.0)
    mon.start()
    import time

    deadline = time.time() + 10
    while mon.watch.event is None and time.time() < deadline:
        time.sleep(0.01)
    ev = mon.stop()
    assert ev and ev["cell"] == "a" and mon.polls >= 2


def test_read_cell_epochs_reads_each_running_cells_last_epoch(tmp_path):
    def cell(name, recs):
        d = tmp_path / name
        d.mkdir()
        (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")

    cell("20261209T000000Z-ab-cd-t0001__f-2__s0-ef", [_r(0, 0.5, 100.0, 50.0), _r(1, 0.3, 130.0, 30.0)])
    cell("20261209T000000Z-ab-cd-t0002__f-2__s0-ef", [_r(0, 0.5, 50.0, 50.0)])       # older than the batch
    cell("20261209T000000Z-ab-cd-t0003__f-2__s0-ef", [_r(0, 0.5, 120.0, 50.0)])      # another variant
    (tmp_path / "20261209T000000Z-ab-cd-t0001__f-1__s0-ef").mkdir()                   # no metrics.jsonl yet
    got = GP.read_cell_epochs(tmp_path, ["t0001", "t0002"], since=90.0)
    assert list(got) == ["20261209T000000Z-ab-cd-t0001__f-2__s0-ef"] and got[next(iter(got))]["epoch"] == 1
    assert GP.read_cell_epochs(tmp_path / "missing", ["t0001"], since=0.0) == {}


class StubRates:
    """Stands in for the step-rate monitor: reports a collapse at the stop of the first ``collapse_on`` batches."""

    def __init__(self, collapse_on=1):
        self.collapse_on, self.batches = collapse_on, []

    def __call__(self, variants, since):
        self.batches.append(list(variants))
        n = len(self.batches)
        outer = self

        class Mon:
            def start(self):
                return self

            def stop(self):
                if n <= outer.collapse_on:
                    return {"cell": f"{variants[0]}__f-2__s0", "sec_per_step": 0.05, "lone_sec_per_step": 0.01,
                            "epoch": 1}
                return None
        return Mon()


def test_a_collapse_is_recorded_and_stops_further_parallel_launches_also_after_resume(tmp_path, bars_csv):
    pytest.importorskip("optuna")
    rates = StubRates()
    rec = _layout_record(tmp_path, per_cell=2000)
    sw, trainer = _sweep(tmp_path, bars_csv, record=rec, n_trials=4, rate_monitor_factory=rates)
    res = sw.run()
    assert res.state == "complete" and len(res.trials) == 4
    assert [len(b) for b in sw.launcher.batches] == [2]                    # one parallel batch, then one at a time
    assert rates.batches == [["t0000", "t0001"]]                           # no watch while one cell runs
    assert len(trainer.calls) == len(set(trainer.calls))                   # no cell trained twice
    doc = json.loads(sw.summary_path.read_text(encoding="utf-8"))
    (ev,) = doc["parallel_events"]
    assert ev["kind"] == GP.COLLAPSE and ev["parallel_before"] == 2 and ev["parallel_after"] == 1
    assert ev["layout"] == "tiny" and doc["parallel_now"] == 1
    # a resumed sweep keeps to one trial at a time
    sw2, _ = _sweep(tmp_path, bars_csv, record=rec, n_trials=6, rate_monitor_factory=StubRates(collapse_on=0),
                    resume=True)
    res2 = sw2.run()
    assert len(res2.trials) == 6 and sw2.launcher.batches == [] and sw2._n == 1


def test_no_collapse_keeps_the_parallel_batches(tmp_path, bars_csv):
    pytest.importorskip("optuna")
    rates = StubRates(collapse_on=0)
    sw, _ = _sweep(tmp_path, bars_csv, record=_layout_record(tmp_path, per_cell=2000), rate_monitor_factory=rates)
    res = sw.run()
    assert res.state == "complete" and [len(b) for b in sw.launcher.batches] == [2, 2, 1]   # the re-run: one trial
    assert len(rates.batches) == 2 and json.loads(sw.summary_path.read_text(encoding="utf-8"))["parallel_events"] == []


def test_the_default_watch_reads_the_sweeps_own_cells(tmp_path, bars_csv):
    """Without an injected factory the sweep builds a StepRateMonitor over its scenario directory, the lone cell's
    rate being the sweep's sec_per_step."""
    pytest.importorskip("optuna")
    sw, _ = _sweep(tmp_path, bars_csv, record=_layout_record(tmp_path, per_cell=2000))
    sw._sps, sw._n = 0.01, 2
    mon = sw._rate_monitor(["t0000", "t0001"], 0.0)
    sw._baselines = {"t0000": {"sec_per_step": 0.01}, "t0001": None}                # NT-424: each cell's own baseline
    assert isinstance(mon, GP.StepRateMonitor) and mon.watch.n == 2
    assert mon.watch._lone_of("x-t0000__f-2__s0-a") == 0.01 and mon.watch._lone_of("x-t0001__f-2__s0-a") is None
    assert mon.read() == {}                                                 # nothing has run yet
    assert isinstance(GpuStatus(True), GpuStatus)
