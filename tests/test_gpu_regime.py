"""NT-416: every run records the machine's GPU regime (the PCIe link under load, a synced-call latency) in env.json.

The GPU and nvidia-smi are stubbed: the suite runs with CUDA_VISIBLE_DEVICES=-1 and no test touches a GPU."""
from __future__ import annotations

import json
import logging
import sys
import time

import pytest

from neural_trade.utils import gpu_regime as GR

SLOW_LINE = "0, 2026/12/06 00:08:51.100, 00000000:01:00.0, P2, 2610, 42, 1, 4, 8, 16, NVIDIA GeForce RTX 4070 Ti"
FAST_LINE = "0, 2026/12/06 00:08:51.100, 00000000:01:00.0, P2, 2610, 42, 4, 4, 16, 16, NVIDIA GeForce RTX 4070 Ti"
GPUS = ["/physical_device:GPU:0"]


def _stub_smi(tmp_path, body: str):
    """A stand-in for nvidia-smi: a Python script; it writes its argv to called.txt."""
    script = tmp_path / "smi_stub.py"
    script.write_text("import sys, pathlib, time\n"
                      f"pathlib.Path({str(tmp_path / 'called.txt')!r}).write_text(' '.join(sys.argv[1:]))\n"
                      + body, encoding="utf-8")
    return [sys.executable, str(script)]


def _printing(tmp_path, line: str):
    return _stub_smi(tmp_path, f"print({line!r})\n")


def _stub_gpu(delay: float = 0.0003):
    calls = []

    def make():
        def call():
            calls.append(1)
            time.sleep(delay)
        return call
    return make, calls


def test_a_gpu_run_records_the_link_under_load_and_the_synced_call_latency(tmp_path):
    make, calls = _stub_gpu()
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_printing(tmp_path, SLOW_LINE))
    assert rec["status"] == "ok" and rec["gpu"] is True
    g = rec["pcie"]["gpus"][0]
    assert (g["link_gen"], g["link_width"], g["link_gen_max"], g["link_width_max"]) == (1, 8, 4, 16)
    assert g["link_full"] is False and g["pstate"] == "P2" and g["utilization_gpu_pct"] == 42
    assert g["name"] == "NVIDIA GeForce RTX 4070 Ti" and g["smi_timestamp"] == "2026/12/06 00:08:51.100"
    # each reading carries its time and how it was taken
    for part in ("pcie", "synced_call"):
        assert rec[part]["status"] == "ok" and rec[part]["taken_utc"] and rec[part]["method"]
    assert "while this process ran the synced call" in rec["pcie"]["method"]
    assert "--query-gpu=" + ",".join(GR.SMI_FIELDS) in (tmp_path / "called.txt").read_text()
    sc = rec["synced_call"]
    assert sc["n_calls"] > 10 and 200 <= sc["median_us"] < 20000 and sc["p10_us"] <= sc["median_us"] <= sc["p90_us"]
    assert rec["started_utc"] and "init_s" in rec
    # the reading ran under the warm-up's load: calls continued while nvidia-smi ran
    assert len(calls) > sc["n_calls"] - 1
    json.dumps(rec)                                     # env.json-serialisable


def test_an_idle_first_sample_is_read_again_under_longer_load(tmp_path):
    make, _ = _stub_gpu()
    idle = SLOW_LINE.replace("P2, 2610, 42", "P8, 210, 0")
    counter = tmp_path / "n.txt"
    cmd = _stub_smi(tmp_path, f"p = pathlib.Path({str(counter)!r}); n = int(p.read_text()) if p.exists() else 0\n"
                              f"p.write_text(str(n + 1)); print({idle!r} if n == 0 else {FAST_LINE!r})\n")
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=cmd)
    assert rec["pcie"]["readings"] == 2 and counter.read_text() == "2"
    assert rec["pcie"]["first_reading"][0]["pstate"] == "P8"
    assert rec["pcie"]["gpus"][0]["pstate"] == "P2" and rec["pcie"]["gpus"][0]["link_full"] is True
    assert rec["seconds"] >= 2 * GR.WARMUP_S


def test_a_gpu_that_stays_idle_is_flagged_not_loaded_and_describe_says_so(tmp_path):
    """NT-419: both samples at P8 (the warm-up never lifted the card) must not read as an ``ok`` regime."""
    make, _ = _stub_gpu()
    idle = SLOW_LINE.replace("P2, 2610, 42", "P8, 210, 0")
    counter = tmp_path / "n.txt"
    cmd = _stub_smi(tmp_path, f"p = pathlib.Path({str(counter)!r}); n = int(p.read_text()) if p.exists() else 0\n"
                              f"p.write_text(str(n + 1)); print({idle!r})\n")
    seen = []
    handler = logging.Handler(logging.INFO)
    handler.emit = seen.append                  # the package logger does not propagate to caplog's root handler
    GR.log.addHandler(handler)
    try:
        rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=cmd)
    finally:
        GR.log.removeHandler(handler)
    # the INFO line carries the reason (the lead's addition to NT-419)
    assert any("NOT LOADED" in r.getMessage() and rec["reason"] in r.getMessage() for r in seen)
    assert counter.read_text() == "2" and rec["pcie"]["readings"] == 2
    assert rec["pcie"]["status"] == "ok" and rec["synced_call"]["status"] == "ok"
    assert rec["loaded"] is False and rec["status"] == "partial"
    assert "P8" in rec["reason"] and "idle" in rec["reason"]
    line = GR.describe(rec)
    assert line.startswith("partial: NOT LOADED") and "gen 1 x8 of gen 4 x16 at P8" in line
    json.dumps(rec)


def test_an_idle_sample_with_a_failed_call_is_also_flagged(tmp_path):
    def make():
        def call():
            raise RuntimeError("CUDA_ERROR_LAUNCH_FAILED")
        return call
    idle = SLOW_LINE.replace("P2, 2610, 42", "P5, 600, 0")
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_printing(tmp_path, idle))
    assert rec["loaded"] is False and rec["status"] == "partial" and "P5" in rec["reason"]
    assert "NOT LOADED" in GR.describe(rec)


def test_a_loaded_reading_says_loaded_and_has_no_reason(tmp_path):
    make, _ = _stub_gpu()
    for line in (SLOW_LINE, SLOW_LINE.replace("P2, 2610, 42", "P4, 2000, 10")):
        rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_printing(tmp_path, line))
        assert rec["loaded"] is True and rec["status"] == "ok" and "reason" not in rec
        assert "NOT LOADED" not in GR.describe(rec)


def test_loaded_is_unknown_when_the_link_was_not_read_or_has_no_pstate(tmp_path):
    make, _ = _stub_gpu()
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_stub_smi(tmp_path, "sys.exit(3)\n"))
    assert rec["loaded"] is None and "reason" not in rec
    no_pstate = SLOW_LINE.replace("P2, 2610, 42", "[N/A], 2610, 42")
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_printing(tmp_path, no_pstate))
    assert rec["loaded"] is None and rec["status"] == "ok"


def test_a_loaded_first_sample_is_read_once(tmp_path):
    make, _ = _stub_gpu()
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_printing(tmp_path, SLOW_LINE))
    assert rec["pcie"]["readings"] == 1 and "first_reading" not in rec["pcie"]


def test_a_full_link_reads_as_full(tmp_path):
    make, _ = _stub_gpu()
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_printing(tmp_path, FAST_LINE))
    assert rec["pcie"]["gpus"][0]["link_full"] is True
    assert "gen 4 x16 of gen 4 x16" in GR.describe(rec)


def test_the_cost_is_well_under_a_second_and_bounded(tmp_path):
    make, _ = _stub_gpu()
    t = time.perf_counter()
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_printing(tmp_path, SLOW_LINE))
    wall = time.perf_counter() - t
    assert rec["seconds"] <= wall + 1e-3
    assert wall < 2 * GR.WARMUP_S + 1.0      # at most two warm-ups and two nvidia-smi calls (a Python stub here)


def test_a_cpu_run_records_no_gpu_and_never_calls_nvidia_smi(tmp_path):
    make, calls = _stub_gpu()
    rec = GR.gpu_regime([], make_call=make, smi_cmd=_printing(tmp_path, SLOW_LINE))
    assert rec["status"] == "no_gpu" and rec["gpu"] is False
    assert not calls and not (tmp_path / "called.txt").exists()
    assert rec["seconds"] < 0.05
    assert GR.describe(rec) == "no_gpu"


def test_missing_nvidia_smi_is_recorded_not_raised(tmp_path):
    make, _ = _stub_gpu()
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=[str(tmp_path / "no_such_nvidia_smi.exe")])
    assert rec["status"] == "partial"
    assert rec["pcie"]["status"] == "failed" and rec["pcie"]["error"]
    assert rec["synced_call"]["status"] == "ok" and rec["synced_call"]["n_calls"] > 0
    assert "PCIe not read" in GR.describe(rec)


def test_a_failing_nvidia_smi_is_recorded_with_its_message(tmp_path):
    make, _ = _stub_gpu()
    cmd = _stub_smi(tmp_path, "sys.stderr.write('NVIDIA-SMI has failed'); sys.exit(9)\n")
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=cmd)
    assert rec["pcie"]["status"] == "failed" and "exit 9" in rec["pcie"]["error"]
    assert "NVIDIA-SMI has failed" in rec["pcie"]["error"]


def test_a_hanging_nvidia_smi_is_killed_at_its_timeout(tmp_path):
    make, _ = _stub_gpu()
    cmd = _stub_smi(tmp_path, "time.sleep(30)\n")
    t = time.perf_counter()
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=cmd, smi_timeout_s=0.5)
    assert time.perf_counter() - t < 5
    assert rec["pcie"]["status"] == "failed" and "TimeoutError" in rec["pcie"]["error"]
    assert rec["status"] == "partial"


def test_unparseable_output_is_a_failed_reading(tmp_path):
    make, _ = _stub_gpu()
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_printing(tmp_path, "garbage"))
    assert rec["pcie"]["status"] == "failed" and "fields" in rec["pcie"]["error"]


def test_a_failing_gpu_call_still_reads_the_link_and_says_it_was_unloaded(tmp_path):
    def make():
        def call():
            raise RuntimeError("CUDA_ERROR_LAUNCH_FAILED")
        return call
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_printing(tmp_path, SLOW_LINE))
    assert rec["status"] == "partial"
    assert rec["synced_call"]["status"] == "failed" and "CUDA_ERROR_LAUNCH_FAILED" in rec["synced_call"]["error"]
    assert rec["pcie"]["status"] == "ok" and "NO load" in rec["pcie"]["method"]


def test_a_failing_gpu_setup_is_recorded(tmp_path):
    def make():
        raise ImportError("no tensorflow")
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_printing(tmp_path, SLOW_LINE))
    assert rec["synced_call"]["status"] == "failed" and "no tensorflow" in rec["synced_call"]["error"]


def test_listing_gpus_that_fails_is_recorded(monkeypatch):
    def boom():
        raise RuntimeError("driver gone")
    monkeypatch.setattr(GR, "_list_gpus", boom)
    rec = GR.gpu_regime(None)
    assert rec["status"] == "failed" and "driver gone" in rec["error"]


def test_the_reading_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv("NT_GPU_REGIME", "off")
    make, calls = _stub_gpu()
    rec = GR.gpu_regime(GPUS, make_call=make, smi_cmd=_printing(tmp_path, SLOW_LINE))
    assert rec["status"] == "skipped" and not calls and not (tmp_path / "called.txt").exists()


def test_parse_smi_reads_not_available_fields_as_none():
    rows = GR.parse_smi("0, 2026/12/06 00:08:51.100, 00000000:01:00.0, P0, 2610, [N/A], [N/A], 4, 8, 16, Some, GPU\n\n")
    assert rows[0]["utilization_gpu_pct"] is None and rows[0]["link_gen"] is None
    assert rows[0]["link_full"] is None and rows[0]["name"] == "Some, GPU"
    with pytest.raises(ValueError):
        GR.parse_smi("\n")


def test_describe_a_run_before_nt416():
    assert "before NT-416" in GR.describe(None)


def test_the_real_synced_call_runs_without_random_ops(monkeypatch):
    """The TF call itself, on the CPU here (soft placement): it runs, and it leaves the global seed's state alone."""
    import tensorflow as tf

    monkeypatch.setattr(GR, "_CALL_CACHE", {})
    tf.random.set_seed(5)
    a = tf.random.uniform((3,)).numpy()
    tf.random.set_seed(5)
    call = GR._tf_synced_call()
    assert float(call()) == pytest.approx(256.0 * 256.0 / 256.0)    # sum of (A @ A), A = 1/256 everywhere
    assert GR._tf_synced_call() is call                              # cached per process
    b = tf.random.uniform((3,)).numpy()
    assert (a == b).all()


def test_run_context_writes_the_regime_into_env_json_on_a_cpu_run(tmp_path):
    from neural_trade.core.config import Config
    from neural_trade.experiments.run_context import RunContext

    ctx = RunContext.create(Config(), root=tmp_path / "runs")
    env = json.loads((ctx.run_dir / "env.json").read_text(encoding="utf-8"))
    assert env["gpu_regime"]["status"] == "no_gpu" and env["gpu_regime"]["gpu"] is False


def test_run_context_on_a_stubbed_gpu_records_the_link(tmp_path, monkeypatch):
    from neural_trade.core.config import Config
    from neural_trade.experiments import run_context as RC

    real = RC.fingerprint
    monkeypatch.setattr(RC, "fingerprint", lambda: {**real(), "gpus": GPUS})
    make, _ = _stub_gpu()
    monkeypatch.setattr(GR, "_tf_synced_call", make)
    monkeypatch.setattr(GR, "SMI_CMD", _printing(tmp_path, SLOW_LINE))
    ctx = RC.RunContext.create(Config(), root=tmp_path / "runs")
    env = json.loads((ctx.run_dir / "env.json").read_text(encoding="utf-8"))
    reg = env["gpu_regime"]
    assert reg["status"] == "ok" and reg["pcie"]["gpus"][0]["link_gen"] == 1
    assert reg["synced_call"]["median_us"] > 0


def test_run_context_never_fails_on_a_broken_reading(tmp_path, monkeypatch):
    from neural_trade.core.config import Config
    from neural_trade.experiments import run_context as RC

    real = RC.fingerprint
    monkeypatch.setattr(RC, "fingerprint", lambda: {**real(), "gpus": GPUS})

    def make():
        raise RuntimeError("no device")
    monkeypatch.setattr(GR, "_tf_synced_call", make)
    monkeypatch.setattr(GR, "SMI_CMD", [str(tmp_path / "missing_smi")])
    ctx = RC.RunContext.create(Config(), root=tmp_path / "runs")
    reg = json.loads((ctx.run_dir / "env.json").read_text(encoding="utf-8"))["gpu_regime"]
    assert reg["status"] == "failed" and reg["pcie"]["error"] and reg["synced_call"]["error"]
