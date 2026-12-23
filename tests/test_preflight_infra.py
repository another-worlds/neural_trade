"""NT-365 and NT-381: a census that the machine kills (memory) is not a finding about the config.

* The failures seen on this machine at the Windows commit limit (docs/RUNBOOK.md "Traps on this machine") are
  classified as ``infrastructure_error``: a DLL load failure ("paging file too small"), the exit codes 3221225477 and
  3221225725, ``ResourceExhaustedError`` and ``_ArrayMemoryError`` (also raised inside one knob's observation).
* Such a subprocess is retried once after a short wait; if it fails again the run stops with a message that names the
  machine, and ``preflight.json`` records it so.
* A failed census is never cached and never served back (an entry cached before NT-365 included).
* The processes that need one census key (a screen's shards) compute it once: the others wait on a lock file.
* A real violation is still blocked.

Every subprocess here is a fake (no TensorFlow model is built), so the file runs in seconds.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

DLL_TEXT = ("ImportError: DLL load failed while importing _pywrap_tensorflow_internal: "
            "Файл подкачки слишком мал для завершения операции.")
DLL_TEXT_EN = "ImportError: DLL load failed while importing _multiarray_umath: The paging file is too small"
ARRAY_TEXT = ("numpy.core._exceptions._ArrayMemoryError: Unable to allocate 1.2 GiB for an array with shape "
              "(1000, 160000) and data type float64")
RESOURCE_TEXT = "tensorflow.python.framework.errors_impl.ResourceExhaustedError: OOM when allocating tensor"
KNOBS = ["LAMBDA_POINT", "LR"]


@pytest.fixture
def cache(monkeypatch, tmp_path):
    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path))
    monkeypatch.setenv(pf.RETRY_WAIT_ENV, "0")
    return tmp_path


def _clean_part(fields=KNOBS):
    return {"fields": {n: {"status": "effect"} for n in fields}, "findings": [], "knobs": len(fields), "seconds": 0.1,
            "used_fields": list(fields), "seed": pf.CENSUS_SEED, "batch": 12}


def _fake_popen(plan, started):
    """A Popen stand-in: ``plan(n)`` gives the n-th launch's (returncode, stderr, output dict or None)."""
    class _Fake:
        def __init__(self, cmd, **kw):
            started.append(cmd)
            self.returncode, self._err, data = plan(len(started))
            if data is not None:
                Path(cmd[5]).write_text(json.dumps(data), encoding="utf-8")

        def communicate(self, timeout=None):
            return "", self._err

        def kill(self):
            pass
    return _Fake


# ------------------------------------------------------------------------------------------- the classification
@pytest.mark.parametrize("rc, text", [(1, DLL_TEXT), (1, DLL_TEXT_EN), (3221225477, ""), (3221225725, ""),
                                      (-1073741819, ""), (1, ARRAY_TEXT), (1, RESOURCE_TEXT),
                                      (None, "ResourceExhaustedError: OOM when allocating tensor")])
def test_the_machines_failures_are_classified_apart_from_a_finding(rc, text):
    assert pf.is_infrastructure_failure(rc, text)


@pytest.mark.parametrize("rc, text", [(3, "boom"), (1, "ValueError: LOOKBACK must be positive"), (0, ""),
                                      (1, "KeyError: 'LAMBDA_FOO'")])
def test_an_ordinary_failure_is_not_the_machines(rc, text):
    assert not pf.is_infrastructure_failure(rc, text)


def test_exceptions_raised_in_a_knob_are_classified_by_type():
    import numpy as np
    from tensorflow.python.framework import errors

    array_error = np.core._exceptions._ArrayMemoryError((10 ** 6, 10 ** 6), np.dtype("float64"))
    assert pf.is_infrastructure_exception(array_error)
    assert pf.is_infrastructure_exception(errors.ResourceExhaustedError(None, None, "OOM when allocating"))
    assert pf.is_infrastructure_exception(MemoryError())
    assert not pf.is_infrastructure_exception(ValueError("a real defect"))
    assert not pf.is_infrastructure_exception(RuntimeError("shapes do not match"))


# ------------------------------------------------------------------------------- inside one knob (in process)
def _census_with_knob_error(monkeypatch, exc_factory, step_error=None):
    class _FakeCensus:
        def __init__(self, cfg, batch=12, step=True):
            self.reads, self.loss_reads, self.opt_reads, self.step_reads = set(), set(), set(), set()
            self.seed, self.step_error = pf.CENSUS_SEED, step_error

        def knob(self, spec):
            if spec.name == "LR":
                raise exc_factory()
            return {"status": "effect"}

    monkeypatch.setattr(pf, "_Census", _FakeCensus)
    monkeypatch.setattr("neural_trade.registries.load_all", lambda *a, **k: None)
    return pf.census(Config(), fields=KNOBS)


def test_a_resource_exhausted_error_in_a_knob_is_the_machines(monkeypatch):
    from tensorflow.python.framework import errors

    res = _census_with_knob_error(monkeypatch, lambda: errors.ResourceExhaustedError(None, None, "OOM"))
    assert [(f["kind"], f["field"]) for f in res["findings"]] == [(pf.INFRA_KIND, "LR")]
    assert "not because of the config" in res["findings"][0]["message"]
    assert res["fields"]["LR"]["status"] == pf.INFRA_KIND and res["fields"]["LAMBDA_POINT"]["status"] == "effect"


def test_an_array_memory_error_in_a_knob_is_the_machines(monkeypatch):
    import numpy as np

    res = _census_with_knob_error(
        monkeypatch, lambda: np.core._exceptions._ArrayMemoryError((10 ** 6, 10 ** 6), np.dtype("float64")))
    assert [(f["kind"], f["field"]) for f in res["findings"]] == [(pf.INFRA_KIND, "LR")]


def test_a_real_exception_in_a_knob_stays_a_census_error(monkeypatch):
    res = _census_with_knob_error(monkeypatch, lambda: ValueError("a real defect"))
    assert [(f["kind"], f["field"]) for f in res["findings"]] == [("census_error", "LR")]


def test_a_training_step_killed_for_memory_is_the_machines(monkeypatch):
    res = _census_with_knob_error(monkeypatch, lambda: ValueError("x"),
                                  step_error="ResourceExhaustedError: OOM when allocating tensor")
    kinds = {f["field"]: f["kind"] for f in res["findings"]}
    assert kinds == {"(train_step)": pf.INFRA_KIND, "LR": "census_error"}


# ----------------------------------------------------------------------------- the retry of a census subprocess
@pytest.mark.parametrize("first", [
    (1, DLL_TEXT, None),
    (3221225477, "", None),
    (3221225725, "", None),
    (1, ARRAY_TEXT, None),
    (1, RESOURCE_TEXT, None),
    # the subprocess finished, but a knob inside it ran out of memory (an in-process ResourceExhaustedError)
    (0, "", {**_clean_part(), "findings": [{"kind": pf.INFRA_KIND, "field": "LR", "level": "violation",
                                            "message": "LR: ... ResourceExhaustedError('OOM')"}]}),
], ids=["dll", "0xC0000005", "0xC00000FD", "array_memory", "resource_exhausted", "knob_resource_exhausted"])
def test_a_machine_failure_is_retried_once_and_a_pass_on_the_retry_is_a_pass(cache, monkeypatch, first):
    started = []
    monkeypatch.setattr(pf.subprocess, "Popen",
                        _fake_popen(lambda n: first if n == 1 else (0, "", _clean_part()), started))
    res = pf.run_census(Config(), fields=KNOBS, workers=1)
    assert len(started) == 2, "one attempt and one retry"
    assert res["status"] == "done" and res["findings"] == [] and res["retried"] is True
    assert sorted(res["fields"]) == sorted(KNOBS)
    again = pf.run_census(Config(), fields=KNOBS, workers=1)    # the good result is cached
    assert again["cached"] is True and len(started) == 2


def test_only_the_failed_shard_runs_again(cache, monkeypatch):
    started = []

    def plan(n):
        if n == 2:    # shard 2 of 2 dies on its first attempt
            return 3221225477, "", None
        return 0, "", _clean_part(["LR"] if n == 1 else ["LAMBDA_POINT"])

    monkeypatch.setattr(pf.subprocess, "Popen", _fake_popen(plan, started))
    res = pf.run_census(Config(), fields=KNOBS, workers=2)
    assert [c[c.index("--shard") + 1] for c in started] == ["0", "1", "1"]
    assert res["status"] == "done" and sorted(res["fields"]) == sorted(KNOBS)


@pytest.mark.parametrize("fail", [(1, DLL_TEXT, None), (3221225477, "", None), (3221225725, "", None),
                                  (1, ARRAY_TEXT, None), (1, RESOURCE_TEXT, None)],
                         ids=["dll", "0xC0000005", "0xC00000FD", "array_memory", "resource_exhausted"])
def test_a_persistent_machine_failure_says_so_and_is_never_cached(cache, monkeypatch, fail):
    started = []
    monkeypatch.setattr(pf.subprocess, "Popen", _fake_popen(lambda n: fail, started))
    res = pf.run_census(Config(), fields=KNOBS, workers=1)
    assert len(started) == 2
    assert res["status"] == "infrastructure_error" and res["retried"] is True
    assert res["reason"].startswith("the machine, not the config")
    assert [f["kind"] for f in res["findings"]] == [pf.INFRA_KIND]
    assert "not because of the config" in res["findings"][0]["message"]
    assert not list(cache.glob("*.json")), "a failed census is never cached"
    pf.run_census(Config(), fields=KNOBS, workers=1)
    assert len(started) == 4, "the next run computes it again"


def test_an_ordinary_subprocess_failure_is_not_retried(cache, monkeypatch):
    started = []
    monkeypatch.setattr(pf.subprocess, "Popen", _fake_popen(lambda n: (3, "boom", None), started))
    res = pf.run_census(Config(), fields=KNOBS, workers=1)
    assert len(started) == 1 and res["status"] == "error" and res["retried"] is False
    assert [f["kind"] for f in res["findings"]] == ["census_error"]


def test_a_process_windows_cannot_start_for_the_paging_file_is_the_machines(cache, monkeypatch):
    calls = []

    def popen(cmd, **kw):
        calls.append(cmd)
        raise OSError(22, "The paging file is too small for this operation to complete")

    monkeypatch.setattr(pf.subprocess, "Popen", popen)
    res = pf.run_census(Config(), fields=KNOBS, workers=1)
    assert len(calls) == 2 and res["status"] == "infrastructure_error"


# ------------------------------------------------------------------------------------------------- the cache
def test_a_census_error_cached_before_nt365_is_not_served(cache, monkeypatch):
    """NT-381: an in-process knob exception (a memory failure before NT-365 was a census_error) was cached under the
    configuration's exact key for up to 30 days, so the configuration stayed blocked. It is computed again now."""
    cfg = Config()
    (cache / f"{pf.census_exact_key(cfg, KNOBS)}.json").write_text(json.dumps(
        {**_clean_part(), "findings": [{"kind": "census_error", "field": "LR", "level": "violation",
                                        "message": "LR: the census could not observe it: ResourceExhaustedError()"}],
         "continuous_values": {}}), encoding="utf-8")
    started = []
    monkeypatch.setattr(pf.subprocess, "Popen", _fake_popen(lambda n: (0, "", _clean_part()), started))
    res = pf.run_census(cfg, fields=KNOBS, workers=1)
    assert len(started) == 1 and res["status"] == "done" and res["findings"] == []
    assert pf.run_census(cfg, fields=KNOBS, workers=1)["cached"] is True     # the clean result replaced it


def test_a_failed_entry_is_never_written(tmp_path):
    for kind in ("census_error", pf.INFRA_KIND):
        pf._cache_write(tmp_path / f"{kind}.json", {"findings": [{"kind": kind}]})
    assert not list(tmp_path.glob("*.json"))
    pf._cache_write(tmp_path / "ok.json", {"findings": [{"kind": "no_effect"}]})   # a real finding stays cached
    assert [p.name for p in tmp_path.glob("*.json")] == ["ok.json"]


def test_a_real_finding_is_still_cached_and_served(cache, monkeypatch):
    finding = {"kind": "no_effect", "field": "LR", "level": "violation", "message": "LR: no effect"}
    started = []
    monkeypatch.setattr(pf.subprocess, "Popen",
                        _fake_popen(lambda n: (0, "", {**_clean_part(), "findings": [finding]}), started))
    first = pf.run_census(Config(), fields=KNOBS, workers=1)
    second = pf.run_census(Config(), fields=KNOBS, workers=1)
    assert len(started) == 1 and second["cached"] is True
    assert first["findings"] == second["findings"] == [finding]


# ------------------------------------------------------------------------------------------------- the gate
def _gate_with_census(monkeypatch, tmp_path, census_result, mode="block"):
    monkeypatch.setattr(pf, "run_census", lambda *a, **k: census_result)
    monkeypatch.setattr(pf, "check_effective", lambda *a, **k: {"findings": [], "checked_fields": 0,
                                                                "live_fields": 0, "fields": {}})
    cfg = Config().copy(PREFLIGHT=mode)
    ctx = SimpleNamespace(run_dir=tmp_path)
    return cfg, ctx


def test_a_persistent_machine_failure_stops_the_run_naming_the_machine(cache, monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(pf.subprocess, "Popen", _fake_popen(lambda n: (3221225477, "", None), started))
    census_result = pf.run_census(Config(), fields=KNOBS, workers=1)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg, ctx = _gate_with_census(monkeypatch, run_dir, census_result)
    with pytest.raises(pf.PreflightError) as err:
        pf.gate(cfg, pf.requested_of(cfg), None, None, run_context=ctx)
    assert "MACHINE, not the config" in str(err.value)
    rec = json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))
    assert rec["infrastructure_error"] is True and "the machine, not the config" in rec["infrastructure_reason"]
    assert rec["census"]["status"] == "infrastructure_error" and rec["passed"] is False
    assert [f["kind"] for f in rec["findings"] if f["level"] == "violation"] == [pf.INFRA_KIND]


def test_a_real_violation_is_still_blocked_and_is_not_called_the_machine(monkeypatch, tmp_path):
    finding = {"kind": "no_effect", "field": "LR", "level": "violation", "message": "LR: no effect"}
    cfg, ctx = _gate_with_census(monkeypatch, tmp_path, {"status": "done", "findings": [finding], "fields": {}})
    with pytest.raises(pf.PreflightError) as err:
        pf.gate(cfg, pf.requested_of(cfg), None, None, run_context=ctx)
    assert "MACHINE" not in str(err.value) and "1 violation(s)" in str(err.value)
    rec = json.loads((tmp_path / "preflight.json").read_text(encoding="utf-8"))
    assert rec["infrastructure_error"] is False and "infrastructure_reason" not in rec


def test_a_real_violation_beside_a_machine_failure_is_named_as_both(monkeypatch, tmp_path):
    findings = [{"kind": "no_effect", "field": "LR", "level": "violation", "message": "LR: no effect"},
                {"kind": pf.INFRA_KIND, "field": "(census)", "level": "violation", "message": "memory"}]
    cfg, ctx = _gate_with_census(monkeypatch, tmp_path, {"status": "done", "findings": findings, "fields": {}})
    with pytest.raises(pf.PreflightError) as err:
        pf.gate(cfg, pf.requested_of(cfg), None, None, run_context=ctx)
    assert "2 violation(s) (1 of them the machine, not the config)" in str(err.value)


def test_a_machine_failure_under_warn_trains_and_is_recorded(monkeypatch, tmp_path):
    findings = [{"kind": pf.INFRA_KIND, "field": "(census)", "level": "violation", "message": "memory"}]
    cfg, ctx = _gate_with_census(monkeypatch, tmp_path, {"status": "infrastructure_error", "findings": findings,
                                                         "fields": {}}, mode="warn")
    rec = pf.gate(cfg, pf.requested_of(cfg), None, None, run_context=ctx)
    assert rec["passed"] is False and rec["infrastructure_error"] is True


def test_the_screen_row_tells_the_machine_from_a_finding():
    from neural_trade.experiments.screen import preflight_summary

    row = preflight_summary({"mode": "block", "passed": False, "infrastructure_error": True,
                             "census": {"status": "infrastructure_error", "retried": True, "reason": "the machine"}})
    assert row["infrastructure_error"] is True and row["census"]["retried"] is True
    assert "infrastructure_error" not in preflight_summary({"mode": "block", "passed": True})


# ----------------------------------------------------------------------------------- one census per key (NT-381)
def test_two_callers_of_one_key_compute_one_census(cache, monkeypatch):
    """The shards of a screen: the second caller waits on the lock of the key and is served what the first wrote."""
    started = []

    class _Slow:
        def __init__(self, cmd, **kw):
            started.append(cmd)
            self.returncode, self._out = 0, cmd[5]

        def communicate(self, timeout=None):
            time.sleep(1.5)
            Path(self._out).write_text(json.dumps(_clean_part()), encoding="utf-8")
            return "", ""

    monkeypatch.setattr(pf.subprocess, "Popen", _Slow)
    results = []
    first = threading.Thread(target=lambda: results.append(pf.run_census(Config(), fields=KNOBS, workers=1)))
    first.start()
    deadline = time.time() + 10
    while not list(cache.glob("*.lock")) and time.time() < deadline:
        time.sleep(0.05)
    assert list(cache.glob("*.lock")), "the first caller holds the key's lock while it computes"
    second = pf.run_census(Config().copy(LR=Config().LR * 3), fields=KNOBS, workers=1)  # a sweep's other value
    first.join()
    assert len(started) == 1, "one census for the key"
    assert second["waited_for_lock"] is True and second["cached"] is True and "shared_from" in second
    assert results[0]["status"] == "done" and not list(cache.glob("*.lock")), "the lock is released"


def test_the_lock_waits_for_another_process(tmp_path):
    lock = tmp_path / "k.lock"
    holder = subprocess.Popen([sys.executable, "-c", (
        "import json, os, sys, time; p = sys.argv[1]; "
        "fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY); "
        "os.write(fd, json.dumps({'pid': os.getpid()}).encode()); os.close(fd); "
        "time.sleep(2.0); os.unlink(p)"), str(lock)])
    try:
        deadline = time.time() + 20
        while not lock.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert lock.exists()
        t0 = time.time()
        with pf._CensusLock(lock, stale_after=600) as held:
            waited = time.time() - t0
            assert held.held and held.waited and lock.exists()
        assert waited > 0.3 and not lock.exists()
    finally:
        holder.wait(timeout=30)


def test_a_lock_whose_holder_died_is_taken_over_at_once(tmp_path):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    lock = tmp_path / "k.lock"
    lock.write_text(json.dumps({"pid": dead.pid}), encoding="utf-8")
    t0 = time.time()
    with pf._CensusLock(lock, stale_after=600) as held:
        assert held.held and not held.waited
    assert time.time() - t0 < 5


def test_a_lock_older_than_its_limit_is_taken_over(tmp_path):
    import os

    lock = tmp_path / "k.lock"
    lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")   # alive, but hung for too long
    old = time.time() - 3600
    os.utime(lock, (old, old))
    with pf._CensusLock(lock, stale_after=600) as held:
        assert held.held


# ------------------------------------------- NT-399: the findings that finished stay beside the machine's failure
NO_EFFECT = {"kind": "no_effect", "field": "LR", "level": "violation", "message": "LR: no effect"}
KNOB_OOM = {"kind": pf.INFRA_KIND, "field": "LAMBDA_POINT", "level": "violation",
            "message": "LAMBDA_POINT: ResourceExhaustedError('OOM when allocating tensor')"}


def _shard_popen(plans, started):
    """A Popen stand-in that answers by job: ``plans[(kind, attempt)]`` with kind ``"maths"`` or the knob shard's index
    (an int) and attempt 1 or 2; a missing attempt 2 repeats attempt 1. Each answer is (returncode, stderr, data)."""
    attempts = {}

    def plan_of(cmd):
        kind = "maths" if "--maths-json" in cmd else int(cmd[cmd.index("--shard") + 1])
        attempts[kind] = attempts.get(kind, 0) + 1
        return plans.get((kind, attempts[kind])) or plans[(kind, 1)]

    class _Fake:
        def __init__(self, cmd, **kw):
            started.append(cmd)
            self.returncode, self._err, data = plan_of(cmd)
            if data is not None:
                Path(cmd[5]).write_text(json.dumps(data), encoding="utf-8")

        def communicate(self, timeout=None):
            return "", self._err

        def kill(self):
            pass
    return _Fake


def _gate_record(monkeypatch, tmp_path, census_result):
    run_dir = tmp_path / "run"          # apart from the cache folder (the fixture's tmp_path)
    run_dir.mkdir()
    cfg, ctx = _gate_with_census(monkeypatch, run_dir, census_result)
    with pytest.raises(pf.PreflightError) as err:
        pf.gate(cfg, pf.requested_of(cfg), None, None, run_context=ctx)
    return str(err.value), json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))


def _assert_kept_beside_the_machine(res, text, rec, cache):
    kinds = [(f["kind"], f["field"]) for f in res["findings"]]
    assert ("no_effect", "LR") in kinds and (pf.INFRA_KIND, "(census)") in kinds
    assert res["kept_findings"] == 1 and res["retried"] is True
    assert not list(cache.glob("*.json")), "a census the machine failed is never cached, its kept findings included"
    # the gate counts the two apart (as for an ordinary failure, QA's case G4), not "the MACHINE" alone
    assert "MACHINE" not in text and "2 violation(s) (1 of them the machine, not the config)" in text
    assert "[no_effect] LR: no effect" in text
    assert [(f["kind"], f["field"]) for f in rec["findings"] if f["level"] == "violation"] == kinds
    assert rec["infrastructure_error"] is True and pf.stopped_by_machine(rec)


def test_g2_a_real_finding_in_one_shard_is_kept_beside_a_persistent_crash_in_another(cache, monkeypatch, tmp_path):
    """QA's case G2 on NT-365: shard 0 finds a real ``no_effect``, shard 1 is killed (0xC0000005) twice."""
    started = []
    plans = {(0, 1): (0, "", {**_clean_part(["LR"]), "findings": [NO_EFFECT]}),
             (1, 1): (3221225477, "fatal", None)}
    monkeypatch.setattr(pf.subprocess, "Popen", _shard_popen(plans, started))
    res = pf.run_census(Config(), fields=KNOBS, workers=2)
    assert [c[c.index("--shard") + 1] for c in started] == ["0", "1", "1"], "only the crashed shard is retried"
    assert res["status"] == "infrastructure_error"
    text, rec = _gate_record(monkeypatch, tmp_path, res)
    _assert_kept_beside_the_machine(res, text, rec, cache)


def test_g3_a_real_finding_beside_a_knob_killed_for_memory_in_one_shard_is_kept(cache, monkeypatch, tmp_path):
    """QA's case G3 on NT-365: one shard holds a real ``no_effect`` and a knob's ``ResourceExhaustedError``, twice."""
    started = []
    plans = {(0, 1): (0, "", {**_clean_part(), "findings": [NO_EFFECT, KNOB_OOM]})}
    monkeypatch.setattr(pf.subprocess, "Popen", _shard_popen(plans, started))
    res = pf.run_census(Config(), fields=KNOBS, workers=1)
    assert len(started) == 2
    text, rec = _gate_record(monkeypatch, tmp_path, res)
    _assert_kept_beside_the_machine(res, text, rec, cache)
    assert "ResourceExhaustedError" in [f for f in res["findings"] if f["kind"] == pf.INFRA_KIND][0]["message"]


def test_a_shard_that_passes_on_its_retry_keeps_only_the_retrys_findings(cache, monkeypatch):
    """The first attempt's partial findings are never added to a retry that finished: no duplicate, no stale one."""
    started = []
    plans = {(0, 1): (0, "", {**_clean_part(), "findings": [NO_EFFECT, KNOB_OOM]}),
             (0, 2): (0, "", {**_clean_part(), "findings": [NO_EFFECT]})}
    monkeypatch.setattr(pf.subprocess, "Popen", _shard_popen(plans, started))
    res = pf.run_census(Config(), fields=KNOBS, workers=1)
    assert res["status"] == "done" and res["findings"] == [NO_EFFECT] and res["retried"] is True
    assert "kept_findings" not in res


def test_an_ordinary_failure_beside_a_real_finding_keeps_the_finding_too(cache, monkeypatch):
    started = []
    plans = {(0, 1): (0, "", {**_clean_part(["LR"]), "findings": [NO_EFFECT]}),
             (1, 1): (3, "ValueError: a real defect", None)}
    monkeypatch.setattr(pf.subprocess, "Popen", _shard_popen(plans, started))
    res = pf.run_census(Config(), fields=KNOBS, workers=2)
    assert len(started) == 2 and res["status"] == "error" and res["kept_findings"] == 1
    assert sorted(f["kind"] for f in res["findings"]) == ["census_error", "no_effect"]


def test_the_maths_judged_beside_a_knob_shard_the_machine_killed_are_kept(cache, monkeypatch):
    """The maths subprocesses finished and the knob shard died twice: the maths' judgement is kept, not cached."""
    from neural_trade.training import preflight_maths as pm

    maths_finding = pf.Finding("loss_at_init", "crps_loss", "crps_loss: out of range").to_dict()
    monkeypatch.setattr(pm, "load_thresholds", lambda *a, **k: {"sha256": "x", "spec": pm.SPEC})
    monkeypatch.setattr(pm, "thresholds_spec", lambda thr: pm.SPEC)
    monkeypatch.setattr(pm, "merge", lambda *parts: {"merged": len(parts)})
    judged = []
    monkeypatch.setattr(pm, "judge", lambda meas, thr, cfg: judged.append(meas) or [pf.Finding(**{
        k: maths_finding[k] for k in ("kind", "field", "message")})])
    started = []
    plans = {("maths", 1): (0, "", {"part": 1}), ("maths", 2): (0, "", {"part": 1}),
             (0, 1): (3221225477, "", None)}
    monkeypatch.setattr(pf.subprocess, "Popen", _shard_popen(plans, started))
    res = pf.run_census(Config(), workers=1)
    assert judged == [{"merged": 2}]
    assert res["status"] == "infrastructure_error" and res["kept_findings"] == 1
    assert [f["kind"] for f in res["findings"]] == ["loss_at_init", pf.INFRA_KIND]
    assert not list(cache.glob("*.json"))


# ------------------------------------------------------------------------------------- NT-402: the subprocess edges
def _child(code):
    return [sys.executable, "-c", code]


def _child_env():
    import os
    return dict(os.environ, PYTHONIOENCODING="utf-8")    # as _run_census starts its children


#: the Windows paging-file failure as a Russian system prints it, with no ASCII marker beside it
RU_PAGING = "OSError: [WinError 1455] Файл подкачки слишком мал для завершения операции"


def test_a_childs_russian_memory_failure_is_read_as_utf8_and_named_the_machines(tmp_path):
    """NT-402 point 1, a real child: it writes the paging-file failure in Russian (UTF-8, as the census's children
    do). The text reaches the classifier as written, so the failure is the machine's. Decoded with the locale's code
    page (cp1251 on this machine) it was mojibake, and the marker never matched."""
    code = f"import sys; sys.stderr.write({RU_PAGING!r}); sys.exit(1)"
    [res] = pf._run_jobs([("census", "shard 0", tmp_path / "out.json", _child(code))], _child_env(), timeout=60)
    assert res["data"] is None and res["machine"] is True, res
    assert RU_PAGING in res["text"]


def test_a_byte_the_code_page_lacks_does_not_lose_the_childs_text(tmp_path):
    """NT-402 point 1: a capital И is 0xD0 0x98 in UTF-8, and cp1251 has no 0x98: decoded with it, the reader thread
    raised and the whole text was lost. A stray byte that is no UTF-8 is replaced, and the rest is kept."""
    code = (f"import sys; sys.stderr.write('Исключение: ' + {RU_PAGING!r}); sys.stderr.flush(); "
            "sys.stderr.buffer.write(b' \\xff the end'); sys.exit(3)")
    [res] = pf._run_jobs([("census", "shard 0", tmp_path / "out.json", _child(code))], _child_env(), timeout=60)
    assert res["machine"] is True and "Исключение: " + RU_PAGING in res["text"], res
    assert "\ufffd the end" in res["text"] and res["text"].startswith("exited 3: ")


def test_hung_jobs_share_one_deadline(tmp_path):
    """NT-402 point 2: jobs run side by side, so one deadline bounds them all: three hung children end after about
    the timeout (each later one gets at least a second to have its pipes read), not three times it. The census lock's
    staleness (``run_census``) assumes that a holder's attempt ends within its timeout."""
    jobs = [("census", f"shard {i}", tmp_path / f"{i}.json", _child("import time; time.sleep(120)"))
            for i in range(3)]
    t0 = time.monotonic()
    res = pf._run_jobs(jobs, _child_env(), timeout=4)
    took = time.monotonic() - t0
    assert [r["text"] for r in res] == ["timed out after 4 s"] * 3 and not any(r["machine"] for r in res)
    assert 4 <= took < 9, took          # one deadline: 4 s and a second for each later job; three deadlines: 12 s


def test_a_waiter_on_a_live_lock_stops_after_its_limit_and_leaves_the_lock_alone(tmp_path):
    """NT-402 point 2: a lock held by a live process and never stale by its age (dated in the future here, as a
    clock change could leave it): the waiter stops after ``max_wait`` on its own clock and goes on without the lock;
    the holder's lock file stays."""
    import os

    lock = tmp_path / "k.lock"
    lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    future = time.time() + 3600
    os.utime(lock, (future, future))
    t0 = time.monotonic()
    with pf._CensusLock(lock, stale_after=0.5, max_wait=1.0) as held:
        waited = time.monotonic() - t0
        assert held.expired and held.waited and not held.held
    assert 1.0 <= waited < 10, waited
    assert lock.exists() and json.loads(lock.read_text(encoding="utf-8"))["pid"] == os.getpid()
    assert pf._CensusLock(lock, stale_after=600).max_wait == 600      # by default the lock's own staleness


@pytest.mark.tf     # NT-131: the census key holds the TensorFlow version, a run-time import the marker rule cannot see
def test_a_census_whose_lock_wait_expired_computes_and_says_so(cache, monkeypatch):
    """NT-402 point 2, through ``run_census``: the key's lock is held by a live process that never finishes; the
    caller waits its limit, computes the census itself, and its result says ``lock_wait_expired``."""
    import os

    class _ShortWait(pf._CensusLock):
        def __init__(self, path, stale_after, *, max_wait=None):
            super().__init__(path, stale_after, max_wait=0.5)

    monkeypatch.setattr(pf, "_CensusLock", _ShortWait)
    started = []
    monkeypatch.setattr(pf.subprocess, "Popen", _fake_popen(lambda n: (0, "", _clean_part()), started))
    cfg = Config()
    lock = cache / f"{pf.census_key(cfg, KNOBS)}.lock"
    lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")      # alive, and fresh
    res = pf.run_census(cfg, fields=KNOBS, workers=1)
    assert res["status"] == "done" and res["lock_wait_expired"] is True and res["waited_for_lock"] is True
    assert len(started) == 1 and lock.exists()
