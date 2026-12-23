"""NT-440: how many of the preflight's subprocesses run side by side also respects the free commit charge.

Without NT_PREFLIGHT_WORKERS (or a caller's ``workers``), each subprocess counts at its measured peak commit
(``preflight.MATHS_COMMIT_GB``, ``preflight.CENSUS_SHARD_COMMIT_GB``), the mathematics' two in the same budget, and
``preflight.COMMIT_RESERVE_GB`` stays free: the knob census takes fewer shards, and when even one shard and the
mathematics do not fit, the subprocesses run in waves, one at a time at the least. With room, or without a reading of
the free commit charge (not Windows), everything runs side by side as before. The record says how many ran side by
side and why. The census result does not depend on the number of shards.

The readings and the sizes are stubbed and the subprocesses are fakes, except in the last test, which runs the
census's shards in this process.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

MATHS = ["terms units gradient", "overfit"]
#: fixed sizes (GiB) for the plan's tests, so that they do not move with the measured ones: a shard of more knobs
#: (fewer shards) is larger
SIZES = {"maths": {"terms units gradient": 1.5, "overfit": 1.5}, "shards": {1: 3.0, 2: 2.5, 5: 2.0}}


@pytest.fixture
def by_memory(monkeypatch, tmp_path):
    """No shard count set by hand, today's CPU default (5 shards), the fixed sizes, a fresh cache, no retry wait."""
    for name in (pf.WORKERS_ENV, pf.COMMIT_RESERVE_ENV, pf.CENSUS_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(pf.CACHE_ENV, str(tmp_path / "cache"))
    monkeypatch.setenv(pf.RETRY_WAIT_ENV, "0")
    monkeypatch.setattr(pf.os, "cpu_count", lambda: 32)
    monkeypatch.setattr(pf, "MATHS_COMMIT_GB", dict(SIZES["maths"]))
    monkeypatch.setattr(pf, "CENSUS_SHARD_COMMIT_GB", dict(SIZES["shards"]))
    assert pf._workers() == 5 and pf._workers_asked() is None
    return tmp_path


def _free(monkeypatch, gb):
    monkeypatch.setattr(pf, "_free_commit_gb", lambda: gb)


def _need(shards, maths=MATHS):
    """What the mathematics and ``shards`` knob shards need together (GiB), at the fixed sizes."""
    return sum(SIZES["maths"][m] for m in maths) + shards * pf._shard_commit_gb(shards)


# ------------------------------------------------------------------------------------------------ the plan
def test_the_sizes_of_a_shard_count_come_from_the_nearest_measurement_at_or_below_it(by_memory):
    assert [pf._shard_commit_gb(k) for k in (1, 2, 3, 4, 5, 8)] == [3.0, 2.5, 2.5, 2.5, 2.0, 2.0]
    assert _need(5) == 13.0 and _need(2) == 8.0 and _need(1) == 6.0


def test_with_room_or_without_a_reading_everything_runs_side_by_side_as_before(by_memory, monkeypatch):
    for free in (None, 1000.0, pf.COMMIT_RESERVE_GB + _need(5)):
        _free(monkeypatch, free)
        plan = pf.side_by_side_plan(5, MATHS, True, None)
        assert plan["knob_shards"] == 5 and plan["waves"] is None, plan
        assert plan["at_once"] == plan["jobs"] == 7 and plan["maths_subprocesses"] == 2
        assert plan["reason"].startswith("no reading" if free is None else "room"), plan["reason"]
        assert plan["need_gb"] == 13.0 and plan["reserve_gb"] == pf.COMMIT_RESERVE_GB


def test_short_of_memory_the_knob_census_takes_fewer_shards(by_memory, monkeypatch):
    """Room for the mathematics and two shards, not three: two shards, all side by side, within the budget."""
    free = pf.COMMIT_RESERVE_GB + _need(2) + 0.5
    assert _need(3) > free - pf.COMMIT_RESERVE_GB
    _free(monkeypatch, free)
    plan = pf.side_by_side_plan(5, MATHS, True, None)
    assert plan["knob_shards"] == 2 and plan["waves"] is None and plan["at_once"] == plan["jobs"] == 4, plan
    assert plan["need_gb"] == 8.0 <= free - plan["reserve_gb"] and plan["asked_shards"] == 5
    assert "2 knob shard(s) instead of 5" in plan["reason"]
    # the mathematics count in the same budget: without them, more shards fit in the same memory
    assert pf.side_by_side_plan(5, [], True, None)["knob_shards"] == 3


def test_the_reserve_stays_free_and_can_be_set(by_memory, monkeypatch):
    _free(monkeypatch, _need(5) + 1.0)       # room for everything, but not for everything and the reserve
    assert pf.side_by_side_plan(5, MATHS, True, None)["knob_shards"] < 5
    monkeypatch.setenv(pf.COMMIT_RESERVE_ENV, "1")
    plan = pf.side_by_side_plan(5, MATHS, True, None)
    assert plan["knob_shards"] == 5 and plan["reserve_gb"] == 1.0


@pytest.mark.parametrize("short, waves", [
    (0.5, [[0, 2], [1]]),        # 5.5 GiB of budget: the shard (3.0) and one maths part (1.5), then the other
    (3.0, [[2], [0, 1]]),        # 3.0 GiB: the shard alone, then the two maths parts (1.5 each) together
    (50.0, [[2], [0], [1]]),     # below the reserve: one at a time
], ids=["one shard and the maths just miss", "a little", "below the reserve"])
def test_with_too_little_memory_they_run_in_waves_and_one_always_runs(by_memory, monkeypatch, short, waves):
    free = pf.COMMIT_RESERVE_GB + _need(1) - short
    _free(monkeypatch, free)
    plan = pf.side_by_side_plan(5, MATHS, True, None)
    assert plan["knob_shards"] == 1 and plan["jobs"] == 3 and plan["waves"] == waves, plan
    assert sorted(i for wave in plan["waves"] for i in wave) == [0, 1, 2]    # every subprocess runs, once
    sizes = [SIZES["maths"][m] for m in MATHS] + [pf._shard_commit_gb(1)]
    for wave in plan["waves"]:
        assert len(wave) == 1 or sum(sizes[i] for i in wave) <= free - pf.COMMIT_RESERVE_GB
    assert plan["at_once"] == max(len(w) for w in plan["waves"]) < 3
    assert f"{len(waves)} waves" in plan["reason"]


def test_the_maths_alone_are_planned_too_and_no_job_needs_no_room(by_memory, monkeypatch):
    """The knob census served from the cache: only the mathematics run, in the same budget."""
    _free(monkeypatch, pf.COMMIT_RESERVE_GB + 2.0)
    plan = pf.side_by_side_plan(5, MATHS, False, None)
    assert plan["knob_shards"] == 0 and plan["jobs"] == 2 and plan["waves"] == [[0], [1]] and plan["at_once"] == 1
    _free(monkeypatch, 0.0)
    plan = pf.side_by_side_plan(5, [], False, None)
    assert plan["jobs"] == 0 and plan["waves"] is None and plan["at_once"] == 0


def test_shards_set_by_hand_are_not_limited_and_the_memory_is_not_read(by_memory, monkeypatch):
    monkeypatch.setattr(pf, "_free_commit_gb", lambda: pytest.fail("set by hand: the memory is not consulted"))
    monkeypatch.setenv(pf.WORKERS_ENV, "5")
    plan = pf.side_by_side_plan(pf._workers(), MATHS, True, pf._workers_asked())
    assert plan["knob_shards"] == 5 and plan["waves"] is None and plan["at_once"] == 7
    assert plan["reason"].startswith("NT_PREFLIGHT_WORKERS=5") and plan["free_commit_gb"] is None


def test_the_waves_fill_largest_first_and_a_job_larger_than_the_budget_runs_alone():
    assert pf._waves([2.0, 2.0, 3.0], 10.0) == [[0, 1, 2]]
    assert pf._waves([2.0, 2.0, 3.0], 4.0) == [[2], [0, 1]]
    assert pf._waves([2.0, 2.0, 3.0], 0.0) == [[2], [0], [1]]
    assert pf._waves([], 4.0) == []


def test_the_free_commit_charge_is_read_on_windows_and_is_none_elsewhere(monkeypatch):
    free = pf._free_commit_gb()
    if os.name != "nt":
        assert free is None
        return
    assert free is not None and 0.0 <= free < 4096.0, free
    import ctypes

    def broken(name):
        raise OSError("no psapi")
    monkeypatch.setattr(ctypes, "WinDLL", broken)
    assert pf._free_commit_gb() is None       # no reading: the preflight runs as before NT-440


def test_the_reserve_reads_its_variable_and_falls_back_to_the_default(monkeypatch):
    monkeypatch.setenv(pf.COMMIT_RESERVE_ENV, "2.5")
    assert pf._commit_reserve_gb() == 2.5
    monkeypatch.setenv(pf.COMMIT_RESERVE_ENV, "not a number")
    assert pf._commit_reserve_gb() == pf.COMMIT_RESERVE_GB
    monkeypatch.delenv(pf.COMMIT_RESERVE_ENV)
    assert pf._commit_reserve_gb() == pf.COMMIT_RESERVE_GB > 0


def test_the_shipped_sizes_cover_every_subprocess():
    assert set(pf.MATHS_COMMIT_GB) == set(MATHS)
    assert 1 in pf.CENSUS_SHARD_COMMIT_GB and pf._workers() in range(1, 6)
    assert all(v > 0 for v in list(pf.MATHS_COMMIT_GB.values()) + list(pf.CENSUS_SHARD_COMMIT_GB.values()))


# ------------------------------------------------------------------------------------------------ through run_census
def _clean_part(fields=("LAMBDA_POINT", "LR")):
    return {"fields": {n: {"status": "effect"} for n in fields}, "findings": [], "knobs": len(fields), "seconds": 0.1,
            "used_fields": list(fields), "seed": pf.CENSUS_SEED, "batch": 12}


def _tracking_popen(events):
    """A Popen stand-in that records when each subprocess starts and ends (``communicate``)."""
    class _Fake:
        def __init__(self, cmd, **kw):
            if "--maths-json" in cmd:
                self.label, self.data = "maths " + cmd[cmd.index("--parts") + 1], {"part": 1}
            else:
                at = cmd.index("--shard")
                self.label, self.data = f"shard {cmd[at + 1]} of {cmd[at + 2]}", _clean_part()
            self.returncode, self.out = 0, Path(cmd[5])
            events.append(("start", self.label))

        def communicate(self, timeout=None):
            self.out.write_text(json.dumps(self.data), encoding="utf-8")
            events.append(("end", self.label))
            return "", ""

        def kill(self):
            pass
    return _Fake


def _at_once(events):
    running = most = 0
    for kind, _label in events:
        running += 1 if kind == "start" else -1
        most = max(most, running)
    return most


@pytest.fixture
def fake_maths(monkeypatch):
    from neural_trade.training import preflight_maths as pm
    monkeypatch.setattr(pm, "load_thresholds", lambda *a, **k: {"sha256": "x", "spec": pm.SPEC})
    monkeypatch.setattr(pm, "thresholds_spec", lambda thr: pm.SPEC)
    monkeypatch.setattr(pm, "merge", lambda *parts: {"merged": len(parts)})
    monkeypatch.setattr(pm, "judge", lambda meas, thr, cfg: [])


@pytest.mark.tf     # NT-131: the census key holds the TensorFlow version, a run-time import the marker rule cannot see
@pytest.mark.parametrize("free, shards, at_once", [(None, 5, 7), (1000.0, 5, 7), (17.0, 2, 4), (0.0, 1, 1)],
                         ids=["no reading", "room", "two shards fit", "nothing fits"])
def test_the_census_runs_its_subprocesses_as_the_plan_says_and_records_it(by_memory, fake_maths, monkeypatch, free,
                                                                         shards, at_once):
    _free(monkeypatch, free)
    events = []
    monkeypatch.setattr(pf.subprocess, "Popen", _tracking_popen(events))
    res = pf.run_census(Config())
    assert res["status"] == "done" and res["workers"] == shards, res.get("reason")
    started = [label for kind, label in events if kind == "start"]
    assert sorted(started) == sorted(["maths terms", "maths overfit"] + [f"shard {i} of {shards}"
                                                                         for i in range(shards)])
    assert _at_once(events) == at_once
    side = res["side_by_side"]
    assert side["knob_shards"] == shards and side["at_once"] == at_once and side["jobs"] == shards + 2
    assert side["reason"] and side["free_commit_gb"] == free
    if at_once < shards + 2:     # the record names the subprocesses of each wave
        assert sorted(label for wave in side["waves"] for label in wave) == sorted(
            ["maths subprocess (terms, units, gradient)", "maths subprocess (overfit)", "knob census shard 1 of 1"])
    else:
        assert side["waves"] is None
    # served from the cache, nothing runs: the memory is not read and there is no side-by-side record
    monkeypatch.setattr(pf, "_free_commit_gb", lambda: pytest.fail("a cache hit reads no memory"))
    again = pf.run_census(Config())
    assert again["cached"] is True and "side_by_side" not in again
    # preflight.json carries the record (the gate keeps every key of the census result but the findings)
    monkeypatch.setattr(pf, "run_census", lambda *a, **k: res)
    monkeypatch.setattr(pf, "check_effective", lambda *a, **k: {"findings": [], "checked_fields": 0,
                                                                "live_fields": 0, "fields": {}})
    run = by_memory / "run"
    run.mkdir()
    cfg = Config()
    pf.gate(cfg, pf.requested_of(cfg), None, None, run_context=SimpleNamespace(run_dir=run))
    assert json.loads((run / "preflight.json").read_text(encoding="utf-8"))["census"]["side_by_side"] == side


@pytest.mark.tf     # NT-131: the census key holds the TensorFlow version, a run-time import the marker rule cannot see
def test_a_retry_after_a_machine_failure_reads_the_memory_again(by_memory, fake_maths, monkeypatch):
    """The subprocesses the machine failed run once more, in waves when the free commit charge has fallen since."""
    readings = iter([1000.0, 0.0])
    monkeypatch.setattr(pf, "_free_commit_gb", lambda: next(readings))
    events, launches = [], []
    fake = _tracking_popen(events)

    class _FailFirst(fake):
        def __init__(self, cmd, **kw):
            super().__init__(cmd, **kw)
            launches.append(self.label)
            if launches.count(self.label) == 1 and self.label.startswith("shard"):
                self.returncode = 3221225477          # the machine (0xC0000005), on the first attempt only

        def communicate(self, timeout=None):
            if self.returncode:
                events.append(("end", self.label))
                return "", "fatal"
            return super().communicate(timeout)

    monkeypatch.setattr(pf.subprocess, "Popen", _FailFirst)
    res = pf.run_census(Config())
    assert res["status"] == "done" and res["retried"] is True, res.get("reason")
    side = res["side_by_side"]
    assert side["knob_shards"] == 5 and side["at_once"] == 7
    assert side["retry"] == {"jobs": 5, "free_commit_gb": 0.0, "at_once": 1}
    assert _at_once(events[14:]) == 1 and len(events) == 14 + 10      # the retry: five shards, one at a time


# ------------------------------------------------------------------------------------------------ criterion 2
def _summary(rows):
    return {n: (r["status"], r.get("stage"), (r.get("effect") or {}).get("observable"), r.get("moved_to"),
                r.get("rebuilt_model"), r.get("escalated_to"), tuple(r.get("escalated") or ()), r.get("reason"))
            for n, r in rows.items()}


def test_the_census_result_does_not_depend_on_the_number_of_shards(tiny_close_only_config):
    """One shard holding every knob against two shards, merged as ``run_census`` merges them: the same rows (status,
    stage, observable, moved value, further moves), the same observed values, the same findings and used fields. The
    knobs cover every stage and status: the loss, the activated hinges, the clip, the gradient (a rebuilt model), the
    update, a declared-inactive knob and an exempt one. (The observed values are compared to 1e-5, a hundredth of the
    census's tolerance: on the CPU a forward pass of a close-only config may differ in its last bits, NT-435.)"""
    cfg = tiny_close_only_config
    knobs = ["LAMBDA_POINT", "LAMBDA_VAC", "GRAD_CLIP_NORM", "INDICATOR_GRAD_MULT", "LR", "WEIGHT_DECAY", "PATIENCE"]
    one = pf.census(cfg, fields=knobs, shard=(0, 1))
    parts = [pf.census(cfg, fields=knobs, shard=(i, 2)) for i in range(2)]
    assert sorted(n for p in parts for n in p["fields"]) == sorted(knobs)
    merged = {n: row for p in parts for n, row in p["fields"].items()}
    assert _summary(merged) == _summary(one["fields"])
    assert {r["stage"] for r in one["fields"].values() if r.get("stage")} == {
        "loss", "activated_loss", "gradient_clip", "gradient", "optimizer_update"}
    assert {r["status"] for r in one["fields"].values()} == {"effect", "declared_inactive", "exempt"}
    for name, row in one["fields"].items():
        if row.get("effect"):
            assert merged[name]["effect"]["base"] == pytest.approx(row["effect"]["base"], rel=1e-5)
            assert merged[name]["effect"]["variant"] == pytest.approx(row["effect"]["variant"], rel=1e-5)
    key = lambda f: (f["kind"], f["field"])  # noqa: E731
    assert sorted(map(key, (f for p in parts for f in p["findings"]))) == sorted(map(key, one["findings"])) == []
    assert set().union(*(p["used_fields"] for p in parts)) == set(one["used_fields"])
    # shard 0 runs the training step, alone or among two, so what only the step reads is used in both (NT-325)
    step_only = {"MOMENTUM_CLIP_MIN", "MOMENTUM_CLIP_MAX", "TRAIN_METRICS_EVERY", "PROBE_GRADIENTS"}
    assert step_only <= set(one["train_step_reads"]) and step_only <= set(parts[0]["train_step_reads"])
    assert parts[1]["train_step_reads"] == [] and len(parts[0]["fields"]) < len(parts[1]["fields"])


# ------------------------------------------------------------------------------------- NT-440 repair round 1 (qa-deep)
def test_each_wave_has_its_own_deadline_that_its_jobs_share(monkeypatch):
    """qa-deep of NT-440 (P2): all the waves shared one deadline, while three waves took 833 s of its 900 s on the loaded
    machine, and a timeout is a blocking census_error that is never retried, exactly when memory is short. Each wave now
    has its own deadline of ``timeout``, which the jobs of that wave share (NT-402), and the census lock's holder is
    called before each wave (its heartbeat). Stubbed jobs: each wave takes half a second."""
    import time
    seen, beats = [], []

    def run_jobs(jobs, env, timeout, *, deadline=None):
        seen.append(([j[0] for j in jobs], None if deadline is None else deadline - time.monotonic()))
        time.sleep(0.5)
        return [{"job": j[0]} for j in jobs]

    monkeypatch.setattr(pf, "_run_jobs", run_jobs)
    jobs = [(f"j{i}", "part", Path(f"{i}.json"), []) for i in range(4)]
    out = pf._run_planned(jobs, {}, 60.0, [[0], [1, 2], [3]], heartbeat=lambda: beats.append(1))
    assert [o["job"] for o in out] == ["j0", "j1", "j2", "j3"]
    assert [names for names, _ in seen] == [["j0"], ["j1", "j2"], ["j3"]] and len(beats) == 3
    assert all(59.8 <= left <= 60.0 for _, left in seen), seen   # one deadline for all would leave 60, 59.5, 59
    seen.clear()
    beats.clear()
    out = pf._run_planned(jobs, {}, 60.0, None, heartbeat=lambda: beats.append(1))   # side by side: one call
    assert [names for names, _ in seen] == [["j0", "j1", "j2", "j3"]] and len(beats) == 1


def test_the_lock_holder_touches_its_lock_so_its_age_counts_from_its_last_wave(tmp_path):
    """The heartbeat (``_CensusLock.touch``): a waiter takes a lock older than ``stale_after`` for a hung holder. With
    a deadline per wave a live holder can run longer than that in all, so it touches its lock before each wave and is
    never taken over by its age. A process that does not hold the lock touches nothing."""
    import time
    lock = pf._CensusLock(tmp_path / "k.lock", stale_after=60.0)
    with lock:
        old = time.time() - 3600
        os.utime(lock.path, (old, old))
        assert pf._lock_is_stale(lock.path, 60.0)          # an hour since its last mark: a waiter would take it over
        lock.touch()
        assert not pf._lock_is_stale(lock.path, 60.0)
    assert not lock.path.exists()
    other = pf._CensusLock(tmp_path / "other.lock", stale_after=60.0)
    other.touch()
    assert not other.path.exists()
