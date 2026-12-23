"""The machine gate (NT-169, NT-428): scripts/machine_gate.py, with stubbed machine readings, process lists and a fake
clock, and one real test of several processes asking at once."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "machine_gate.py"


def _load():
    mod = sys.modules.get("machine_gate")
    if mod is None:
        spec = importlib.util.spec_from_file_location("machine_gate", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["machine_gate"] = mod
        spec.loader.exec_module(mod)
    return mod


mg = _load()
P = mg.Proc


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def reading(commit=30.0, disk=40.0, procs=(), cmd_ok=True):
    base = (P(1, 0, "system"), P(os.getpid(), 1, "python.exe", 0.2, ("python", "me.py"), None))
    return mg.Reading(commit, 82.5, disk, tuple(base) + tuple(procs), cmd_ok)


def gate(tmp_path, rd, clock=None, **kw):
    clock = clock or Clock()
    reader = rd if callable(rd) else (lambda: rd)
    return mg.Gate(tmp_path / "state", reader=reader, clock=clock, sleep=clock.sleep, say=lambda m: None, **kw), clock


def holder(tmp_path, kind, pids, start, expect=None, growth=None, label="", created=None):
    k = mg.KINDS[kind]
    d = tmp_path / "state" / "holders"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{kind}-{pids[0]}.json"
    path.write_text(json.dumps({"id": path.stem, "kind": kind, "pids": pids, "created": created or {},
                                "start": start, "go_t": None, "label": label,
                                "expect_gb": k.expect_gb if expect is None else expect,
                                "growth_s": k.growth_s if growth is None else growth}), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------------------------- the decision


def test_a_free_machine_gives_one_go_and_records_it(tmp_path):
    g, clock = gate(tmp_path, reading())
    v = g.request("test", timeout=10)
    assert v.go and v.text.startswith("GO")
    starts = [json.loads(x) for x in (tmp_path / "state" / "starts.jsonl").read_text().splitlines()]
    assert len(starts) == 1 and starts[0]["kind"] == "test" and starts[0]["expect_gb"] == mg.KINDS["test"].expect_gb


@pytest.mark.parametrize("kw, needle", [
    ({"commit": 55.0}, "commit 55.0 GB"),
    ({"disk": 11.9}, "has grown by 0.0 GB (needs 12 together, 7 free)"),
])
def test_commit_and_disk_lines_refuse(tmp_path, kw, needle):
    g, _ = gate(tmp_path, reading(**kw))
    v = g.request("test", timeout=0)
    assert not v.go and v.text.startswith("BUSY") and any(needle in r for r in v.reasons), v.reasons


def test_just_below_every_line_is_go(tmp_path):
    g, _ = gate(tmp_path, reading(commit=54.9, disk=12.0))
    assert g.request("test", timeout=1).go


@pytest.mark.parametrize("free, pagefile, go", [
    (10.1, 18.6, True),      # 06:41 on 2026-12-23: the page file grew by 2.6 GB and stayed; room taken is still room
    (10.1, 16.0, False),     # the page file at rest: 10.1 GB is all the room there is
    (6.9, 18.6, False),      # below the floor whatever the page file's size
    (6.9, 40.0, False),
    (6.9, None, False),
])
def test_the_disk_rule_counts_what_the_page_file_has_grown(free, pagefile, go):
    r = mg.Reading(30.0, 82.5, free, reading().procs, True, pagefile)
    v = mg.decide("test", r, mg.State(), 1000.0)
    assert v.go is go, v.reasons
    if not go:
        grown = max(0.0, (pagefile or 16.0) - 16.0)
        assert any(f"has {free:.1f} GB free and the page file has grown by {grown:.1f} GB" in x for x in v.reasons)


def test_without_a_physical_memory_reading_the_disk_rule_is_free_space_alone():
    assert mg.Reading(30.0, 82.5, 11.9).pagefile_grown_gb() == 0.0
    assert not mg.decide("test", mg.Reading(30.0, 82.5, 11.9, reading().procs), mg.State(), 1000.0).go
    assert mg.decide("test", mg.Reading(30.0, 82.5, 12.0, reading().procs), mg.State(), 1000.0).go


def test_the_disk_limits_are_options_of_start():
    lim = mg._limits_from(argparse.Namespace(
        spacing=60.0, ours_max=13.0, max_runs=2, max_commit=None, min_disk=12.0, pagefile_rest=20.0, disk_floor=5.0,
        max_workers=4, max_cells=1))
    assert (lim.pagefile_rest_gb, lim.disk_floor_gb) == (20.0, 5.0)
    r = mg.Reading(30.0, 82.5, 6.0, reading().procs, True, 26.5)
    assert mg.decide("test", r, mg.State(), 1000.0, lim).go


def test_a_failed_reading_is_busy(tmp_path):
    def broken():
        raise OSError("GetPerformanceInfo failed")
    g, _ = gate(tmp_path, broken)
    v = g.request("test", timeout=0)
    assert not v.go and "could not be read" in v.reasons[0] and "GetPerformanceInfo" in v.reasons[0]


def test_timeout_zero_is_a_reading_never_a_permission(tmp_path):
    g, _ = gate(tmp_path, reading())
    v = g.request("test", timeout=0)
    assert not v.go and v.text.startswith("FREE")
    assert not (tmp_path / "state" / "starts.jsonl").exists() or not (tmp_path / "state" / "starts.jsonl").read_text()


def test_spacing_holds_the_next_start_until_the_last_ones_memory_is_visible(tmp_path):
    g, clock = gate(tmp_path, reading())
    assert g.request("test", timeout=1).go
    clock.t += 10
    v = g.request("test", timeout=0)
    assert any("started 10 s ago" in r for r in v.reasons)
    v = g.request("test", timeout=120)          # waits on the fake clock until the spacing has passed
    assert v.go and clock.t >= 1_000_000.0 + mg.SPACING_S


def test_our_heavy_processes_refuse_tests_but_not_inside_a_holders_tree(tmp_path):
    heavy = (P(500, 1, "python.exe", 5.0, ("python", "x.py")), P(501, 1, "python.exe", 4.5, ("python", "y.py")),
             P(502, 1, "python.exe", 0.5, ("python", "watch.py")))
    g, clock = gate(tmp_path, reading(procs=heavy))
    v = g.request("test", timeout=0)
    assert v.reasons == ["2 big runs of ours are going (3 GB or more each, a golden run always; start below 2)"]
    # many small runs: the gigabytes refuse them, not the count
    small = tuple(P(520 + i, 1, "python.exe", 2.0, ("python", f"s{i}.py")) for i in range(7))
    g, _ = gate(tmp_path, reading(procs=small), clock)
    assert g.request("test", timeout=0).reasons == ["our runs hold 14.0 GB in 7 processes (start below 13)"]
    # the same processes as a GPU cell's tree (the cell's driver 500 and its child 501) do not count as ours
    kids = (P(500, 1, "python.exe", 5.0, ("python", "drv.py")), P(501, 500, "python.exe", 4.5, ("python", "c.py")))
    holder(tmp_path, "cell", [500], start=clock.t - 1000)
    g, _ = gate(tmp_path, reading(procs=kids), clock)
    v = g.request("test", timeout=0)
    assert not any("our runs" in r for r in v.reasons), v.reasons


def test_with_a_cell_running_tests_use_the_higher_line(tmp_path):
    clock = Clock()
    cell = (P(700, 1, "python.exe", 20.0, ("python", "driver.py")),)
    holder(tmp_path, "cell", [700], start=clock.t - 1000)      # fully grown: no reserve left
    g, _ = gate(tmp_path, reading(commit=60.0, procs=cell), clock)
    assert g.request("test", timeout=0).reasons == []
    g, _ = gate(tmp_path, reading(commit=62.0, procs=cell), clock)
    assert any("start below 62" in r for r in g.request("test", timeout=0).reasons)


def test_the_incident_of_0214_a_growing_cell_and_requests_in_the_same_second(tmp_path):
    """2026-12-23 02:14: a GPU cell started under 4 minutes before and still growing to 25 GB; several test runs asked
    within the same seconds; the commit reached 94.7 GB. Now the cell's remaining growth is reserved, and requests in
    the same second get at most one GO."""
    clock = Clock()
    cell = (P(700, 1, "python.exe", 8.0, ("python", "gpu_queue.py")),)
    holder(tmp_path, "cell", [700], start=clock.t - 30)        # 30 s old: 21.9 of its 25 GB still to come
    g, _ = gate(tmp_path, reading(commit=45.0, procs=cell), clock)
    v = g.request("test", timeout=0)
    assert any("21.9 reserved = 66.9 GB" in r for r in v.reasons), v.reasons
    # 150 s later the cell has 9.4 GB to go: one request passes, the next ones in the same second do not
    clock.t += 120
    t_cell, t_go = clock.t - 150, clock.t
    gos = [g.request("test", timeout=1e-3).go for _ in range(5)]
    assert gos == [True, False, False, False, False]
    # later, the first start's own reserve is still counted beside the cell's
    clock.t = t_go + 50
    v = g.request("test", timeout=0)
    first = mg.KINDS["test"].expect_gb * (1 - 50 / mg.KINDS["test"].growth_s)
    cell_left = 25.0 * (1 - (clock.t - t_cell) / 240)
    assert v.load_gb == pytest.approx(45.0 + first + cell_left)


def test_abandoned_holders_are_ignored_and_removed(tmp_path):
    clock = Clock()
    path = holder(tmp_path, "cell", [4242], start=clock.t - 10)          # pid 4242 is not running
    g, _ = gate(tmp_path, reading(), clock)
    v = g.request("cell", timeout=0)
    assert v.reasons == [] and not path.exists()


def test_a_reused_pid_does_not_keep_a_holder_alive(tmp_path):
    clock = Clock()
    procs = (P(800, 1, "python.exe", 1.0, ("python", "other.py"), 5000.0),)
    path = holder(tmp_path, "cell", [800], start=clock.t - 10, created={"800": 1000.0})
    g, _ = gate(tmp_path, reading(procs=procs), clock)
    assert g.request("cell", timeout=0).reasons == [] and not path.exists()
    path = holder(tmp_path, "cell", [800], start=clock.t - 10, created={"800": 5000.5})
    assert any("GPU cell(s) run" in r for r in g.request("cell", timeout=0).reasons)


@pytest.mark.parametrize("cmd, blocks", [
    (("python", "-m", "pytest", "-q", "-m", "not slow", "-n", "8"), True),
    (("python", "-m", "pytest", "-m", "slow", "-n", "8", "-p", "no:cacheprovider"), True),
    (("C:/env/Scripts/pytest.exe", "tests", "-n8"), True),
    (("python", "-m", "pytest", "tests/test_a.py", "tests/test_b.py", "-n", "2"), False),
    (("python", "-m", "pytest", "tests/test_a.py::test_x", "-x"), False),
    (("python", "-m", "pytest", "tests/test_a.py", "-n", "8"), True),            # above the worker count
    (("python", "-m", "pytest", "-n", "auto", "tests/test_a.py"), True),
    (("python", "-m", "pytest", "--collect-only", "-q", "tests"), False),
    (("python", "-m", "pytest", "-k", "preflight", "-n", "2"), False),
    (("python", "-c", "import sys;exec(eval(sys.stdin.readline()))"), False),   # an xdist worker
    (("python", "driver.py", "--cells", "3"), False),
])
def test_a_cell_waits_only_for_a_full_suite_or_many_workers(tmp_path, cmd, blocks):
    procs = (P(900, 1, "python.exe", 0.3, cmd),)
    g, _ = gate(tmp_path, reading(procs=procs))
    reasons = g.request("cell", timeout=0).reasons
    assert any("pid 900" in r for r in reasons) == blocks, reasons


def test_a_cell_refuses_when_command_lines_cannot_be_read(tmp_path):
    g, _ = gate(tmp_path, reading(cmd_ok=False))
    assert any("command lines" in r for r in g.request("cell", timeout=0).reasons)


def test_cells_and_suites_exclude_each_other_and_one_cell_at_a_time(tmp_path):
    clock = Clock()
    procs = (P(700, 1, "python.exe", 1.0, ("python", "d.py")), P(710, 1, "python.exe", 1.0, ("python", "p.py")))
    holder(tmp_path, "cell", [700], start=clock.t - 1000)
    g, _ = gate(tmp_path, reading(procs=procs), clock)
    assert any("GPU cell runs" in r for r in g.request("suite", timeout=0).reasons)
    assert any("1 GPU cell(s) run" in r for r in g.request("cell", timeout=0).reasons)
    os.remove(tmp_path / "state" / "holders" / "cell-700.json")
    holder(tmp_path, "suite", [710], start=clock.t - 1000)
    assert any("full suite holds the lock" in r for r in g.request("cell", timeout=0).reasons)


def test_a_quiet_window_blocks_every_start(tmp_path):
    clock = Clock()
    holder(tmp_path, "quiet", [os.getpid() + 1], start=clock.t)
    procs = (P(os.getpid() + 1, 1, "python.exe", 0.3, ("python", "timing.py")),)
    g, _ = gate(tmp_path, reading(procs=procs), clock)
    for kind in ("test", "cell", "suite", "golden"):
        assert any("quiet window" in r for r in g.request(kind, timeout=0).reasons), kind


def test_a_waiting_cell_holds_back_tests_but_not_itself_and_expires(tmp_path):
    clock = Clock()
    w = tmp_path / "state" / "waiters"
    w.mkdir(parents=True)
    (w / "700.json").write_text(json.dumps({"pid": 700, "created": None, "since": clock.t, "label": "c1"}))
    procs = (P(700, 1, "python.exe", 0.3, ("python", "drv.py")),)
    g, _ = gate(tmp_path, reading(procs=procs), clock)
    assert any("waits for memory" in r for r in g.request("test", timeout=0).reasons)
    assert not any("waits for memory" in r for r in g.request("cell", timeout=0).reasons)
    clock.t += mg.WAITER_MAX_AGE_S + 1
    assert g.request("test", timeout=0).reasons == []


def test_request_writes_a_waiter_while_a_cell_waits_and_removes_it(tmp_path):
    clock = Clock()
    seen = []
    state = {"commit": 60.0}

    def rd():
        seen.append(sorted(p.name for p in (tmp_path / "state" / "waiters").glob("*.json")))
        if len(seen) > 3:
            state["commit"] = 40.0
        return reading(commit=state["commit"])
    g, _ = gate(tmp_path, rd, clock)
    v = g.request("cell", timeout=None, wait_marker=True)
    assert v.go and [f"{os.getpid()}.json"] in seen
    assert not list((tmp_path / "state" / "waiters").glob("*.json"))


def test_foreign_locks_block_and_a_foreign_cell_lock_counts_as_a_cell(tmp_path, monkeypatch):
    clock = Clock()
    quiet = tmp_path / "GPU_TIMING.lock"
    quiet.write_text("x")
    monkeypatch.setenv(mg.FOREIGN_LOCKS_ENV, str(quiet))
    g, _ = gate(tmp_path, reading(), clock)
    assert any("foreign locks" in r for r in g.request("test", timeout=0).reasons)
    monkeypatch.delenv(mg.FOREIGN_LOCKS_ENV)
    cell = tmp_path / "gpu_cell.lock"
    cell.write_text("pid=700\njob=x\nstart=2026-12-23T02:26:57\n")
    os.utime(cell, (clock.t - 30, clock.t - 30))
    monkeypatch.setenv(mg.FOREIGN_CELLS_ENV, str(cell))
    g, _ = gate(tmp_path, reading(commit=45.0, procs=(P(700, 1, "python.exe", 8.0, ("python", "q.py")),)), clock)
    v = g.request("test", timeout=0)
    assert any("21.9 reserved" in r for r in v.reasons), v.reasons
    assert any("GPU cell runs" in r for r in g.request("suite", timeout=0).reasons)
    assert cell.exists()                                 # never removed by the gate
    g, _ = gate(tmp_path, reading(commit=45.0), clock)   # its process is gone: ignored
    assert g.request("suite", timeout=0).reasons == [] or not any("GPU cell" in r for r in
                                                                     g.request("suite", timeout=0).reasons)


def test_hold_marks_the_holder_while_it_runs_and_removes_it(tmp_path):
    clock = Clock()
    g, _ = gate(tmp_path, reading(), clock)
    with mg.hold("cell", expect_gb=20, label="c1", gate=g) as h:
        files = list((tmp_path / "state" / "holders").glob("*.json"))
        assert len(files) == 1
        rec = json.loads(files[0].read_text())
        assert rec["kind"] == "cell" and rec["pids"] == [os.getpid()] and rec["expect_gb"] == 20
        assert rec["go_t"] == clock.t
        h.add_pid(12345)
        assert json.loads(files[0].read_text())["pids"] == [os.getpid(), 12345]
        # its GO is counted once, as the holder
        st = g.load(clock.t)
        assert mg.reserve_gb(st, mg.live_holders(st, reading(), clock.t), clock.t) == pytest.approx(20.0)
    assert not list((tmp_path / "state" / "holders").glob("*.json"))


def test_hold_times_out_with_the_reasons(tmp_path):
    g, _ = gate(tmp_path, reading(commit=80.0))
    with pytest.raises(TimeoutError, match="commit 80.0"):
        with mg.hold("cell", timeout=30, gate=g):
            pass


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError):
        mg.decide("gpu", reading(), mg.State(), 0.0)


# ------------------------------------------------------------------------------------------------- pytest arguments


@pytest.mark.parametrize("argv, full", [
    ([], True),
    (["-q", "-p", "no:cacheprovider", "-m", "not slow", "-n", "8"], True),
    (["-m", "slow", "-n", "8"], True),
    (["tests"], True),
    (["tests/", "-n", "8"], True),
    (["./tests", "-m", "slow"], True),
    (["tests/test_x.py"], False),
    (["tests/test_x.py::test_y", "-n", "2"], False),
    (["tests/registries"], False),
    (["-k", "preflight"], False),
    (["-kpreflight"], False),
    (["--collect-only", "-q"], False),
    (["--deselect", "tests/test_x.py::t", "-n", "8"], True),
    (["--junitxml", "out.xml", "-m", "not slow"], True),
])
def test_is_full_suite(argv, full):
    assert mg.is_full_suite(mg.parse_pytest_args(argv)) == full


def test_is_full_suite_with_a_root(tmp_path):
    root = tmp_path / "repo"
    (root / "tests" / "registries").mkdir(parents=True)
    a = mg.parse_pytest_args
    assert mg.is_full_suite(a([str(root)]), root=root, cwd=tmp_path)
    assert mg.is_full_suite(a(["tests"]), root=root, cwd=root)
    assert mg.is_full_suite(a(["."]), root=root, cwd=root)
    assert not mg.is_full_suite(a(["tests/registries"]), root=root, cwd=root)
    assert not mg.is_full_suite(a(["registries"]), root=root, cwd=root / "tests")


@pytest.mark.parametrize("cmd, argv", [
    (["python", "-m", "pytest", "-n", "2"], ["-n", "2"]),
    (["C:\\env\\Scripts\\pytest.exe", "a.py"], ["a.py"]),
    (["python", "C:/env/Scripts/pytest-script.py", "-q"], ["-q"]),
    (["python", "-X", "utf8", "-m", "pytest"], []),
    (["python", "driver.py"], None),
    (["python", "-c", "import sys;exec(eval(sys.stdin.readline()))"], None),
])
def test_pytest_argv(cmd, argv):
    assert mg.pytest_argv(cmd) == argv


@pytest.mark.parametrize("argv, workers, marker", [
    (["-n", "8", "-m", "not slow"], "8", "not slow"),
    (["-n8"], "8", None),
    (["--numprocesses=auto"], "auto", None),
    (["--numprocesses", "3", "-mslow"], "3", "slow"),
])
def test_parse_workers_and_marker(argv, workers, marker):
    a = mg.parse_pytest_args(argv)
    assert (a.workers, a.marker) == (workers, marker)


# ------------------------------------------------------------------------------------------------- the state dir


def test_state_dir_is_the_common_git_dir_of_any_worktree(tmp_path, monkeypatch):
    main = tmp_path / "main"
    (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
    (main / ".git" / "worktrees" / "wt" / "commondir").write_text("../..\n")
    wt = tmp_path / "wt"
    (wt / "scripts").mkdir(parents=True)
    (wt / ".git").write_text(f"gitdir: {main / '.git' / 'worktrees' / 'wt'}\n")
    assert mg.git_common_dir(wt / "scripts" / "machine_gate.py") == (main / ".git").resolve()
    assert mg.git_common_dir(main / "x.py") == main / ".git"
    monkeypatch.setenv(mg.STATE_ENV, str(tmp_path / "s"))
    assert mg.state_dir() == tmp_path / "s" and (tmp_path / "s").is_dir()


def test_the_real_state_dir_is_shared_by_this_worktree_and_the_main_checkout(monkeypatch):
    monkeypatch.delenv(mg.STATE_ENV, raising=False)
    common = mg.git_common_dir()
    if common is None:
        pytest.skip("not a git checkout")
    out = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=str(REPO), capture_output=True, text=True,
                         encoding="utf-8")
    if out.returncode != 0:
        pytest.skip("git not available")
    assert common == (REPO / out.stdout.strip()).resolve()


# ------------------------------------------------------------------------------------------------- the file lock


def test_file_lock_is_exclusive_and_freed_when_its_process_dies(tmp_path):
    path = tmp_path / "x.lock"
    a, b = mg.FileLock(path), mg.FileLock(path)
    assert a.try_acquire() and not b.try_acquire()
    a.release()
    assert b.try_acquire()
    b.release()
    code = (f"import importlib.util,sys,time;s=importlib.util.spec_from_file_location('m',{str(SCRIPT)!r});"
            f"m=importlib.util.module_from_spec(s);sys.modules['m']=m;s.loader.exec_module(m);l=m.FileLock({str(path)!r});"
            "assert l.try_acquire();print('held',flush=True);time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "held"
        assert not a.try_acquire()
    finally:
        p.kill()
        p.wait()
    assert a.acquire(timeout=10)                 # the dead process's lock is gone
    a.release()


# ------------------------------------------------------------------------------- several processes asking at once


def test_several_processes_asking_at_once_get_one_go(tmp_path):
    fake = tmp_path / "reading.json"
    fake.write_text(json.dumps({"commit_gb": 30.0, "commit_limit_gb": 82.5, "disk_free_gb": 40.0, "cmdlines_ok": True,
                                "procs": [{"pid": 1, "ppid": 0, "name": "system"}]}))
    env = dict(os.environ, NT_MACHINE_STATE=str(tmp_path / "state"), NT_GATE_FAKE_READING=str(fake))
    go = tmp_path / "go"
    starter = ("import os,sys,time,runpy\n"
               f"while not os.path.exists({str(go)!r}): time.sleep(0.01)\n"
               f"sys.argv=['machine_gate.py','start','--timeout','3','--label',sys.argv[1]]\n"
               f"runpy.run_path({str(SCRIPT)!r}, run_name='__main__')\n")
    procs = [subprocess.Popen([sys.executable, "-c", starter, f"r{i}"], env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for i in range(5)]
    time.sleep(1.0)                      # every process has started and waits for the signal
    go.write_text("x")
    outs = [p.communicate(timeout=120) for p in procs]
    codes = [p.returncode for p in procs]
    lines = [o[0].strip() for o in outs]
    assert sorted(codes) == [0, 1, 1, 1, 1], (codes, lines, [o[1][-500:] for o in outs])
    assert sum(ln.startswith("GO") for ln in lines) == 1
    assert all("another run started" in ln for ln in lines if ln.startswith("BUSY"))
    log = (tmp_path / "state" / "gate.log").read_text(encoding="utf-8")
    assert log.count(": GO ") == 1 and log.count(": BUSY ") == 4


# ------------------------------------------------------------------------- runs whose memory comes after their start


def test_a_running_golden_run_blocks_a_second_one_before_its_census_exists(tmp_path):
    """2026-12-23, 03:01: two golden runs let through 14 s apart took 28 GB with their censuses; C: fell to 5.0 GB.
    A running golden_run.py counts 16 GB from its start, its children included, so a second one waits."""
    clock = Clock()
    golden = (P(600, 1, "python.exe", 0.9, ("python", "D:\\wt\\scripts\\golden_run.py", "verify", "g.npz")),)
    g, _ = gate(tmp_path, reading(commit=30.0, procs=golden), clock)
    clock.t += 1000                                   # no recent start record: only the running process counts
    v = g.request("golden", timeout=0)
    assert any("a golden run is in its census (pid 600, 0.9 of its 16 GB so far)" in r for r in v.reasons), v.reasons
    assert v.load_gb == pytest.approx(30.0 + 16.0 - 0.9)
    # in its census it counts 16 GB of ours, so no run of ours starts beside it
    assert g.request("test", timeout=0).reasons == ["our runs hold 16.0 GB in 1 processes (start below 13)"]
    g, _ = gate(tmp_path, reading(commit=40.0, procs=golden), clock)
    assert any("15.1 reserved" in r for r in g.request("test", timeout=0).reasons)
    # its census (seven children) counts against the 16 GB: nothing is counted twice
    census = tuple(P(610 + i, 600, "python.exe", 2.0, ("python", "-c", "census")) for i in range(7))
    g, _ = gate(tmp_path, reading(commit=40.0, procs=golden + census), clock)
    v = g.request("test", timeout=0)
    assert v.load_gb == pytest.approx(40.0 + 16.0 - 14.9)
    # without the golden run the second one may start
    g, _ = gate(tmp_path, reading(commit=30.0), clock)
    assert g.request("golden", timeout=0).reasons == []


def _golden(pid, age, now, setup=True, gb=3.5, kids=()):
    cmd = ("python", "scripts/golden_run.py", "verify", "g.npz") + (("--setup", "default") if setup else ())
    return (P(pid, 1, "python.exe", gb, cmd, now - age),) + tuple(
        P(pid + 1 + i, pid, "python.exe", k, ("python", "-c", "census"), now - 5) for i, k in enumerate(kids))


def test_the_golden_reserve_ends_with_the_census(tmp_path):
    """2026-12-23, 03:22: two golden runs past their census (3.5 GB each) counted as 32 GB and kept eleven requests
    waiting. A golden run counts 16 GB while it is younger than 7 minutes, has a Python child or names no --setup (a
    second census follows); after that its own tree plus 1 GB."""
    clock = Clock()
    now = clock.t + 1000
    clock.t = now
    past = _golden(600, 600, now)
    g, _ = gate(tmp_path, reading(commit=45.0, procs=past), clock)
    v = g.request("test", timeout=0)
    assert v.reasons == [] and v.load_gb == pytest.approx(46.0) and v.ours_gb == pytest.approx(4.5)
    assert g.request("golden", timeout=0).reasons == []          # past its census, a second one may start
    for still, why in ((_golden(600, 100, now), "younger than 7 minutes"),
                       (_golden(600, 600, now, setup=False), "no --setup: a second census follows"),
                       (_golden(600, 600, now, kids=(0.3,)), "a Python child runs")):
        g, _ = gate(tmp_path, reading(commit=45.0, procs=still), clock)
        v = g.request("test", timeout=0)
        assert v.ours_gb == pytest.approx(16.0), why
        assert v.load_gb == pytest.approx(45.0 + 16.0 - sum(p.private_gb for p in still)), why
        assert any("start below 55" in r for r in v.reasons) and any("our runs hold 16.0" in r for r in v.reasons), why
        assert any("a golden run is in its census (pid 600" in r for r in g.request("golden", timeout=0).reasons), why


def test_runs_are_counted_not_only_gigabytes(tmp_path):
    """2026-12-23, 03:33: one real test run and three light mutation loops held 9.0 GB, so nothing could start at
    56.6 GB of commit beside a GPU cell. A start of ours needs fewer than two big runs (3 GB or more with their Python
    descendants, holders' trees excluded; a golden run always) and less than 13 GB in all heavy processes."""
    clock = Clock()
    cell = (P(700, 1, "python.exe", 20.0, ("python", "driver.py")),)
    holder(tmp_path, "cell", [700], start=clock.t - 1000)
    test_run = (P(800, 1, "python.exe", 0.4, ("python", "-m", "pytest", "tests/test_a.py", "-n", "2")),
                P(801, 800, "python.exe", 2.6, ("python", "-c", "worker")),
                P(802, 800, "python.exe", 2.6, ("python", "-c", "worker")))
    loops = tuple(P(810 + i, 1, "python.exe", 1.25, ("python", "mutate.py")) for i in range(3))
    g, _ = gate(tmp_path, reading(commit=56.6, procs=cell + test_run + loops), clock)
    v = g.request("test", timeout=0)
    assert v.reasons == [] and v.ours_gb == pytest.approx(8.95) and v.n_ours == 5
    # a second big run: the count refuses, though the gigabytes would fit
    second = (P(900, 1, "python.exe", 3.2, ("python", "train.py")),)
    g, _ = gate(tmp_path, reading(commit=56.6, procs=cell + test_run + loops + second), clock)
    assert g.request("test", timeout=0).reasons == [
        "2 big runs of ours are going (3 GB or more each, a golden run always; start below 2)"]
    # a golden run is always big, however small it is now
    g, _ = gate(tmp_path, reading(commit=56.6, procs=cell + test_run + _golden(950, 900, clock.t, gb=0.2)), clock)
    assert any("2 big runs" in r for r in g.request("test", timeout=0).reasons)
    # a cell's tree is not ours; the option raises the count
    g, _ = gate(tmp_path, reading(commit=56.6, procs=cell + test_run + second), clock,
                limits=mg.Limits(max_runs=3))
    assert g.request("test", timeout=0).reasons == []


def test_a_golden_start_reserves_its_size_before_its_process_shows(tmp_path):
    clock = Clock()
    g, _ = gate(tmp_path, reading(commit=30.0), clock)
    assert g.request("golden", timeout=1).go
    clock.t += mg.SPACING_S + 1
    v = g.request("test", timeout=0)
    assert v.load_gb == pytest.approx(30.0 + 16.0 * (1 - 61 / mg.KINDS["golden"].growth_s))


def test_needs_reserves_a_holders_size_until_its_tree_holds_it(tmp_path):
    clock = Clock()
    g, _ = gate(tmp_path, reading(commit=30.0), clock)
    with mg.hold("train", needs=16, label="scenario run", gate=g) as h:
        rec = json.loads(Path(h.path).read_text())
        assert rec["needs"] is True and rec["expect_gb"] == 16
        clock.t += 3600                                # long after any time decay: the size still counts
        me = (P(os.getpid(), 1, "python.exe", 0.5, ("python", "neural-trade", "scenario", "run")),
              P(4000, os.getpid(), "python.exe", 6.0, ("python", "-c", "census")))
        g2, _ = gate(tmp_path, reading(commit=40.0, procs=me), clock)
        # the gate seen from another process: our own tree is not excluded
        v = mg.decide("test", reading(commit=40.0, procs=me), g2.load(clock.t), clock.t)
        assert v.load_gb == pytest.approx(40.0 + 16.0 - 6.7)


def test_the_cli_takes_needs(tmp_path, monkeypatch, capsys):
    fake = tmp_path / "reading.json"
    fake.write_text(json.dumps({"commit_gb": 30.0, "commit_limit_gb": 82.5, "disk_free_gb": 40.0, "cmdlines_ok": True,
                                "procs": [{"pid": 1, "ppid": 0, "name": "system"}]}))
    monkeypatch.setenv("NT_MACHINE_STATE", str(tmp_path / "state"))
    monkeypatch.setenv("NT_GATE_FAKE_READING", str(fake))
    assert mg.main(["start", "--kind", "train", "--needs", "16", "--timeout", "1", "--label", "scenario"]) == 0
    assert capsys.readouterr().out.startswith("GO")
    rec = json.loads((tmp_path / "state" / "starts.jsonl").read_text().splitlines()[-1])
    assert rec["expect_gb"] == 16 and rec["growth_s"] >= 180


def test_a_failed_reading_never_gives_go_while_waiting(tmp_path):
    def broken():
        raise OSError("snapshot failed")
    g, clock = gate(tmp_path, broken)
    v = g.request("test", timeout=30)
    assert not v.go and v.text.startswith("BUSY") and clock.t >= 1_000_030


# ------------------------------------------------------------------------------------------ repair round 1 (QA)


FULL = ("python", "-m", "pytest", "-q", "-m", "not slow", "-n", "8")


def _suite_waiting(tmp_path, pid, since):
    d = tmp_path / "state" / "suite_waiting"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{pid}.json").write_text(json.dumps({"pid": pid, "created": None, "since": since, "label": "full"}))
    return d / f"{pid}.json"


def test_a_waiting_suite_lets_cells_pass_and_blocks_them_once_let_go(tmp_path):
    """QA of NT-169/428: a full suite waiting at the gate (commit above 35 GB) blocked every GPU cell by its command
    line, so neither could start. While a suite waits, cells pass; once it is let go (its GO and its holder) it blocks
    them. When both wait, the cell goes first."""
    clock = Clock()
    suite = P(900, 1, "python.exe", 0.3, FULL)
    marker = _suite_waiting(tmp_path, 900, clock.t)
    g, _ = gate(tmp_path, reading(commit=40.0, procs=(suite,)), clock)
    assert any("start below 35" in r for r in g.request("suite", timeout=0, self_pids=[900]).reasons)
    v = g.request("cell", timeout=1)                       # the suite waits: the cell is let go
    assert v.go, v.reasons
    cell = P(700, 1, "python.exe", 8.0, ("python", "driver.py"))
    holder(tmp_path, "cell", [700], start=clock.t)
    g, _ = gate(tmp_path, reading(commit=50.0, procs=(suite, cell)), clock)
    assert any("a GPU cell runs" in r for r in g.request("suite", timeout=0, self_pids=[900]).reasons)
    # the cell ends, the commit falls: the suite gets its GO and becomes a holder
    (tmp_path / "state" / "holders" / "cell-700.json").unlink()
    clock.t += 400
    g, _ = gate(tmp_path, reading(commit=30.0, procs=(suite,)), clock)
    v = g.request("suite", timeout=1, self_pids=[900])
    assert v.go, v.reasons
    marker.unlink()
    holder(tmp_path, "suite", [900], start=clock.t)
    clock.t += 400
    v = g.request("cell", timeout=0)
    assert any("a full suite holds the lock" in r for r in v.reasons), v.reasons
    assert any("a full pytest suite -n 8 runs (pid 900)" in r for r in v.reasons), v.reasons


def test_when_a_cell_and_a_suite_both_wait_the_cell_goes_first(tmp_path):
    clock = Clock()
    procs = (P(900, 1, "python.exe", 0.3, FULL), P(700, 1, "python.exe", 0.3, ("python", "driver.py")))
    _suite_waiting(tmp_path, 900, clock.t)
    w = tmp_path / "state" / "waiters"
    w.mkdir(parents=True)
    (w / "700.json").write_text(json.dumps({"pid": 700, "created": None, "since": clock.t, "label": "c1"}))
    g, _ = gate(tmp_path, reading(commit=30.0, procs=procs), clock)
    assert any("the cell goes first" in r for r in g.request("suite", timeout=0, self_pids=[900]).reasons)
    assert g.request("cell", timeout=0, self_pids=[700]).reasons == []


def test_a_suite_lock_marks_itself_waiting_until_it_is_let_go(tmp_path):
    clock = Clock()
    seen = []
    commit = {"v": 40.0}

    def rd():
        seen.append(sorted(p.name for p in (tmp_path / "state" / "suite_waiting").glob("*.json")))
        if len(seen) > 2:
            commit["v"] = 30.0
        return reading(commit=commit["v"])
    lock = mg.SuiteLock(tmp_path / "state", label="full", say=lambda m: None, clock=clock,
                        sleep=clock.sleep, reader=rd)
    try:
        assert lock.acquire()
        assert [f"{os.getpid()}.json"] in seen                 # waiting at the gate: marked
        assert not list((tmp_path / "state" / "suite_waiting").glob("*.json"))     # let go: no longer waiting
        assert list((tmp_path / "state" / "holders").glob("suite-*.json"))
    finally:
        lock.release()


@pytest.mark.parametrize("delay", [45, 90, 150])
def test_a_start_counts_as_a_big_run_until_its_run_shows(tmp_path, delay):
    """QA of NT-169: with the 60 s spacing alone, runs whose memory showed after 75-150 s let a third big run in. A
    start counts as a big run from its GO until a run of ours created after it reaches 3 GB, or 180 s."""
    clock = Clock()
    t0 = clock.t
    gos = []

    def rd():
        procs = []
        for i, go in enumerate(gos):
            if clock.t < go + 400:                          # each run lasts 400 s
                gb = 3.5 if clock.t >= go + delay else 0.5
                procs.append(P(5000 + i, 1, "python.exe", gb, ("python", "-m", "pytest", f"t{i}.py"), go + 1))
        return reading(commit=30.0, procs=procs)
    g, _ = gate(tmp_path, rd, clock)
    worst = 0
    while clock.t < t0 + 1500:
        if g.check("test", record=True).go:
            gos.append(clock.t)
        worst = max(worst, sum(go <= clock.t < go + 400 for go in gos))
        clock.t += 5
    assert worst == 2, (delay, [go - t0 for go in gos])
    assert len(gos) >= 4                                    # new starts once runs end


def test_a_start_that_expects_less_than_a_big_run_does_not_count(tmp_path):
    clock = Clock()
    big = (P(800, 1, "python.exe", 4.0, ("python", "train.py"), clock.t - 1000),)
    g, _ = gate(tmp_path, reading(procs=big), clock)
    assert g.request("test", timeout=1, expect_gb=1.0).go
    clock.t += mg.SPACING_S + 1
    assert g.request("test", timeout=0).reasons == []      # 1 big run + a small start: room for one more
    assert g.request("test", timeout=1).go
    clock.t += mg.SPACING_S + 1
    v = g.request("test", timeout=0)
    assert any("2 big runs of ours are going" in r and "1 started and not shown yet" in r for r in v.reasons), v.reasons


def test_an_unreadable_holder_file_is_busy_and_named(tmp_path):
    clock = Clock()
    d = tmp_path / "state" / "holders"
    d.mkdir(parents=True)
    (d / "cell-700.json").write_text("{not json", encoding="utf-8")
    g, _ = gate(tmp_path, reading(commit=30.0), clock)
    v = g.request("test", timeout=0)
    assert any("a holder file cannot be read" in r and "cell-700.json" in r for r in v.reasons), v.reasons
    assert (d / "cell-700.json").exists()                  # never removed by the gate: its run may be alive


def test_a_broken_worktree_link_is_busy_never_a_second_state_dir(tmp_path, monkeypatch, capsys):
    wt = tmp_path / "wt"
    (wt / "scripts").mkdir(parents=True)
    gone = tmp_path / "moved" / ".git" / "worktrees" / "wt"
    (wt / ".git").write_text(f"gitdir: {gone}\n")
    with pytest.raises(mg.StateError, match="does not exist"):
        mg.git_common_dir(wt / "scripts" / "machine_gate.py")
    assert not gone.exists()
    monkeypatch.delenv(mg.STATE_ENV, raising=False)
    real = mg.git_common_dir
    monkeypatch.setattr(mg, "git_common_dir", lambda start=None: real(wt / "scripts" / "machine_gate.py"))
    assert mg.main(["start", "--timeout", "0"]) == 1
    out = capsys.readouterr().out
    assert out.startswith("BUSY") and str(gone) in out


def test_the_decision_lock_respects_the_timeout_and_never_decides_without_it(tmp_path, monkeypatch):
    clock = Clock()
    g, _ = gate(tmp_path, reading(commit=30.0), clock)
    other = mg.FileLock(g.root / "gate.mutex")
    assert other.try_acquire()
    monkeypatch.setattr(mg, "MUTEX_READING_WAIT_S", 0.2)
    try:
        t = time.monotonic()
        v = g.request("test", timeout=0)
        assert time.monotonic() - t < 5
        assert not v.go and any("decision lock" in r and "gate.mutex" in r for r in v.reasons), v.reasons
        g.mutex_wait_s = 0.2
        v = g.request("test", timeout=1)
        assert not v.go and not (g.root / "starts.jsonl").exists()
    finally:
        other.release()
    assert g.request("test", timeout=1).go


def test_a_processes_own_holders_do_not_hold_it_back(tmp_path):
    clock = Clock()
    me = (P(os.getpid(), 1, "python.exe", 0.2, ("python", "neural-trade", "scenario", "run")),)
    holder(tmp_path, "train", [os.getpid()], start=clock.t - 5, expect=16.0)
    g, _ = gate(tmp_path, reading(commit=45.0, procs=me), clock)
    assert g.request("census", timeout=0, self_pids=[os.getpid()]).reasons == []
    assert any("start below 55" in r for r in g.request("census", timeout=0).reasons)


def test_a_waiter_pid_reused_by_another_program_is_not_alive(tmp_path):
    clock = Clock()
    w = tmp_path / "state" / "waiters"
    w.mkdir(parents=True)
    (w / "700.json").write_text(json.dumps({"pid": 700, "created": 123.0, "since": clock.t, "label": "c1"}))
    g, _ = gate(tmp_path, reading(procs=(P(700, 1, "svchost.exe"),)), clock)
    assert g.request("test", timeout=0).reasons == []


def test_a_foreign_lock_without_a_pid_expires_and_one_with_a_dead_pid_is_ignored(tmp_path, monkeypatch):
    lock = tmp_path / "suite_window.lock"
    lock.write_text("held by hand\n")
    monkeypatch.setenv(mg.FOREIGN_LOCKS_ENV, str(lock))
    g, clock = gate(tmp_path, reading())
    assert any("foreign locks" in r for r in g.request("test", timeout=0).reasons)
    old = time.time() - mg.FOREIGN_NO_PID_MAX_AGE_S - 10
    os.utime(lock, (old, old))
    assert g.request("test", timeout=0).reasons == []
    lock.write_text("pid=777\n")
    assert g.request("test", timeout=0).reasons == []                     # 777 is not running
    g, _ = gate(tmp_path, reading(procs=(P(777, 1, "python.exe", 0.2, ("python", "x.py")),)), clock)
    assert any("foreign locks" in r for r in g.request("test", timeout=0).reasons)


@pytest.mark.parametrize("opt", ["--markers", "--fixtures", "--fixtures-per-test"])
def test_listing_options_run_no_test_and_block_no_cell(tmp_path, opt):
    assert mg.parse_pytest_args([opt]).collect_only
    g, _ = gate(tmp_path, reading(procs=(P(900, 1, "python.exe", 0.3, ("python", "-m", "pytest", opt)),)))
    assert g.request("cell", timeout=0).reasons == []


def test_a_start_whose_run_never_shows_stops_counting_after_180_s(tmp_path):
    clock = Clock()
    big = (P(800, 1, "python.exe", 4.0, ("python", "train.py"), clock.t - 1000),)
    g, _ = gate(tmp_path, reading(procs=big), clock)
    assert g.request("test", timeout=1).go                 # its run never starts
    clock.t += mg.SPACING_S + 1
    assert any("1 started and not shown yet" in r for r in g.request("test", timeout=0).reasons)
    clock.t += mg.START_SHOW_S - mg.SPACING_S
    assert g.request("test", timeout=0).reasons == []
