"""The full-suite lock (NT-169, D-048): tests/conftest.py makes a full pytest run take an OS lock and wait for it,
printing who holds it; a targeted run does not. Two real pytest subprocesses check it end to end."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_machine_gate import mg

REPO = Path(__file__).resolve().parent.parent


def fake_config(args, root, *, worker=False, collectonly=False):
    cfg = SimpleNamespace(option=SimpleNamespace(help=False, collectonly=collectonly),
                          invocation_params=SimpleNamespace(args=tuple(args), dir=Path(root)), rootpath=Path(root))
    if worker:
        cfg.workerinput = {"workerid": "gw0"}
    return cfg


@pytest.mark.parametrize("env, platform, mode", [
    ({}, "win32", "on"),
    ({"NT_SUITE_LOCK": "lock"}, "win32", "lock"),
    ({"NT_SUITE_LOCK": "off"}, "win32", "off"),
    ({"CI": "true"}, "win32", "off"),
    ({"GITHUB_ACTIONS": "true"}, "win32", "off"),
    ({}, "linux", "off"),
    ({"NT_SUITE_LOCK": "force"}, "linux", "on"),
    ({"NT_SUITE_LOCK": "force", "CI": "true"}, "linux", "on"),
    ({"NT_SUITE_LOCK_HELD": "123"}, "win32", "off"),          # a pytest started inside a suite never waits for it
])
def test_suite_mode(env, platform, mode):
    assert mg.suite_mode(env, platform) == mode


def test_a_full_run_takes_the_lock_and_a_targeted_run_or_a_worker_does_not(tmp_path, monkeypatch):
    monkeypatch.setenv(mg.STATE_ENV, str(tmp_path / "state"))
    monkeypatch.delenv(mg.SUITE_HELD_ENV, raising=False)
    env = {"NT_SUITE_LOCK": "force-lock"}
    root = tmp_path
    for args in (["tests/test_x.py", "-n", "2"], ["-k", "foo"], ["tests/test_x.py::t"]):
        assert mg.pytest_suite_lock(fake_config(args, root), env=env) is None, args
    assert mg.pytest_suite_lock(fake_config([], root, worker=True), env=env) is None
    assert mg.pytest_suite_lock(fake_config([], root, collectonly=True), env=env) is None
    lock = mg.pytest_suite_lock(fake_config(["-m", "not slow", "-n", "8"], root), env=env)
    try:
        assert lock is not None and lock.lock.fd is not None
        assert os.environ[mg.SUITE_HELD_ENV] == str(os.getpid())
        assert not mg.FileLock(tmp_path / "state" / "suite.lock").try_acquire()
        assert lock.owner()["pid"] == os.getpid() and "not slow" in lock.owner()["label"]
    finally:
        lock.release()
    assert mg.SUITE_HELD_ENV not in os.environ
    probe = mg.FileLock(tmp_path / "state" / "suite.lock")
    assert probe.try_acquire()
    probe.release()


def test_the_suite_waits_for_the_machine_and_marks_itself_as_a_holder(tmp_path):
    clock = SimpleNamespace(t=1_000_000.0)
    state = {"commit": 40.0}
    root = tmp_path / "state"
    said = []

    def tick(s):
        clock.t += s
        state["commit"] = 30.0 if clock.t > 1_000_100 else 40.0

    def rd():
        return mg.Reading(state["commit"], 82.5, 40.0, (mg.Proc(os.getpid(), 1, "python.exe", 0.2, ("python",)),))
    lock = mg.SuiteLock(root, label="pytest -n 8", expect_gb=22.0, say=said.append, clock=lambda: clock.t,
                        sleep=tick)
    orig = mg.read_machine
    mg.read_machine = rd
    try:
        # the Gate inside SuiteLock uses the module's reader: patch it for this test
        g_init = mg.Gate.__init__

        def init(self, root_, **kw):
            kw["reader"] = rd
            g_init(self, root_, **kw)
        mg.Gate.__init__ = init
        try:
            assert lock.acquire()
        finally:
            mg.Gate.__init__ = g_init
        assert clock.t > 1_000_100                          # it waited until the commit fell under 35 GB
        assert any("commit 40.0" in m and "start below 35" in m for m in said), said
        holders = list((root / "holders").glob("suite-*.json"))
        assert len(holders) == 1
    finally:
        mg.read_machine = orig
        lock.release()
    assert not list((root / "holders").glob("*.json"))


def test_an_interrupted_wait_leaves_no_lock(tmp_path):
    def boom(_s):
        raise KeyboardInterrupt
    root = tmp_path / "state"

    lock = mg.SuiteLock(root, label="x", say=lambda m: None, sleep=boom)
    g_init = mg.Gate.__init__

    def init(self, root_, **kw):
        kw["reader"] = lambda: mg.Reading(80.0, 82.5, 40.0, ())
        g_init(self, root_, **kw)
    mg.Gate.__init__ = init
    try:
        with pytest.raises(KeyboardInterrupt):
            lock.acquire()
    finally:
        mg.Gate.__init__ = g_init
    probe = mg.FileLock(root / "suite.lock")
    assert probe.try_acquire()
    probe.release()
    assert mg.SUITE_HELD_ENV not in os.environ or os.environ[mg.SUITE_HELD_ENV] != str(os.getpid())


def test_conftest_hooks_skip_workers_and_release_on_unconfigure(monkeypatch):
    from tests import conftest
    called = []
    monkeypatch.setattr(mg, "pytest_suite_lock", lambda cfg: called.append(cfg) or SimpleNamespace(
        release=lambda: called.append("released")))
    monkeypatch.setitem(sys.modules, "machine_gate", mg)
    monkeypatch.setenv("NT_SUITE_LOCK", "force")
    worker = SimpleNamespace(workerinput={})
    conftest.pytest_configure(worker)
    assert called == []
    cfg = SimpleNamespace()
    conftest.pytest_configure(cfg)
    assert called == [cfg]
    conftest.pytest_unconfigure(cfg)
    assert called[-1] == "released" and cfg._nt_suite_lock is None


# ------------------------------------------------------------------------------------- two real pytest processes

_CONFTEST = """
import importlib.util, sys
_s = importlib.util.spec_from_file_location("nt_repo_conftest", {path!r})
_m = importlib.util.module_from_spec(_s)
sys.modules["nt_repo_conftest"] = _m
_s.loader.exec_module(_m)
pytest_configure = _m.pytest_configure
pytest_unconfigure = _m.pytest_unconfigure
"""


def _project(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (proj / "conftest.py").write_text(_CONFTEST.format(path=str(REPO / "tests" / "conftest.py")), encoding="utf-8")
    (proj / "test_trivial.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in (mg.SUITE_HELD_ENV, "PYTEST_ADDOPTS", "PYTEST_XDIST_WORKER")}
    env.update(NT_SUITE_LOCK="force-lock", NT_MACHINE_STATE=str(tmp_path / "state"), PYTHONIOENCODING="utf-8",
               PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / "src"), env.get("PYTHONPATH", "")]))
    return proj, env


def _pytest(proj, env, *args):
    return subprocess.Popen([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args], cwd=str(proj),
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")


def test_a_full_suite_waits_for_the_holder_and_a_targeted_run_does_not(tmp_path):
    proj, env = _project(tmp_path)
    held = mg.SuiteLock(tmp_path / "state", label="the holder of test_suite_lock", gate=False, say=lambda m: None)
    assert held.acquire(timeout=5)
    try:
        full = _pytest(proj, env, "-m", "not slow")
        targeted = _pytest(proj, env, "test_trivial.py")
        out, err = targeted.communicate(timeout=180)
        assert targeted.returncode == 0, (out, err)
        assert "suite lock" not in err
        time.sleep(3.0)
        assert full.poll() is None                  # still waiting for the lock
    finally:
        held.release()
    out, err = full.communicate(timeout=180)
    assert full.returncode == 0, (out, err)
    assert f"suite lock: waiting for pid {os.getpid()} (the holder of test_suite_lock" in err, err
    assert "1 passed" in out
    # the finished suite released its lock
    probe = mg.FileLock(tmp_path / "state" / "suite.lock")
    assert probe.try_acquire()
    probe.release()


def test_a_killed_waiting_suite_leaves_the_lock_free(tmp_path):
    proj, env = _project(tmp_path)
    holder = _pytest(proj, env)                     # a full suite: takes the lock, runs the trivial test, exits
    holder.communicate(timeout=180)
    assert holder.returncode == 0
    code = ("import importlib.util,sys,time;"
            f"s=importlib.util.spec_from_file_location('m',{str(REPO / 'scripts' / 'machine_gate.py')!r});"
            "m=importlib.util.module_from_spec(s);sys.modules['m']=m;s.loader.exec_module(m);"
            f"l=m.SuiteLock({str(tmp_path / 'state')!r},label='killed',gate=False);l.acquire();"
            "print('held',flush=True);time.sleep(120)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "held"
        assert not mg.FileLock(tmp_path / "state" / "suite.lock").try_acquire()
    finally:
        p.kill()
        p.wait()
    full = _pytest(proj, env, "-m", "not slow")
    out, err = full.communicate(timeout=180)
    assert full.returncode == 0 and "waiting" not in err, (out, err)


# ------------------------------------------------------------------------------------------ repair round 1 (QA)


@pytest.mark.parametrize("flag", ["markers", "showfixtures", "show_fixtures_per_test"])
def test_listing_options_take_no_lock(tmp_path, monkeypatch, flag):
    monkeypatch.setenv(mg.STATE_ENV, str(tmp_path / "state"))
    cfg = fake_config([], tmp_path)
    setattr(cfg.option, flag, True)
    assert mg.pytest_suite_lock(cfg, env={"NT_SUITE_LOCK": "force-lock"}) is None


def test_pytests_own_parse_decides_full_or_targeted(tmp_path, monkeypatch):
    """`--count 3 -n 8` (a plugin's option with a value) is a full suite: the 3 is not a test path."""
    monkeypatch.setenv(mg.STATE_ENV, str(tmp_path / "state"))
    monkeypatch.delenv(mg.SUITE_HELD_ENV, raising=False)
    env = {"NT_SUITE_LOCK": "force-lock"}
    cfg = fake_config(["--count", "3", "-n", "8"], tmp_path)
    cfg.option.keyword = ""
    cfg.args, cfg.args_source = [str(tmp_path / "tests")], SimpleNamespace(name="TESTPATHS")
    lock = mg.pytest_suite_lock(cfg, env=env)
    try:
        assert lock is not None
    finally:
        lock.release()
    cfg.args, cfg.args_source = ["tests/test_x.py"], SimpleNamespace(name="ARGS")
    assert mg.pytest_suite_lock(cfg, env=env) is None
    cfg.args, cfg.option.keyword = [], "foo"
    assert mg.pytest_suite_lock(cfg, env=env) is None


def test_the_waiting_messages_name_a_way_out(tmp_path):
    said = []
    held = mg.SuiteLock(tmp_path / "state", label="holder", gate=False, say=lambda m: None)
    assert held.acquire(timeout=5)
    try:
        waiting = mg.SuiteLock(tmp_path / "state", label="second", gate=False, say=said.append)
        assert not waiting.acquire(timeout=0.5)
    finally:
        held.release()
    assert said and "Ctrl-C" in said[0] and "[ci]" in said[0] and "off" not in said[0]


def test_conftest_without_the_script_takes_no_lock_and_says_so(tmp_path, monkeypatch, capsys):
    from tests import conftest
    monkeypatch.setattr(conftest, "REPO_ROOT", tmp_path)
    monkeypatch.delitem(sys.modules, "machine_gate", raising=False)
    monkeypatch.setenv("NT_SUITE_LOCK", "force")
    cfg = SimpleNamespace()
    conftest.pytest_configure(cfg)
    assert getattr(cfg, "_nt_suite_lock", None) is None
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "scripts/machine_gate.py is missing" in err
