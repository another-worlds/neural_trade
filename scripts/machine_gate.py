"""The machine gate: one start at a time while the machine has room, a lock for full test suites, and markers for GPU
cells (NT-169, NT-428; the scratch gate of the night of 2026-12-23 was its model).

Every agent and study driver on this machine asks it before a run that takes memory:

    python scripts/machine_gate.py start [--kind test|golden|census|train|cell] [--timeout 540] [--label TEXT]
        GO (exit 0) or BUSY with the reasons (exit 1). One GO is one start, within a minute. --timeout 0 is a reading.
    python scripts/machine_gate.py status
        one reading: FREE (exit 0) or BUSY (exit 1), never a permission; then the holders and the recent starts.
    python scripts/machine_gate.py hold --kind cell --expect-gb 25 [--label TEXT] -- <command ...>
        waits for GO, marks the command as a running holder (pid, start, expected memory) while it runs, returns its
        exit code. A study driver in Python uses ``with machine_gate.hold("cell", expect_gb=25, label=...) as h:``
        and ``h.add_pid(child.pid)``.
    python scripts/machine_gate.py suite -- <command ...>
        takes the suite lock, waits for GO as a full suite, runs the command (tests/conftest.py does this by itself for
        a full pytest run, see :func:`pytest_suite_lock`).

**One state directory for every worktree** (:func:`state_dir`): ``$NT_MACHINE_STATE``, else ``nt-machine/`` in the
repository's common git directory (``git rev-parse --git-common-dir``), found from this file without running git.

**What a GO needs** (:func:`decide`; every limit is a constant below, with its reason, and an option of ``start``):

1. no live *quiet* holder (a timing window, RUNBOOK "GPU rules"), no foreign lock file (``$NT_GATE_FOREIGN_LOCKS``);
2. a GPU cell: no other live cell, no suite holding the lock, and no full pytest suite on the machine, by its command
   line (a pytest run with no test file, node or sub-folder argument, or with more than :data:`MAX_TARGETED_WORKERS`
   xdist workers; NT-428). A targeted ``pytest <files> -n 2`` does not block a cell: the commit charge covers it. A
   full suite that still waits (for the suite lock or for its GO; it marks itself in ``suite_waiting/``) does not
   block a cell either: a suite blocks cells only once it has been let go;
3. a full suite: no live GPU cell and no GPU cell that waits for memory (RUNBOOK: a full suite and a GPU cell never
   run together). **When both wait, the cell goes first**: a waiting suite never holds a cell back, and a waiting
   cell holds the suite back;
4. anything else: no GPU cell that waits for memory (a waiter younger than :data:`WAITER_MAX_AGE_S`);
5. nobody got a GO in the last :data:`SPACING_S` seconds, so the next one sees the memory the last one took;
6. tests, golden runs, censuses and CPU training (:func:`our_runs`): fewer than :data:`MAX_RUNS` big runs (a run is a
   Python process with its Python descendants, outside the holders' trees; big is :data:`RUN_GB` or more, a golden
   run always is) and less than :data:`OURS_MAX_GB` in all our heavy processes together. This is the RUNBOOK rule
   "at most two agents with TensorFlow work at once", measured directly. A start of ours counts as one of the big
   runs from its GO until its run shows (a run of ours created after the GO that reached :data:`RUN_GB`) or
   :data:`START_SHOW_S` have passed (:func:`pending_starts`); a start that expects less than :data:`RUN_GB` does not;
7. the commit charge plus what recent starts, holders and running heavy commands will still take (:func:`reserve_gb`,
   :data:`KNOWN_HEAVY`: a golden run counts 16 GB while its census may still run, its children included, and its own
   tree plus 1 GB after it; ``--needs`` says a run's own size) stays below the kind's limit (:data:`KINDS`;
   :data:`MAX_COMMIT_WITH_CELL_GB` while a cell runs);
8. the page file has room on its disk: the disk's free space plus what the page file has already grown above its size
   at rest (:data:`PAGEFILE_REST_GB`; grown = commit limit - physical memory - that size) is at least
   :data:`MIN_DISK_FREE_GB`, and the disk has :data:`DISK_FLOOR_GB` free in any case. Where physical memory cannot be
   read (Linux), grown is 0 and the rule is free space alone.

A reading that fails counts as busy, and so does a holder file that cannot be read or a state directory that a broken
worktree link points to (the BUSY line names the file). A holder or a waiter whose process is gone is abandoned and
removed. The gate's decision runs under an OS file lock, so several processes that ask at once get one GO between
them.

This file imports only the standard library (``psutil`` lazily, for the command lines of Python processes), and a
reading takes about a quarter of a second on this machine: it never imports TensorFlow or ``neural_trade``.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------------------------------------- the limits

#: Seconds between two GOs. A run takes its memory in its first minute; the next request must see it (the second
#: incident of 2026-12-23, 02:14: several test runs started within the same seconds and the commit reached 94.7 GB).
SPACING_S = 60.0
#: Our heavy Python processes (outside GPU cells and the suite) may hold this much together before a start of ours is
#: refused. 9 GB counted light processes as if they were runs: at 03:33 on 2026-12-23 one test run and three light
#: mutation loops held 9.0 GB and nothing could start at 56.6 GB of commit with three cores busy. With the run count
#: below doing the main work, 13 GB is two TensorFlow test runs at -n 2 plus light helpers.
OURS_MAX_GB = 13.0
#: A run (a Python process with its Python descendants) is big from this much on; a golden run always is.
RUN_GB = 3.0
#: A start of ours counts as a big run until its run shows, at most this long: a run reaches 3 GB within about two
#: minutes (QA of NT-169: with the 60 s spacing alone, runs whose memory showed after 75-150 s let a third one in).
START_SHOW_S = 180.0
#: Fewer big runs than this may run when one of ours starts: RUNBOOK "at most two agents with TensorFlow work at once"
#: (2026-12-04/05 and 2026-12-23: C: filled through the page file with more).
MAX_RUNS = 2
#: A Python process counts as heavy from this private memory on (an idle interpreter or a watcher holds 0.05-0.3 GB).
HEAVY_GB = 0.7
#: While a GPU cell runs, a test may start up to this commit charge: no second cell will start (one at a time), and
#: the cell's own growth is in the reserve. 62 + a targeted run's 6 GB stays under the 82.5 GB commit limit.
MAX_COMMIT_WITH_CELL_GB = 62.0
#: The page file grows on C: (C: fell to 0.6 GB at 02:14 on 2026-12-23 and to 0.2 GB three times on 2026-12-04/05).
#: The disk's free space plus what the page file has already grown must reach this: room the page file has taken
#: still counts as room. Free space alone said BUSY for good once the page file grew from 16 to 18.6 GB at 06:41 on
#: 2026-12-23 and stayed (C: then had 10 GB free instead of 13, whatever the load).
MIN_DISK_FREE_GB = 12.0
#: The page file's size at rest on this machine (commit limit 82.5 - physical memory 63.9 = 18.6 GB after the growth).
PAGEFILE_REST_GB = 16.0
#: The disk keeps this much free in any case, however much the page file has grown.
DISK_FLOOR_GB = 7.0
PAGEFILE_DISK = "C:/" if os.name == "nt" else "/"
#: A pytest run with more xdist workers than this blocks a GPU cell even with test paths (NT-428; targeted runs use
#: -n 2, the night rules' limit; the fast suite uses -n 8).
MAX_TARGETED_WORKERS = 4
#: A GPU cell that waits for memory keeps other starts out for at most this long (the scratch gpu_cell.wait rule).
WAITER_MAX_AGE_S = 1200.0
#: How long the gate waits for its own decision lock before it answers busy (never longer than the request's
#: --timeout; a reading, --timeout 0, waits at most MUTEX_READING_WAIT_S).
MUTEX_WAIT_S = 30.0
MUTEX_READING_WAIT_S = 2.0
#: A file of $NT_GATE_FOREIGN_LOCKS without a "pid=" line blocks for at most this long after its last change; one with
#: a pid blocks while that process lives (a leftover gpu_cell.wait would otherwise block every start for ever).
FOREIGN_NO_PID_MAX_AGE_S = 3600.0
#: A hint printed with every waiting message: how to stop waiting without switching the lock off.
WAY_OUT = ("to stop waiting: Ctrl-C, then run only the test files you need (a targeted run takes no lock), or push "
           "with [ci] in the head commit's message for the whole suite on GitHub (D-091)")
POLL_S = 5.0


@dataclass(frozen=True)
class Kind:
    """A kind of start: the commit charge below which it may start, the memory it will take and how fast."""
    max_commit_gb: float
    expect_gb: float
    growth_s: float
    why: str


KINDS = {
    "test": Kind(55.0, 6.0, 120.0, "a targeted pytest at -n 2: the controller and two workers of up to 2.5 GB each; "
                 "55 GB leaves room for a GPU cell's 25 GB under the 82.5 GB limit (D-087)"),
    "golden": Kind(55.0, 16.0, 120.0, "scripts/golden_run.py: the preflight census starts seven subprocesses of about "
                   "2 GB for 1.5-3 minutes (2026-12-23, 03:01: two golden runs 14 s apart took 28 GB); once its process "
                   "runs, KNOWN_HEAVY counts it"),
    "census": Kind(55.0, 4.0, 120.0, "one preflight census: two CPU subprocesses of about 2 GB"),
    "train": Kind(55.0, 4.0, 180.0, "one CPU training or measurement script"),
    "cell": Kind(55.0, 25.0, 240.0, "a GPU cell of the Binance timed layout grows to about 25 GB in its first 4 minutes "
                 "(2026-12-23); D-087's 55 GB launch line"),
    "suite": Kind(35.0, 22.0, 420.0, "a full suite at -n 8 commits about 20 GB (fast) to 40 GB (slow); RUNBOOK "
                  "(2026-12-05): start only under 35 GB"),
    "quiet": Kind(55.0, 4.0, 120.0, "a timing window (D-018): while it is held nothing else starts"),
}
#: Running commands whose memory comes later than their start (pattern in the command line, GB with the process's
#: children, why). From its start until its tree holds that much, the difference is reserved. NT-440 (the census picks
#: its workers from the CPU count, not the memory) is the root cause; a caller that knows its size passes --needs.
#: The reserve ends with the census: a match younger than ``census_s``, or with a Python child, or without ``single``
#: on its command line (another census follows) counts ``gb``; after that its own tree plus ``after_gb``. At 03:22 on
#: 2026-12-23 two golden runs past their census (3.5 GB each) counted as 32 GB and kept eleven requests waiting.
KNOWN_HEAVY = (
    ("golden_run.py", 16.0, "the preflight census: seven subprocesses of about 2 GB for 1.5-3 minutes (2026-12-23, "
                            "03:01: two golden runs 14 s apart took 28 GB and C: fell to 5.0 GB)"),
)
#: pattern -> (census_s, single, after_gb) for the entries of KNOWN_HEAVY.
CENSUS = {"golden_run.py": (420.0, "--setup", 1.0)}
#: Kinds limited by our own heavy processes (point 6 of the module docstring).
OURS_KINDS = ("test", "golden", "census", "train")
#: Kinds that hold a marker while they run (``hold``) and how many may run at once.
HOLDER_KINDS = ("cell", "suite", "quiet", "train")


@dataclass(frozen=True)
class Limits:
    spacing_s: float = SPACING_S
    ours_max_gb: float = OURS_MAX_GB
    run_gb: float = RUN_GB
    max_runs: int = MAX_RUNS
    heavy_gb: float = HEAVY_GB
    max_commit_with_cell_gb: float = MAX_COMMIT_WITH_CELL_GB
    min_disk_free_gb: float = MIN_DISK_FREE_GB
    pagefile_rest_gb: float = PAGEFILE_REST_GB
    disk_floor_gb: float = DISK_FLOOR_GB
    max_targeted_workers: int = MAX_TARGETED_WORKERS
    waiter_max_age_s: float = WAITER_MAX_AGE_S
    max_commit_gb: float | None = None      # overrides the kind's line
    max_cells: int = 1                      # RUNBOOK: one Binance timed cell at a time (the note under D-087)


# ------------------------------------------------------------------------------------------------------ the state dir

STATE_ENV = "NT_MACHINE_STATE"
FOREIGN_LOCKS_ENV = "NT_GATE_FOREIGN_LOCKS"            # files whose presence blocks every start (a quiet window)
FOREIGN_CELLS_ENV = "NT_GATE_FOREIGN_CELL_LOCKS"       # files of another driver's running cell: a line "pid=<n>"
SUITE_ENV = "NT_SUITE_LOCK"            # off | lock (no machine gate) | on (default on Windows) | force (any platform)
SUITE_HELD_ENV = "NT_SUITE_LOCK_HELD"  # set in a suite's process: a pytest it starts never waits for its parent's lock


class StateError(RuntimeError):
    """The state directory cannot be found or used (a broken worktree link): the gate answers busy."""


def git_common_dir(start: Path | None = None) -> Path | None:
    """The repository's common git directory, read from the ``.git`` entry above ``start`` (no git process): a
    directory in the main checkout, a ``gitdir:`` file in a worktree whose ``commondir`` points back. A ``.git`` file
    that points to a directory that does not exist (a worktree moved with its repository) raises
    :class:`StateError`, so the state never splits into a second place."""
    here = (start or Path(__file__)).resolve()
    for d in [here, *here.parents]:
        g = d / ".git"
        if g.is_dir():
            return g
        if g.is_file():
            try:
                gitdir = Path(g.read_text(encoding="utf-8").split("gitdir:", 1)[1].strip())
            except (OSError, IndexError):
                break
            if not gitdir.is_absolute():
                gitdir = (d / gitdir).resolve()
            if not gitdir.is_dir():
                raise StateError(f"{g} points to {gitdir}, which does not exist (a broken worktree link: run the "
                                 f"main checkout's scripts/machine_gate.py by its full path, or repair the worktree)")
            common = gitdir / "commondir"
            try:
                found = (gitdir / common.read_text(encoding="utf-8").strip()).resolve() if common.exists() else gitdir
            except OSError as e:
                raise StateError(f"{common} cannot be read: {e}") from e
            if not found.is_dir():
                raise StateError(f"{common} points to {found}, which does not exist (a broken worktree link)")
            return found
    try:
        out = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=str(here.parent), capture_output=True,
                             text=True, encoding="utf-8", timeout=10)
        return (here.parent / out.stdout.strip()).resolve() if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def state_dir() -> Path:
    env = os.environ.get(STATE_ENV)
    if env:
        p = Path(env)
    else:
        common = git_common_dir()
        if common is None or not common.is_dir():
            raise StateError(f"no git directory above {__file__}; set {STATE_ENV}")
        p = common / "nt-machine"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------------------------------- the file lock


class FileLock:
    """An OS lock on one byte of a file: released by the OS when its process dies, so it is never left behind."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.fd: int | None = None

    def try_acquire(self) -> bool:
        if self.fd is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self.fd = fd
        return True

    def acquire(self, timeout: float | None, *, poll_s: float = 0.05, sleep=time.sleep, clock=time.monotonic) -> bool:
        end = None if timeout is None else clock() + timeout
        while not self.try_acquire():
            if end is not None and clock() >= end:
                return False
            sleep(poll_s)
        return True

    def release(self) -> None:
        if self.fd is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                os.lseek(self.fd, 0, os.SEEK_SET)
                with contextlib.suppress(OSError):
                    msvcrt.locking(self.fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                with contextlib.suppress(OSError):
                    fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)
            self.fd = None


def _write_json(path: Path, obj) -> None:
    _write_text(path, json.dumps(obj, ensure_ascii=False))


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for _ in range(20):                        # a reader may hold the file open for a moment (Windows)
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(tmp, path)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ----------------------------------------------------------------------------------------------- reading the machine


@dataclass(frozen=True)
class Proc:
    pid: int
    ppid: int
    name: str                       # the executable's file name, lower case
    private_gb: float = 0.0         # read for Python processes only
    cmdline: tuple | None = None    # read for Python processes only; None when it could not be read
    created: float | None = None    # the process's start time (epoch seconds), for Python processes only


@dataclass(frozen=True)
class Reading:
    commit_gb: float
    commit_limit_gb: float
    disk_free_gb: float
    procs: tuple = ()
    cmdlines_ok: bool = True
    #: Commit limit minus physical memory: the page file's present size (None where physical memory is not read).
    pagefile_gb: float | None = None

    def pagefile_grown_gb(self, rest_gb: float = PAGEFILE_REST_GB) -> float:
        """How much the page file has grown above its size at rest (0 where it cannot be read)."""
        return 0.0 if self.pagefile_gb is None else max(0.0, self.pagefile_gb - rest_gb)


def _is_python(name: str) -> bool:
    return name.startswith("python")


def _read_windows() -> Reading:
    import ctypes
    from ctypes import wintypes

    class PI(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable", "SystemCache",
            "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")] + [(n, wintypes.DWORD) for n in (
                "HandleCount", "ProcessCount", "ThreadCount")]

    class PE(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("pid", wintypes.DWORD),
                    ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("ppid", wintypes.DWORD), ("prio", wintypes.LONG), ("flags", wintypes.DWORD),
                    ("exe", ctypes.c_wchar * 260)]

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    pi = PI()
    pi.cb = ctypes.sizeof(PI)
    if not psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
        raise OSError(f"GetPerformanceInfo failed ({ctypes.get_last_error()})")
    g = pi.PageSize / 2 ** 30
    snap = k32.CreateToolhelp32Snapshot(2, 0)          # TH32CS_SNAPPROCESS
    if not snap or snap == wintypes.HANDLE(-1).value:
        raise OSError("CreateToolhelp32Snapshot failed")
    raw, e = [], PE()
    e.dwSize = ctypes.sizeof(PE)
    ok = k32.Process32FirstW(wintypes.HANDLE(snap), ctypes.byref(e))
    while ok:
        raw.append((int(e.pid), int(e.ppid), e.exe.lower()))
        ok = k32.Process32NextW(wintypes.HANDLE(snap), ctypes.byref(e))
    k32.CloseHandle(wintypes.HANDLE(snap))
    if not raw:
        raise OSError("the process list is empty")
    try:
        import psutil
    except ImportError:
        psutil = None
    procs, cmd_ok = [], psutil is not None
    for pid, ppid, exe in raw:
        if not _is_python(exe):
            procs.append(Proc(pid, ppid, exe))
            continue
        priv = 0.0
        h = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if h:
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            if psapi.GetProcessMemoryInfo(wintypes.HANDLE(h), ctypes.byref(c), c.cb):
                priv = c.PagefileUsage / 2 ** 30
            k32.CloseHandle(wintypes.HANDLE(h))
        cmd = created = None
        if psutil is not None:
            try:
                p = psutil.Process(pid)
                cmd, created = tuple(p.cmdline()), p.create_time()
            except psutil.NoSuchProcess:
                continue                               # gone since the snapshot
            except (psutil.AccessDenied, OSError):
                pass
        procs.append(Proc(pid, ppid, exe, priv, cmd, created))
    return Reading(pi.CommitTotal * g, pi.CommitLimit * g, shutil.disk_usage(PAGEFILE_DISK).free / 2 ** 30,
                   tuple(procs), cmd_ok, (pi.CommitLimit - pi.PhysicalTotal) * g if pi.PhysicalTotal else None)


def _read_posix() -> Reading:
    info = {}
    with open("/proc/meminfo", encoding="ascii") as fh:
        for ln in fh:
            k, v = ln.split(":", 1)
            info[k] = float(v.split()[0]) / 2 ** 20     # kB -> GB
    import psutil
    procs = []
    for p in psutil.process_iter(["pid", "ppid", "name", "cmdline", "create_time", "memory_info"]):
        i = p.info
        name = (i.get("name") or "").lower()
        mem = i.get("memory_info")
        procs.append(Proc(i["pid"], i.get("ppid") or 0, name, (mem.rss / 2 ** 30) if mem else 0.0,
                          tuple(i.get("cmdline") or ()), i.get("create_time")))
    return Reading(info["Committed_AS"], info["CommitLimit"], shutil.disk_usage(PAGEFILE_DISK).free / 2 ** 30,
                   tuple(procs), True)


def read_machine() -> Reading:
    """One reading of this machine. Raises when a part cannot be read (the gate then answers busy)."""
    fake = os.environ.get("NT_GATE_FAKE_READING")     # tests only: a JSON file with a Reading's fields
    if fake:
        d = json.loads(Path(fake).read_text(encoding="utf-8"))
        procs = tuple(Proc(**{**p, "cmdline": tuple(p["cmdline"]) if p.get("cmdline") is not None else None})
                      for p in d.pop("procs", []))
        return Reading(procs=procs, **d)
    return _read_windows() if os.name == "nt" else _read_posix()


# ----------------------------------------------------------------------------------------------------- pytest runs

#: pytest options that take a separate value (so the value is not read as a test path).
_VALUE_OPTS = {
    "-m", "-k", "-n", "-p", "-c", "-o", "-W", "-r", "--numprocesses", "--maxprocesses", "--maxfail", "--durations",
    "--durations-min", "--tb", "--dist", "--cov", "--cov-report", "--cov-config", "--cov-fail-under", "--junitxml",
    "--junit-xml", "--junit-prefix", "--rootdir", "--basetemp", "--deselect", "--ignore", "--ignore-glob",
    "--timeout", "--log-level", "--log-file", "--log-cli-level", "--log-format", "--confcutdir", "--import-mode",
    "--capture", "--color", "--tx", "--rsyncdir", "--override-ini", "--inifile", "--config-file", "--json-report-file",
    "--random-order-seed", "--html", "--report-log", "--debug", "--trace-config", "--dist-load", "--max-worker-restart",
}


@dataclass(frozen=True)
class PytestArgs:
    paths: tuple = ()
    keyword: str | None = None
    marker: str | None = None
    workers: str | None = None      # "-n" as given ("8", "auto", "0"); None without -n
    collect_only: bool = False


def pytest_argv(cmdline) -> list | None:
    """The arguments after ``pytest`` in a command line (``python -m pytest ...``, ``pytest.exe ...``,
    ``.../pytest-script.py ...``); None when the command is not pytest."""
    cmd = [str(a) for a in (cmdline or ())]
    for i, a in enumerate(cmd):
        if a == "-m" and i + 1 < len(cmd) and cmd[i + 1] in ("pytest", "py.test"):
            return cmd[i + 2:]
        if i <= 1:
            base = a.replace("\\", "/").rsplit("/", 1)[-1].lower()
            for suffix in (".exe", "-script.py", ".py"):
                if base.endswith(suffix):
                    base = base[: -len(suffix)]
            if base in ("pytest", "py.test"):
                return cmd[i + 1:]
    return None


def parse_pytest_args(argv) -> PytestArgs:
    paths, kw, marker, workers, co = [], None, None, None, False
    it = list(argv)
    i = 0
    while i < len(it):
        a = it[i]
        nxt = it[i + 1] if i + 1 < len(it) else None
        if a in ("--collect-only", "--co", "--markers", "--fixtures", "--funcargs", "--fixtures-per-test"):
            co = True                           # lists, runs no test
        elif a in _VALUE_OPTS:
            if a == "-k":
                kw = nxt
            elif a == "-m":
                marker = nxt
            elif a in ("-n", "--numprocesses"):
                workers = nxt
            i += 1
        elif a.startswith("--") and "=" in a:
            k, v = a.split("=", 1)
            if k == "--numprocesses":
                workers = v
        elif a.startswith("-n") and len(a) > 2:
            workers = a[2:].lstrip("=")
        elif a.startswith("-k") and len(a) > 2:
            kw = a[2:]
        elif a.startswith("-m") and len(a) > 2:
            marker = a[2:]
        elif not a.startswith("-"):
            paths.append(a)
        i += 1
    return PytestArgs(tuple(paths), kw, marker, workers, co)


def narrows(path: str, root: Path | None = None, cwd: Path | None = None) -> bool:
    """Does a positional pytest argument narrow the run below the whole test tree? A file or a node does; so does a
    folder under ``tests/``. The repository root and ``tests`` itself do not. Without ``root`` (a process seen from
    outside) an unknown folder is taken as not narrowing, the cautious side for a GPU cell's launch."""
    p = str(path).replace("\\", "/").rstrip("/")
    if "::" in p or p.endswith(".py"):
        return True
    if root is not None:
        try:
            q = Path(path)
            q = (q if q.is_absolute() else Path(cwd or Path.cwd()) / q).resolve()
            r = Path(root).resolve()
            return q not in (r, r / "tests")
        except OSError:
            return True
    parts = [x for x in p.split("/") if x not in ("", ".")]
    return "tests" in parts[:-1]


def is_full_suite(args: PytestArgs, root: Path | None = None, cwd: Path | None = None) -> bool:
    """A full suite: no argument narrows it (no file, node or sub-folder) and no ``-k``. ``-m`` does not narrow:
    ``-m "not slow"`` and ``-m slow`` are the two full suites (D-048)."""
    if args.collect_only:
        return False
    return not args.keyword and not any(narrows(p, root, cwd) for p in args.paths)


def _workers(n: str | None) -> int:
    if n is None:
        return 0
    try:
        return int(n)
    except ValueError:
        return 10 ** 6          # "auto" / "logical": as many as there are cores


def blocking_pytest(procs, *, max_workers: int = MAX_TARGETED_WORKERS, exclude=()) -> list:
    """(pid, reason) of the pytest runs on the machine that block a GPU cell (NT-428): a full suite, or a run with more
    than ``max_workers`` workers. A targeted run at ``-n 2`` does not block."""
    out = []
    for p in procs:
        if p.pid in exclude or not p.cmdline:
            continue
        argv = pytest_argv(p.cmdline)
        if argv is None:
            continue
        a = parse_pytest_args(argv)
        if a.collect_only:
            continue
        if is_full_suite(a):
            out.append((p.pid, "a full pytest suite" + (f" -n {a.workers}" if a.workers else "")))
        elif _workers(a.workers) > max_workers:
            out.append((p.pid, f"pytest -n {a.workers} (above {max_workers} workers)"))
    return out


# ----------------------------------------------------------------------------------------------------- the decision


@dataclass
class State:
    holders: list = field(default_factory=list)     # dicts: id, kind, pids, created, start, expect_gb, growth_s, label
    waiters: list = field(default_factory=list)     # dicts: pid, created, since, label
    starts: list = field(default_factory=list)      # dicts: t, kind, expect_gb, growth_s, pid, label
    foreign: list = field(default_factory=list)     # dicts of foreign lock files that exist: path, pid, age
    suite_waiting: list = field(default_factory=list)   # dicts: pid, created, since, label (a full suite not let go)
    broken: list = field(default_factory=list)      # holder files that could not be read


def _alive(pid: int, created, procs_by_pid: dict) -> bool:
    p = procs_by_pid.get(int(pid))
    if p is None:
        return False
    if created is not None and p.created is not None and abs(float(created) - p.created) > 2.0:
        return False            # the pid was reused by a new process
    return True


def live_holders(state: State, reading: Reading, now: float | None = None) -> list:
    by = {p.pid: p for p in reading.procs}
    return [h for h in state.holders
            if any(_alive(pid, (h.get("created") or {}).get(str(pid)), by) for pid in h.get("pids", []))]


def _alive_python(pid: int, created, by: dict) -> bool:
    """A waiter's process is always a Python process: a pid reused by any other program is not it (the start times of
    other programs are not read)."""
    p = by.get(int(pid))
    return p is not None and _is_python(p.name) and _alive(pid, created, by)


def live_waiters(state: State, reading: Reading, now: float, limits: Limits) -> list:
    by = {p.pid: p for p in reading.procs}
    return [w for w in state.waiters
            if now - float(w.get("since", 0)) < limits.waiter_max_age_s and _alive_python(w["pid"], w.get("created"),
                                                                                           by)]


def live_suite_waiters(state: State, reading: Reading) -> list:
    by = {p.pid: p for p in reading.procs}
    return [w for w in state.suite_waiting if _alive_python(w["pid"], w.get("created"), by)]


def _decay(expect: float, growth: float, age: float) -> float:
    if growth <= 0:
        return 0.0
    return max(0.0, float(expect) * (1.0 - max(0.0, age) / float(growth)))


def tree_gb(procs, roots) -> float:
    """The private memory of ``roots`` and all their descendants (GB)."""
    t = tree(procs, roots)
    return sum(p.private_gb for p in procs if p.pid in t)


def known_heavy(procs, exclude=(), now: float | None = None) -> list:
    """(pid, GB it counts as, GB its tree holds now, pattern, in its census) of the running commands of
    :data:`KNOWN_HEAVY`, outside ``exclude``; a match whose parent matches the same pattern is counted with its parent.
    In its census (:data:`CENSUS`) a match counts its full size; after it, its tree plus ``after_gb``. A match whose
    age cannot be read is in its census."""
    by = {p.pid: p for p in procs}
    now = time.time() if now is None else now
    out = []
    for p in procs:
        if p.pid in exclude or not p.cmdline:
            continue
        text = " ".join(map(str, p.cmdline)).replace("\\", "/")
        for pattern, gb, _why in KNOWN_HEAVY:
            parent = by.get(p.ppid)
            if pattern in text and not (parent and parent.cmdline and pattern in " ".join(map(str, parent.cmdline))):
                t = tree(procs, [p.pid])
                has = sum(q.private_gb for q in procs if q.pid in t)
                census_s, single, after = CENSUS.get(pattern, (float("inf"), "", 0.0))
                census = (p.created is None or now - p.created < census_s
                          or any(q.pid in t and q.pid != p.pid and _is_python(q.name) for q in procs)
                          or single not in text.split())
                out.append((p.pid, max(gb, has) if census else has + after, has, pattern, census))
    return out


def our_runs(procs, exclude, now: float, limits: Limits | None = None):
    """Our runs outside ``exclude`` (the holders' trees and the caller's own): (GB of the heavy processes, the number
    of heavy processes, the number of big runs, the known-heavy matches). A run is a Python process with its Python
    descendants; a known-heavy match (a golden run) is one big run that counts as :func:`known_heavy` says."""
    limits = limits or Limits()
    heavy_runs = known_heavy(procs, exclude=exclude, now=now)
    taken = tree(procs, [k[0] for k in heavy_runs]) if heavy_runs else set()
    py = {p.pid: p for p in procs if _is_python(p.name) and p.pid not in exclude and p.pid not in taken}
    sizes = [p.private_gb for p in py.values() if p.private_gb >= limits.heavy_gb]
    trees: dict = {}
    for p in py.values():                       # a pytest run with its workers is one run
        r = p
        while r.ppid in py and r.ppid != r.pid:
            r = py[r.ppid]
        trees[r.pid] = trees.get(r.pid, 0.0) + p.private_gb
    big_created = [py[r].created for r, x in trees.items() if x >= limits.run_gb]
    by = {p.pid: p for p in procs}
    big_created += [by[k[0]].created for k in heavy_runs]
    total = sum(sizes) + sum(k[1] for k in heavy_runs)
    return total, len(sizes) + len(heavy_runs), len(big_created), heavy_runs, big_created


def pending_starts(starts, big_created, now: float, limits: Limits | None = None, held_gos=()) -> int:
    """Starts of ours whose run has not shown yet: a start that expects :data:`RUN_GB` or more, younger than
    :data:`START_SHOW_S`, with no big run of ours created at or after its GO left to match it (each run matches one
    start, the earliest first). A start that became a holder is counted as the holder."""
    limits = limits or Limits()
    free = sorted(c for c in big_created if c is not None)
    n = 0
    for s in sorted(starts, key=lambda s: float(s["t"])):
        t0 = float(s["t"])
        if (s.get("kind") not in OURS_KINDS or float(s.get("expect_gb", 0)) < limits.run_gb
                or now - t0 >= START_SHOW_S or t0 in held_gos):
            continue
        shown = next((c for c in free if c >= t0 - 1.0), None)
        if shown is None:
            n += 1
        else:
            free.remove(shown)
    return n


def reserve_gb(state: State, holders: list, now: float, procs=()) -> float:
    """What recent starts and running holders will still take. A holder that said ``--needs`` will take its
    ``expect_gb`` with its children: the part its process tree does not hold yet is reserved. Other holders and the
    starts take ``expect_gb`` linearly over ``growth_s`` seconds from their start. A start that became a holder is
    counted once, as the holder."""
    held_gos = {h.get("go_t") for h in holders}
    r = sum(max(0.0, float(h.get("expect_gb", 0)) - tree_gb(procs, h.get("pids", []))) if h.get("needs") else
            _decay(h.get("expect_gb", 0), h.get("growth_s", 0), now - float(h.get("start", now))) for h in holders)
    r += sum(_decay(s.get("expect_gb", 0), s.get("growth_s", 0), now - float(s["t"]))
             for s in state.starts if s.get("t") not in held_gos)
    return r


def tree(procs, roots) -> set:
    """``roots`` and all their descendants."""
    roots = {int(x) for x in roots}
    out = set(roots)
    children: dict = {}
    for p in procs:
        children.setdefault(p.ppid, []).append(p.pid)
    todo = list(roots)
    while todo:
        for c in children.get(todo.pop(), []):
            if c not in out and c not in roots:
                out.add(c)
                todo.append(c)
    return out


@dataclass
class Verdict:
    go: bool
    reasons: list
    reading: Reading | None
    load_gb: float = float("nan")
    ours_gb: float = 0.0
    n_ours: int = 0
    holders: list = field(default_factory=list)
    go_t: float | None = None       # the GO's time, when one was recorded
    text: str = ""                  # the line printed for it

    def line(self, head: str | None = None, waited: float = 0.0) -> str:
        r = self.reading
        if head is None:
            head = "GO" if self.go else "BUSY"
        if r is None:
            body = "no decision"
        else:
            cells = [h for h in self.holders if h.get("kind") == "cell"]
            body = (f"commit {r.commit_gb:.1f} of {r.commit_limit_gb:.1f} GB (+{self.load_gb - r.commit_gb:.1f} "
                    f"reserved), our runs {self.ours_gb:.1f} GB in {self.n_ours}, GPU cells {len(cells)}, holders "
                    f"{len(self.holders)}, disk free {r.disk_free_gb:.1f} GB (page file +{r.pagefile_grown_gb():.1f} GB), waited {waited:.0f} s")
        return f"{head} {body}" + (": " + "; ".join(self.reasons) if self.reasons else "")


def decide(kind: str, reading: Reading | None, state: State, now: float, limits: Limits | None = None, *,
           self_pids=(), error: str | None = None) -> Verdict:
    """The gate's rule for one start of ``kind`` (see the module docstring); ``reasons`` empty means GO."""
    limits = limits or Limits()
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; one of {sorted(KINDS)}")
    if reading is None:
        return Verdict(False, [f"the machine could not be read ({error or 'no reading'}): a failed check is busy"],
                       None)
    k = KINDS[kind]
    why: list = []
    holders = live_holders(state, reading, now)
    me = tree(reading.procs, self_pids) if self_pids else set()
    holders_other = [h for h in holders if not (set(map(int, h.get("pids", []))) & me)]
    cells = [h for h in holders_other if h.get("kind") == "cell"]
    suites = [h for h in holders_other if h.get("kind") == "suite"]
    quiet = [h for h in holders_other if h.get("kind") == "quiet"]
    by_pid = {p.pid: p for p in reading.procs}
    foreign = [x["path"] for x in state.foreign
               if (by_pid.get(x["pid"]) is not None if x.get("pid") is not None
                   else x.get("age_s", 0.0) < FOREIGN_NO_PID_MAX_AGE_S)]
    if foreign:
        why.append(f"foreign locks {foreign}")
    if state.broken:
        why.append(f"a holder file cannot be read ({', '.join(map(str, state.broken))}): a failed check is busy; "
                   f"remove it once you know its run is over")
    if quiet:
        why.append(f"a quiet window is held ({_who(quiet[0])})")
    if kind == "quiet" and holders_other:
        why.append(f"{len(holders_other)} holders run ({', '.join(_who(h) for h in holders_other)})")
    if kind == "cell":
        if len(cells) >= limits.max_cells:
            why.append(f"{len(cells)} GPU cell(s) run ({_who(cells[0])}); at most {limits.max_cells}")
        if suites:
            why.append(f"a full suite holds the lock ({_who(suites[0])})")
        if not reading.cmdlines_ok:
            why.append("the command lines of Python processes could not be read (psutil): a failed check is busy")
        waiting_suites = {int(w["pid"]) for w in live_suite_waiters(state, reading)}
        launchers = {by_pid[p].ppid for p in waiting_suites if by_pid[p].ppid in by_pid
                     and pytest_argv(by_pid[by_pid[p].ppid].cmdline) is not None}
        for pid, what in blocking_pytest(reading.procs, max_workers=limits.max_targeted_workers,
                                         exclude=me | waiting_suites | launchers):
            why.append(f"{what} runs (pid {pid})")
    if kind == "suite" and cells:
        why.append(f"a GPU cell runs ({_who(cells[0])}): a full suite and a GPU cell never run together")
    if kind == "suite":
        waiting_cells = [w for w in live_waiters(state, reading, now, limits) if int(w["pid"]) not in me]
        if waiting_cells:
            why.append(f"a GPU cell waits for memory (pid {waiting_cells[0]['pid']}, {waiting_cells[0].get('label', '')})"
                       f": when both wait, the cell goes first")
    if kind not in ("cell", "suite"):
        waiting = [w for w in live_waiters(state, reading, now, limits) if int(w["pid"]) not in me]
        if waiting:
            why.append(f"a GPU cell waits for memory (pid {waiting[0]['pid']}, {waiting[0].get('label', '')})")
    last = max((float(s["t"]) for s in state.starts), default=None)
    if last is not None and now - last < limits.spacing_s:
        why.append(f"another run started {now - last:.0f} s ago (spacing {limits.spacing_s:g} s)")
    held = tree(reading.procs, [pid for h in holders for pid in h.get("pids", [])]) | me
    ours_total, n_heavy, n_big, heavy_runs, big_created = our_runs(reading.procs, held, now, limits)
    n_pending = pending_starts(state.starts, big_created, now, limits, held_gos={h.get("go_t") for h in holders})
    if kind in OURS_KINDS and n_big + n_pending >= limits.max_runs:
        pend = f", {n_pending} started and not shown yet" if n_pending else ""
        why.append(f"{n_big + n_pending} big runs of ours are going ({limits.run_gb:g} GB or more each, a golden run "
                   f"always{pend}; start below {limits.max_runs})")
    if kind in OURS_KINDS and ours_total >= limits.ours_max_gb:
        why.append(f"our runs hold {ours_total:.1f} GB in {n_heavy} processes (start below {limits.ours_max_gb:g})")
    load = reading.commit_gb + reserve_gb(state, holders_other, now, reading.procs)
    for pid, gb, has, pattern, census in heavy_runs:
        load += max(0.0, gb - has)
        if kind == "golden" and pattern == "golden_run.py" and census:
            why.append(f"a golden run is in its census (pid {pid}, {has:.1f} of its {gb:g} GB so far); run them one "
                       f"at a time")
    top = limits.max_commit_gb
    if top is None:
        top = limits.max_commit_with_cell_gb if (cells and kind in OURS_KINDS) else k.max_commit_gb
    if load >= top:
        why.append(f"commit {reading.commit_gb:.1f} GB + {load - reading.commit_gb:.1f} reserved = {load:.1f} GB "
                   f"(start below {top:g})")
    grown = reading.pagefile_grown_gb(limits.pagefile_rest_gb)
    if reading.disk_free_gb + grown < limits.min_disk_free_gb or reading.disk_free_gb < limits.disk_floor_gb:
        why.append(f"{PAGEFILE_DISK} has {reading.disk_free_gb:.1f} GB free and the page file has grown by "
                   f"{grown:.1f} GB (needs {limits.min_disk_free_gb:g} together, {limits.disk_floor_gb:g} free)")
    return Verdict(not why, why, reading, load, ours_total, n_heavy, holders)


def _who(h: dict) -> str:
    return f"{h.get('kind')} pid {','.join(map(str, h.get('pids', [])))} {h.get('label', '')}".strip()


# ------------------------------------------------------------------------------------------------------- the gate


class Gate:
    """The gate on one state directory. ``reader``, ``clock`` and ``sleep`` are replaceable for tests."""

    def __init__(self, root: Path | None = None, *, reader=read_machine, clock=time.time, sleep=time.sleep,
                 limits: Limits | None = None, say=None):
        self.root = Path(root) if root is not None else state_dir()
        (self.root / "holders").mkdir(parents=True, exist_ok=True)
        (self.root / "waiters").mkdir(parents=True, exist_ok=True)
        self.reader, self.clock, self.sleep, self.limits = reader, clock, sleep, limits or Limits()
        self.say = say or (lambda msg: print(msg, file=sys.stderr, flush=True))
        self.mutex = FileLock(self.root / "gate.mutex")
        self.mutex_wait_s = MUTEX_WAIT_S
        self.starts_path = self.root / "starts.jsonl"

    # ---- state
    def load(self, now: float) -> State:
        st = State()
        for path in sorted((self.root / "holders").glob("*.json")):
            h = _read_json(path)
            if isinstance(h, dict) and isinstance(h.get("pids"), list):
                h["_path"] = str(path)
                st.holders.append(h)
            elif path.exists():                 # unreadable, not just removed meanwhile: fail closed
                st.broken.append(path)
        for path in sorted((self.root / "suite_waiting").glob("*.json")):
            w = _read_json(path)
            if isinstance(w, dict) and "pid" in w:
                w["_path"] = str(path)
                st.suite_waiting.append(w)
        for path in sorted((self.root / "waiters").glob("*.json")):
            w = _read_json(path)
            if isinstance(w, dict):
                w["_path"] = str(path)
                st.waiters.append(w)
        horizon = max([self.limits.spacing_s] + [k.growth_s for k in KINDS.values()])
        try:
            for ln in self.starts_path.read_text(encoding="utf-8").splitlines():
                with contextlib.suppress(ValueError, KeyError, TypeError):
                    s = json.loads(ln)
                    if now - float(s["t"]) < horizon:
                        st.starts.append(s)
        except OSError:
            pass
        for p in filter(None, os.environ.get(FOREIGN_LOCKS_ENV, "").split(os.pathsep)):
            try:
                text = Path(p).read_text(encoding="utf-8", errors="replace")
                age = time.time() - Path(p).stat().st_mtime
            except OSError:
                continue
            pids = [int(v.strip()) for k, _, v in (ln.partition("=") for ln in text.splitlines())
                    if k.strip().lower() == "pid" and v.strip().isdigit()]
            st.foreign.append({"path": p, "pid": pids[0] if pids else None, "age_s": age})
        for p in filter(None, os.environ.get(FOREIGN_CELLS_ENV, "").split(os.pathsep)):
            h = foreign_cell(Path(p))
            if h is not None:
                st.holders.append(h)
        return st

    def _prune(self, st: State, reading: Reading, now: float) -> None:
        """Remove abandoned holders and waiters (their processes are gone) and old start records."""
        alive = {id(h) for h in live_holders(st, reading, now)}
        for h in st.holders:
            if id(h) not in alive and not h.get("foreign"):
                with contextlib.suppress(OSError):
                    os.remove(h["_path"])
                self.log(f"abandoned {_who(h)}: its process is gone; removed")
        st.holders = [h for h in st.holders if id(h) in alive]
        by = {p.pid: p for p in reading.procs}
        keep = []
        for w in st.waiters:
            if _alive(w["pid"], w.get("created"), by) and now - float(w.get("since", 0)) < self.limits.waiter_max_age_s:
                keep.append(w)
            else:
                with contextlib.suppress(OSError):
                    os.remove(w["_path"])
        st.waiters = keep
        self._write_starts(st.starts)

    def _write_starts(self, starts) -> None:
        _write_text(self.starts_path, "".join(json.dumps(s) + "\n" for s in starts))

    def log(self, line: str) -> None:
        path = self.root / "gate.log"
        with contextlib.suppress(OSError):
            if path.exists() and path.stat().st_size > 2 ** 20:
                os.replace(path, self.root / "gate.log.1")
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} pid {os.getpid()} {line}\n")

    # ---- one decision
    def check(self, kind: str, *, record: bool, label: str = "", expect_gb: float | None = None,
              growth_s: float | None = None, self_pids=(), lock_wait_s: float | None = None) -> Verdict:
        # The reading (0.2-1 s, several seconds when many processes ask at once) is taken before the decision lock:
        # the lock serialises only the state (the last GO, the holders), which is what keeps two GOs apart.
        try:
            reading, err = self.reader(), None
        except Exception as e:  # noqa: BLE001  a failed check counts as busy
            reading, err = None, f"{type(e).__name__}: {e}"
        wait = self.mutex_wait_s if lock_wait_s is None else max(0.0, min(self.mutex_wait_s, lock_wait_s))
        t0 = time.monotonic()
        if not self.mutex.acquire(wait):
            return Verdict(False, [f"the gate's own decision lock ({self.root / 'gate.mutex'}) stayed busy for "
                                   f"{time.monotonic() - t0:.0f} s: another request is deciding, or hangs; no decision"],
                           None)
        try:
            now = self.clock()
            st = self.load(now)
            v = decide(kind, reading, st, now, self.limits, self_pids=self_pids, error=err)
            if reading is not None:
                self._prune(st, reading, now)
            if v.go and record:
                k = KINDS[kind]
                rec = {"t": now, "kind": kind, "expect_gb": k.expect_gb if expect_gb is None else expect_gb,
                       "growth_s": k.growth_s if growth_s is None else growth_s, "pid": os.getpid(), "label": label}
                st.starts.append(rec)
                self._write_starts(st.starts)
                v.go_t = now
            return v
        finally:
            self.mutex.release()

    def request(self, kind: str = "test", *, timeout: float | None = 540.0, label: str = "",
                expect_gb: float | None = None, growth_s: float | None = None, wait_marker: bool = False,
                self_pids=(), every_s: float = 60.0, quiet: bool = False) -> Verdict:
        """Wait up to ``timeout`` seconds (None: no limit) for a GO. ``timeout`` 0 gives one reading that is never a
        permission. ``wait_marker`` (a GPU cell): while it waits, other starts are held back."""
        t0 = self.clock()
        last_said = -1e18
        waiter = None
        try:
            while True:
                left = (MUTEX_READING_WAIT_S if timeout == 0 else
                        None if timeout is None else max(MUTEX_READING_WAIT_S, timeout - (self.clock() - t0)))
                v = self.check(kind, record=timeout != 0, label=label, expect_gb=expect_gb, growth_s=growth_s,
                               self_pids=self_pids, lock_wait_s=left)
                waited = self.clock() - t0
                if timeout == 0:
                    v.go = False
                    head = "FREE" if not v.reasons else "BUSY"
                    self.log(f"{kind} {label}: {v.line(head)}")
                    v.text = v.line(head)
                    return v
                if v.go:
                    v.text = v.line("GO", waited)
                    self.log(f"{kind} {label}: {v.text}")
                    return v
                if timeout is not None and waited >= timeout:
                    v.text = v.line("BUSY", waited)
                    self.log(f"{kind} {label}: {v.text}")
                    return v
                if wait_marker and waiter is None and not any("foreign" in r or "quiet" in r for r in v.reasons):
                    waiter = self._add_waiter(label)
                if not quiet and self.clock() - last_said >= every_s:
                    hint = f" ({WAY_OUT})" if kind == "suite" else ""
                    self.say(f"machine gate: waiting ({kind} {label}): {v.line('BUSY', waited)}{hint}")
                    last_said = self.clock()
                self.sleep(POLL_S)
        finally:
            if waiter is not None:
                with contextlib.suppress(OSError):
                    os.remove(waiter)

    def _add_waiter(self, label: str) -> Path:
        path = self.root / "waiters" / f"{os.getpid()}.json"
        _write_json(path, {"pid": os.getpid(), "created": _created(os.getpid()), "since": self.clock(),
                           "label": label})
        return path

    # ---- a full suite that waits (it does not block GPU cells while it waits)
    def add_suite_waiter(self, label: str = "", pid: int | None = None) -> Path:
        pid = pid or os.getpid()
        d = self.root / "suite_waiting"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{pid}.json"
        _write_json(path, {"pid": pid, "created": _created(pid), "since": self.clock(), "label": label})
        return path

    # ---- holders
    def add_holder(self, kind: str, pids, *, label: str = "", expect_gb: float | None = None,
                   growth_s: float | None = None, go_t: float | None = None, needs: bool = False) -> Path:
        k = KINDS[kind]
        now = self.clock()
        hid = f"{kind}-{os.getpid()}-{int(now * 1000)}"
        path = self.root / "holders" / f"{hid}.json"
        pids = [int(p) for p in pids]
        _write_json(path, {"id": hid, "kind": kind, "pids": pids, "created": {str(p): _created(p) for p in pids},
                           "start": now, "go_t": go_t, "label": label, "needs": bool(needs),
                           "expect_gb": k.expect_gb if expect_gb is None else expect_gb,
                           "growth_s": k.growth_s if growth_s is None else growth_s})
        self.log(f"holder {hid} {label}: pids {pids}")
        return path


def foreign_cell(path: Path) -> dict | None:
    """Another driver's running GPU cell, from its lock file (a line ``pid=<n>``; started at the file's time), as a
    holder that the gate never removes; None without the file or a pid. A lock whose process is gone is ignored."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        start = path.stat().st_mtime
    except OSError:
        return None
    for ln in text.splitlines():
        k, _, v = ln.partition("=")
        if k.strip().lower() == "pid" and v.strip().isdigit():
            kind = KINDS["cell"]
            return {"id": f"foreign-{path.name}", "kind": "cell", "pids": [int(v)], "created": {}, "start": start,
                    "go_t": None, "label": f"foreign {path}", "expect_gb": kind.expect_gb,
                    "growth_s": kind.growth_s, "foreign": True}
    return None


def _created(pid: int):
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:  # noqa: BLE001  unknown start time: liveness by pid alone
        return None


class Holder:
    """A running holder's marker; :meth:`add_pid` adds a child process (the marker lives while any pid lives)."""

    def __init__(self, gate: Gate, path: Path):
        self.gate, self.path = gate, path

    def add_pid(self, pid: int) -> None:
        h = _read_json(self.path) or {}
        h.setdefault("pids", []).append(int(pid))
        h.setdefault("created", {})[str(int(pid))] = _created(int(pid))
        _write_json(self.path, h)

    def release(self) -> None:
        with contextlib.suppress(OSError):
            os.remove(self.path)
        self.gate.log(f"holder {self.path.stem} released")


@contextlib.contextmanager
def hold(kind: str = "cell", *, expect_gb: float | None = None, growth_s: float | None = None, label: str = "",
         timeout: float | None = None, gate: Gate | None = None, pid: int | None = None, needs: float | None = None):
    """Wait for GO as ``kind`` (a GPU cell marks itself as waiting meanwhile), then mark this process (or ``pid``) as
    a running holder until the block ends. ``needs`` (GB, with the children): the run's own size, reserved until its
    process tree holds it (``--needs``). Raises TimeoutError when ``timeout`` passes without GO."""
    gate = gate or Gate()
    if needs is not None:
        expect_gb = needs
    v = gate.request(kind, timeout=timeout, label=label, expect_gb=expect_gb, growth_s=growth_s,
                     wait_marker=kind == "cell", self_pids=[os.getpid()])
    if not v.go:
        raise TimeoutError(v.text)
    path = gate.add_holder(kind, [pid or os.getpid()], label=label, expect_gb=expect_gb, growth_s=growth_s,
                           go_t=getattr(v, "go_t", None), needs=needs is not None)
    h = Holder(gate, path)
    try:
        yield h
    finally:
        h.release()


# --------------------------------------------------------------------------------------------------- the suite lock


class SuiteLock:
    """The full-suite lock (NT-169, D-048): an OS lock on ``suite.lock`` in the state directory, its owner in
    ``suite.owner.json``. With ``gate`` true the holder then waits for the machine gate as a full suite and is marked
    as a ``suite`` holder, so no GPU cell starts beside it."""

    def __init__(self, root: Path | None = None, *, label: str = "", expect_gb: float | None = None,
                 gate: bool = True, say=None, clock=time.time, sleep=time.sleep, every_s: float = 30.0,
                 reader=None):
        self.root = Path(root) if root is not None else state_dir()
        self.reader = reader
        self.waiting: Path | None = None
        self.lock = FileLock(self.root / "suite.lock")
        self.owner_path = self.root / "suite.owner.json"
        self.label, self.expect_gb, self.use_gate = label, expect_gb, gate
        self.say = say or (lambda msg: print(msg, file=sys.stderr, flush=True))
        self.clock, self.sleep, self.every_s = clock, sleep, every_s
        self.holder: Holder | None = None

    def owner(self) -> dict:
        return _read_json(self.owner_path) or {}

    def _gate(self) -> Gate:
        kw = {} if self.reader is None else {"reader": self.reader}
        return Gate(self.root, clock=self.clock, sleep=self.sleep, say=self.say, **kw)

    def _stop_waiting(self) -> None:
        if self.waiting is not None:
            with contextlib.suppress(OSError):
                os.remove(self.waiting)
            self.waiting = None

    def acquire(self, timeout: float | None = None) -> bool:
        t0 = self.clock()
        last = -1e18
        try:
            self.waiting = self._gate().add_suite_waiter(self.label)
        except OSError:
            self.waiting = None
        try:
            return self._acquire(t0, last, timeout)
        finally:
            self._stop_waiting()

    def _acquire(self, t0: float, last: float, timeout: float | None) -> bool:
        while not self.lock.try_acquire():
            if timeout is not None and self.clock() - t0 >= timeout:
                return False
            if self.clock() - last >= self.every_s:
                o = self.owner()
                self.say(f"suite lock: waiting for pid {o.get('pid', '?')} ({o.get('label', 'unknown')}, since "
                         f"{o.get('since', '?')}, {o.get('cwd', '')}); {self.clock() - t0:.0f} s so far; {WAY_OUT}")
                last = self.clock()
            self.sleep(1.0)
        try:
            return self._after_lock(t0, timeout)
        except BaseException:          # interrupted while waiting for the machine: leave nothing behind
            self.release()
            raise

    def _after_lock(self, t0: float, timeout: float | None) -> bool:
        _write_json(self.owner_path, {"pid": os.getpid(), "label": self.label, "cwd": os.getcwd(),
                                      "since": time.strftime("%Y-%m-%dT%H:%M:%S")})
        os.environ[SUITE_HELD_ENV] = str(os.getpid())
        if self.use_gate:
            g = self._gate()
            left = None if timeout is None else max(1e-3, timeout - (self.clock() - t0))
            v = g.request("suite", timeout=left, label=self.label, expect_gb=self.expect_gb,
                          self_pids=[os.getpid()], every_s=self.every_s)
            if not v.go:
                self.release()
                return False
            self.holder = Holder(g, g.add_holder("suite", [os.getpid()], label=self.label, expect_gb=self.expect_gb,
                                                 go_t=getattr(v, "go_t", None)))
        self._stop_waiting()                   # let go: from now on the suite blocks GPU cells
        return True

    def release(self) -> None:
        self._stop_waiting()
        if self.holder is not None:
            self.holder.release()
            self.holder = None
        if self.lock.fd is not None:
            o = self.owner()
            if o.get("pid") == os.getpid():
                with contextlib.suppress(OSError):
                    os.remove(self.owner_path)
            self.lock.release()
            if os.environ.get(SUITE_HELD_ENV) == str(os.getpid()):
                del os.environ[SUITE_HELD_ENV]


def suite_mode(env=None, platform: str | None = None) -> str:
    """``off``, ``lock`` (the lock without the machine gate) or ``on``, from ``$NT_SUITE_LOCK``: on by default on
    Windows outside CI; never on CI (``CI`` / ``GITHUB_ACTIONS``) or Linux unless ``force``; never inside a suite."""
    env = os.environ if env is None else env
    platform = sys.platform if platform is None else platform
    want = (env.get(SUITE_ENV) or "on").strip().lower()
    if want == "off" or env.get(SUITE_HELD_ENV):
        return "off"
    if want == "force":
        return "on"
    if want == "force-lock":
        return "lock"
    if env.get("CI") or env.get("GITHUB_ACTIONS") or not platform.startswith("win"):
        return "off"
    return "lock" if want == "lock" else "on"


def suite_expect_gb(args: PytestArgs) -> float:
    """A full suite's memory: about 2.5 GB per xdist worker for the fast suite, 5 GB for the slow (RUNBOOK 2026-12-05:
    about 20 and 40 GB at -n 8), and 2 GB for the controller."""
    n = _workers(args.workers)
    n = 8 if n > 64 else n
    per = 5.0 if (args.marker or "").strip() == "slow" else 2.5
    return 2.0 + per * max(1, n)


def pytest_suite_lock(config, *, env=None, platform=None, say=None) -> SuiteLock | None:
    """Called from tests/conftest.py ``pytest_configure``: a full suite on this machine takes the suite lock and waits;
    a targeted run, an xdist worker, CI and Linux do not. Returns the held lock (release it in
    ``pytest_unconfigure``) or None."""
    if hasattr(config, "workerinput"):
        return None
    mode = suite_mode(env, platform)
    opt = config.option
    if mode == "off" or any(getattr(opt, k, False) for k in ("help", "collectonly", "markers", "showfixtures",
                                                              "show_fixtures_per_test", "version")):
        return None
    args = parse_pytest_args([str(a) for a in config.invocation_params.args])
    source = getattr(config, "args_source", None)
    if source is not None:                     # pytest's own parse knows every plugin's options (`--count 3 -n 8`)
        paths = tuple(str(a) for a in config.args) if getattr(source, "name", "") == "ARGS" else ()
        args = PytestArgs(paths, getattr(opt, "keyword", "") or None, args.marker, args.workers, args.collect_only)
    root = Path(str(config.rootpath))
    if not is_full_suite(args, root=root, cwd=Path(str(config.invocation_params.dir))):
        return None
    label = "pytest " + " ".join(str(a) for a in config.invocation_params.args)
    try:
        lock = SuiteLock(label=label[:200], expect_gb=suite_expect_gb(args), gate=mode == "on", say=say)
    except StateError as e:
        import pytest
        raise pytest.UsageError(f"machine gate: BUSY, the state directory cannot be used: {e}") from e
    lock.acquire()
    return lock


# ---------------------------------------------------------------------------------------------------------- the CLI


def _limits_from(a) -> Limits:
    return Limits(spacing_s=a.spacing, ours_max_gb=a.ours_max, max_runs=a.max_runs, max_commit_gb=a.max_commit,
                  min_disk_free_gb=a.min_disk, pagefile_rest_gb=a.pagefile_rest, disk_floor_gb=a.disk_floor,
                  max_targeted_workers=a.max_workers, max_cells=a.max_cells)


def _status(gate: Gate, kind: str = "test") -> int:
    v = gate.request(kind, timeout=0)
    print(v.text)
    now = gate.clock()
    for h in v.holders:
        print(f"  holder {_who(h)}: since {now - float(h.get('start', now)):.0f} s, expects {h.get('expect_gb')} GB")
    for s in gate.load(now).starts:
        print(f"  start {s.get('kind')} {s.get('label', '')}: {now - float(s['t']):.0f} s ago")
    o = _read_json(gate.root / "suite.owner.json")
    probe = FileLock(gate.root / "suite.lock")
    if probe.try_acquire():
        probe.release()
    else:
        print(f"  suite lock held by pid {(o or {}).get('pid')} ({(o or {}).get('label')}, since "
              f"{(o or {}).get('since')})")
    return 0 if not v.reasons else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("start", "status", "hold", "suite"):
        p = sub.add_parser(name)
        p.add_argument("--kind", default={"hold": "cell", "suite": "suite"}.get(name, "test"), choices=sorted(KINDS))
        p.add_argument("--timeout", type=float, default=None if name in ("hold", "suite") else 540.0,
                       help="seconds to wait for GO (start: 540, 0 = one reading; hold and suite: no limit)")
        p.add_argument("--label", default="")
        p.add_argument("--expect-gb", type=float, default=None, help="the memory the run will take (default: the kind's)")
        p.add_argument("--needs", type=float, default=None, help="GB the run will take with its children (a scenario "
                       "run that trains: 16); reserved from its start, and with hold until its process tree holds it")
        p.add_argument("--growth-s", type=float, default=None)
        p.add_argument("--spacing", type=float, default=SPACING_S)
        p.add_argument("--ours-max", type=float, default=OURS_MAX_GB)
        p.add_argument("--max-runs", type=int, default=MAX_RUNS, help="start only below this many big runs of ours")
        p.add_argument("--max-commit", type=float, default=None, help="overrides the kind's commit line")
        p.add_argument("--min-disk", type=float, default=MIN_DISK_FREE_GB,
                       help="GB of free disk plus the page file's growth above its size at rest")
        p.add_argument("--pagefile-rest", type=float, default=PAGEFILE_REST_GB, help="the page file's size at rest")
        p.add_argument("--disk-floor", type=float, default=DISK_FLOOR_GB, help="GB the disk keeps free in any case")
        p.add_argument("--max-workers", type=int, default=MAX_TARGETED_WORKERS)
        p.add_argument("--max-cells", type=int, default=1)
        p.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    try:
        gate = Gate(limits=_limits_from(a))
    except (StateError, OSError) as e:
        print(f"BUSY the machine gate's state directory cannot be used: {e}")
        return 1
    if a.needs is not None:
        a.expect_gb = a.needs
        if a.cmd == "start":
            a.growth_s = max(a.growth_s or 0.0, KINDS[a.kind].growth_s, 180.0)
    if a.cmd == "status":
        return _status(gate, a.kind)
    if a.cmd == "start":
        v = gate.request(a.kind, timeout=a.timeout, label=a.label, expect_gb=a.expect_gb, growth_s=a.growth_s,
                         wait_marker=a.kind == "cell")
        print(v.text)
        return 0 if v.go else 1
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error(f"{a.cmd} needs a command after --")
    if a.cmd == "suite":
        lock = SuiteLock(gate.root, label=a.label or " ".join(cmd)[:200], expect_gb=a.expect_gb)
        if not lock.acquire(a.timeout):
            print("BUSY: the suite lock or the machine did not free in time")
            return 1
        try:
            return subprocess.call(cmd)
        finally:
            lock.release()
    try:
        with hold(a.kind, expect_gb=a.expect_gb, growth_s=a.growth_s, label=a.label or " ".join(cmd)[:200],
                  timeout=a.timeout, gate=gate, needs=a.needs) as h:
            proc = subprocess.Popen(cmd)
            h.add_pid(proc.pid)
            return proc.wait()
    except TimeoutError as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
