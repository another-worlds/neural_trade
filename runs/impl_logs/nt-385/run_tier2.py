"""NT-385 tier 2, in order, each with its own log under runs/impl_logs/nt-385/ that starts with the HEAD sha:

1. the fast suite without tests/test_preflight_configs.py (-n 8);
2. tests/test_preflight_configs.py alone (-n 2);
3. -m stability (-n 8).

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-385/run_tier2.py [--deadline HH:MM] [--skip LOGNAME ...]

A step starts only if its expected length ends before the deadline (default 18:28, from a memory window planned for
18:30 that was later cancelled; wait_and_run_tier2.py passes 23:59), and a step still running at the deadline is killed
with its workers. A step skipped or killed is written to tier2_summary.txt with its command, for the lead to run later.
"""
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PY = sys.executable
BASE = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
STEPS = [  # (log name, command, expected minutes)
    ("suite_fast.log", BASE + ["-m", "not slow", "-n", "8", "--ignore", "tests/test_preflight_configs.py"], 21),
    ("suite_preflight_configs.log", BASE + ["-m", "not slow", "-n", "2", "tests/test_preflight_configs.py"], 2),
    ("suite_stability.log", BASE + ["-m", "stability", "-n", "8"], 9),
]


def main():
    deadline_s = sys.argv[sys.argv.index("--deadline") + 1] if "--deadline" in sys.argv else "18:28"
    now = dt.datetime.now()
    hh, mm = (int(x) for x in deadline_s.split(":"))
    deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", TF_CPP_MIN_LOG_LEVEL="2",
               PYTHONPATH=str(ROOT / "src"))
    summary = [f"HEAD {head}; deadline {deadline:%H:%M}"]
    skip = set(sys.argv[sys.argv.index("--skip") + 1:]) if "--skip" in sys.argv else set()
    for log, cmd, minutes in STEPS:
        if log in skip:
            summary.append(f"{log}: run separately (--skip)")
            continue
        start = dt.datetime.now()
        shown = " ".join(c if " " not in c else f'"{c}"' for c in cmd[1:])
        if start + dt.timedelta(minutes=minutes) > deadline:
            summary.append(f"SKIPPED (would end after {deadline:%H:%M}): python {shown}")
            print(summary[-1], flush=True)
            continue
        path = HERE / log
        with path.open("w", encoding="utf-8") as fh:
            fh.write(f"HEAD {head}\n# cmd: python {shown}\n# start {start:%Y-%m-%d %H:%M:%S}\n")
            fh.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
            try:
                rc = proc.wait(timeout=max(1.0, (deadline - dt.datetime.now()).total_seconds()))
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
                proc.wait()
                rc = "killed at the deadline"
            end = dt.datetime.now()
            fh.write(f"\n# end {end:%Y-%m-%d %H:%M:%S} exit {rc}\n")
        tail = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
                if " passed" in ln or " failed" in ln or ln.startswith("FAILED") or ln.startswith("ERROR")]
        summary.append(f"{log}: exit {rc}, {(end - start).total_seconds() / 60:.1f} min: " + (tail[-1] if tail else "?"))
        summary += [f"    {ln}" for ln in tail[:-1] if ln.startswith(("FAILED", "ERROR"))]
        print(summary[-1], flush=True)
        if rc == "killed at the deadline":
            break
    (HERE / "tier2_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
