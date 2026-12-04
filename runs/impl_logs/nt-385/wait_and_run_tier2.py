"""Start NT-385's remaining tier-2 runs (the fast suite, then -m stability) once no other full suite runs.

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-385/wait_and_run_tier2.py

The lead's merge-batch suites (fast, then slow) run until about 17:55, and two full suites never run at once. This
starts when no full suite (a pytest with ``-n 8`` or ``-m slow``) has run for three checks in a row, 30 s apart, and
either the lead's slow suite was seen to finish or it is 17:56 or later. The memory window planned from 18:30 was
cancelled, so run_tier2.py gets a late deadline and runs every step to its end. What happened goes to wait_tier2.txt.
"""
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GIVE_UP = (23, 0)
PLANNED_END = (17, 56)


def full_suites():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                          "Select-Object -ExpandProperty CommandLine"], capture_output=True, text=True).stdout
    return [ln.strip() for ln in out.splitlines()
            if "pytest" in ln and ("-n 8" in ln or "-m slow" in ln or '-m "slow"' in ln)]


def at(hm):
    return dt.datetime.now().replace(hour=hm[0], minute=hm[1], second=0, microsecond=0)


def main():
    notes = []

    def note(text):
        notes.append(f"{dt.datetime.now():%H:%M:%S} {text}")
        (HERE / "wait_tier2.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")

    seen_slow, quiet, last = False, 0, None
    note("waiting for the lead's suites")
    while True:
        now = dt.datetime.now()
        if now >= at(GIVE_UP):
            note("gave up: a full suite still ran at the give-up time; tier 2 not started")
            return
        running = full_suites()
        if any("-m slow" in r or '-m "slow"' in r for r in running):
            seen_slow = True
        quiet = 0 if running else quiet + 1
        state = (tuple(sorted(running)), seen_slow)
        if state != last:
            note(f"full suites running: {len(running)}; the slow suite seen: {seen_slow}"
                 + "".join(f"\n    {r[:200]}" for r in running))
            last = state
        if quiet >= 3 and (seen_slow or now >= at(PLANNED_END)):
            break
        time.sleep(30)
    note("starting run_tier2.py (the fast suite, then -m stability; no deadline in practice: 23:59)")
    rc = subprocess.run([sys.executable, str(HERE / "run_tier2.py"), "--deadline", "23:59",
                         "--skip", "suite_preflight_configs.log"], cwd=ROOT).returncode
    note(f"run_tier2.py exit {rc}; see tier2_summary.txt")


if __name__ == "__main__":
    main()
