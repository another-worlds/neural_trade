"""Repair round 1: run mutate.py's mutations from QA's eight to the end of the round-1 list, and the mutex one.

    python runs/impl_logs/nt-169/mutate_r1.py > runs/impl_logs/nt-169/mutations_r1.txt
"""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("mutate", Path(__file__).with_name("mutate.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
names = [n for _, n, _, _ in m.MUTATIONS]
first, last = names.index("QA: --numprocesses=N not parsed"), names.index("no way out in the waiting message")
sys.argv = [sys.argv[0], *names[first:last + 1], "decision without the OS mutex"]
m.main()
