"""NT-193 / NT-130: apply each mutant the items name to the source, run the pinning tests, record which fail, restore.

    python runs/impl_logs/nt-193/mutants.py > runs/impl_logs/nt-193/mutants.log

Every mutant must make at least one test fail (the "killed" column); the source is restored after each one (and the
script checks that `git diff` of the mutated files is empty at the end). Numpy only: no TensorFlow starts.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = sys.executable
SRC = ROOT / "src" / "neural_trade"

CAL = "tests/test_calibration.py"
EXT = "tests/test_data_processor.py::test_extended_trend_features_are_the_past_dollar_delta_to_the_decision_bar"
PURGE = "tests/test_purge_reach.py"

#: (name, file, old text, new text, count of replacements expected, tests)
MUTANTS = [
    ("temperature fit ignores the deadband mask", "calibration/pipeline.py",
     "pairs += [p[mask], lab[mask]]", "pairs += [p, lab]", 1, [CAL]),
    ("beta clip at 0.5", "calibration/pipeline.py",
     "np.dot(y[:, i], d) / dd, 0.0, 1.0)", "np.dot(y[:, i], d) / dd, 0.0, 0.5)", 1, [CAL]),
    ("conformal (N + 1) correction dropped", "calibration/conformal.py",
     "(1.0 - alpha) * (N + 1))", "(1.0 - alpha) * N)", 2, [CAL]),
    ("conformal rank shifted by one", "calibration/conformal.py",
     ", N) - 1", ", N - 1)", 2, [CAL]),
    ("conformal scale floor 0.1% instead of 1% of the median", "calibration/conformal.py",
     "0.01 * float(np.median(u))", "0.001 * float(np.median(u))", 1, [CAL]),
    ("realized-vol scale of h2 x1.3", "calibration/conformal.py",
     "return {h: step_sd * np.sqrt(float(k)) for h, k in zip(keys, horizon_steps)}",
     "return {h: step_sd * np.sqrt(float(k)) * (1.3 if h == 'h2' else 1.0) for h, k in zip(keys, horizon_steps)}",
     1, [CAL]),
    ("realized-vol scale k instead of sqrt(k)", "calibration/conformal.py",
     "return {h: step_sd * np.sqrt(float(k)) for h, k in zip(keys, horizon_steps)}",
     "return {h: step_sd * float(k) for h, k in zip(keys, horizon_steps)}", 1, [CAL]),
    ("extended-trend sign flipped", "data/windowing.py",
     "delta = current_price - past_price", "delta = past_price - current_price", 1, [EXT]),
    ("extended-trend lag off by one bar", "data/windowing.py",
     "ref_idx = int(idx - p)", "ref_idx = int(idx - p + 1)", 1, [EXT]),
    ("purge gap back to LOOKBACK + max(H) (the reach ignored)", "data/splits.py",
     "return input_reach(lookback, list(extended_trend_periods)) + int(max(int(h) for h in horizon_steps))",
     "return int(lookback) + int(max(int(h) for h in horizon_steps))", 1, [PURGE]),
    ("plan guard removed (check_purge does nothing)", "data/splits.py",
     "            if first_input <= last_label:", "            if False:", 1, [PURGE]),
]


def run_tests(tests):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    out = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "2", "-rf", *tests], cwd=ROOT,
                         env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    failed = sorted(set(re.findall(r"^FAILED (\S+)", out.stdout, flags=re.M)))
    tail = [ln for ln in out.stdout.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    return out.returncode, failed, tail[-1] if tail else out.stdout[-300:]


def main():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    print(f"HEAD {head}")
    code, failed, summary = run_tests([CAL, EXT, PURGE])
    print(f"unmutated: {summary}")
    assert code == 0, failed
    alive = []
    for name, rel, old, new, count, tests in MUTANTS:
        path = SRC / rel
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        assert text.count(old) == count, (name, text.count(old))
        try:
            path.write_bytes(text.replace(old, new).encode("utf-8"))
            code, failed, summary = run_tests(tests)
        finally:
            path.write_bytes(raw)
        killed = code != 0 and failed
        if not killed:
            alive.append(name)
        print(f"\nMUTANT {name} ({rel}): {'KILLED' if killed else 'SURVIVED'}; {summary}")
        for f in failed:
            print(f"    failed: {f}")
    diff = subprocess.run(["git", "diff", "--stat", "--", "src"], cwd=ROOT, capture_output=True, text=True).stdout
    print(f"\nsource restored: {'yes' if not diff.strip() else 'NO: ' + diff}")
    print(f"{len(MUTANTS) - len(alive)} of {len(MUTANTS)} mutants killed" + (f"; survived: {alive}" if alive else ""))
    return 1 if alive or diff.strip() else 0


if __name__ == "__main__":
    sys.exit(main())
