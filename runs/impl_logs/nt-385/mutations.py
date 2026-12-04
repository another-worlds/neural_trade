"""Run NT-385's new tests under each mutation of runs/impl_logs/nt-385/mut385.py and record which fail.

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-385/mutations.py [--slow]

Writes runs/impl_logs/nt-385/mutations.log. ``--slow`` also runs the slow bit-for-bit test under the mutations it must
catch (about 2 minutes each).
"""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FAST = ["raw", "no_total_guard", "fallback_one", "masks_in_strict", "one_ulp", "no_finite_check", "no_scale_check",
        "weight_off", "untouched_targets"]
SLOW = ["raw", "one_ulp", "weight_off"]
SLOW_TEST = ("tests/test_masked_steps_nt385.py::"
             "test_without_a_masked_step_contrib_and_probe_log_what_they_logged_before_bit_for_bit")


def run(mut, target, marker):
    env = dict(os.environ, NT385_MUT=mut, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", TF_CPP_MIN_LOG_LEVEL="2")
    env["PYTHONPATH"] = os.pathsep.join([str(HERE), str(ROOT / "src"), env.get("PYTHONPATH", "")])
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "mut385", target, "-m", marker,
           "-rf", "-W", "ignore::DeprecationWarning", "-n", "2"]
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    text = out.stdout + out.stderr
    failed = sorted(set(re.findall(r"FAILED (\S+?)(?: - |\s*$)", text, flags=re.M)))
    summary = next((ln for ln in reversed(text.splitlines()) if re.search(r"\d+ (passed|failed)", ln)), "?")
    return failed, summary


def main():
    lines = [f"HEAD {subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()}"
             " (the mutations patch the working tree's NT-385 code at import, runs/impl_logs/nt-385/mut385.py)"]
    for mut in [""] + FAST:
        failed, summary = run(mut, "tests/test_masked_steps_nt385.py", "not slow")
        lines.append(f"[fast] {mut or 'none'}: {summary}")
        lines += [f"    FAILED {t.split('::')[-1]}" for t in failed]
        print(lines[-1 - len(failed)], flush=True)
    if "--slow" in sys.argv:
        for mut in [""] + SLOW:
            failed, summary = run(mut, SLOW_TEST, "slow")
            lines.append(f"[slow] {mut or 'none'}: {summary}" + (" (caught)" if failed else ""))
            print(lines[-1], flush=True)
    (HERE / "mutations.log").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
