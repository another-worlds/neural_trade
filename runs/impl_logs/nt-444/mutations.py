"""NT-444: mutate the new clip rule's code one way at a time and check that the tests kill each mutant.

Each mutation is one exact replacement in ``src/neural_trade/experiments/screen.py`` (applied in place, restored in a
``finally`` and verified byte for byte against a copy taken first; pytest's ``pythonpath = ["src"]`` puts the
worktree's own ``src`` first, so a copy elsewhere would not be imported). For each, the fast tests of the clip rule run
in one process (``-n 0``): a mutant is killed when at least one test fails. One TensorFlow process at a time (the
night's gate, ``--needs 3``, covers the chain).

Usage (worktree root): PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 \
    $PY runs/impl_logs/nt-444/mutations.py      Output: mutations.txt beside this file.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TARGET = ROOT / "src" / "neural_trade" / "experiments" / "screen.py"
TESTS = ["tests/test_screen_clip_nt444.py", "tests/test_screen.py::test_apply_rules_pass_and_fail_with_reasons",
         "tests/test_screen.py::test_grad_norm_sampler_excludes_the_first_clip_skip_epochs_from_the_joint_telemetry"]

MUTATIONS = [
    ("the rule fails a share AT the limit (>=)",
     "        if share is not None and share > limit:", "        if share is not None and share >= limit:"),
    ("the smaller group's share is judged",
     'out["clipped_share_larger_group"] = max(out[f"clipped_share_{g}"] for g in groups)',
     'out["clipped_share_larger_group"] = min(out[f"clipped_share_{g}"] for g in groups)'),
    ("the partial epoch keeps its skipped updates (no snapshot subtraction)",
     "                count -= float(snap[g])", "                count -= 0.0"),
    ("the skip is one update short",
     "            skipped_here = min(n_updates, max(0, skip - first))",
     "            skipped_here = min(n_updates, max(0, skip - first - 1))"),
    ("the joint telemetry counts AT the clip (>=)",
     "            if self.clip_norm > 0 and value > self.clip_norm:",
     "            if self.clip_norm > 0 and value >= self.clip_norm:"),
    ("the shares divide by the finite logged steps (the joint denominator)",
     '        out[f"clipped_share_{g}"] = clipped[g] / judged_total',
     '        out[f"clipped_share_{g}"] = clipped[g] / max(1, sampler.n_valid_steps)'),
    ("the report counts a not-judged trial as passed",
     '        if row["passed"] and unjudged:', '        if False and unjudged:'),
    ("a stored row's old share is not judged",
     '    out.update(judged_share=h.get("clipped_share"), basis="joint", not_judged=None)',
     '    out.update(judged_share=None, basis="joint", not_judged=None)'),
    ("a not-judged trial is not listed in unjudged_rules",
     '                unjudged.append("max_clipped_share")', '                pass'),
    ("the counters are read one update late",
     "        if (self.skip_unit != \"updates\" or batch == 0 or self.n_updates != self.skip_n",
     "        if (self.skip_unit != \"updates\" or batch == 0 or self.n_updates != self.skip_n + 1"),
]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


original = TARGET.read_bytes()
text = original.decode("utf-8")
# M0: the code before the change, the branch's base (nt-091's head b25c1e40): the new tests must fail on it
BEFORE = subprocess.run(["git", "show", "b25c1e40:src/neural_trade/experiments/screen.py"], cwd=ROOT,
                        capture_output=True, check=True).stdout.decode("utf-8")
MUTATIONS.insert(0, ("the code before the change (b25c1e40)", text, BEFORE))
lines = [f"NT-444 mutations of {TARGET.relative_to(ROOT).as_posix()} (sha256 {sha(original)[:12]}), tests: {TESTS}"]
killed = 0
try:
    for i, (what, old, new) in enumerate(MUTATIONS):
        n = text.count(old)
        if n != 1:
            lines.append(f"M{i} {what}: NOT APPLIED (the text occurs {n} times)")
            continue
        TARGET.write_bytes(text.replace(old, new).encode("utf-8"))
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "0", "-m",
                               "not slow", *TESTS], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        tail = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1:]
        failed = [ln.split(" - ")[0] for ln in proc.stdout.splitlines() if ln.startswith("FAILED ")]
        status = "KILLED" if proc.returncode != 0 else "SURVIVED"
        killed += status == "KILLED"
        lines.append(f"M{i} {what}: {status} ({time.perf_counter() - t0:.0f} s) {tail[0] if tail else ''}")
        lines += [f"    {f}" for f in failed[:6]]
        print(lines[-1 - len(failed[:6])], flush=True)
finally:
    TARGET.write_bytes(original)
    assert sha(TARGET.read_bytes()) == sha(original), "the target was not restored"
lines.append(f"killed {killed} of {len(MUTATIONS)} (M0 is the code before the change); the target restored "
             f"(sha256 {sha(TARGET.read_bytes())[:12]})")
(HERE / "mutations.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[-1:]))
