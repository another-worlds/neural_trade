"""NT-444: mutate the new clip rule's code one way at a time and check that the tests kill each mutant.

Each mutation is one exact replacement in ``src/neural_trade/experiments/screen.py`` (applied in place, restored in a
``finally`` and verified byte for byte against a copy taken first; pytest's ``pythonpath = ["src"]`` puts the
worktree's own ``src`` first, so a copy elsewhere would not be imported). For each, the fast tests of the clip rule run
in one process (``-n 0``): a mutant is killed when at least one test fails. One TensorFlow process at a time (the
night's gate, ``--needs 3``, covers the chain).

Usage (worktree root): PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 \
    $PY runs/impl_logs/nt-444/mutations.py      Output: mutations.txt beside this file.

``--ruling``: only the lines the lead's ruling of 2026-12-23 changed (the clip rule's denominator is the finite judged
updates), R0 being the code before the ruling (a161e0a9); output ``mutations_ruling.txt``. A mutant there may replace
several texts at once.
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

RULING = "--ruling" in sys.argv[1:]
MUTATIONS_RULING = [
    ("the denominator keeps the non-finite updates",
     [("    finite_total = judged_total - nonfinite_total\n", "    finite_total = judged_total\n")]),
    ("the sampler reads 0 for the non-finite counter",
     [('                snap["nonfinite"] = _as_float(nonfinite.result())',
       '                snap["nonfinite"] = 0.0')]),
    ("a missing non-finite counter counts as none",
     [('    if "nonfinite_grad_steps" not in hist:\n', "    if False:\n"),
      ('        nonfinite, why = judged_count("nonfinite_grad_steps", "nonfinite", epoch, skipped_here)\n'
       "        if why:\n            return not_judged(why)\n",
       '        nonfinite, why = judged_count("nonfinite_grad_steps", "nonfinite", epoch, skipped_here)\n'
       "        if why:\n            nonfinite = 0.0\n")]),
    ("no finite judged update gives a share of 0",
     [("    if finite_total <= 0:\n", "    if False:\n"),
      ('        out[f"clipped_share_{g}"] = clipped[g] / finite_total\n',
       '        out[f"clipped_share_{g}"] = clipped[g] / max(finite_total, 1)\n')]),
    ("the non-finite counter is not checked against the judged updates",
     [("        if nonfinite < 0 or nonfinite > judged_here:\n", "        if nonfinite < 0:\n")]),
    ("a negative non-finite count is accepted",
     [("        if nonfinite < 0 or nonfinite > judged_here:\n", "        if nonfinite > judged_here:\n")]),
    ("a clip counter is checked against the judged updates, not the finite ones",
     [("            if count < 0 or count > finite_here:\n", "            if count < 0 or count > judged_here:\n")]),
    ("the reason counts every judged update as finite",
     [('else f"{judged - nonfinite} finite judged updates', 'else f"{judged} finite judged updates')]),
]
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
# M0 / R0: the code before the change (nt-091's head b25c1e40) or before the ruling (a161e0a9): the new tests must fail
BASE_SHA, PREFIX = ("a161e0a9", "R") if RULING else ("b25c1e40", "M")
BEFORE = subprocess.run(["git", "show", f"{BASE_SHA}:src/neural_trade/experiments/screen.py"], cwd=ROOT,
                        capture_output=True, check=True).stdout.decode("utf-8")
if RULING:
    MUTATIONS = MUTATIONS_RULING
    TESTS = ["tests/test_screen_clip_nt444.py"]
    MUTATIONS.insert(0, (f"the code before the ruling ({BASE_SHA})", [(text, BEFORE)]))
else:
    MUTATIONS.insert(0, (f"the code before the change ({BASE_SHA})", text, BEFORE))
lines = [f"NT-444 mutations of {TARGET.relative_to(ROOT).as_posix()} (sha256 {sha(original)[:12]}), tests: {TESTS}"]
killed = 0
try:
    for i, (what, *change) in enumerate(MUTATIONS):
        pairs = change[0] if len(change) == 1 else [tuple(change)]
        counts = [text.count(old) for old, _ in pairs]
        if any(n != 1 for n in counts):
            lines.append(f"{PREFIX}{i} {what}: NOT APPLIED (the texts occur {counts} times)")
            continue
        mutated = text
        for old, new in pairs:
            mutated = mutated.replace(old, new)
        TARGET.write_bytes(mutated.encode("utf-8"))
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "0", "-m",
                               "not slow", *TESTS], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        tail = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1:]
        failed = [ln.split(" - ")[0] for ln in proc.stdout.splitlines() if ln.startswith("FAILED ")]
        status = "KILLED" if proc.returncode != 0 else "SURVIVED"
        killed += status == "KILLED"
        lines.append(f"{PREFIX}{i} {what}: {status} ({time.perf_counter() - t0:.0f} s) {tail[0] if tail else ''}")
        lines += [f"    {f}" for f in failed[:6]]
        print(lines[-1 - len(failed[:6])], flush=True)
finally:
    TARGET.write_bytes(original)
    assert sha(TARGET.read_bytes()) == sha(original), "the target was not restored"
lines.append(f"killed {killed} of {len(MUTATIONS)} ({PREFIX}0 is the code before the "
             f"{'ruling' if RULING else 'change'}); the target restored (sha256 {sha(TARGET.read_bytes())[:12]})")
(HERE / ("mutations_ruling.txt" if RULING else "mutations.txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[-1:]))
