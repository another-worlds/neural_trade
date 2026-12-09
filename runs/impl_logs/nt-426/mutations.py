"""NT-426: do the tests bite? Each mutation below edits the gate in ``src/neural_trade/training/monitor.py`` of THIS
checkout, runs ``tests/test_monitor_lr_clock_nt426.py`` (the non-live tests; the live training test too where the
mutation names it) and restores the file, whatever happens. A mutation the tests do not catch is reported as SURVIVED.

Usage (from the checkout root):
    PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python runs/impl_logs/nt-426/mutations.py
Writes ``runs/impl_logs/nt-426/mutations.txt``."""
import hashlib
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MON = ROOT / "src" / "neural_trade" / "training" / "monitor.py"
OUT = Path(__file__).with_name("mutations.txt")
TEST = "tests/test_monitor_lr_clock_nt426.py"

# (name, what it breaks, [(old, new), ...], run the live test too)
MUTATIONS = [
    ("gate_ignored", "the gate never closes: _lr_gate returns True",
     [("    g = _min_lr_sum(p)\n    if g <= 0:\n        return True\n",
       "    g = _min_lr_sum(p)\n    if True:\n        return True\n")], True),
    ("clock_without_n_steps", "the clock sums lr_used only, not lr_used x n_steps",
     [("        c += lr * n\n", "        c += lr\n")], True),
    ("clock_with_the_current_row", "the clock sums over h (the evaluated row too), not h[:-1]",
     [("    for i, r in enumerate(h[:-1]):\n        lr, n = _num(r.get(\"lr_used\"))",
       "    for i, r in enumerate(h):\n        lr, n = _num(r.get(\"lr_used\"))")], True),
    ("strict_comparison", "the clock must exceed the gate: >= becomes >",
     [("    return c if isinstance(c, Skip) else c >= g\n", "    return c if isinstance(c, Skip) else c > g\n")], False),
    ("current_lr_times_all_steps", "the clock is the evaluated row's lr_used x the earlier steps (an LR change is lost)",
     [("        c += lr * n\n", "        c += _num(h[-1].get(\"lr_used\")) * n\n")], False),
    ("missing_key_silent", "an earlier row without the key gives None instead of a Skip",
     [("            return Skip(f\"min_lr_sum needs the LR clock, the sum of lr_used x n_steps over the earlier epochs; "
       "epoch \"\n                        f\"row {i} (0-based) has no finite {keys}\")",
       "            return False")], False),
    ("skip_text_without_the_key", "the Skip does not name the key",
     [("f\"row {i} (0-based) has no finite {keys}\")", "f\"row {i} (0-based) has no finite value\")")], False),
    ("gate_before_the_probe_checks_high", "grad_share_high reads the clock before its own probe checks",
     [("def _grad_share_high(h, p, ctx):\n    sh = _grad_shares(h[-1], p)\n",
       "def _grad_share_high(h, p, ctx):\n    _g0 = _lr_gate(h, p)\n    if _g0 is not True:\n"
       "        return _g0 if isinstance(_g0, Skip) else None\n    sh = _grad_shares(h[-1], p)\n")], False),
    ("gate_after_the_core_terms_low", "grad_share_low reads the clock after its core-terms check",
     [("    gate = _lr_gate(h, p)             # NT-426: after the checks above, before the evaluation\n"
       "    if gate is not True:\n        return gate if isinstance(gate, Skip) else None\n"
       "    core = [t for t in _core_terms(h[-1], p) if t in sh]\n    if not core:\n        return None\n",
       "    core = [t for t in _core_terms(h[-1], p) if t in sh]\n    if not core:\n        return None\n"
       "    gate = _lr_gate(h, p)\n    if gate is not True:\n        return gate if isinstance(gate, Skip) else None\n")],
     False),
    ("gate_only_in_low", "grad_share_high has no gate",
     [("    gate = _lr_gate(h, p)             # NT-426, as in _grad_share_low\n"
       "    if gate is not True:\n        return gate if isinstance(gate, Skip) else None\n", "")], False),
    ("negative_gate_accepted", "a negative min_lr_sum is read as 0 instead of raising",
     [("    if not math.isfinite(g) or g < 0:\n", "    if not math.isfinite(g):\n")], False),
    ("bool_gate_accepted", "min_lr_sum: true is read as 1.0 instead of raising",
     [("        g = float(\"nan\") if isinstance(v, bool) else float(v)\n", "        g = float(v)\n")], False),
    ("default_gate_not_0", "an absent min_lr_sum means 0.125, not 0",
     [("    v = p.get(\"min_lr_sum\")\n    if v is None:\n        return 0.0\n",
       "    v = p.get(\"min_lr_sum\")\n    if v is None:\n        return 0.125\n")], False),
]


def sh256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run(args, env):
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "2", TEST, *args],
                       cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = r.stdout.splitlines()
    summary = next((ln for ln in reversed(lines) if re.search(r"\d+ (passed|failed)", ln)), "(no summary line)")
    failed = sorted({m.group(1) for ln in lines for m in [re.match(r"FAILED \S+::(\S+)", ln)] if m})
    return r.returncode, summary.strip(), failed, time.time() - t


def main():
    import os

    env = dict(os.environ)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    orig = MON.read_bytes()
    out = [f"git rev-parse HEAD: {head}", f"monitor.py sha256 (unmutated, LF bytes as on disk): {sh256(orig)}",
           f"tests: {TEST}, -n 2; non-live = -k 'not live_row'; live = the live training test", ""]
    rc, summary, failed, dt = run(["-k", "not live_row"], env)
    out.append(f"baseline (no mutation), non-live: rc {rc}: {summary} ({dt:.0f} s)")
    assert rc == 0, "the baseline must pass"
    caught = 0
    try:
        for name, what, reps, live in MUTATIONS:
            src = orig.decode("utf-8")
            for old, new in reps:
                assert src.count(old) == 1, (name, old[:70])
                src = src.replace(old, new)
            MON.write_bytes(src.encode("utf-8"))
            res = [run(["-k", "not live_row"], env)]
            if live:
                res.append(run(["-k", "live_row"], env))
            MON.write_bytes(orig)
            bit = any(r[0] != 0 for r in res)
            caught += bit
            out.append(f"\n[{'CAUGHT' if bit else 'SURVIVED'}] {name}: {what}")
            for label, (rc, summary, failed, dt) in zip(("non-live", "live"), res):
                out.append(f"  {label}: rc {rc}: {summary} ({dt:.0f} s)")
                out += [f"    FAILED {f}" for f in failed]
    finally:
        MON.write_bytes(orig)
    assert sh256(MON.read_bytes()) == sh256(orig)
    out.append(f"\n{caught} of {len(MUTATIONS)} mutations caught; monitor.py restored, sha256 {sh256(MON.read_bytes())}")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
