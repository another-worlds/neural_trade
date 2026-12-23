"""NT-382 batch: mutation checks of the new tests. Each mutation edits one source line in this worktree, runs the tests
that should catch it, and restores the file (always). A mutation is CAUGHT when pytest fails. Run from the worktree:

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-382/mutations.py > runs/impl_logs/nt-382/mutations.txt

One pytest process at a time (-n 0); the whole script is one job behind one gate GO.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

WT = Path(__file__).resolve().parents[3]
MON = "src/neural_trade/training/monitor.py"
CAL = "scripts/calibrate_monitor.py"
G = "tests/test_monitor_grace_nt382.py"
MUTATIONS = [
    ("M1 grace: '>' becomes '>=' (the last grace epoch judged)", MON,
     "if best[j - 1] is not None and j - best[j - 1] > grace)", "if best[j - 1] is not None and j - best[j - 1] >= grace)",
     [G + "::test_the_judged_epochs_are_the_served_one_and_before_and_the_late_ones"]),
    ("M2 a tie becomes a new best", MON,
     "(best is None or (v < best if mode == \"min\" else v > best))", "(best is None or (v <= best if mode == \"min\" else v >= best))",
     [G + "::test_a_tie_or_a_non_finite_value_is_never_a_new_best"]),
    ("M3 the best, not the worst, newly judged value", MON,
     "if worst is None or (value > worst[0] if op == \"gt\" else value < worst[0]):",
     "if worst is None or (value < worst[0] if op == \"gt\" else value > worst[0]):",
     [G + "::test_a_runs_worst_value_is_the_worst_over_its_judged_epochs",
      G + "::test_epochs_before_a_later_best_are_judged_when_it_comes"]),
    ("M4 grace ignored (every epoch judged)", MON,
     "    if grace is None or isinstance(res, Skip):\n        return res\n",
     "    if True:\n        return res\n",
     [G + "::test_nt370s_reference_alarms_were_all_in_the_patience_epochs",
      G + "::test_patience_epochs_are_left_out_and_later_ones_judged_again"]),
    ("M5 the probe back at on_epoch_end only (NT-429)", MON,
     "        if self.core is None or not self._in_epoch or self._probe_model is None:\n            return\n        t0 = time.perf_counter()\n",
     "        if True:\n            return\n        t0 = time.perf_counter()\n",
     ["tests/test_monitor_probe_nt429.py::test_the_stopping_epochs_probe_reads_the_weights_it_trained"]),
    ("M6 the all-masked skip reason gone (NT-391)", MON,
     "        return _no_shares(h)              # NT-391: no contrib_* at all, or an all-masked epoch",
     "        return Skip(\"no contrib_* in the logs\")",
     ["tests/test_monitor_skip_nt391.py"]),
    ("M7 grace_epochs not checked at load (NT-431)", MON,
     "for key, read in ((\"min_lr_sum\", _min_lr_sum), (\"grace_epochs\", _grace_epochs)):",
     "for key, read in ((\"min_lr_sum\", _min_lr_sum),):",
     ["tests/test_monitor_params_nt431.py"]),
    ("M8 min_lr_sum not checked at load (NT-431)", MON,
     "for key, read in ((\"min_lr_sum\", _min_lr_sum), (\"grace_epochs\", _grace_epochs)):",
     "for key, read in ((\"grace_epochs\", _grace_epochs),):",
     ["tests/test_monitor_params_nt431.py"]),
    ("M9 every thresholds value left out of the identity again (NT-366)", "src/neural_trade/experiments/scenario.py",
     "    sig = _hard_signature(value)\n    return sig is not None and sig == _hard_signature(\"v1\")",
     "    return True",
     ["tests/test_monitor_thresholds_nt366.py"]),
    ("M10 the panel falls back to v1 again (NT-366)", "src/neural_trade/telemetry/run_view.py",
     "            if self.thresholds_file:\n                cands.append(_ROOT / self.thresholds_file)\n",
     "            if self.thresholds_file:\n                cands.append(_ROOT / self.thresholds_file)\n            cands.append(THRESHOLDS_FILE)\n",
     ["tests/test_monitor_thresholds_nt366.py"]),
    ("M11 a stored missing path refused again (NT-366)", "src/neural_trade/core/config.py",
     "if not path.is_file() and value not in _STORED_MISSING_THRESHOLDS:",
     "if not path.is_file():",
     ["tests/test_monitor_thresholds_nt366.py"]),
    ("M12 R_W without the -1 (NT-383)", CAL,
     "    k = math.floor(alpha * (w + 1)) - 1\n", "    k = math.floor(alpha * (w + 1))\n",
     ["tests/test_calibrate_monitor_rw_nt383.py"]),
    ("M13 --min-lr-sum not written (NT-431)", CAL,
     "    gate = {} if min_lr_sum is None else {\"min_lr_sum\": min_lr_sum}\n",
     "    gate = {}\n",
     ["tests/test_monitor_params_nt431.py"]),
    ("M14 the probe's seconds not counted at the epoch's end (NT-429)", MON,
     "            probe_s = self._epoch_probe[3] if self._epoch_probe is not None else 0.0\n",
     "            probe_s = 0.0\n",
     ["tests/test_monitor_probe_nt429.py::test_the_epoch_costs_count_the_probe"]),
    ("M15 the served rule not read from the context (NT-382)", MON,
     "    served = ctx.get(\"served\", DEFAULT_SERVED)\n",
     "    served = DEFAULT_SERVED\n",
     [G + "::test_the_served_rule_comes_from_the_context",
      G + "::test_a_run_without_a_restoring_stopper_judges_every_epoch"]),
    ("M16 build_monitor does not pass the rule: the monitor reads CALLBACKS during fit (NT-382)", MON,
     "run_id=run_id, mode=mode, served=served)", "run_id=run_id, mode=mode)",
     [G + "::test_the_trainers_monitor_takes_the_rule_from_the_runs_config_before_fit"]),
]


def main() -> int:
    """Byte-exact: the files are read and restored as bytes (this checkout has CRLF line endings, core.autocrlf)."""
    py = sys.executable
    caught = 0
    originals = {}
    # M0: every targeted test passes on the code as committed (else a "caught" below would prove nothing)
    targets = sorted({t for *_, tests in MUTATIONS for t in tests})
    t0 = time.time()
    r = subprocess.run([py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "0", *targets],
                       cwd=WT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    print(f"M0 no mutation, the {len(targets)} targets: {'PASS' if r.returncode == 0 else 'FAIL'} "
          f"(exit {r.returncode}, {time.time() - t0:.0f} s): {tail}", flush=True)
    if r.returncode != 0:
        print(r.stdout[-4000:])
        return 1
    for name, rel, old, new, tests in MUTATIONS:
        path = WT / rel
        raw = path.read_bytes()
        originals.setdefault(rel, raw)
        src = raw.decode("utf-8")
        nl = "\r\n" if "\r\n" in src else "\n"
        old_, new_ = old.replace("\n", nl), new.replace("\n", nl)
        n = src.count(old_)
        if n != 1:
            print(f"{name}: NOT APPLIED (the line is found {n} times)", flush=True)
            continue
        t0 = time.time()
        try:
            path.write_bytes(src.replace(old_, new_).encode("utf-8"))
            r = subprocess.run([py, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-n", "0", *tests],
                               cwd=WT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        finally:
            path.write_bytes(raw)
        tail = (r.stdout.strip().splitlines() or [""])[-1]
        ok = r.returncode != 0
        caught += ok
        print(f"{name}: {'CAUGHT' if ok else 'NOT CAUGHT'} (exit {r.returncode}, {time.time() - t0:.0f} s): {tail}",
              flush=True)
    print(f"caught {caught} of {len(MUTATIONS)}")
    same = all((WT / rel).read_bytes() == raw for rel, raw in originals.items())
    print(f"every mutated file restored byte for byte: {same}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
