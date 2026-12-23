"""NT-091/093/436: each new rule is removed in turn (a text replacement in the committed file), the tests that pin it
run and must FAIL, then the file is restored from git (``git checkout -- <file>``). Prints one line per mutant.

  PYTHONPATH=<tree>/src python mutate.py [--tf [--fake-tf=<plugin dir>]]     (without --tf: only the mutants whose tests need no TensorFlow)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = sys.executable
TF = "--tf" in sys.argv
P = "src/neural_trade/data/processor.py"
S = "src/neural_trade/experiments/screen.py"
C = "src/neural_trade/core/config.py"
L = "src/neural_trade/notebook/longrun.py"
D = "tests/test_data_end_nt091.py"
R = "tests/test_screen_resume_nt091.py"

MUTANTS = [  # (name, file, old, new, tests, needs TF)
    ("long-file floor removed", P, "        if days < DEFAULT_PROTECTED_DAYS:\n            raise",
     "        if False:\n            raise", [D + "::test_a_long_file_refuses_a_lowered_protected_span",
                                            D + "::test_every_loader_path_refuses_a_lowered_span_on_a_long_file"], False),
    ("short-file test block ignored", P, "    if block < by_days:\n        return block,",
     "    if False:\n        return block,", [D + "::test_on_a_short_file_the_default_test_block_is_protected_whatever_the_span"],
     False),
    ("too-short file not protected whole", P, "    if block is None:\n        return first,",
     "    if block is None:\n        return by_days,", [D + "::test_a_file_too_short_for_the_default_layout_protects_everything"],
     False),
    ("block from the decision bar, not the first input bar", P,
     "    first_bar = max(0, int(np.min(test)) - input_reach(ref.LOOKBACK, ref.EXTENDED_TREND_PERIODS))",
     "    first_bar = max(0, int(np.min(test)) - 1)",
     [D + "::test_on_a_short_file_the_default_test_block_is_protected_whatever_the_span"], False),
    ("stored record refused", P, "        if not is_stored_record(config):\n            raise ValueError(refusal)",
     "        if True:\n            raise ValueError(refusal)", [D + "::test_a_stored_record_is_read_with_a_warning_not_refused"],
     False),
    ("copy drops the stored mark", C, "        if getattr(self, \"_stored_record\", False):\n            new._stored_record = True",
     "        pass", [D + "::test_a_stored_record_is_read_with_a_warning_not_refused"], False),
    ("launch guard trusts the recorded hash", L, "        if config_hash_of_dir(d) != expected[eng[\"cell_key\"]]:",
     "        if eng.get(\"config_hash\") != expected[eng[\"cell_key\"]]:",
     ["tests/test_longrun.py::test_a_done_cell_with_a_stale_recorded_hash_counts_as_done"], False),
    # TensorFlow (tests/test_screen*.py import it)
    ("resume reads only the same shard count", S,
     "    return paths + sorted(out_dir.glob(\"results.shard-*-of-*.jsonl\"))",
     "    return paths",
     [R + "::test_a_plain_run_after_three_shards_and_a_two_shard_run_find_every_finished_row",
      "tests/test_screen.py::test_a_resume_reads_shard_files_of_every_shard_count"], True),
    ("identity not recomputed from the row", S, "            key = _row_identity(row, base)\n",
     "            key = None\n", [R + "::test_a_row_under_an_older_identity_is_found_by_its_recorded_configuration"], True),
    ("recomputed for any spec record", S, "        if same:\n            key = _row_identity",
     "        if True:\n            key = _row_identity",
     [R + "::test_a_row_of_another_spec_record_is_not_taken_for_this_specs_trial"], True),
    ("noted rows not counted", S, "        if row_notes:\n            self.noted += 1",
     "        if False:\n            self.noted += 1", [R + "::test_the_report_counts_rows_judged_with_notes"], True),
    ("each slice reloads the file", S, "        frame = cache.get(fkey)\n", "        frame = None\n",
     ["tests/test_screen.py::test_load_cached_loads_the_raw_data_once_per_distinct_data_key"], True),
    ("screen preflight skips the rule", S, "        try:\n            apply_data_end(df, probe_cfg)\n",
     "        try:\n            pass\n",
     ["tests/test_screen.py::test_screen_spec_cannot_lower_protected_days_against_a_file_at_least_that_long"], True),
]

env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
if not TF:
    env["NT_BLOCK_TF"] = "1"
FAKE = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--fake-tf=")]  # a stand-in TF plugin dir (no training)
PLUG = ["-p", "faketf_plugin"] if FAKE else []
if FAKE:
    env["PYTHONPATH"] += os.pathsep + FAKE[0]
head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
print(f"git {head}  mutants with{'' if TF else 'out'} TensorFlow{' (stand-in: ' + FAKE[0] + ')' if FAKE else ''}",
      flush=True)
if TF:  # the tests must pass unmutated, or a KILLED below says nothing
    every = sorted({t for m in MUTANTS if m[5] for t in m[4]})
    r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "0", *PLUG, *every], cwd=ROOT,
                       env=env, capture_output=True, text=True)
    print("unmutated:", (r.stdout.strip().splitlines() or ["?"])[-1], flush=True)
for name, rel, old, new, tests, needs_tf in MUTANTS:
    if needs_tf != TF:
        continue
    path = ROOT / rel
    text = path.read_bytes().decode("utf-8")
    if text.count(old) != 1:
        print(f"SETUP ERROR {name}: the text to mutate is found {text.count(old)} times in {rel}", flush=True)
        continue
    path.write_bytes(text.replace(old, new).encode("utf-8"))
    try:
        r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "0", "-x", *PLUG, *tests], cwd=ROOT,
                           env=env, capture_output=True, text=True)
    finally:
        subprocess.run(["git", "checkout", "--", rel], cwd=ROOT, check=True)
    last = (r.stdout.strip().splitlines() or ["?"])[-1]
    print(f"{'KILLED' if r.returncode != 0 else 'SURVIVED'}  {name}  ({rel})  -> {last}", flush=True)
clean = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True, text=True).stdout
print("src restored:", "yes" if not clean.strip() else clean)
