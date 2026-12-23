"""Mutation checks of NT-172, NT-442 and NT-158: remove each new rule, run the test that pins it, expect a failure,
put the rule back. Run from the worktree root with NT_BLOCK_TF=1 and PYTHONPATH=src; prints one line per mutation."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = sys.executable
T172 = "tests/test_stored_cells_nt172.py"
T158 = "tests/test_run_record_hygiene_nt158.py"

MUTATIONS = [
    ("M1 runner: a run of another configuration counts", "src/neural_trade/experiments/runner.py",
     "        if short_hash(stored) != pc.config_hash:", "        if False:",
     T172 + "::test_a_stored_cell_of_an_old_default_is_not_reused_and_the_plan_names_the_field"),
    ("M2 runner: moved blocks are ignored", "src/neural_trade/experiments/runner.py",
     "        return moved", "        return None",
     T172 + "::test_a_run_whose_purge_gap_differs_from_the_plan_is_not_done"),
    ("M3 runner: block ranges are not compared", "src/neural_trade/experiments/runner.py",
     "            parts.append(f\"{b} block [", "            pass  # parts.append(f\"{b} block [",
     T172 + "::test_a_run_whose_block_range_moved_is_not_done"),
    ("M4 runner: an unrecorded run always counts", "src/neural_trade/experiments/runner.py",
     "        if plan_gap == old:", "        if True:",
     T172 + "::test_a_run_that_records_no_blocks_is_done_only_at_the_old_gap"),
    ("M5 runner: no warning for a run not reused", "src/neural_trade/experiments/runner.py",
     "            if pc.stale:\n                self._log_stale(pc)", "            pass",
     T172 + "::test_a_stored_cell_of_an_old_default_is_not_reused_and_the_plan_names_the_field"),
    ("M6 rescore: the skip reason names no field", "src/neural_trade/experiments/rescore.py",
     "\"spec was edited): \" + describe_identity_difference(identity_difference(stored, ids[key])))",
     "\"spec was edited)\")",
     T172 + "::test_the_rescore_skip_reason_names_the_fields"),
    ("M7 run_context: no purge gap recorded", "src/neural_trade/experiments/run_context.py",
     "        return {\"purge_gap\": int(purge_gap(config))}", "        return {}",
     T172 + "::test_every_new_run_records_its_purge_gap"),
    ("M8 run_report: no warning when only the gap differs", "src/neural_trade/notebook/run_report.py",
     "    if note:\n        warnings.warn(", "    if False:\n        warnings.warn(",
     T172 + "::test_the_gap_note_names_both_gaps_and_the_reader_of_one_block_warns"),
    ("M9 env: an untracked run directory makes a run dirty", "src/neural_trade/utils/env.py",
     "        if path.split(\"/\", 1)[0] in SOURCE_DIRS:", "        if True:",
     T158 + "::test_untracked_run_directories_do_not_make_a_run_dirty"),
    ("M10 env: untracked source files are ignored", "src/neural_trade/utils/env.py",
     "        if path.split(\"/\", 1)[0] in SOURCE_DIRS:", "        if False:",
     T158 + "::test_an_untracked_or_staged_source_file_makes_a_run_dirty"),
    ("M11 runs: pick_run by mtime", "src/neural_trade/notebook/runs.py",
     "return sorted(found, key=lambda d: (run_created(d), str(d)), reverse=True)",
     "return sorted(found, key=os.path.getmtime, reverse=True)",
     T158 + "::test_pick_run_takes_the_newest_run_by_when_it_was_made_not_by_mtime"),
    ("M12 cli: backtest.json with NaN", "src/neural_trade/cli.py",
     "write_text(dumps_strict(res.to_dict(), default=float)", "write_text(json.dumps(res.to_dict(), default=float)",
     T158 + "::test_the_cli_backtest_json_is_strict"),
    ("M13 cli: --epochs not in config.yaml", "src/neural_trade/cli.py",
     "        cfg.override(EPOCHS=int(args.epochs))", "        pass",
     T158 + "::test_cli_train_records_epochs_and_no_calibrate"),
    ("M14 run_context: a same-second collision raises", "src/neural_trade/experiments/run_context.py",
     "                if on_collision == \"raise\":", "                if True:",
     T158 + "::test_two_direct_runs_in_one_second_get_distinct_directories"),
    ("M15 run_context: strict_json keeps NaN", "src/neural_trade/experiments/run_context.py",
     "        return obj if math.isfinite(obj) else None", "        return obj",
     T158 + "::test_dumps_strict_writes_null_for_every_non_finite_number"),
]


def main():
    for label, rel, old, new, test in MUTATIONS:
        path = ROOT / rel
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            print(f"{label}: SETUP ERROR (the line occurs {text.count(old)} times)")
            continue
        path.write_text(text.replace(old, new), encoding="utf-8")
        try:
            r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "0", "-x", test], cwd=ROOT,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
        finally:
            path.write_text(text, encoding="utf-8")
        last = [ln for ln in r.stdout.splitlines() if ln.strip()][-1:] or ["(no output)"]
        print(f"{label}: {'KILLED' if r.returncode != 0 else 'SURVIVED'} ({last[0].strip()})", flush=True)


if __name__ == "__main__":
    main()
