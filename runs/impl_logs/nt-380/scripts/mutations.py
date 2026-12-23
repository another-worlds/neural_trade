"""NT-380, NT-386, NT-363, NT-402, NT-440: mutation checks of the new tests. Each mutation (``nt380_mut.py``) runs
the tests that should catch it, one pytest process at a time (``-n 0``), and is CAUGHT when a test fails, or when the
run hangs and is killed at its time limit. ``none`` first runs every selected test unmutated: they must pass.

Usage: python mutations.py <checkout> <log> [mutation ...]   (default: all)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

tree = Path(sys.argv[1]).resolve()
log_path = Path(sys.argv[2])
here = Path(__file__).resolve().parent
S = "tests/test_preflight_census_stages.py::"
I = "tests/test_preflight_infra.py::"   # noqa: E741
B = "tests/test_preflight_side_by_side.py::"
CORNER = "tests/test_preflight.py::test_the_block_b_corner_gives_lambda_dir_an_effect_and_no_finding"
GRADIENT_ONLY = S + "test_a_reference_scale_weight_that_shows_only_in_the_gradients_is_observed_there"
PLAN = {
    "C1_clip_stage_ignored": [S + "test_the_clip_is_a_knob_observed_at_its_own_stage",
                              S + "test_a_clip_switched_off_shows_its_effect_too"],
    "C2_clip_stage_copies_the_formula": [S + "test_the_clip_stage_runs_the_training_models_clip_on_gradients_above_it",
                                         S + "test_a_clip_the_training_step_stops_applying_fails_the_census"],
    "C3_clip_stage_below_the_clip": [S + "test_the_clip_stage_runs_the_training_models_clip_on_gradients_above_it"],
    "E1_no_further_moves": [S + "test_the_further_moves_are_larger_magnitudes_of_a_continuous_knob_the_config_accepts",
                            S + "test_a_weight_at_1e_6_shows_its_effect",
                            S + "test_a_weight_too_small_to_move_any_counted_number_is_found_by_a_further_move",
                            S + "test_the_further_moves_are_tried_in_order_until_one_shows",
                            S + "test_a_knob_the_code_does_not_read_still_fails_after_every_further_move"],
    "E3_further_moves_past_the_first_that_shows": [S + "test_the_further_moves_are_tried_in_order_until_one_shows"],
    "E2_declared_knobs_moved_further": [S + "test_a_knob_declared_to_do_nothing_is_not_moved_further"],
    "K1_monitor_fields_keyed": ["tests/test_preflight.py::test_the_monitor_fields_change_no_census_or_maths_key",
                                "tests/test_preflight_configs.py::test_the_monitor_fields_add_no_census_case"],
    "U1_child_output_in_the_code_page": [
        I + "test_a_childs_russian_memory_failure_is_read_as_utf8_and_named_the_machines",
        I + "test_a_byte_the_code_page_lacks_does_not_lose_the_childs_text"],
    "D1_a_timeout_per_job": [I + "test_hung_jobs_share_one_deadline"],
    "L1_a_waiter_without_a_limit": [
        I + "test_a_waiter_on_a_live_lock_stops_after_its_limit_and_leaves_the_lock_alone"],
    "S1_memory_not_read": [B + "test_short_of_memory_the_knob_census_takes_fewer_shards",
                           B + "test_with_too_little_memory_they_run_in_waves_and_one_always_runs",
                           B + "test_the_census_runs_its_subprocesses_as_the_plan_says_and_records_it"],
    "S2_maths_not_counted": [B + "test_short_of_memory_the_knob_census_takes_fewer_shards",
                             B + "test_the_maths_alone_are_planned_too_and_no_job_needs_no_room"],
    "S3_no_reserve": [B + "test_the_reserve_stays_free_and_can_be_set"],
    "S4_waves_not_run": [B + "test_the_census_runs_its_subprocesses_as_the_plan_says_and_records_it"],
    "S5_retry_not_planned": [B + "test_a_retry_after_a_machine_failure_reads_the_memory_again"],
    "S6_a_job_too_large_dropped": [B + "test_the_waves_fill_largest_first_and_a_job_larger_than_the_budget_runs_alone",
                                   B + "test_with_too_little_memory_they_run_in_waves_and_one_always_runs"],
    "S7_no_record": [B + "test_the_census_runs_its_subprocesses_as_the_plan_says_and_records_it"],
    "R1_no_shard_runs_the_step": [B + "test_the_census_result_does_not_depend_on_the_number_of_shards"],
    "R2_a_knob_lost_between_shards": [B + "test_the_census_result_does_not_depend_on_the_number_of_shards"],
    "MA_constructor_weights_never_applied": [CORNER, GRADIENT_ONLY],
    "MB_gradient_stage_without_the_variants_weights": [CORNER, GRADIENT_ONLY],
    "MC_constructor_weights_read_unrecorded": [CORNER, GRADIENT_ONLY],
    "MD_gradient_stage_of_the_base": [CORNER, GRADIENT_ONLY],
}
#: NT-380 criterion 4: each of NT-338 re-QA's four gradient-stage mutations against the corner test and the new test
#: apart, so that each test's catch is shown on its own
SEPARATE = {name: [[CORNER], [GRADIENT_ONLY]] for name in PLAN if name[:2] in ("MA", "MB", "MC", "MD")}
TIMEOUT = {"L1_a_waiter_without_a_limit": 120}
wanted = sys.argv[3:] or ["none"] + list(PLAN)


def run(name, tests, limit):
    env = dict(os.environ, NT380_MUT=name, PYTHONPATH=os.pathsep.join([str(tree / "src"), str(here)]),
               CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8", TF_CPP_MIN_LOG_LEVEL="2", NT_PREFLIGHT_WORKERS="1")
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", "nt380_mut", "-q", "-n", "0", "-rf",
           "--no-header", *tests]
    t0 = time.monotonic()
    proc = psutil.Popen(cmd, cwd=str(tree), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                        encoding="utf-8", errors="replace")
    try:
        out, _ = proc.communicate(timeout=limit)
        hung = False
    except subprocess.TimeoutExpired:
        for child in proc.children(recursive=True):
            child.kill()
        proc.kill()
        out, _ = proc.communicate()
        hung = True
    return proc.returncode, hung, out, time.monotonic() - t0


with open(log_path, "a", encoding="utf-8", newline="\n") as log:
    head = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    log.write(f"\n# mutations.py at {time.strftime('%Y-%m-%d %H:%M:%S')}, head {head} (with the working tree's edits)\n")
    for name in wanted:
        groups = [sorted({t for ts in PLAN.values() for t in ts})] if name == "none" else SEPARATE.get(name,
                                                                                                         [PLAN[name]])
        for tests in groups:
            rc, hung, out, took = run(name, tests, TIMEOUT.get(name, 900))
            lines = [ln for ln in out.splitlines() if ln.strip()]
            summary = lines[-1] if lines else "(no output)"
            if name == "none":
                verdict = "all pass (unmutated)" if rc == 0 else "FAILED UNMUTATED"
            else:
                verdict = (f"CAUGHT (hung, killed after {took:.0f} s)" if hung else
                           "CAUGHT" if rc == 1 else "NOT CAUGHT" if rc == 0 else f"error (exit {rc})")
            log.write(f"\n## {name}: {verdict}; {took:.0f} s; {len(tests)} test(s): {' '.join(tests)}\n")
            log.write("\n".join(f"    {ln}" for ln in lines[:-1] if ln.startswith(("FAILED", "ERROR", "[nt380_mut]",
                                                                                     "E   ")))[-6000:])
            log.write(f"\n    {summary}\n")
            log.flush()
            print(f"{time.strftime('%H:%M:%S')} {name}: {verdict} ({took:.0f} s) {summary}", flush=True)
