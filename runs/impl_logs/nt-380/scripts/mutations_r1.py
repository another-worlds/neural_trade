"""Repair round 1 of NT-380's batch: mutations of the repaired code against the new tests that need no TensorFlow.

Run from the worktree with NT_BLOCK_TF=1 and PYTHONPATH=<worktree>/src; each mutation replaces one function of
``training/preflight.py`` in this process, runs the tests named for it, and must fail at least one of them; the
unmutated code must pass them all. The census-level tests (the tiny network) are in ``r1_tf.log``.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))      # the worktree, for the tests package

from neural_trade.training import preflight as pf                 # noqa: E402
import tests.test_preflight_census_stages as stages              # noqa: E402
import tests.test_preflight_side_by_side as side                 # noqa: E402

_real = {name: getattr(pf, name) for name in ("_differs", "_run_planned", "_escalated_moves")}
_real_touch = pf._CensusLock.touch


def old_differs(a, b):
    if a != a and b != b:
        return False
    return abs(a - b) > pf.REL_TOL * max(abs(a), abs(b)) + pf.ABS_TOL


def one_deadline_for_all(jobs, env, timeout, waves, *, heartbeat=None):
    if waves is None:
        return pf._run_jobs(jobs, env, timeout)
    deadline = time.monotonic() + float(timeout)
    outcomes = [None] * len(jobs)
    for wave in waves:
        if heartbeat is not None:
            heartbeat()
        for i, outcome in zip(wave, pf._run_jobs([jobs[i] for i in wave], env, timeout, deadline=deadline)):
            outcomes[i] = outcome
    return [o for o in outcomes if o is not None]


def no_heartbeat(jobs, env, timeout, waves, *, heartbeat=None):
    return _real["_run_planned"](jobs, env, timeout, waves)


def no_absolute_move(spec, cfg, moved_to):
    return [v for v in _real["_escalated_moves"](spec, cfg, moved_to)
            if v != 1.0 and v != pf.Config.field_specs()[spec.name].default]


MUTATIONS = {
    "none": ({}, None),
    "N1_old_differs": ({"_differs": old_differs}, None),
    "W1_one_deadline_for_all_waves": ({"_run_planned": one_deadline_for_all}, None),
    "W2_no_heartbeat_before_a_wave": ({"_run_planned": no_heartbeat}, None),
    "H1_touch_does_nothing": ({}, lambda self: None),
    "A1_no_absolute_move": ({"_escalated_moves": no_absolute_move}, None),
}


def tests():
    def waves():
        mp = pytest.MonkeyPatch()
        try:
            side.test_each_wave_has_its_own_deadline_that_its_jobs_share(mp)
        finally:
            mp.undo()

    def touch():
        with tempfile.TemporaryDirectory() as tmp:
            side.test_the_lock_holder_touches_its_lock_so_its_age_counts_from_its_last_wave(Path(tmp))

    return {
        "differs": stages.test_a_value_that_turns_non_finite_differs_and_two_equal_non_finite_values_do_not,
        "further_moves": stages.test_the_further_moves_are_larger_magnitudes_of_a_continuous_knob_the_config_accepts,
        "waves": waves,
        "touch": touch,
    }


def main() -> int:
    bad = 0
    print(f"# mutations_r1.py at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    for name, (funcs, touch) in MUTATIONS.items():
        for attr, fn in funcs.items():
            setattr(pf, attr, fn)
        if touch is not None:
            pf._CensusLock.touch = touch
        results = {}
        for tname, test in tests().items():
            try:
                test()
                results[tname] = "passed"
            except AssertionError:
                results[tname] = "FAILED"
            except Exception as exc:          # an error under a mutation also counts as caught
                results[tname] = f"error {type(exc).__name__}"
        for attr, fn in _real.items():
            setattr(pf, attr, fn)
        pf._CensusLock.touch = _real_touch
        failed = [t for t, r in results.items() if r != "passed"]
        verdict = ("all pass" if not failed else "FAILS " + ", ".join(failed)) if name == "none" else (
            "CAUGHT by " + ", ".join(failed) if failed else "NOT CAUGHT")
        if (name == "none") == bool(failed):
            bad += 1
        print(f"{name}: {verdict}  {results}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
