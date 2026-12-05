"""NT-404 point 3: a mutation check of the v3 rule's boundary tests (run from the worktree root, CPU, no TensorFlow).

Each mutation replaces ``training.preflight._v3_comparison`` with a variant whose boundary handling is wrong, runs
``tests/test_preflight_lr_band.py::test_the_v3_rule_on_each_side_of_each_group`` against it in this process, and
prints which planted distances the tests catch. The real code is never edited.
"""
import math
import sys

import pytest

from neural_trade.training import preflight as pf

real = pf._v3_comparison


def variant(tol, op):
    def comparison(group, field_name, side, value, block, n, margin, spd):
        comp = real(group, field_name, side, value, block, n, margin, spd)
        if comp["steps"] is not None:
            comp["fires"] = op(comp["steps"], margin + tol)
        return comp
    return comparison


MUTATIONS = {
    "tolerance 0.05 (hides a real 1.5 + 1e-6, 1.51)": variant(0.05, lambda a, b: a > b),
    "tolerance 0, '>=' (fires at exactly the margin)": variant(0.0, lambda a, b: a >= b),
    "tolerance 0, '>' (fires 1e-10 beyond the margin)": variant(0.0, lambda a, b: a > b),
    "a margin of 1 step, v2's resolution (fires at 1.5)": variant(-0.5, lambda a, b: a > b),
    "a margin of 0.9 steps (one grid step fires)": variant(-0.6, lambda a, b: a > b),
}


class Patch:
    def __init__(self, fn):
        self.fn = fn

    def pytest_configure(self, config):
        pf._v3_comparison = self.fn

    def pytest_unconfigure(self, config):
        pf._v3_comparison = real


if __name__ == "__main__":
    status = 0
    for name, fn in MUTATIONS.items():
        print(f"== mutation: {name}", flush=True)
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "--tb=no", "-rf", "-W", "ignore::DeprecationWarning",
                          "tests/test_preflight_lr_band.py::test_the_v3_rule_on_each_side_of_each_group"],
                         plugins=[Patch(fn)])
        print(f"== {name}: pytest exit {int(rc)} ({'caught' if int(rc) == 1 else 'NOT CAUGHT'})", flush=True)
        status |= int(rc) != 1
    print("== unmutated:", flush=True)
    rc = pytest.main(["-q", "-p", "no:cacheprovider", "--tb=no", "-W", "ignore::DeprecationWarning",
                      "tests/test_preflight_lr_band.py::test_the_v3_rule_on_each_side_of_each_group"])
    print(f"== unmutated: pytest exit {int(rc)}", flush=True)
    sys.exit(status or int(rc))
