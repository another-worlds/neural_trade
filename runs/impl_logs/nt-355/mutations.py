"""NT-355: the tests must fail when the vector bookkeeping changes a number (mutation check).

    python mutations.py <scratch dir>

Each mutant is a copy of this checkout's src/ with ONE edit to the NT-355 code. The checkout's tests run against it
(``pytest -o pythonpath=<mutant>/src``, which replaces pyproject's ``pythonpath = ["src"]``; the path is passed in POSIX
form because pytest splits a "paths" value with shlex, which eats Windows backslashes). For each mutant the training
comparison and the unit test that covers the mutated code run; a mutant is caught by a test only when that test fails
on a compared number ("logged values differ", "... differs", or an assertion on the compared values), never on an
import or setup error. The unmutated copy must pass every test. Prints one line per (mutant, test).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CM = "neural_trade/training/custom_model.py"
FILE = "tests/test_step_bookkeeping.py"
TRAIN = FILE + "::test_vector_bookkeeping_logs_what_the_base_scalars_logged_bit_for_bit"
UNIT = FILE + "::test_a_group_update_is_the_scalar_accumulators_update_bit_for_bit"
BATCH = FILE + "::test_a_batch_adds_every_tally_of_a_call_once_and_a_nested_graph_counts_at_once"

MUTANTS = {
    "none (unmutated copy)": (None, None, [TRAIN + "[masks-on]", TRAIN + "[strict]", UNIT + "[mean]", BATCH]),
    "M1 global norm sums its terms in reverse order": (
        "half_squared_norm = tf.reduce_sum(tf.stack(half_squares))",
        "half_squared_norm = tf.reduce_sum(tf.stack(half_squares[::-1]))", [TRAIN + "[masks-on]"]),
    "M2 contrib mean multiplies by the reciprocal of the count": (
        "vals = state[0] / tf.maximum(state[1], 1.0) if self.kind == \"mean\" else state",
        "vals = state[0] * (1.0 / tf.maximum(state[1], 1.0)) if self.kind == \"mean\" else state",
        [TRAIN + "[masks-on]", UNIT + "[mean]"]),
    "M3 a key tallied at several sites counts once per call": (
        "per_slot[i] = f if i not in per_slot else per_slot[i] + f",
        "per_slot[i] = f if i not in per_slot else tf.maximum(per_slot[i], f)", [TRAIN + "[masks-on]", BATCH]),
    "M4 group norms not zeroed on a non-finite step": (
        "nn_pre_norm = (tf.where(step_finite, _global_norm_of(nn_hsq), zero) if nn_gvs",
        "nn_pre_norm = (_global_norm_of(nn_hsq) if nn_gvs", [TRAIN + "[strict]"]),
}
#: Failure text of a comparison (as opposed to an import or setup error).
ON_NUMBERS = ("logged values differ", "differs", "assert got ==", "assert np.asarray(", "AssertionError: ('k")


def main(scratch: str) -> int:
    scratch = Path(scratch)
    py = sys.executable
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    env.pop("PYTHONPATH", None)
    bad = 0
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"git HEAD: {head}")
    for name, (old, new, tests) in MUTANTS.items():
        dst = scratch / ("mutant_" + name.split()[0])
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(REPO / "src", dst / "src", ignore=shutil.ignore_patterns("__pycache__"))
        if old is not None:
            path = dst / "src" / CM
            text = path.read_text(encoding="utf-8")
            assert text.count(old) == 1, f"{name}: the edit's anchor must occur once"
            path.write_text(text.replace(old, new), encoding="utf-8")
        src = (dst / "src").as_posix()
        where = subprocess.run([py, "-c", "import neural_trade; print(neural_trade.__file__)"], cwd=REPO,
                               env=dict(env, PYTHONPATH=src), capture_output=True, text=True).stdout.strip()
        print(f"== {name}: neural_trade from {where}")
        caught = []
        for test in tests:
            cmd = [py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", f"pythonpath={src}", test]
            r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
            passed = r.returncode == 0
            import_error = any("ModuleNotFoundError" in ln or "ImportError" in ln
                               for ln in r.stdout.splitlines() if ln.startswith("E "))
            on_numbers = not passed and not import_error and any(s in r.stdout for s in ON_NUMBERS)
            short = test.split("::")[1]
            if old is None:
                ok = passed
                verdict = "passed" if passed else "FAILED"
            else:
                ok = True  # judged per mutant below
                verdict = "failed on the numbers" if on_numbers else ("passed" if passed else "failed, NOT on numbers")
                if on_numbers:
                    caught.append(short)
            bad += not ok
            print(f"   {'OK ' if ok else 'BAD'} {short}: {verdict}")
            for ln in [ln for ln in r.stdout.splitlines() if ln.startswith("E ")][:3]:
                print("        " + ln[:200])
        if old is not None:
            if caught:
                print(f"   caught by: {', '.join(caught)}")
            else:
                bad += 1
                print("   BAD: no test caught this mutant")
    print(f"mutation check: {'every mutant caught, the unmutated copy passes' if not bad else f'{bad} unexpected'}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
