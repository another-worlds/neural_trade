"""NT-346, NT-379, NT-317: each new test fails on its item's mutant.

For each mutant: copy the worktree's src/ to the scratch folder, apply one text replacement (asserted to match once),
run the test against the copy (pytest's ini pythonpath overridden, so the copy is imported, not the worktree's src),
and report whether it failed. Run from the worktree root:

    python runs/impl_logs/nt-376/mutants.py [name ...]
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRATCH = Path(os.environ.get("NT_MUTANT_DIR",
                              "D:/\u0420\u0430\u0437\u043e\u0431\u0440\u0430\u0442\u044c/nt/nt_scratch_1223/nt-376/mutants"))
PY = sys.executable

ROW_IN_TAPE = """                terms = self._probe_term_values(c)
                targets = self._as_entered_total(
                    tf.stack([tf.cast(c.total, tf.float32)] + [tf.cast(terms[k], tf.float32) for k in names]),
                    target_no_own_guard)
            grads = tape.gradient("""
ROW_OUT_OF_TAPE = """                terms = self._probe_term_values(c)
            targets = self._as_entered_total(
                tf.stack([tf.cast(c.total, tf.float32)] + [tf.cast(terms[k], tf.float32) for k in names]),
                target_no_own_guard)
            grads = tape.gradient("""

MUTANTS = {
    # NT-346: the per-term losses stacked outside the GradientTape, so the probe sees no gradient
    "stack_outside_tape": ("neural_trade/training/custom_model.py", ROW_IN_TAPE, ROW_OUT_OF_TAPE,
                           "tests/test_probe_values_nt340.py"),
    # NT-379: QA's mutant of NT-355, the crps_loss tally dropped (the guard stays, uncounted)
    "crps_tally_dropped": ("neural_trade/losses/functions.py",
                           'total_crps = _finite_or_zero(model, total_crps, "crps_loss")',
                           "total_crps = tf.where(tf.math.is_finite(total_crps), total_crps, tf.zeros_like(total_crps))",
                           "tests/test_mask_counts_nt379.py"),
    # NT-317: NT-305 QA's mutant, the screen's statistics measured on the trial's validation windows
    "screen_fits_on_val": ("neural_trade/experiments/screen.py",
                           "fit_trunk_input_norm(base_model, prepared.X_train)",
                           'fit_trunk_input_norm(base_model, prepared.val_block["X"])',
                           "tests/test_trunk_input_norm.py::test_screen_statistics_never_read_validation_calibration_or_test_bars"),
}


def run(name):
    rel, old, new, test = MUTANTS[name]
    dst = SCRATCH / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ROOT / "src", dst / "src", ignore=shutil.ignore_patterns("__pycache__"))
    path = dst / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (name, text.count(old))
    path.write_text(text.replace(old, new), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(dst / "src"), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    cmd = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", "-o",
           f"pythonpath={(dst / 'src').as_posix()} {ROOT.as_posix()}", test]
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = [ln for ln in out.stdout.splitlines() if ln.startswith(("E ", "FAILED", "PASSED")) or " passed" in ln
            or " failed" in ln][-6:]
    print(f"=== {name}: {rel} mutated; test {test}")
    print("\n".join(tail))
    print(f"VERDICT {name}: {'CAUGHT (test failed)' if out.returncode != 0 else 'SURVIVED (test passed)'}")
    shutil.rmtree(dst, ignore_errors=True)
    return out.returncode != 0


if __name__ == "__main__":
    print(subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    names = sys.argv[1:] or list(MUTANTS)
    results = [run(n) for n in names]
    sys.exit(0 if all(results) else 1)
