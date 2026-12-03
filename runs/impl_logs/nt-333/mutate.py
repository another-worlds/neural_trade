"""NT-333 criterion 4: show that the new tests fail on the behaviour they pin, in a scratch copy of the branch.

The copy is ``git archive <sha>`` of src, tests, configs, scripts, pyproject.toml and the calibration outputs the
tests read, extracted afresh for every mutation, so the checkout and its frozen files are never touched. Each mutation
replaces one exact text (it must occur once), then runs the named tests in the copy with PYTHONPATH on the copy's src.
The base version of a test (from the base commit) is run too where the item says the old test missed the defect.

    python mutate.py <worktree> <sha> <base sha> <scratch dir> <log>
"""
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

WT, SHA, BASE, SCRATCH, LOG = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])
PY = "C:/Users/Step/miniforge3/envs/nt/python"
PATHS = ["src", "tests", "configs", "scripts", "pyproject.toml", "runs/impl_logs/nt-327",
         "runs/experiments/monitor_v2/calibration", "runs/experiments/monitor_v2/thresholds_v2.sha256",
         "runs/scenarios/monitor_v2_noprobe"]
MON = "src/neural_trade/training/monitor.py"
TM = "tests/test_training_monitor.py"

MUTATIONS = [
    # (name, file, old text, new text, tests to run in the new file, also run the base version of the test file?)
    ("F_sliding_reference (NT-327 re-QA mutation F: the divergence reference slides with the 512-window history)",
     MON, "ref = float(np.median(self._start))", "ref = float(np.median(list(self._windows)[:warm]))",
     "test_divergence_reference_is_the_starting_level_not_a_sliding_window", True),
    ("T1_v1_sigma_explode_rounded_inward (27.32 -> 27.31, under its derived 27.3155)",
     "configs/monitor_thresholds_v1.yaml", "    threshold: 27.32\n", "    threshold: 27.31\n",
     "test_every_threshold_is_rounded_outward_from_the_value_the_calibration_derived", True),
    ("T2_v2_p_up_constant_rounded_inward (0.0008957 -> 0.0008958, over its derived 0.00089574)",
     "configs/monitor_thresholds_v2.yaml", "    threshold: 0.0008957\n", "    threshold: 0.0008958\n",
     "test_every_threshold_is_rounded_outward_from_the_value_the_calibration_derived", False),
    ("R1_v2_gap_growth_tightened (1.868 -> 1.8: one of the 18 calibration cells, 1.8678, now fires)",
     "configs/monitor_thresholds_v2.yaml", "    threshold: 1.868\n", "    threshold: 1.8\n",
     "test_v2_replayed_over_its_calibration_cells_in_this_checkout_stays_within_the_stated_rate", False),
    ("C1_cause_text_hard_coded (the cause quotes v1's +0.19 for every file, as before NT-333)",
     MON, "    if name != \"val_far_below_baseline\":\n        return info.cause\n",
     "    if name != \"val_far_below_baseline\" or True:\n        return info.cause + \" (healthy stored runs sit about +0.19 nats above it, median)\"\n",
     "test_val_far_below_baseline_cause_gives_the_files_typical_epoch_beside_its_worst_median", False),
]


def extract(sha: str, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    blob = subprocess.run(["git", "archive", "--format=tar", sha, *PATHS], cwd=WT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        tar.extractall(dest)


def run_tests(root: Path, test_file: str, k: str) -> str:
    env = dict(os.environ, PYTHONPATH=str(root / "src"), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([PY, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rA", test_file, "-k", k],
                       cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    keep = [ln for ln in r.stdout.splitlines() if ln.startswith(("PASSED", "FAILED", "ERROR", "SKIPPED"))
            or " passed" in ln or " failed" in ln]
    return f"(rc {r.returncode})\n" + "\n".join(keep)


def mutate(root: Path, rel: str, old: str, new: str, name: str) -> None:
    path = root / rel
    text = path.read_bytes().decode("utf-8")
    assert text.count(old) == 1, (name, rel, text.count(old))
    path.write_bytes(text.replace(old, new).encode("utf-8"))


out = [f"worktree head {SHA}; base {BASE}; every mutation in a fresh `git archive` copy under {SCRATCH}"]
for name, rel, old, new, k, with_base in MUTATIONS:
    root = SCRATCH / "copy"
    extract(SHA, root)
    out.append(f"\n=== {name}\n--- unmutated copy of {SHA[:8]}, the new test(s):\n{run_tests(root, TM, k)}")
    mutate(root, rel, old, new, name)
    out.append(f"--- mutated copy of {SHA[:8]}, the new test(s):\n{run_tests(root, TM, k)}")
    if with_base:
        # the old test on the old code (base: v1 is the default file there), with the same defect
        base = SCRATCH / "copy_base"
        extract(BASE, base)
        mutate(base, rel, old, new, name)
        out.append(f"--- mutated copy of the BASE {BASE[:8]}, its own version of the test:\n{run_tests(base, TM, k)}")
shutil.rmtree(SCRATCH / "copy", ignore_errors=True)
shutil.rmtree(SCRATCH / "copy_base", ignore_errors=True)
LOG.write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
