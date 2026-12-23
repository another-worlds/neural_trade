"""NT-446: mutation checks of the new rule. Each mutant breaks one piece of the chunk rule or of the report's names; the
tests of the item must fail on every one. Works on a copy of src/ and the item's test files in a scratch folder (the
worktree is never edited), numpy only (no_tf_plugin), one pytest process at a time with -n 2.

Run: python mutation_check.py <worktree> <scratch_dir>   ->  prints a table, writes mutation_check.json beside it.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

STATS = "src/neural_trade/metrics/statistics.py"
REPORT = "src/neural_trade/evaluation/report.py"
TABLES = "src/neural_trade/visualization/analytics_tables.py"
TESTS = ["tests/test_interval_toolkit.py", "tests/test_nt446_report.py", "tests/test_viz_variance.py",
         "tests/test_viz_direction.py", "tests/test_viz_delta.py", "tests/test_viz_tables.py", "tests/test_viz_misc.py",
         "tests/test_statistics_module.py", "tests/test_eval_metrics.py", "tests/test_notebook_ui.py"]
AV = "src/neural_trade/visualization/analytics_variance.py"
AD = "src/neural_trade/visualization/analytics_delta.py"
CP = "src/neural_trade/visualization/calibration_plots.py"
MUTANTS = [
    ("jackknife factor (K-1)/K dropped", STATS, "return math.sqrt((k - 1.0) / k * float(", "return math.sqrt(1.0 / k * float("),
    ("one chunk allowed (no 'not resolved')", STATS, "return chunk_labels(n, k) if k >= 2 else None",
     "return chunk_labels(n, max(k, 2))"),
    ("t critical value -> normal 1.96", STATS, "return float(student_t.ppf(1.0 - alpha / 2.0, df))", "return Z95"),
    ("jackknife interval on a normal reference", STATS, "    half = t_critical(df, alpha) * se\n",
     "    half = Z95 * se\n"),
    ("jackknife weights keep only chunk k", STATS, "return (lab[None, :] != np.arange(k)[:, None]).astype(float)",
     "return (lab[None, :] == np.arange(k)[:, None]).astype(float)"),
    ("boot z on a normal reference (t not mapped)", REPORT, "z = t_to_normal_z(margin / se, df) if se > 0 else None",
     "z = margin / se if se > 0 else None"),
    ("report chunks of 80 bars", REPORT, "chunk = time_chunks(len(frame), int(max(frame.horizon_steps)))",
     "chunk = time_chunks(len(frame), 1, chunks=10_000, min_chunk=80)"),
    ("'not resolved' dropped from the markdown", REPORT, "untested=NOT_RESOLVED_CELL if tests else \"\")",
     "untested=\"\")"),
    ("new report named 'boot z'", REPORT, "return \"chunk z\" if key == \"boot_z\" and \"boot_chunks\" in (meta or {}) else label",
     "return label"),
    ("'not resolved' dropped from the baseline table", TABLES, "verdict += \" (not resolved: no noise test)\"",
     "verdict += \"\""),
    ("ECE tested by the jackknife again", REPORT, "and metric not in JACKKNIFE_UNTESTED:", ":"),
    ("reliability clusters of one bar", STATS,
     "blk = max(1, int(block)) if block is not None else max(RELIABILITY_BLOCK, 2 * int(steps))", "blk = 1"),
    ("reliability clusters ignore the horizon (80 bars always)", STATS,
     "blk = max(1, int(block)) if block is not None else max(RELIABILITY_BLOCK, 2 * int(steps))",
     "blk = max(1, int(block)) if block is not None else RELIABILITY_BLOCK"),
    ("reliability band below the binomial one (floor dropped)", STATS,
     "se = max(float(np.sqrt(np.sum(sums * sums))) / n, math.sqrt(m * (1 - m) / n))",
     "se = float(np.sqrt(np.sum(sums * sums))) / n"),
    ("calibration explorer back on its HAC band", CP, "return reliability_bins(labels, probs, n_bins=n_bins, steps=max(int(lag), 1), "
     "independent=not lag)[:, :5]", "return _binned_rate(probs, labels, n_bins, lag)"),
    ("PIT band halved", AV, "hw.append(1.96 * np.sqrt(w * (1 - w) * f / n) / w)",
     "hw.append(1.96 * np.sqrt(w * (1 - w) * f / n) / w / 2)"),
    ("PIT band one width for every bin (the mean factor)", AV, "    return np.array(hw, float), np.array(fac, float)\n",
     "    return np.full(len(hw), float(np.mean(hw))), np.array(fac, float)\n"),
    ("skill interval without the overlap lag", STATS, "    lag = 2 * int(steps) if steps > 1 else 0\n    return float(Z95",
     "    lag = 0\n    return float(Z95"),
    ("decile bars on independent samples", AD, "t = binned_means(d, y, ctx[\"n_bins\"], steps=q[\"steps\"])",
     "t = binned_means(d, y, ctx[\"n_bins\"], steps=1)"),
]


DESELECT = []


def run_tests(root, env, log, *, first=False):
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no_tf_plugin", "-n", "2",
           "-m", "not slow", *([] if first else ["-x"]), *[t for t in TESTS if (root / t).exists()],
           *[f"--deselect={d}" for d in DESELECT]]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().splitlines()
    tail = out[-3:]
    if first:          # the unmutated code: its failures are the TensorFlow tests (blocked here); deselect them
        DESELECT.extend(ln.split()[1] for ln in out if ln.startswith("FAILED ") and len(ln.split()) > 1)
    log.write(f"$ {' '.join(cmd[3:])}\nexit {r.returncode} in {time.time() - t0:.0f} s\n" + "\n".join(tail) + "\n\n")
    return r.returncode, tail


def main(worktree, scratch):
    worktree, scratch = Path(worktree), Path(scratch)
    root = scratch / "mut"
    if root.exists():
        shutil.rmtree(root)                                   # only this script's own copy
    shutil.copytree(worktree / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "tests").mkdir(parents=True)
    for t in TESTS + ["tests/conftest.py", "tests/__init__.py"]:
        if (worktree / t).exists():
            shutil.copy2(worktree / t, root / t)
    for f in ("pyproject.toml",):
        shutil.copy2(worktree / f, root / f)
    plugin = worktree / "runs/impl_logs/nt-127"
    env = dict(os.environ, PYTHONPATH=f"{root / 'src'};{plugin}", CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    here = Path(__file__).resolve().parent
    rows = []
    with open(here / "mutation_check.log", "w", encoding="utf-8") as log:
        code, tail = run_tests(root, env, log, first=True)
        rows.append({"mutant": "none (the code as committed)", "exit": code, "killed": None, "tail": tail,
                     "deselected (need TensorFlow)": list(DESELECT)})
        for name, rel, old, new in MUTANTS:
            path = root / rel
            text = path.read_text(encoding="utf-8")
            if text.count(old) != 1:
                rows.append({"mutant": name, "exit": None, "killed": None, "tail": [f"pattern found {text.count(old)}x"]})
                continue
            path.write_text(text.replace(old, new), encoding="utf-8")
            try:
                log.write(f"== {name}\n")
                code, tail = run_tests(root, env, log)
            finally:
                path.write_text(text, encoding="utf-8")
            rows.append({"mutant": name, "exit": code, "killed": code != 0, "tail": tail})
            print(f"{name}: {'killed' if code else 'SURVIVED'}", flush=True)
    (here / "mutation_check.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    killed = sum(1 for r in rows if r["killed"])
    print(f"{killed} of {len(MUTANTS)} mutants killed; the unmutated code exits {rows[0]['exit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
