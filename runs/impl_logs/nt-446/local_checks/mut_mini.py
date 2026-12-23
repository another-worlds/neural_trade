"""NT-446: the mutants of runs/impl_logs/nt-446/mutation_check.py, run with the lean direct runner (mini_runner2.py,
TensorFlow blocked, no pytest) instead of pytest, because the memory gate stayed BUSY. Three worker folders, each a
copy of src/ and tests/; a mutant is killed when a test that passes on the unmutated copy fails on it.
Usage: python mut_mini.py <worktree> <scratch>   -> prints a table, writes mut_mini.json in <scratch>.
"""
from __future__ import annotations

import concurrent.futures as cf
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

wt, scratch = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("mc", wt / "runs/impl_logs/nt-446/mutation_check.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)
runner = scratch / "mini_runner2.py"

TESTS = [f"tests/test_interval_toolkit.py::{t}" for t in (
    "test_t_to_normal_z_fallback_joins_the_exact_tail_where_both_exist",
    "test_batch_means_chunks_are_cut_over_the_scored_bars_when_unscored_bars_bunch",
    "test_chunk_labels_cut_like_batch_means_and_time_chunks_follow_the_dm_rule",
    "test_jackknife_of_a_mean_equals_batch_means_and_the_t_interval_uses_k_minus_1_df",
    "test_chunk_intervals_hold_their_size_where_short_bandwidths_do_not",
    "test_the_figure_helpers_live_in_the_shared_module_and_the_figures_import_them_from_there",
    "test_moved_helpers_unit",
    "test_reliability_table_and_the_direction_rows_call_one_function_with_identical_half_widths",
    "test_pit_band_is_per_bin_and_wider_at_the_edges_on_overlapping_heavy_tailed_data",
    "test_reliability_bins_never_go_below_the_binomial_band_and_cluster_by_max_80_2h",
    "test_the_rank_correlation_difference_is_the_hand_jackknife")]
TESTS += [f"tests/test_nt446_report.py::{t}" for t in (
    "test_ranked_metrics_use_the_delete_a_chunk_jackknife_recomputed_independently",
    "test_a_new_report_names_the_chunk_rule_and_a_stored_old_one_keeps_its_bootstrap",
    "test_a_cell_no_test_could_resolve_does_not_read_like_an_established_win",
    "test_ece_gets_no_jackknife_z_and_its_cells_read_not_resolved")]
TESTS += ["tests/test_viz_variance.py::test_pit_band_is_drawn_as_edges_and_its_key_matches",
          "tests/test_viz_variance.py::test_subtitle_names_the_interval_methods_and_that_their_size_is_not_held",
          "tests/test_viz_tables.py::test_baseline_table_shows_values_margins_and_noise",
          "tests/test_viz_misc.py::test_reliability_bands_account_for_overlapping_outcomes",
          "tests/test_eval_metrics.py::test_ranked_metrics_get_a_paired_bootstrap_noise_flag"]
for f in ("tests/test_viz_delta.py", "tests/test_statistics_module.py"):
    src = (wt / f).read_text(encoding="utf-8")
    for m in re.finditer(r"(?m)^(@pytest\.mark\.parametrize[^\n]*\n(?:@[^\n]*\n)*)?def (test_\w+)\(", src):
        if not m.group(1):
            TESTS.append(f"{f}::{m.group(2)}")


def _root(i):
    root = scratch / f"mut_root_{i}"
    if not root.exists():
        shutil.copytree(wt / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(wt / "tests", root / "tests", ignore=shutil.ignore_patterns("__pycache__", "data", "*.csv"))
    return root


def _run(root):
    env = dict(os.environ, PYTHONPATH=str(root / "src"), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, str(runner), str(root), *TESTS], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, timeout=900, cwd=str(wt))
    res = {}
    for line in r.stdout.splitlines():
        if line.startswith(("PASS ", "FAIL ")):
            res[line.split()[1]] = line.split()[0]
    return res, r.stdout.splitlines()[-1:] + [r.stderr[-400:]] if not res else []


def worker(i, jobs):
    root = _root(i)
    out = []
    for name, path, old, new in jobs:
        f = root / path
        orig = f.read_bytes()
        s = orig.decode("utf-8")
        if s.count(old) != 1:
            out.append({"mutant": name, "error": f"pattern found {s.count(old)} times"})
            continue
        f.write_bytes(s.replace(old, new).encode("utf-8"))
        t0 = time.time()
        try:
            res, err = _run(root)
        finally:
            f.write_bytes(orig)
        out.append({"mutant": name, "res": res, "err": err, "sec": round(time.time() - t0, 1)})
        print(f"done {name} in {time.time() - t0:.0f}s", flush=True)
    return out


base_res, base_err = _run(_root(0))
print(f"baseline: {sum(v == 'PASS' for v in base_res.values())} pass, "
      f"{sum(v == 'FAIL' for v in base_res.values())} fail {base_err}", flush=True)
passing = {t for t, v in base_res.items() if v == "PASS"}
chunks = [mc.MUTANTS[i::3] for i in range(3)]
with cf.ThreadPoolExecutor(3) as ex:
    rows = [r for part in ex.map(worker, range(3), chunks) for r in part]
table = []
for r in rows:
    if "error" in r:
        table.append((r["mutant"], "PATTERN ERROR", r["error"]))
        continue
    killers = sorted(t for t in passing if r["res"].get(t) == "FAIL")
    table.append((r["mutant"], "killed" if killers else "SURVIVED", killers))
for name, verdict, killers in table:
    print(f"{verdict:9s} {name}: {killers if isinstance(killers, str) else [k.split('::')[1] for k in killers]}")
print(f"killed {sum(v == 'killed' for _, v, _ in table)} of {len(table)}; baseline passing tests {len(passing)}")
(scratch / "mut_mini.json").write_text(json.dumps({"tests": TESTS, "baseline": base_res, "table": table}, indent=1),
                                       encoding="utf-8")
