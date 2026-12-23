"""NT-382 batch: why tests/test_experiment_engine.py::test_a_real_scenario_trains_scores_and_resumes_through_the_cli
failed locally. Its last check compares the run index of two stores of the same scenario (``comparable``: every
column but the test's VOLATILE ones, and every score). This reads the two index.sqlite files the failed run left in
its pytest temp folder and lists every column and score that differs. Reads sqlite only (no TensorFlow):

    python runs/impl_logs/nt-382/compare_engine_stores.py <the test's tmp_path>
"""
from __future__ import annotations

import math
import sqlite3
import sys
from pathlib import Path

VOLATILE = {"run_id", "run_dir", "created_utc", "finished_utc", "wall_s", "sec_per_step"}   # the test's own set


def read(store: Path):
    con = sqlite3.connect(str(store / "index.sqlite"))
    con.row_factory = sqlite3.Row
    rows = {r["cell_key"]: dict(r) for r in con.execute("SELECT * FROM runs WHERE status = 'done'")}
    scores = {}
    for key, r in rows.items():
        scores[key] = {s["name"]: s["value"] for s in con.execute("SELECT name, value FROM scores WHERE run_id = ?",
                                                                    (r["run_id"],))}
    con.close()
    return rows, scores


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def main(tmp: Path) -> int:
    (ra, sa), (rb, sb) = read(tmp / "runs"), read(tmp / "runs_b")
    print(f"cells: runs {sorted(ra)}; runs_b {sorted(rb)}")
    n_cols = n_scores = 0
    for key in sorted(set(ra) & set(rb)):
        for col in sorted(set(ra[key]) | set(rb[key])):
            if col in VOLATILE:
                continue
            n_cols += 1
            if not same(ra[key].get(col), rb[key].get(col)):
                print(f"{key} column {col}: runs {ra[key].get(col)!r} | runs_b {rb[key].get(col)!r}")
        for name in sorted(set(sa[key]) | set(sb[key])):
            n_scores += 1
            if not same(sa[key].get(name), sb[key].get(name)):
                print(f"{key} score {name}: runs {sa[key].get(name)!r} | runs_b {sb[key].get(name)!r}")
    print(f"compared {n_cols} columns and {n_scores} scores over {len(set(ra) & set(rb))} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
