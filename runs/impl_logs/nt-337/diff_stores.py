"""NT-337 criterion 4: where two stores of the engine test differ (a failed run's tmp folder).

usage: diff_stores.py BASETEMP_DIR
Finds the test's two run stores under BASETEMP_DIR (`runs` and `runs_b`), and for each cell prints the index fields
and scores that differ (the test's comparison, ids and clocks left out) and, per epoch, the metrics.jsonl keys that
differ, so the first divergence (a training loss, a validation metric, or only something computed after training)
is visible.
"""
import json
import sys
from pathlib import Path

VOLATILE = {"run_id", "run_dir", "created_utc", "finished_utc", "wall_s", "sec_per_step"}
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from neural_trade.experiments.store import RunStore  # noqa: E402
from neural_trade.telemetry.epoch_logger import read_metrics  # noqa: E402

root = Path(sys.argv[1])
stores = {}
for name in ("runs", "runs_b"):
    hits = [p for p in root.rglob(name) if (p / "index.sqlite").exists()]
    if hits:
        stores[name] = hits[0]
if len(stores) != 2:
    sys.exit(f"stores not found under {root}: {stores}")


def load(path):
    idx = RunStore(path).index
    rows = idx.rows(status="done")
    return ({r["cell_key"]: {k: v for k, v in r.items() if k not in VOLATILE} for r in rows},
            {r["cell_key"]: idx.scores(r["run_id"]) for r in rows},
            {r["cell_key"]: read_metrics(path / r["run_dir"] / "metrics.jsonl") for r in rows})


a, b = load(stores["runs"]), load(stores["runs_b"])
for cell in sorted(a[0]):
    rd = {k: (a[0][cell].get(k), b[0].get(cell, {}).get(k)) for k in a[0][cell]
          if a[0][cell].get(k) != b[0].get(cell, {}).get(k)}
    sd = {k: (a[1][cell].get(k), b[1].get(cell, {}).get(k)) for k in a[1][cell]
          if a[1][cell].get(k) != b[1].get(cell, {}).get(k)}
    print(f"== {cell}: {len(rd)} index fields and {len(sd)} of {len(a[1][cell])} scores differ")
    for k, v in list(rd.items())[:10]:
        print(f"   row {k}: {v[0]!r} != {v[1]!r}")
    for k, v in list(sd.items())[:6]:
        print(f"   score {k}: {v[0]!r} != {v[1]!r}")
    for e, (ra, rb) in enumerate(zip(a[2][cell], b[2].get(cell, []))):
        md = {k: (ra.get(k), rb.get(k)) for k in ra if ra.get(k) != rb.get(k)
              and not any(t in k for t in ("time", "sec", "run_id"))}
        print(f"   epoch {e}: {len(md)} of {len(ra)} metrics keys differ" + (":" if md else ""))
        for k, v in list(md.items())[:10]:
            print(f"      {k}: {v[0]!r} != {v[1]!r}")
