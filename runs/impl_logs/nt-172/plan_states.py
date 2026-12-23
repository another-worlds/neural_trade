"""NT-172 (3) and NT-442 (3): every stored scenario's resume plan (cell -> state and the runs counted), so the plan
before a change can be compared with the plan after it.

For every ``configs/scenarios/*.yaml`` whose scenario has run directories in ``--store``, ``Runner.plan()`` is
called with the run store read only: the index it syncs is a scratch file (``--index``), never the store's own
``index.sqlite``, and nothing is trained or written into a run directory. Needs the scenarios' data files (run it
from the main checkout, so that relative ``CSV_PATH`` values resolve there). No TensorFlow is loaded.

Writes ``plan_<tag>.json``: {scenario: {cell key: {"state", "runs", "stale"}}} plus the errors.

    NT_BLOCK_TF=1 PYTHONPATH=<checkout>/src python plan_states.py --store runs --index <scratch>/i.sqlite \
        --out <dir> --tag before
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import yaml

from neural_trade.experiments import scenario as scn
from neural_trade.experiments.runner import Runner
from neural_trade.experiments.store import RunStore


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--repo", default=str(Path(scn.__file__).resolve().parents[3]))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="now")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    store = RunStore(a.store, a.index)
    out, errors = {}, {}
    t0 = time.time()
    for yml in sorted((Path(a.repo) / "configs" / "scenarios").glob("*.yaml")):
        name = (yaml.safe_load(yml.read_text(encoding="utf-8")) or {}).get("name")
        if not name or not store.scenario_dir(name).is_dir() or (a.only and name not in a.only):
            continue
        t1 = time.time()
        try:
            planned = Runner.from_spec(yml, store, check_components=False).plan()
        except Exception as exc:          # noqa: BLE001 - a record
            errors[name] = f"{type(exc).__name__}: {str(exc)[:300]}"
            print(f"{name}: ERROR {errors[name][:120]}", file=sys.stderr)
            continue
        out[name] = {pc.key: {"state": pc.state, "runs": list(pc.runs),
                              "stale": [dict(s) for s in getattr(pc, "stale", [])]} for pc in planned}
        n_done = sum(v["state"] == "done" for v in out[name].values())
        print(f"{name}: {len(planned)} cells, {n_done} done ({time.time() - t1:.1f} s)", file=sys.stderr)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"plan_{a.tag}.json").write_text(json.dumps({"plans": out, "errors": errors}, indent=1,
                                                               default=str), encoding="utf-8")
    print(f"[{a.tag}] {len(out)} scenarios planned, {len(errors)} errors, {time.time() - t0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
