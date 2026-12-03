"""NT-367 criterion 3: rescore stored scenarios with the code on PYTHONPATH and dump every number.

    PYTHONPATH=<src> python rescore_sample.py OUT_DIR

Run from the main checkout (D:/Разобрать/nt/neural_trade), where the runs and the data files are, once with the
base commit's src (e5dc2db5) and once with nt-367's. The rescore writes its outputs into OUT_DIR (``_new_dir`` is
redirected there), never into runs/. ``summary.json`` holds every cells.csv row and leaderboard row per scenario
and the wall time; with nt-367's code each cell's two blocks are rebuilt and checked before scoring.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import neural_trade  # noqa: F401  (CUDA DLLs, before tensorflow)

SCENARIOS = [("configs/scenarios/funnel_night_v1_screen.yaml", "configs/strategy_studies/example.yaml"),
             ("configs/scenarios/acc_recheck_h1.yaml", "configs/strategy_studies/example.yaml"),
             ("configs/scenarios/funnel_night_v1_confirm.yaml", "configs/strategy_studies/example.yaml")]


def main(out: str) -> None:
    from neural_trade.experiments import rescore as R
    from neural_trade.experiments.scenario import Scenario

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def new_dir(parent, name):
        d = out_dir / Path(parent).parent.name / name.rsplit("-", 1)[0]
        d.mkdir(parents=True, exist_ok=False)
        return d

    R._new_dir = new_dir
    summary = {"new_code": hasattr(R, "rebuilt_blocks"), "scenarios": {}}
    for spec, study in SCENARIOS:
        sc = Scenario.from_yaml(spec)
        st = R.StrategyStudy.from_yaml(study)
        t = time.perf_counter()
        rep = R.rescore(sc, st, "runs")
        secs = time.perf_counter() - t
        with open(rep.out_dir / "cells.csv", encoding="utf-8", newline="") as fh:
            cells = list(csv.DictReader(fh))
        with open(rep.out_dir / "leaderboard.csv", encoding="utf-8", newline="") as fh:
            board = list(csv.DictReader(fh))
        summary["scenarios"][sc.name] = {"n_cells": len(rep.cells), "n_rows": len(cells), "wall_s": round(secs, 2),
                                         "cells": cells, "leaderboard": board}
        print(sc.name, "cells", len(rep.cells), "rows", len(cells), "wall %.1f s" % secs)  # noqa: T201
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
