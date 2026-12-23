"""NT-441 finding: a supersede record raises a false error when the board is built on a SUBSET of a scenario's rows.

The sweep scores each trial with ``build_leaderboard(<that trial's rows>, store_root=...)`` (sweep.dev_net_sharpe, and
the re-run board on the top variants' rows). NT-168's ``apply_supersedes`` refuses a record whose old cell is not among
the rows it is given, so a record on a cell of one configuration makes every OTHER configuration's board raise. No
sweep scenario has a record today: the defect is latent. CPU, no TensorFlow, hand-written run directories in a
temporary folder (nothing is written into the checkout).

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-441/subset_check.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from neural_trade.experiments.leaderboard import SupersedeError, build_leaderboard
from neural_trade.experiments.store import RunStore, read_run


def write_run(root: Path, configuration: str, fold: int, value: float, run_id: str) -> Path:
    d = root / "scenarios" / "S" / run_id
    d.mkdir(parents=True)
    meta = {"run_id": run_id, "seed": 0, "created_utc": "20260101T000000Z",
            "engine": {"scenario": "S", "cell_key": run_id, "configuration": configuration, "variant": configuration,
                       "params": {}, "fold": fold, "fold_id": fold, "role": "dev", "seed": 0, "commit": "x",
                       "config_hash": f"cfg-{configuration}", "settings_hash": "s", "spec_hash": "p"},
            "dataset": {"sha256": "ds", "path": "bars.csv"}, "setup": {"bar_minutes": 1.0}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    result = {"status": "done", "scores": {"backtest/sharpe_net": value}, "finished_utc": "20260101T000000Z"}
    (d / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return d


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "runs"
        for conf in ("a", "b"):
            for fold in (-1, -2):
                write_run(root, conf, fold, 1.0, f"{conf}-f{fold}")
        rerun = write_run(Path(tmp) / "other", "a", -1, 2.0, "a-f-1-rerun")
        record = {"schema_version": 1, "supersedes": [{"old_run_id": "a-f-1", "new_run_dir": rerun.as_posix(),
                                                       "reason": "check", "decision": "check"}]}
        (root / "scenarios" / "S" / "supersede.json").write_text(json.dumps(record), encoding="utf-8")
        rows = [read_run(d, root)[0] for d in RunStore(root).run_dirs("S")]
        whole = build_leaderboard(rows, store_root=root)
        print("the whole scenario's board:", [(r.configuration, r.dev.values.get("sharpe_net")) for r in whole])
        b_only = [r for r in rows if r["configuration"] == "b"]
        try:
            board = build_leaderboard(b_only, store_root=root)
            print("configuration b alone (a sweep trial's rows):", [(r.configuration, r.dev.values.get("sharpe_net"))
                                                                    for r in board])
            return 0
        except SupersedeError as exc:
            print("configuration b alone (a sweep trial's rows) raises SupersedeError:", exc)
            return 1


if __name__ == "__main__":
    sys.exit(main())
