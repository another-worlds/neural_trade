"""NT-168/171/364: dump the leaderboard of every scenario of a run store (text and full-precision numbers), so the
boards before and after a change can be diffed. Reads the store's run directories; writes only a scratch index.

    PYTHONPATH=<checkout>/src python dump_boards.py --store <runs> --specs-dir <configs/scenarios> \
        --index <scratch>/index.sqlite --out <scratch>/boards_<label>.json

Run from the checkout that owns ``--specs-dir`` (a scenario spec's base_config is relative to it).
"""
import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--specs-dir", required=True)
    ap.add_argument("--index", required=True, help="a scratch index path (the store's index is copied there first)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenario", action="append", help="only these scenarios (default: every one)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    import neural_trade  # noqa: F401  (the package this run imports; its path is recorded)
    from neural_trade.experiments import leaderboard as lb
    from neural_trade.experiments.store import ENGINE_SUBTREE, RunStore

    src = Path(neural_trade.__file__).resolve().parents[1]
    try:
        sha = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        sha = "?"
    store_root = Path(args.store)
    index = Path(args.index)
    index.parent.mkdir(parents=True, exist_ok=True)
    if (store_root / "index.sqlite").is_file():
        shutil.copyfile(store_root / "index.sqlite", index)
    store = RunStore(store_root, index)
    base = store_root / ENGINE_SUBTREE
    names = args.scenario or sorted(p.name for p in base.iterdir() if p.is_dir())
    out = {"package": str(src), "git_head": sha, "boards": {}}
    for name in names:
        spec, where = lb.find_scenario_spec(name, args.specs_dir, store.scenario_dir(name) / "specs")
        rails, source = lb.scenario_guard_rails(spec)
        if spec is not None:
            source = f"{where}: {source}"
        _, backtest, folds = lb.spec_parts(spec)
        try:
            board = lb.build_leaderboard(store.sync(name), guard_rails=rails, store_root=store.root,
                                         board_cost=lb.scenario_cost_profile(backtest), spec_folds=folds)
        except Exception as exc:  # recorded, so a refusal shows in the diff
            out["boards"][name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        rows = []
        for r in board:
            rows.append({"configuration": r.configuration, "rank": r.rank, "winner": r.is_winner,
                         "disqualified": r.disqualified, "status": r.status,
                         "dev": {k: v for k, v in r.dev.values.items()},
                         "dev_spread": dict(r.dev.spread), "dev_folds": list(r.dev.folds), "dev_rows": r.dev.n_rows,
                         "test": {k: v for k, v in r.test.values.items()}, "test_rows": r.test.n_rows,
                         "cost_text": r.cost_text, "cost_comparable": r.cost_comparable,
                         "alarms_text": r.alarms_text,
                         "guard_rails": [[g.name, g.passed, g.detail] for g in r.guard_rails]})
        out["boards"][name] = {"spec": where, "markdown": lb.leaderboard_markdown(board, guard_rails=rails,
                                                                                    guard_rail_source=source),
                               "rows": rows}
    Path(args.out).write_text(json.dumps(out, indent=1, default=repr, sort_keys=True), encoding="utf-8")
    print(f"{len(names)} boards from {src} (HEAD {sha}) -> {args.out}")  # noqa: T201 - script output
    return 0


if __name__ == "__main__":
    sys.exit(main())
