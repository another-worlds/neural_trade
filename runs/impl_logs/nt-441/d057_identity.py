"""NT-441 (QA points 1-3): the stored D-057 pair under the record's identity, score and chain checks.

For every supersede record of the checkout's run store (runs/scenarios/*/supersede.json): the old cell's and the
re-run's identity fields (leaderboard._SUPERSEDE_IDENTITY, which holds the comparator's fingerprint), their judged
blocks (meta.json blocks.test), the number of scores the re-run recorded, and whether the board's function applies the
record. Read-only.

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-441/d057_identity.py <checkout>
"""
from __future__ import annotations

import sys
from pathlib import Path


def main(checkout: str) -> int:
    from neural_trade.experiments import leaderboard as L
    from neural_trade.experiments.comparator import FINGERPRINT_FIELDS
    from neural_trade.experiments.store import RunStore, read_run

    root = Path(checkout).resolve() / "runs"
    store = RunStore(root)
    print(f"store {root}\nidentity {L._SUPERSEDE_IDENTITY}\ncomparator fingerprint {FINGERPRINT_FIELDS} + judged block "
          f"{L._JUDGED_BLOCK_FIELDS}\nall fingerprint fields in the identity: "
          f"{set(FINGERPRINT_FIELDS) <= set(L._SUPERSEDE_IDENTITY)}")
    bad = 0
    for path in sorted((root / "scenarios").glob(f"*/{L.SUPERSEDE_FILE}")):
        scenario = path.parent.name
        for rec in L.read_supersedes(root, scenario):
            old = L._scenario_cell(root, scenario, rec["old_run_id"])
            new_dir = L._resolve_new_run(root, rec["new_run_dir"])
            new, scores = read_run(new_dir, new_dir.parent.parent.parent)
            print(f"\n{path.relative_to(root.parent).as_posix()}: {rec['old_run_id']} -> {rec['new_run_dir']} "
                  f"({rec['decision']})")
            print("| field | old cell | re-run | equal |\n|---|---|---|---|")
            for k in L._SUPERSEDE_IDENTITY:
                print(f"| {k} | {old.get(k)!r} | {new.get(k)!r} | {'yes' if old.get(k) == new.get(k) else 'NO'} |")
            ob, nb = L._judged_block(root / old["run_dir"]), L._judged_block(new_dir)
            print(f"| judged block | {ob!r} | {nb!r} | {'yes' if ob == nb else 'NO'} |")
            print(f"re-run status {new.get('status')}, scores recorded {sum(v is not None for v in scores.values())}")
        rows = [read_run(d, root)[0] for d in store.run_dirs(scenario)]       # the run files, never the index
        try:
            applied, notes = L.apply_supersedes(rows, root)
            print(f"apply_supersedes on {len(rows)} cells of {scenario}: applied, {len(notes)} note(s); "
                  f"{len(applied)} cells after")
        except L.SupersedeError as exc:
            bad += 1
            print(f"apply_supersedes on {scenario}: REFUSED: {exc}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
