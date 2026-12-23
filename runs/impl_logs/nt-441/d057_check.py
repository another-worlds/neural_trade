"""NT-441 criterion 3: loss_prune_v1's ece0 comparison read from the scenario's own store, with its supersede record
(runs/scenarios/loss_prune_v1/supersede.json, NT-168), gives D-057's stored numbers.

The spec is the stored one of runs/compares/loss_prune_v1_ece0/result.json (root "runs", the scenario's own store),
rebuilt with its recorded registration. D-057's numbers are those of the hand-made store
runs/loss_prune_v1_ece0_f39_rerun (its result.json). Every field that carries a number or a verdict must be equal;
only the spec's root, its hash, the registration and the time differ. The registration sidecar goes to the scratch
folder; nothing is written into the checkout.

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-441/d057_check.py <checkout with the record> <scratch>
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

FIELDS = ("n_pairs", "n_folds", "pairs", "fold_rows", "excluded_pairs", "estimator", "alpha_used", "estimate",
          "verdict", "refusal_reason", "guard_rails", "non_inferiority")


def canon(d) -> str:
    return json.dumps(d, sort_keys=True, default=str)


def main(checkout: str, scratch: str) -> int:
    checkout, scratch = Path(checkout).resolve(), Path(scratch).resolve()
    import neural_trade.experiments.comparator as C

    os.chdir(checkout)
    stored_old = json.loads(Path("runs/compares/loss_prune_v1_ece0/result.json").read_text(encoding="utf-8"))
    d057 = json.loads(Path("runs/loss_prune_v1_ece0_f39_rerun/compares/loss_prune_v1_ece0/result.json")
                      .read_text(encoding="utf-8"))
    record = Path("runs/scenarios/loss_prune_v1/supersede.json")
    print(f"checkout {checkout}\nrecord {record}: {record.read_text(encoding='utf-8')}")

    side = scratch / "d057" / "registration.json"
    side.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path("runs/compares") / stored_old["spec"]["name"] / "registration.json", side)
    C._registration_path = lambda spec: side
    spec = C.CompareSpec.from_dict(stored_old["spec"])
    spec.registered_utc_effective = stored_old["registration"]["effective"]
    spec.registered_utc_source = stored_old["registration"]["source"]
    res = C.compare(spec)
    got = res.to_dict()
    print(f"\nspec root {spec.root!r}, hash {spec.spec_hash} (stored {stored_old['spec_hash']}), D-057's store's hash "
          f"{d057['spec_hash']}")
    ok = True
    print("\n| field | from the scenario's own store, with the record | D-057's store | equal |\n|---|---|---|---|")
    for k in FIELDS:
        eq = canon(got[k]) == canon(d057[k])
        ok &= eq
        print(f"| {k} | {json.dumps(got[k], default=str)[:90]} | {json.dumps(d057[k], default=str)[:90]} | "
              f"{'yes' if eq else 'NO'} |")
    e = got["estimate"]
    print(f"\nD-057 (DECISIONS): +0.002556 [-0.000997, +0.006109]; here {e['estimate']:+.6f} [{e['ci_lo']:+.6f}, "
          f"{e['ci_hi']:+.6f}]; verdict {got['verdict']}; non-inferiority {got['non_inferiority']['verdict']}")
    print(f"the old cell's comparison (stored, root runs, no record): {stored_old['estimate']['estimate']:+.6f} "
          f"[{stored_old['estimate']['ci_lo']:+.6f}, {stored_old['estimate']['ci_hi']:+.6f}]")
    print("\nsuperseded:", json.dumps(got["superseded"], indent=1))
    print("\n--- report.md ---\n" + res.to_markdown())
    print(f"\nall {len(FIELDS)} fields equal: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
