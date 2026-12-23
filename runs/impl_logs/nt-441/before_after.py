"""NT-441 / NT-437: the paired comparator before (e2a37c5f, the base of nt-441) and after this branch, on every
stored comparison of a checkout.

For each stored result (``runs/compares/*/result.json`` and ``runs/<store>/compares/*/result.json``) the spec is
rebuilt from the result's own "spec" and "registration", and both comparators run on the same run files from the
checkout given (the working directory is that checkout, so a spec's relative ``root`` is its store). The
registration sidecar is redirected to a copy in the scratch folder, so nothing is written into the checkout, and
``generated_utc`` is set to the stored one.

Columns:
- ``same bytes``: the new ``result.json`` text (``json.dumps(..., indent=2, default=str)``, as ``neural-trade compare
  --out`` writes it) without the three new keys equals the old text byte for byte;
- ``md added only``: the new ``report.md`` is the old one with lines added and none changed or removed;
- ``stored``: the old comparator's recomputed result equals the stored file (as JSON);
- then the new fields: supersede records applied, the break-even correlations, the share of training bars.

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-441/before_after.py <checkout> <scratch> <base comparator.py>
"""
from __future__ import annotations

import difflib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

NEW_KEYS = ("superseded", "break_even_correlation", "folds_share")


def load_base(path: Path):
    spec = importlib.util.spec_from_file_location("nt441_comparator_base", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                  # dataclasses look their module up while the class is built
    spec.loader.exec_module(mod)
    return mod


def rebuild(mod, doc):
    spec = mod.CompareSpec.from_dict(doc["spec"])
    reg = doc.get("registration") or {}
    spec.registered_utc_effective = reg.get("effective") or spec.registered_utc
    spec.registered_utc_source = reg.get("source") or "declared"
    return spec


def redirect(mod, checkout: Path, scratch: Path, tag: str):
    """The registration sidecar of ``mod`` goes to a scratch copy of the stored one (or a fresh scratch path)."""
    def path(spec):
        stored = checkout / spec.root / "compares" / spec.name / "registration.json"
        target = scratch / tag / Path(spec.root).as_posix().replace("/", "__").replace(":", "") / spec.name / \
            "registration.json"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            if stored.is_file():
                shutil.copyfile(stored, target)
        return target
    mod._registration_path = path


def canon(d) -> str:
    return json.dumps(d, sort_keys=True, default=str)


def main(checkout: str, scratch: str, base: str) -> int:
    checkout, scratch = Path(checkout).resolve(), Path(scratch).resolve()
    import neural_trade.experiments.comparator as new
    old = load_base(Path(base))
    redirect(old, checkout, scratch, "old")
    redirect(new, checkout, scratch, "new")
    os.chdir(checkout)
    results = sorted(Path("runs").glob("compares/*/result.json")) + sorted(Path("runs").glob("*/compares/*/result.json"))
    print(f"checkout {checkout}; base comparator {base}; {len(results)} stored comparisons\n")
    print("| stored result | spec root | verdict old -> new | same bytes | md added only | stored |")
    print("|---|---|---|---|---|---|")
    details = []
    bad = 0
    for p in results:
        doc = json.loads(p.read_text(encoding="utf-8"))
        r_old = old.compare(rebuild(old, doc))
        r_new = new.compare(rebuild(new, doc))
        r_old.generated_utc = r_new.generated_utc = doc.get("generated_utc")
        d_old, d_new = r_old.to_dict(), r_new.to_dict()
        old_text = json.dumps(d_old, indent=2, default=str)
        new_text = json.dumps({k: v for k, v in d_new.items() if k not in NEW_KEYS}, indent=2, default=str)
        same = old_text == new_text
        md_old, md_new = r_old.to_markdown().splitlines(), r_new.to_markdown().splitlines()
        ops = difflib.SequenceMatcher(a=md_old, b=md_new, autojunk=False).get_opcodes()
        added_only = all(tag in ("equal", "insert") for tag, *_ in ops)
        stored = canon(json.loads(old_text)) == canon(doc)
        bad += (not same) or (not added_only)
        print(f"| {p.as_posix()} | {doc['spec']['root']} | {d_old['verdict']} -> {d_new['verdict']} | "
              f"{'yes' if same else 'NO'} | {'yes' if added_only else 'NO'} | {'yes' if stored else 'no'} |")
        details.append((p, d_old, d_new, same))
    for p, d_old, d_new, same in details:
        print(f"\n## {p.as_posix()}")
        if not same:
            for k in d_new:
                if k not in NEW_KEYS and canon(d_old.get(k)) != canon(d_new.get(k)):
                    print(f"  differs: {k}")
        print(f"  estimate old {d_old['estimate']['estimate']!r} [{d_old['estimate']['ci_lo']!r}, "
              f"{d_old['estimate']['ci_hi']!r}]")
        print(f"  estimate new {d_new['estimate']['estimate']!r} [{d_new['estimate']['ci_lo']!r}, "
              f"{d_new['estimate']['ci_hi']!r}]")
        for s in d_new["superseded"]:
            print(f"  superseded ({s['side']}): {s['scenario']} / {s['configuration']} fold {s['fold']} seed {s['seed']}: "
                  f"{s['old_run_id']} -> {s['new_run_id']} ({s['decision']}; in pairs: {s['in_pairs']})")
        for b in d_new["break_even_correlation"]:
            rho = "n/a" if b["rho"] is None else f"{b['rho']:.4f}"
            q = "n/a" if b["q"] is None else f"{b['q']:.4f}"
            print(f"  break-even {b['verdict_of']:15s} {b['metric']:32s} {b['verdict']:12s} threshold "
                  f"{b['threshold']:+.4g} q {q} rho {rho} fragile {b['fragile']}" + (f"  [{b['note']}]" if b["note"] else ""))
        sh = d_new["folds_share"]
        if sh is None:
            print("  folds share: none (refused)")
        else:
            for side in ("A", "B"):
                x = sh[side]
                txt = (f"mean {x['mean']:.4f} max {x['max']:.4f}" if x["mean"] is not None else
                       f"not recorded: {x['not_recorded']}")
                print(f"  folds share {side}: {txt}")
            print(f"  same blocks: {sh['same_blocks']}; seeds reused: {sh['seeds_reused']}; seeds by fold: "
                  f"{[(x['fold'], x['seeds']) for x in sh['seeds_by_fold']]}")
    print(f"\n{bad} comparison(s) where the new result differs from the old beyond the new keys, or the report "
          f"changes a line")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
