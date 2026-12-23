"""Diff two dumps of dump_boards.py: per scenario, every changed number and text field of every row, and the changed
lines of the Markdown board. Prints one block per scenario that changed and a summary of those that did not."""
import difflib
import json
import math
import sys


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def main(before_path, after_path):
    before = json.load(open(before_path, encoding="utf-8"))
    after = json.load(open(after_path, encoding="utf-8"))
    print(f"before: {before['package']} HEAD {before['git_head']}")
    print(f"after:  {after['package']} HEAD {after['git_head']}")
    unchanged, changed = [], []
    for name in sorted(set(before["boards"]) | set(after["boards"])):
        b, a = before["boards"].get(name), after["boards"].get(name)
        if b == a:
            unchanged.append(name)
            continue
        changed.append(name)
        print(f"\n=== {name}")
        if b is None or a is None or "error" in (b or {}) or "error" in (a or {}):
            print(f"  before: {str(b)[:300]}\n  after: {str(a)[:300]}")
            continue
        brows = {r["configuration"]: r for r in b["rows"]}
        arows = {r["configuration"]: r for r in a["rows"]}
        for cfg in sorted(set(brows) | set(arows)):
            rb, ra = brows.get(cfg), arows.get(cfg)
            if rb is None or ra is None:
                print(f"  {cfg}: row {'added' if rb is None else 'removed'}")
                continue
            for key in sorted(set(rb) | set(ra)):
                vb, va = rb.get(key), ra.get(key)
                if isinstance(vb, dict) and isinstance(va, dict):
                    for k in sorted(set(vb) | set(va)):
                        if not same(vb.get(k), va.get(k)):
                            print(f"  {cfg}.{key}.{k}: {vb.get(k)!r} -> {va.get(k)!r}")
                elif not same(vb, va):
                    print(f"  {cfg}.{key}: {vb!r}\n      -> {va!r}")
        if b.get("spec") != a.get("spec"):
            print(f"  spec: {b.get('spec')} -> {a.get('spec')}")
        md = list(difflib.unified_diff(b["markdown"].splitlines(), a["markdown"].splitlines(), lineterm="", n=0))
        print(f"  markdown: {sum(1 for x in md if x.startswith(('+', '-')) and not x.startswith(('+++', '---')))} "
              "changed lines (full text in the dumps)")
    print(f"\n{len(changed)} boards changed: {changed}")
    print(f"{len(unchanged)} boards identical (every number and every text): {unchanged}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
