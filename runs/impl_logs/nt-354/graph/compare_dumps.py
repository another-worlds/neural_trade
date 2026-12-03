"""Compare two graph dumps node by node (NT-354 criterion 3): every node of the traced step, top level and every library
function, with its function, name, op, requested device, T dtype, inputs and attributes. The comparison is of the two
multisets of node records, so two functions whose names normalise alike cannot hide a difference.

Two passes: strict (the records as dumped; graph_dump.py already writes `_<digits>` at the end of a function name as
`_N`) and masked (every number of four or more digits, TF's graph-wide uids, which depend on what the process traced
before, also masked). Two dumps made by the same script on the same code path should be strictly identical.

    python compare_dumps.py BEFORE.json AFTER.json
Prints STRICT/MASKED IDENTICAL or the differences; exit 0 when the strict pass is identical.
"""
import json
import re
import sys
from collections import Counter

UID = re.compile(r"\d{4,}")


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    strict = Counter(json.dumps(r, sort_keys=True) for r in d["rows"])
    masked = Counter(UID.sub("#", s) for s in strict.elements())
    return d, strict, masked


def report(name, a, b):
    if a == b:
        print(f"  {name}: IDENTICAL ({sum(a.values())} node records)")
        return True
    only_a, only_b = a - b, b - a
    print(f"  {name}: DIFFERENT, {sum(only_a.values())} node records only before, {sum(only_b.values())} only after")
    for s in list(only_a)[:30]:
        r = json.loads(s)
        print("    - before", r["fn"] or "<top>", r["name"], r["op"], repr(r["device"]), r["T"])
    for s in list(only_b)[:30]:
        r = json.loads(s)
        print("    + after ", r["fn"] or "<top>", r["name"], r["op"], repr(r["device"]), r["T"])
    return False


a_meta, a_strict, a_masked = load(sys.argv[1])
b_meta, b_strict, b_masked = load(sys.argv[2])
assert (a_meta["model"], a_meta["step"], a_meta["probe"]) == (b_meta["model"], b_meta["step"], b_meta["probe"])
print(f"{a_meta['model']} {a_meta['step']}_step probe {a_meta['probe']}: {sys.argv[1]} vs {sys.argv[2]}; "
      f"{a_meta['n_functions']} graphs (top level + library functions) before, {b_meta['n_functions']} after")
print(f"  int mods before: {[(m['fn'] or '<top>', m['name'], m['T'], m['device']) for m in a_meta['mods'] if m['T'] != 'int32']}")
print(f"  int mods after:  {[(m['fn'] or '<top>', m['name'], m['T'], m['device']) for m in b_meta['mods'] if m['T'] != 'int32']}")
ok = report("strict", a_strict, b_strict)
report("masked", a_masked, b_masked)
sys.exit(0 if ok else 1)
