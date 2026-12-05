"""NT-337 criterion 4: compare engine_cell.py outputs key by key.

usage: diff_engine.py A.json B.json [C.json ...]
For each output after the first: whether the test's comparison (index rows without ids and clocks, and the scores)
would pass against the first, and the keys that differ: index fields, scores, and per epoch the metrics.jsonl keys,
with both values. The metrics keys that differ first show where two trainings parted.
"""
import json
import sys


def load(p):
    return json.load(open(p))


def diff_dict(a, b, prefix=""):
    out = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, "<missing>"), b.get(k, "<missing>")
        if va != vb and not (isinstance(va, float) and isinstance(vb, float) and va != va and vb != vb):
            out.append((prefix + str(k), va, vb))
    return out


ref = load(sys.argv[1])
for path in sys.argv[2:]:
    o = load(path)
    row_d = [d for cell in ref["rows"] for d in diff_dict(ref["rows"][cell], o["rows"].get(cell, {}), f"{cell}:")]
    score_d = [d for cell in ref["scores"] for d in diff_dict(ref["scores"][cell], o["scores"].get(cell, {}),
                                                                f"{cell}:")]
    print(f"== {path} vs {sys.argv[1]}: test comparison {'PASSES' if not row_d and not score_d else 'FAILS'}; "
          f"{len(row_d)} index fields and {len(score_d)} scores differ")
    for k, va, vb in (row_d + score_d)[:12]:
        print(f"   {k}: {va!r} != {vb!r}")
    for cell in ref["metrics"]:
        for e, (ra, rb) in enumerate(zip(ref["metrics"][cell], o["metrics"].get(cell, []))):
            md = [d for d in diff_dict(ra, rb) if "time" not in d[0] and "sec" not in d[0]]
            if md:
                print(f"   {cell} epoch {e}: {len(md)} metrics keys differ, e.g.:")
                for k, va, vb in md[:8]:
                    print(f"      {k}: {va!r} != {vb!r}")
