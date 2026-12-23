"""Compare two record_layouts.py outputs: every scenario, configuration, hash and fold layout."""
import json
import sys

a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
assert sorted(a) == sorted(b)
same = diff = layouts = 0
for s in sorted(a):
    for k in ("spec_hash", "settings_hash"):
        assert a[s][k] == b[s][k], (s, k)
    for c in sorted(a[s]["configurations"]):
        x, y = a[s]["configurations"][c], b[s]["configurations"][c]
        layouts += "folds" in x
        if x == y:
            same += 1
        else:
            diff += 1
            print("DIFFERS", s, c, sorted(k for k in x if x.get(k) != y.get(k)))
print(f"{len(a)} scenarios, {same + diff} configurations ({layouts} with a fold layout from their data): "
      f"{same} identical, {diff} differ")
