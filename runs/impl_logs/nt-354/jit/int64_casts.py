"""The int64 Cast ops (SrcT or DstT int64) of a dump, with their (SrcT, DstT) and device, probe on against off."""
import json
import re
import sys
from collections import Counter

tag = sys.argv[1]
SRC = re.compile(r"'SrcT', 'type: (DT_\w+)")
DST = re.compile(r"'DstT', 'type: (DT_\w+)")


def casts(path):
    d = json.load(open(path, encoding="utf-8"))
    out = Counter()
    names = {}
    for r in d["rows"]:
        if r["op"] == "Cast" and "DT_INT64" in r["attr"]:
            s, t = SRC.search(r["attr"]), DST.search(r["attr"])
            key = (s.group(1) if s else "?", t.group(1) if t else "?", "nested" if r["fn"] else "top")
            out[key] += 1
            names.setdefault(key, []).append((r["fn"][:40], r["name"], r["device"]))
    return out, names


for model in ("tiny", "gru_attention"):
    off, _ = casts(f"{tag}_{model}_train_off.json")
    on, names = casts(f"{tag}_{model}_train_on.json")
    print(model, "probe off:", dict(off))
    print(model, "probe on: ", dict(on))
    for k in on:
        if on[k] > off.get(k, 0):
            print("   only with the probe:", k, names[k][:3])
