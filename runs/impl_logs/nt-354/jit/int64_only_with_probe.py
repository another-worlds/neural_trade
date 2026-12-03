"""Which int64 ops does the probe-on train_step graph have that the probe-off graph (trained on the GPU in every run) has
not? By (op type, function kind), counting nodes whose attributes carry DT_INT64. Usage: int64_only_with_probe.py TAG"""
import json
import sys
from collections import Counter

tag = sys.argv[1]


def int64_ops(path):
    d = json.load(open(path, encoding="utf-8"))
    out = Counter()
    devices = {}
    for r in d["rows"]:
        if "DT_INT64" in r["attr"]:
            key = (r["op"], "nested" if r["fn"] else "top")
            out[key] += 1
            devices.setdefault(key, Counter())[r["device"] or "''"] += 1
    return out, devices


for model in ("tiny", "linear_indicators", "gru_small", "gru_attention"):
    off, _ = int64_ops(f"{tag}_{model}_train_off.json")
    on, dev_on = int64_ops(f"{tag}_{model}_train_on.json")
    extra = {k: on[k] - off.get(k, 0) for k in on if on[k] > off.get(k, 0)}
    print(f"{model}: int64 op kinds in probe-off {len(off)}, probe-on {len(on)}; only or more with the probe on:")
    for k, n in sorted(extra.items()):
        print(f"   {k[0]:24s} {k[1]:6s} +{n}  devices(on) {dict(dev_on[k])}")
