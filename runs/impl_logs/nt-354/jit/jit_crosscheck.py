"""Cross-check every node of the traced step graphs against the GPU kernels this TF build compiles just in time (NT-354).

The JIT list is the set of MLIR modules embedded in _pywrap_tensorflow_internal.pyd (jit_kernels_all.txt: "Op | in
types -> out type", extracted with grep). A node matches when its op and its dtypes are in that list. Some entries are
the large-tensor fallback of an ahead-of-time kernel (Cast i32 -> f32 runs in every GPU training), so a match is a
candidate, not a failure; a match that asks for the CPU cannot reach the GPU kernel at all.

    python jit_crosscheck.py JIT_LIST TAG
"""
import json
import re
import sys
from collections import Counter

DT = {"DT_INT64": "i64", "DT_INT32": "i32", "DT_FLOAT": "f32", "DT_DOUBLE": "f64", "DT_HALF": "f16", "DT_INT8": "i8",
      "DT_INT16": "i16", "DT_UINT8": "ui8", "DT_UINT16": "ui16", "DT_UINT32": "ui32", "DT_UINT64": "ui64",
      "DT_BOOL": "i1", "DT_BFLOAT16": "bf16", "DT_COMPLEX64": "complex<f32>", "DT_COMPLEX128": "complex<f64>"}


def attr_type(attr, key):
    m = re.search(r"'%s', 'type: (DT_\w+)" % key, attr)
    return DT.get(m.group(1)) if m else None


jit = {}
for line in open(sys.argv[1], encoding="utf-8"):
    op, _, sig = line.strip().partition(" | ")
    ins, _, out = sig.partition(" -> ")
    if "tensor<" in sig:        # a module with concrete shapes: not a kernel signature
        continue
    jit.setdefault(op, set()).add(tuple(t.strip() for t in ins.split(",")) + (out.strip(),))
tag = sys.argv[2]
kinds = {}
for model in ("tiny", "linear_indicators", "gru_small", "gru_attention"):
    for v in ("train_off", "train_on", "test_off"):
        d = json.load(open(f"{tag}_{model}_{v}.json", encoding="utf-8"))
        hits = Counter()
        kinds[(model, v)] = hits
        for r in d["rows"]:
            if r["op"] not in jit:
                continue
            if r["op"] == "Cast":
                src, dst = attr_type(r["attr"], "SrcT"), attr_type(r["attr"], "DstT")
                sigs = {s for s in jit["Cast"] if s[0] == src and s[-1] == dst}
            else:
                t = attr_type(r["attr"], "T")
                sigs = {s for s in jit[r["op"]] if t is not None and s[-1] == t}
            if sigs:
                where = "cpu" if "CPU" in r["device"] else (r["device"] or "''")
                hits[(r["op"], sorted(sigs)[0][-1] if r["op"] != "Cast" else f"{src}->{dst}",
                      "nested" if r["fn"] else "top", where)] += 1
        print(f"{model} {v}: " + ("; ".join(f"{k[0]} {k[1]} {k[2]} device={k[3]} x{n}" for k, n in sorted(hits.items()))
                                  or "no node matches a JIT kernel"))

print("\nJIT-listed (op, dtype) kinds that the probe-on train_step would run off the CPU and the probe-off train_step "
      "(which trains on the GPU in every run of the default network) does not:")
for model in ("tiny", "linear_indicators", "gru_small", "gru_attention"):
    off = {(k[0], k[1]) for k in kinds[(model, "train_off")] if k[3] != "cpu"}
    on = {(k[0], k[1]) for k in kinds[(model, "train_on")] if k[3] != "cpu"}
    print(f"   {model}: {sorted(on - off) or 'none'}")
