"""NT-337: list the AddN nodes of Grappler's optimized graphs (TF_DUMP_GRAPH_PREFIX dumps) with their inputs.

usage: find_addn.py DUMP_DIR [MIN_INPUTS]
For every after_MetaOptimizer_*.pbtxt: the graph's size, and each AddN with at least MIN_INPUTS (default 10) inputs,
with the op of each input and how many data consumers each input has (an input read by another op besides the AddN
is one AddN may find still referenced when it runs, so it cannot reuse that buffer).
"""
import collections
import glob
import os
import sys

from google.protobuf import text_format
from tensorflow.core.framework import graph_pb2

d = sys.argv[1]
min_in = int(sys.argv[2]) if len(sys.argv) > 2 else 10
for path in sorted(glob.glob(os.path.join(d, "after_MetaOptimizer_*.pbtxt"))):
    g = graph_pb2.GraphDef()
    text_format.Parse(open(path, encoding="utf-8").read(), g)
    by_name = {n.name: n for n in g.node}
    consumers = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            if not i.startswith("^"):
                consumers[i.split(":")[0] if ":" not in i or not i.split(":")[1].isdigit() else i].append(n.name)
    addns = [n for n in g.node if n.op == "AddN" and len([i for i in n.input if not i.startswith("^")]) >= min_in]
    if not addns:
        continue
    print(f"== {os.path.basename(path)}: {len(g.node)} nodes")
    for n in addns:
        data_in = [i for i in n.input if not i.startswith("^")]
        print(f"  AddN {n.name}  ({len(data_in)} inputs)  consumers: {consumers.get(n.name, [])[:6]}")
        for k, i in enumerate(data_in):
            src = by_name.get(i.split(":")[0])
            key = i if ":" in i else i
            others = [c for c in consumers.get(key, []) if c != n.name]
            print(f"    [{k:2d}] {i}  op={src.op if src else '?'}  other consumers={len(others)} {others[:3]}")
