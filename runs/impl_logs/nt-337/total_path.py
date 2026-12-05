"""NT-337: in each optimized graph, the nodes that sum the loss total, traced back from the strict-mode total guard.

usage: total_path.py DUMP_DIR
For each after_MetaOptimizer_*.pbtxt: node count, whether it has gradient nodes (a train function), and the add tree
under every AddN/AddV2 that feeds the IsFinite of the total (the last IsFinite reading an AddN/AddV2 whose subtree
holds the point-loss AddN), printed with each node's inputs and each input's other data consumers.
"""
import collections
import glob
import os
import sys

from google.protobuf import text_format
from tensorflow.core.framework import graph_pb2

ADD = ("AddN", "AddV2", "Add")


def load(path):
    g = graph_pb2.GraphDef()
    text_format.Parse(open(path, encoding="utf-8").read(), g)
    return g


def show(node, by, cons, depth=0, seen=None):
    seen = seen if seen is not None else set()
    data = [i for i in node.input if not i.startswith("^")]
    print("   " + "  " * depth + f"{node.op} {node.name} ({len(data)} in)  readers={len(cons[node.name])}")
    for k, i in enumerate(data):
        src = by.get(i.split(":")[0])
        others = [c for c in cons[i] if c != node.name]
        tag = src.op if src is not None else "?"
        print("   " + "  " * depth + f"  [{k}] {i} op={tag} other_readers={len(others)} {others[:4]}")
        if src is not None and src.op in ADD and src.name not in seen and depth < 3:
            seen.add(src.name)
            show(src, by, cons, depth + 1, seen)


for path in sorted(glob.glob(os.path.join(sys.argv[1], "after_MetaOptimizer_*.pbtxt"))):
    g = load(path)
    by = {n.name: n for n in g.node}
    cons = collections.defaultdict(list)
    for n in g.node:
        for i in n.input:
            if not i.startswith("^"):
                cons[i].append(n.name)
    grad = any("gradient_tape" in n.name for n in g.node)
    roots = [n for n in g.node if n.op in ADD and n.name.startswith("ArithmeticOptimizer/AddOpsRewrite_add")
             and len([i for i in n.input if not i.startswith("^")]) >= 8]
    roots += [n for n in g.node if n.op == "AddV2" and n.name in ("add_16", "add_17", "add_18", "add_19")]
    print(f"== {os.path.basename(path)}: {len(g.node)} nodes, train={grad}, total-like roots={[r.name for r in roots]}")
    for r in roots[:3]:
        show(r, by, cons)
