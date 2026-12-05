"""NT-337: AddN that can reorder at run time, in a dumped graph's top level AND in every function of its library.

usage: addn_reach_lib.py GRAPH.pbtxt [GRAPH2.pbtxt ...]
Same rule as addn_reach.py, readers counted per output tensor. In a FunctionDef (a while loop's body, for example)
inputs are "node:output_arg:index" or an argument name, and a tensor the function returns counts as one more reader
(the caller holds it). An AddN "can reorder" when inputs 0 and 1 each have another reader or are constants and some
later input is not a constant.
"""
import collections
import sys

from google.protobuf import text_format
from tensorflow.core.framework import graph_pb2


def scan(nodes, extra_readers, label):
    by = {n.name: n for n in nodes}
    readers = collections.defaultdict(int)
    for n in nodes:
        for i in n.input:
            if not i.startswith("^"):
                readers[i] += 1
    for t in extra_readers:
        readers[t] += 1

    def const(i):
        src = by.get(i.split(":")[0])
        return src is not None and src.op == "Const"

    def busy(i):
        return const(i) or readers[i] > 1

    found = []
    for n in nodes:
        data = [i for i in n.input if not i.startswith("^")]
        if n.op == "AddN" and len(data) >= 3 and busy(data[0]) and busy(data[1]) and any(not const(i)
                                                                                         for i in data[2:]):
            found.append((label, n.name, len(data)))
    return found


for path in sys.argv[1:]:
    g = graph_pb2.GraphDef()
    text_format.Parse(open(path, encoding="utf-8").read(), g)
    hits = scan(g.node, [], "top")
    n_addn = sum(1 for n in g.node if n.op == "AddN")
    for f in g.library.function:
        ret = [v for v in f.ret.values()]
        hits += scan(f.node_def, ret, f.signature.name)
        n_addn += sum(1 for n in f.node_def if n.op == "AddN")
    print(f"{path.split('/')[-1]}: {len(g.node)} top nodes, {len(g.library.function)} library functions, "
          f"{n_addn} AddN in all; can reorder: {len(hits)}")
    for h in hits[:12]:
        print("   ", h)
