"""NT-337: for each AddN with 3 or more data inputs in an optimized graph, does it feed the loss total, and can it reorder?

usage: addn_reach.py GRAPH.pbtxt TOTAL_NODE
An AddN sums in another order when its input 0 cannot be reused at run time (another op still reads it, or it is a
constant, whose buffer is never reused) and a later input k can: it reuses input k's buffer and moves it to the front.
Reusing input 1 changes nothing (a + b = b + a). So an AddN "can reorder" when inputs 0 and 1 each have another reader
or are constants, and some input k >= 2 is not a constant (it may be free when the AddN runs). Whether it does depends
on which readers have run: thread scheduling.
"""
import collections
import sys

from google.protobuf import text_format
from tensorflow.core.framework import graph_pb2

g = graph_pb2.GraphDef()
text_format.Parse(open(sys.argv[1], encoding="utf-8").read(), g)
total = sys.argv[2]
by = {n.name: n for n in g.node}
cons = collections.defaultdict(list)        # readers of each OUTPUT TENSOR ("node:k"; a bare "node" is output 0)
node_readers = collections.defaultdict(list)


def tensor(name):
    return name if ":" in name else name + ":0"


for n in g.node:
    for i in n.input:
        if not i.startswith("^"):
            cons[tensor(i)].append(n.name)
            node_readers[i.split(":")[0]].append(n.name)


def reaches(src, dst):
    seen, stack = set(), [src]
    while stack:
        x = stack.pop()
        if x == dst:
            return True
        for c in node_readers.get(x, []):
            if c not in seen:
                seen.add(c)
                stack.append(c)
    return False


def is_const(name):
    src = by.get(name.split(":")[0])
    return src is not None and src.op == "Const"


def maybe_busy(name):
    return is_const(name) or len(cons[tensor(name)]) > 1


n_can = n_can_total = 0
for n in g.node:
    data = [i for i in n.input if not i.startswith("^")]
    if n.op != "AddN" or len(data) < 3:
        continue
    flags = ["C" if is_const(i) else ("B" if maybe_busy(i) else "-") for i in data]
    can = maybe_busy(data[0]) and maybe_busy(data[1]) and any(not is_const(i) for i in data[2:])
    feeds = reaches(n.name, total) if total else None
    n_can += can
    n_can_total += bool(can and feeds)
    print(f"{n.name:60s} inputs={len(data):3d} {''.join(flags[:24])} can_reorder={can} feeds_total={feeds}")
print(f"AddN with >= 3 inputs that can reorder: {n_can}; of them feeding {total}: {n_can_total}")
