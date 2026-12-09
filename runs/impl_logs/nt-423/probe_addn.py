"""NT-423 criterion 2: count the AddN ops Grappler makes in the output probe's forward graph, with the arithmetic
rewrite on (TensorFlow's default; close-only configs) and off (set_arithmetic_rewrite for the default OHLCV network).

Usage (CPU): CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=<tree>/src python probe_addn.py
"""
import collections

import neural_trade  # noqa: F401  (before tensorflow)
import tensorflow as tf
from tensorflow.core.protobuf import config_pb2, meta_graph_pb2, rewriter_config_pb2
from tensorflow.python.grappler import tf_optimizer
from tensorflow.python.training import saver as saver_lib  # noqa: F401

from neural_trade.core.config import Config
from neural_trade.registries.models import Models
from neural_trade.training.monitor import build_output_probe

cfg = Config()
model = Models.build(cfg.MODEL_NAME, cfg)
fn, _ = build_output_probe(model)
shape = [256] + [int(s) for s in model.inputs[0].shape[1:]]
cf = fn.get_concrete_function(tf.TensorSpec(shape, tf.float32))
graph = cf.graph


def optimized_ops(arith_on: bool):
    mg = tf.compat.v1.train.export_meta_graph(graph_def=graph.as_graph_def(add_shapes=True), graph=graph)
    fetch = meta_graph_pb2.CollectionDef()
    for t in cf.outputs:
        fetch.node_list.value.append(t.name)
    mg.collection_def["train_op"].CopyFrom(fetch)
    rc = rewriter_config_pb2.RewriterConfig()
    rc.arithmetic_optimization = (rewriter_config_pb2.RewriterConfig.ON if arith_on
                                  else rewriter_config_pb2.RewriterConfig.OFF)
    rc.min_graph_nodes = -1
    conf = config_pb2.ConfigProto()
    conf.graph_options.rewrite_options.CopyFrom(rc)
    gd = tf_optimizer.OptimizeGraph(conf, mg)
    ops = collections.Counter(n.op for n in gd.node)
    for f in gd.library.function:
        ops.update(n.op for n in f.node_def)
    return ops, gd


for on in (True, False):
    ops, gd = optimized_ops(on)
    addn = [n for n in gd.node if n.op == "AddN"]
    print(f"arithmetic rewrite {'ON ' if on else 'OFF'}: {sum(ops.values())} nodes, AddN {ops.get('AddN', 0)}")
    for n in addn[:20]:
        print("   AddN", n.name, "inputs", len([i for i in n.input if not i.startswith('^')]))

on_ops, _ = optimized_ops(True)
off_ops, _ = optimized_ops(False)
print("op counts that differ (ON - OFF):")
for op in sorted(set(on_ops) | set(off_ops)):
    if on_ops.get(op, 0) != off_ops.get(op, 0):
        print(f"   {op:<28} on {on_ops.get(op, 0):>5}  off {off_ops.get(op, 0):>5}")
