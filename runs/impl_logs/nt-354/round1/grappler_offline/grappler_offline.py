"""NT-354 repair round 1, criterion 3: run Grappler's meta optimizer offline on the traced probe-on train_step of a model
with a Keras GRU, as if it were placed on a GPU, and report whether an optimizer fails.

Every node without a device gets /device:GPU:0 (what the placer does on the GPU machine); the cluster is virtual (a GPU
and a CPU); fail_on_optimizer_errors turns a logged optimizer failure into an error. The implementation selector then
swaps the GRU's standard implementation for the cuDNN one wherever the call sits on the GPU.

    python grappler_offline.py [--probe on|off] [--model tiny_gru|gru_attention]
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"

import neural_trade  # noqa: F401,E402
import tensorflow as tf  # noqa: E402
from tensorflow.core.protobuf import config_pb2, device_properties_pb2, meta_graph_pb2, rewriter_config_pb2  # noqa: E402
from tensorflow.python.grappler import cluster as gcluster  # noqa: E402
from tensorflow.python.grappler import tf_optimizer  # noqa: E402

GPU = "/job:localhost/replica:0/task:0/device:GPU:0"
CPU = "/job:localhost/replica:0/task:0/device:CPU:0"


def tiny_gru(probe):
    from neural_trade.core.config import Config
    from neural_trade.training.custom_model import CustomTrainModel
    inp = tf.keras.Input(shape=(60,), name="close_window")
    trunk = tf.keras.layers.GRU(4, name="tiny_gru")(tf.keras.layers.Reshape((60, 1))(inp))
    outs = [tf.keras.layers.Dense(1, name=f"head_{i}")(trunk) for i in range(10)]
    base = tf.keras.Model(inp, outs, name="tiny_gru_base")
    m = CustomTrainModel(base_model=base, pred_scale=261.0, pred_mean=3.2, config=Config(PROBE_GRADIENTS=probe),
                         inputs=base.inputs, outputs=base.outputs)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    return m


def registered(name, probe):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from exp_probe import build
    return build(name, probe, 50)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="on")
    ap.add_argument("--model", default="tiny_gru")
    a = ap.parse_args(argv)
    probe = a.probe == "on"
    m = tiny_gru(probe) if a.model == "tiny_gru" else registered(a.model, probe)
    n = m.n_horizons
    spec = (tf.TensorSpec((None,) + tuple(m.base_model.input_shape[1:]), tf.float32), tf.TensorSpec((None, n), tf.float32),
            tf.TensorSpec((None, 1), tf.float32), tf.TensorSpec((None, n), tf.float32))
    cf = tf.function(m.train_step).get_concrete_function(spec)
    gd = cf.graph.as_graph_def()
    placed = 0
    for nd in gd.node:
        if not nd.device:
            nd.device, placed = GPU, placed + 1
    for f in gd.library.function:
        for nd in f.node_def:
            if not nd.device:
                nd.device, placed = GPU, placed + 1
    mg = meta_graph_pb2.MetaGraphDef()
    mg.graph_def.CopyFrom(gd)
    fetch = mg.collection_def["train_op"].node_list.value
    for t in cf.outputs:
        fetch.append(t.op.name)
    config = config_pb2.ConfigProto()
    rw = config.graph_options.rewrite_options
    rw.min_graph_nodes = -1
    rw.fail_on_optimizer_errors = True
    rw.implementation_selector = rewriter_config_pb2.RewriterConfig.ON
    rw.function_optimization = rewriter_config_pb2.RewriterConfig.ON
    devices = [device_properties_pb2.NamedDevice(name=GPU, properties=device_properties_pb2.DeviceProperties(
                   type="GPU", frequency=2000, num_cores=60, environment={"architecture": "8.9"})),
               device_properties_pb2.NamedDevice(name=CPU, properties=device_properties_pb2.DeviceProperties(
                   type="CPU", frequency=3000, num_cores=8))]
    cluster = gcluster.Cluster(allow_soft_placement=True, disable_detailed_stats=True, disable_timeline=True,
                               devices=devices)
    print(f"model {a.model} probe {a.probe}: {len(gd.node)} top-level nodes, {len(gd.library.function)} functions, "
          f"{placed} nodes placed on {GPU}", flush=True)
    try:
        out = tf_optimizer.OptimizeGraph(config, mg, verbose=False, graph_id=b"probe", cluster=cluster)
        swapped = sum(1 for nd in out.node if "gpu_gru" in nd.attr["f"].func.name) if out is not None else 0
        print(f"RESULT ok: Grappler finished; {len(out.node)} nodes after; calls to gpu_gru at the top level: {swapped}")
    except Exception as exc:  # noqa: BLE001 - the point is to report it
        print(f"RESULT failed: {type(exc).__name__}: {str(exc)[:600]}")


if __name__ == "__main__":
    sys.exit(main())
