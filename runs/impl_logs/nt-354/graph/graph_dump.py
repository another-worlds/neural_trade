"""Dump the traced CustomTrainModel.train_step / test_step graph (top-level nodes and every library function):
each node's op, requested device and T dtype, plus the integer Mod-family ops. For NT-354's before/after comparison.

    python graph_dump.py OUT.json --model tiny|linear_indicators|gru_attention|gru_small --probe on|off
        [--step train|test] [--set KEY=VALUE ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import neural_trade  # noqa: F401,E402  (before tensorflow: DLL path, TF_DETERMINISTIC_OPS)
import tensorflow as tf  # noqa: E402
import yaml  # noqa: E402

MOD_OPS = {"FloorMod", "Mod", "TruncateMod"}
# the smallest overrides that make the default config valid for each registered model (D-073's hygiene defaults need
# gru_attention for VARIANCE_CONTEXT and a recurrent trunk for TRUNK_INPUT_NORM)
MODEL_FIT = {"linear_indicators": {"TRUNK_INPUT_NORM": "none", "VARIANCE_CONTEXT": False},
             "gru_small": {"VARIANCE_CONTEXT": False}}


def build(model_name: str, probe: bool, sets: dict):
    from neural_trade.core.config import Config
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel

    from neural_trade.utils.seeding import seed_everything

    seed_everything(0)            # dropout under TF_DETERMINISTIC_OPS needs a seed
    tf.keras.backend.clear_session()
    kw = dict(PROBE_GRADIENTS=probe, **MODEL_FIT.get(model_name, {}), **sets)
    if model_name == "tiny":
        cfg = Config(**kw)
        inp = tf.keras.Input(shape=(60,), name="close_window")
        outs = [tf.keras.layers.Dense(1, name=f"head_{i}")(inp) for i in range(10)]
        base = tf.keras.Model(inp, outs, name="tiny_base")
    else:
        cfg = Config(MODEL_NAME=model_name, **kw)
        base = Models.build(cfg.MODEL_NAME, cfg)
    m = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg,
                         inputs=base.inputs, outputs=base.outputs)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    return m


def specs(m):
    n = m.n_horizons
    x = tf.TensorSpec((None,) + tuple(m.base_model.input_shape[1:]), tf.float32)
    return (x, tf.TensorSpec((None, n), tf.float32), tf.TensorSpec((None, 1), tf.float32),
            tf.TensorSpec((None, n), tf.float32))


def dtype_name(node) -> str:
    if "T" in node.attr and node.attr["T"].type:
        return tf.dtypes.as_dtype(node.attr["T"].type).name
    return ""


_UID = re.compile(r"_\d+\b")


def norm(s: str) -> str:
    return _UID.sub("_N", s)


def dump(cf):
    gd = cf.graph.as_graph_def()
    rows = []
    for n in gd.node:
        rows.append({"fn": "", "name": n.name, "op": n.op, "device": n.device, "T": dtype_name(n),
                     "inputs": list(n.input), "attr": norm(str(sorted((k, str(v)) for k, v in n.attr.items())))})
    for f in gd.library.function:
        fname = norm(f.signature.name)
        for n in f.node_def:
            rows.append({"fn": fname, "name": n.name, "op": n.op, "device": n.device, "T": dtype_name(n),
                         "inputs": list(n.input),
                         "attr": norm(str(sorted((k, str(v)) for k, v in n.attr.items())))})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", default="tiny")
    ap.add_argument("--probe", choices=["on", "off"], default="off")
    ap.add_argument("--step", choices=["train", "test"], default="train")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    a = ap.parse_args(argv)
    sets = {}
    for it in a.sets:
        k, _, v = it.partition("=")
        sets[k] = yaml.safe_load(v)
    t0 = time.perf_counter()
    m = build(a.model, a.probe == "on", sets)
    t1 = time.perf_counter()
    fn = tf.function(m.train_step if a.step == "train" else m.test_step)
    cf = fn.get_concrete_function(specs(m))
    t2 = time.perf_counter()
    rows = dump(cf)
    mods = [r for r in rows if r["op"] in MOD_OPS]
    counts = {}
    for r in rows:
        counts[r["op"]] = counts.get(r["op"], 0) + 1
    out = {"model": a.model, "probe": a.probe, "step": a.step, "sets": sets, "build_s": round(t1 - t0, 2),
           "trace_s": round(t2 - t1, 2), "n_nodes": len(rows), "n_functions": len({r["fn"] for r in rows}),
           "mods": mods, "op_counts": dict(sorted(counts.items())), "rows": rows}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, sort_keys=False)
    print(json.dumps({k: out[k] for k in ("model", "probe", "step", "build_s", "trace_s", "n_nodes", "n_functions")}))
    for r in mods:
        print(f"  MOD fn={r['fn']!r} name={r['name']} op={r['op']} T={r['T']} device={r['device']!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
