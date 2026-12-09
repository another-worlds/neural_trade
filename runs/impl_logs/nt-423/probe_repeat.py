"""NT-423 criterion 2: is the output probe's forward pass repeatable on the CPU?

Builds the default network (Config()), perturbs its weights so P(up) has spread, then runs the probe of
``build_output_probe`` several times on one fixed input and prints, per output, the largest absolute difference from
the first call. Variants: the same compiled probe called again; a second probe built on the same model; the bare Keras
model called eagerly (``model(x, training=False)``); ``model.predict``.

Usage (CPU): CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=<tree>/src python probe_repeat.py [--batch 256] [--calls 5]
Environment knobs worth trying: TF_ENABLE_ONEDNN_OPTS=0, OMP_NUM_THREADS / --intra 1.
"""
import argparse
import os

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--calls", type=int, default=5)
ap.add_argument("--intra", type=int, default=0, help="tf intra-op threads (0: TF's default)")
ap.add_argument("--inter", type=int, default=0)
ap.add_argument("--rewrite", choices=("default", "config"), default="default",
                help="Grappler arithmetic rewrite: TF default (on) or set_arithmetic_rewrite(cfg) as the trainer and screen do")
args = ap.parse_args()

import neural_trade  # noqa: E402,F401  (before tensorflow)
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

if args.intra:
    tf.config.threading.set_intra_op_parallelism_threads(args.intra)
if args.inter:
    tf.config.threading.set_inter_op_parallelism_threads(args.inter)

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.registries.models import Models  # noqa: E402
from neural_trade.training.monitor import build_output_probe  # noqa: E402

print("TF", tf.__version__, "TF_ENABLE_ONEDNN_OPTS", os.environ.get("TF_ENABLE_ONEDNN_OPTS"),
      "TF_DETERMINISTIC_OPS", os.environ.get("TF_DETERMINISTIC_OPS"), "intra", args.intra, "inter", args.inter)
tf.random.set_seed(0)
cfg = Config()
if args.rewrite == "config":
    from neural_trade.utils.seeding import set_arithmetic_rewrite
    print("set_arithmetic_rewrite(cfg) ->", set_arithmetic_rewrite(cfg))
model = Models.build(cfg.MODEL_NAME, cfg)
rng = np.random.default_rng(3)
model.set_weights([w + rng.normal(scale=0.05, size=w.shape).astype(w.dtype) if w.dtype.kind == "f" else w
                   for w in model.get_weights()])
shape = [int(s) for s in model.inputs[0].shape[1:]]
X = tf.constant(rng.normal(size=[args.batch] + shape).astype("float32"))


def as_list(r):
    return [np.asarray(a) for a in (r if isinstance(r, (list, tuple)) else [r])]


def report(tag, calls):
    ref = calls[0]
    worst = 0.0
    for c in calls[1:]:
        for a, b in zip(ref, c):
            d = float(np.max(np.abs(a.astype("float64") - b.astype("float64")))) if a.size else 0.0
            worst = max(worst, d)
    rel = worst / max(1e-30, max(float(np.max(np.abs(a))) for a in ref if a.size))
    per = [max(float(np.max(np.abs(a.astype("float64") - b.astype("float64")))) if a.size else 0.0
               for c in calls[1:] for a, b in [(ref[i], c[i])]) for i in range(len(ref))]
    print(f"{tag:<34} calls {len(calls)}  max |diff| {worst:.3e}  relative {rel:.3e}  "
          f"bit-identical {worst == 0.0}  outputs differing {[i for i, d in enumerate(per) if d > 0]}")
    return worst


fn, gi = build_output_probe(model)
report("same compiled probe", [as_list(fn(X)) for _ in range(args.calls)])
fn2, _ = build_output_probe(model)
report("two probes built on one model", [as_list(fn(X)), as_list(fn2(X))])
report("eager model(x, training=False)", [as_list(model(X, training=False)) for _ in range(args.calls)])
report("model.predict", [as_list(model.predict(X, batch_size=args.batch, verbose=0)) for _ in range(args.calls)])
