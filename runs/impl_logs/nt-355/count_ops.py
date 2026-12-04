"""NT-355 criterion 2: count the ops of the traced train_step (and test_step) graph on the CPU at the reference config.

    PYTHONPATH=<src> CUDA_VISIBLE_DEVICES=-1 python count_ops.py --src <checkout>/src --csv <bundled csv> --out <json>

The reference config is Config() (the shipped defaults: gru_attention, OHLCV input with all 14 indicator families, the
hygiene bundle), the model notebook 01's reference run builds. The model is built as trainer.train_and_evaluate builds it
(Models.build, the trunk-input and direction-skip fits, build_optimizers, CustomTrainModel, compile), and train_step and
test_step are traced with the element spec of the real training dataset (DataProcessor on the bundled file; the sequence
count is capped at 3,000 to keep the run short, which changes no op: the batch dimension is None either way).

Counted: every node of the traced FuncGraph's GraphDef (the "top" graph) plus every node of every function in its
library (the tf.cond branches, the GRU's defun bodies, while bodies). Both totals and the per-op-type histogram go to
the JSON, so two checkouts can be diffed by op type (compare_ops.py).

``--base-sources masks,contrib,clip`` (any subset; ``none`` for the empty set) builds
``tests.step_bookkeeping_base.BaseBookkeepingModel`` instead: NT-355's code with the base's bookkeeping put back for
the named sources. With all three it must count exactly what the base commit counts; one source at a time gives the
ops each source removes.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="the src/ directory to import neural_trade from")
ap.add_argument("--csv", required=True, help="the bundled OHLCV file")
ap.add_argument("--out", required=True)
ap.add_argument("--label", default="")
ap.add_argument("--base-sources", default=None,
                help="comma-separated subset of masks,contrib,clip (or none): build BaseBookkeepingModel")
args = ap.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.abspath(args.src))
sys.path.insert(1, os.path.dirname(os.path.abspath(args.src)))  # the checkout root, for tests.step_bookkeeping_base

import neural_trade  # noqa: E402,F401  (before tensorflow: CUDA paths, TF_DETERMINISTIC_OPS)
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.data.datasets import create_datasets  # noqa: E402
from neural_trade.data.processor import DataProcessor  # noqa: E402
from neural_trade.registries.models import Models  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402
from neural_trade.training.optim import build_optimizers  # noqa: E402
from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite  # noqa: E402

assert os.path.abspath(neural_trade.__file__).startswith(os.path.abspath(args.src)), neural_trade.__file__

cfg = Config()
cfg.CSV_PATH = os.path.abspath(args.csv)
cfg.MAX_SEQUENCE_COUNT = 3000
cfg.validate()
seed_everything(int(cfg.SEED))
set_arithmetic_rewrite(cfg)

dp = DataProcessor(cfg)
df, close_values = dp.load_and_prepare_data()
(X_tr, y_tr_s, lc_tr, ext_tr, X_te, y_te_s, lc_te, ext_te, y_tr, y_te, _ts) = dp.prepare_datasets(df, close_values)
base = Models.build(cfg.MODEL_NAME, cfg)
if str(getattr(cfg, "TRUNK_INPUT_NORM", "none")).lower() != "none":
    from neural_trade.training.trainer import fit_trunk_input_norm
    fit_trunk_input_norm(base, X_tr)
from neural_trade.training.trainer import fit_direction_skip  # noqa: E402
fit_direction_skip(base, cfg, X_tr, y_tr, lc_tr)
pair = build_optimizers(cfg)
model_cls, extra = CustomTrainModel, {}
if args.base_sources is not None:
    from tests.step_bookkeeping_base import BaseBookkeepingModel
    model_cls = BaseBookkeepingModel
    extra = {"base_sources": tuple(s for s in args.base_sources.split(",") if s and s != "none")}
model = model_cls(base_model=base, pred_scale=float(np.std(y_tr)), pred_mean=float(np.mean(y_tr)),
                  lambda_point=cfg.LAMBDA_POINT, lambda_local_trend=cfg.LAMBDA_LOCAL_TREND,
                  lambda_global_trend=cfg.LAMBDA_GLOBAL_TREND, lambda_extended_trend=cfg.LAMBDA_EXTENDED_TREND,
                  lambda_dir=cfg.LAMBDA_DIR, config=cfg, indicator_optimizer=pair.indicator,
                  inputs=base.inputs, outputs=base.outputs, **extra)
vb = dp.val_block
train_ds, _val_ds = create_datasets(cfg, X_tr, y_tr_s, lc_tr, ext_tr, vb["X"], vb["y_scaled"], vb["last_close"],
                                    vb["extended_trends"])
model.compile(optimizer=pair.main)
spec = train_ds.element_spec


def count(fn_name):
    fn = tf.function(getattr(model, fn_name))
    cf = fn.get_concrete_function(spec)
    gd = cf.graph.as_graph_def()
    top = collections.Counter(n.op for n in gd.node)
    lib = collections.Counter()
    per_fn = {}
    for f in gd.library.function:
        c = collections.Counter(n.op for n in f.node_def)
        lib.update(c)
        per_fn[f.signature.name] = sum(c.values())
    total = top + lib
    return {
        "top_ops": sum(top.values()),
        "library_ops": sum(lib.values()),
        "total_ops": sum(total.values()),
        "n_library_functions": len(per_fn),
        "top_by_type": dict(sorted(top.items())),
        "library_by_type": dict(sorted(lib.items())),
        "total_by_type": dict(sorted(total.items())),
        "library_function_sizes": dict(sorted(per_fn.items())),
    }


out = {
    "label": args.label,
    "src": os.path.abspath(args.src),
    "model_class": type(model).__name__,
    "base_sources": sorted(getattr(model, "_base_sources", [])),
    "tf_version": tf.__version__,
    "n_trainable_variables": len(model.trainable_variables),
    "n_indicator_variables": sum(1 for v in model.trainable_variables if id(v) in model._indicator_var_ids),
    "element_spec": str(spec),
    "train_step": count("train_step"),
    "test_step": count("test_step"),
}
with open(args.out, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not kk.endswith(("by_type", "sizes"))})
                  for k, v in out.items()}, indent=1))
