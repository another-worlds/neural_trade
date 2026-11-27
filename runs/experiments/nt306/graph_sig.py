"""Print a signature of the default model's JSON and of the traced train_step graph (switch off)."""
import hashlib
import json
import sys

import neural_trade  # noqa
import numpy as np
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.registries.models import Models
from neural_trade.training.custom_model import CustomTrainModel
from neural_trade.training.optim import build_optimizers
from neural_trade.utils.seeding import seed_everything

print("neural_trade from", neural_trade.__file__)
cfg = Config().override(MAX_SEQUENCE_COUNT=600, BATCH_SIZE=16)
cfg.validate()
seed_everything(0)
base = Models.build(cfg.MODEL_NAME, cfg)
opt = build_optimizers(cfg)
m = CustomTrainModel(base_model=base, pred_scale=1.0, pred_mean=0.0, lambda_point=cfg.LAMBDA_POINT,
                     lambda_local_trend=cfg.LAMBDA_LOCAL_TREND, lambda_global_trend=cfg.LAMBDA_GLOBAL_TREND,
                     lambda_extended_trend=cfg.LAMBDA_EXTENDED_TREND, lambda_dir=cfg.LAMBDA_DIR, config=cfg,
                     indicator_optimizer=opt.indicator, inputs=base.inputs, outputs=base.outputs)
m.compile(optimizer=opt.main)
layers_desc = [(lay.name, type(lay).__name__, str(lay.output_shape), [w.name + str(w.shape) for w in lay.weights],
                [n.name for node in lay._inbound_nodes for n in getattr(node, "inbound_layers", []) or []]
                if isinstance(getattr(lay._inbound_nodes[0], "inbound_layers", None), list) else
                getattr(getattr(lay._inbound_nodes[0], "inbound_layers", None), "name", None))
               for lay in base.layers]
open(sys.argv[1], "w").write("\n".join(json.dumps(x, default=str) for x in layers_desc))
mj = hashlib.sha256(json.dumps(layers_desc, default=str).encode()).hexdigest()
L, C, H = cfg.LOOKBACK, len(cfg.INPUT_SERIES), len(cfg.HORIZON_STEPS)
spec = (tf.TensorSpec([16, L, C], tf.float32), tf.TensorSpec([16, H], tf.float32), tf.TensorSpec([16, 1], tf.float32),
        tf.TensorSpec([16, H], tf.float32))
cf = tf.function(m.train_step).get_concrete_function(spec)
ops = [(n.op, n.name) for n in cf.graph.as_graph_def().node]
sig = hashlib.sha256(json.dumps(ops).encode()).hexdigest()
print("model_layers", len(layers_desc), "sha256", mj)
print("train_step_nodes", len(ops), "sha256", sig)
print("weights", len(base.weights), "params", int(np.sum([np.prod(w.shape) for w in base.weights])))
