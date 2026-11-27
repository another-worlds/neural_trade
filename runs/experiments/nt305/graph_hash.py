"""Hash the traced train-step graph of the default config (TRUNK_INPUT_NORM absent / 'none')."""
import hashlib
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
import neural_trade  # noqa: F401
import numpy as np
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.data.datasets import create_datasets
from neural_trade.registries.models import Models
from neural_trade.training.custom_model import CustomTrainModel
from neural_trade.training.optim import build_optimizers
from neural_trade.utils.seeding import seed_everything

print("neural_trade from", neural_trade.__file__)
cfg = Config()
cfg.BATCH_SIZE = 16
cfg.validate()
seed_everything(42)
base = Models.build(cfg.MODEL_NAME, cfg)
opt = build_optimizers(cfg)
m = CustomTrainModel(base_model=base, pred_scale=1.0, pred_mean=0.0, lambda_point=cfg.LAMBDA_POINT,
                     lambda_local_trend=cfg.LAMBDA_LOCAL_TREND, lambda_global_trend=cfg.LAMBDA_GLOBAL_TREND,
                     lambda_extended_trend=cfg.LAMBDA_EXTENDED_TREND, lambda_dir=cfg.LAMBDA_DIR, config=cfg,
                     indicator_optimizer=opt.indicator, inputs=base.inputs, outputs=base.outputs)
m.compile(optimizer=opt.main)
n = 64
X = np.random.default_rng(0).normal(size=(n, cfg.LOOKBACK, len(cfg.INPUT_SERIES))).astype(np.float32)
y = np.zeros((n, len(cfg.HORIZON_STEPS)), np.float32)
lc = np.ones((n,), np.float32)
et = np.zeros((n, len(cfg.EXTENDED_TREND_PERIODS)), np.float32)
train_ds, _ = create_datasets(cfg, X, y, lc, et, X, y, lc, et)
fn = m.make_train_function()
cf = fn.get_concrete_function(iter(train_ds)) if False else None
spec = train_ds.element_spec
conc = tf.function(m.train_step).get_concrete_function(spec)
nodes = sorted(f"{nd.op}|{nd.name}" for nd in conc.graph.as_graph_def().node)
ops = sorted(nd.op for nd in conc.graph.as_graph_def().node)
print("n_nodes", len(nodes), "nodes_sha", hashlib.sha256("\n".join(nodes).encode()).hexdigest()[:16],
      "ops_sha", hashlib.sha256("\n".join(ops).encode()).hexdigest()[:16],
      "n_weights", len(base.weights), "n_trainable", len(base.trainable_weights))
sys.stdout.flush()
