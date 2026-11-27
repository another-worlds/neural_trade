import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import neural_trade  # noqa: F401  (CUDA DLLs before tensorflow)
from neural_trade.core.config import Config
from neural_trade.models.registry import Models
import tensorflow as tf

cfg = Config.from_yaml('D:/Разобрать/nt/neural_trade/configs/default.yaml') if hasattr(Config, 'from_yaml') else Config()
for name in ('gru_attention', 'gru_small', 'linear_indicators'):
    cfg.MODEL_NAME = name
    try:
        m = Models.build(name, cfg) if hasattr(Models, 'build') else Models.get(name)(cfg)
    except Exception as e:
        print(name, 'build failed', repr(e)[:300]); continue
    tr = sum(int(tf.size(w)) for w in m.trainable_weights)
    print(name, 'trainable params', tr)
    if name == 'gru_attention':
        big = sorted(((int(tf.size(w)), w.name) for w in m.trainable_weights), reverse=True)[:6]
        print('  largest:', big)
