"""Does DIRECTION_DEEP_ZERO_INIT change the initial DIRECTION_SKIP kernels (RNG stream shift)?
Build gru_attention twice with seed 0 (control, deep_zero) on the CPU and compare skip kernels."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import neural_trade  # noqa: F401
import numpy as np
import tensorflow as tf
from neural_trade.core.config import Config
from neural_trade.models.registry import Models
from neural_trade.utils.seeding import seed_everything

def skips(deep_zero):
    cfg = Config.from_yaml('D:/Разобрать/nt/neural_trade/configs/default.yaml')
    cfg.DIRECTION_DEEP_ZERO_INIT = deep_zero
    tf.keras.backend.clear_session()
    seed_everything(0)
    m = Models.build('gru_attention', cfg)
    out = {}
    for w in m.weights:
        if '_skip' in w.name and 'kernel' in w.name:
            out[w.name.split('/')[0]] = w.numpy().reshape(-1)
    return out

a = skips(False); b = skips(True); c = skips(False)
for k in sorted(a):
    print(k, 'control', np.round(a[k], 3))
    print(k, 'deep0  ', np.round(b.get(k, np.full(8, np.nan)), 3))
    print(k, 'rebuild', np.round(c[k], 3), 'control==rebuild', np.allclose(a[k], c[k]), 'control==deep0', np.allclose(a[k], b.get(k, 0)))
