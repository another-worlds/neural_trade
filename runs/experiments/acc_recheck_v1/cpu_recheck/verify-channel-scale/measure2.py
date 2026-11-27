"""Second pass (verify-channel-scale): trained weights (meta_adjust + indicator logits copied
from the cell's weights.h5), seeds 0-4 at init on 2,048-window samples, per-channel tables,
and the window-start transient check (std over positions >= 10 only). CPU only."""
import json
import os
import time

import h5py
import numpy as np

import neural_trade  # noqa: F401
import tensorflow as tf
import yaml

from neural_trade.core.config import Config
from neural_trade.data.processor import DataProcessor
from neural_trade.indicators import Indicators, indicator_instances
from neural_trade.models.registry import Models
from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite

OUT = os.path.dirname(os.path.abspath(__file__))
CELL = ("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/"
        "20261006T075146Z-61014d0-d9a2d6d3-control__f-96__s0")
H5 = os.path.join(CELL, "weights.h5")
t0 = time.time()
raw = yaml.safe_load(open(os.path.join(CELL, "config.yaml"), encoding="utf-8"))
raw["CSV_PATH"] = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
cfg = Config.from_dict(raw)
dp = DataProcessor(cfg)
df, close = dp.load_and_prepare_data()
out = dp.prepare_datasets(df, close)
Xtr, Xte = out[0], out[4]
del df
print("data", Xtr.shape, Xte.shape, f"{time.time()-t0:.0f}s", flush=True)

names = []
for fam_name, insts in indicator_instances(cfg).items():
    fam = Indicators.get(fam_name)
    for i in range(len(insts)):
        for ch in fam.channels:
            names.append(f"{fam_name}{i}:{ch.name}")
names.append("raw_close")


def build(seed):
    tf.keras.backend.clear_session()
    seed_everything(seed)
    set_arithmetic_rewrite(cfg)
    m = Models.build(cfg.MODEL_NAME, cfg)
    return m


def sub_of(m):
    return tf.keras.Model(m.input, m.get_layer("learnable_indicators").output)


def load_trained(m):
    with h5py.File(H5, "r") as f:
        # learnable_indicators logits
        li = m.get_layer("learnable_indicators")
        g = f["learnable_indicators"]["learnable_indicators"]
        gm = f["model"]["learnable_indicators"]
        diffs = []
        for v in li.weights:
            key = v.name.split("/")[-1]
            val = np.array(g[key])
            diffs.append(float(np.abs(val - np.array(gm[key])).max()))
            v.assign(val)
        ma = m.get_layer("meta_adjust")
        k = np.array(f["meta_adjust"]["meta_adjust"]["kernel:0"])
        b = np.array(f["meta_adjust"]["meta_adjust"]["bias:0"])
        ma.set_weights([k, b])
    return max(diffs)


def stats(A, skip=0):
    C = A.shape[-1]
    flat = A[:, skip:, :].reshape(-1, C).astype(np.float64)
    return flat.std(axis=0), np.abs(flat).max(axis=0)


def summ(s, m):
    return dict(std_min=float(s.min()), std_median=float(np.median(s)), std_max=float(s.max()),
                n_std_gt10=int((s > 10).sum()), absmax=float(m.max()),
                argmin=names[int(s.argmin())], argmax=names[int(s.argmax())],
                argabsmax=names[int(m.argmax())], n_std_lt_0p1=int((s < 0.1).sum()),
                max_over_min=float(s.max() / s.min()))


res = {"names": names}
itr = np.sort(np.random.default_rng(12345).choice(len(Xtr), 2048, replace=False))
ite = np.sort(np.random.default_rng(54321).choice(len(Xte), 2048, replace=False))

# trained weights on the FULL train and test blocks
m = build(0)
init_logits = {v.name: float(v.numpy()) for v in m.get_layer("learnable_indicators").weights}
maxdiff = load_trained(m)
sub = sub_of(m)
Atr = sub.predict(Xtr, batch_size=512, verbose=0)
Ate = sub.predict(Xte, batch_size=512, verbose=0)
s_tr, m_tr = stats(Atr)
s_te, m_te = stats(Ate)
s_tr10, m_tr10 = stats(Atr, 10)
ratio = s_te / s_tr
res["trained"] = dict(h5_top_vs_nested_maxdiff=maxdiff, train_all=summ(s_tr, m_tr), test_all=summ(s_te, m_te),
                      train_skip10=summ(s_tr10, m_tr10),
                      ratio_median=float(np.median(ratio)),
                      ratio_q10_q90=[float(np.quantile(ratio, .1)), float(np.quantile(ratio, .9))],
                      per_channel={n: [float(a), float(b), float(c)] for n, a, b, c in zip(names, s_tr, s_te, m_tr)})
# block bootstrap of the ratio median (block 80 windows)
brng = np.random.default_rng(7)
bt = []
for _ in range(200):
    i1 = (brng.integers(0, len(Atr) // 80, len(Atr) // 80)[:, None] * 80 + np.arange(80)).ravel()
    i2 = (brng.integers(0, len(Ate) // 80, len(Ate) // 80)[:, None] * 80 + np.arange(80)).ravel()
    a, _ = stats(Atr[i1]); b, _ = stats(Ate[i2])
    bt.append(np.median(b / a))
res["trained"]["ratio_median_ci95"] = [float(np.quantile(bt, .025)), float(np.quantile(bt, .975))]
print("trained", json.dumps({k: v for k, v in res["trained"].items() if k != "per_channel"}, indent=1), flush=True)
del Atr, Ate

# seeds 0..4 at init on 2,048 train + 2,048 test windows
for seed in range(5):
    m = build(seed)
    sub = sub_of(m)
    A = sub.predict(Xtr[itr], batch_size=512, verbose=0)
    B = sub.predict(Xte[ite], batch_size=512, verbose=0)
    s, mx = stats(A)
    sb, mb = stats(B)
    s10, m10 = stats(A, 10)
    meta = tf.keras.Model(m.input, m.get_layer("meta_adjust").output).predict(Xtr[itr], batch_size=512, verbose=0)
    r = dict(train_2048=summ(s, mx), test_2048=summ(sb, mb), train_2048_skip10=summ(s10, m10),
             ratio_median=float(np.median(sb / s)),
             meta_adjust_absmean=float(np.abs(meta).mean()), meta_adjust_absmax=float(np.abs(meta).max()),
             per_channel={n: [float(a), float(b), float(c)] for n, a, b, c in zip(names, s, sb, mx)})
    res[f"init_s{seed}"] = r
    print(f"init_s{seed}", json.dumps({k: v for k, v in r.items() if k != "per_channel"}), flush=True)

with open(os.path.join(OUT, "results2.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=1)
print(f"done {time.time()-t0:.0f}s", flush=True)
