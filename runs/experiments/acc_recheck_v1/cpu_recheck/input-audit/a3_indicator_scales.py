"""input-audit A3: per-channel scale of the LearnableIndicators output (initial, untrained weights) on the
capacity_v1 fold -96 TRAIN and TEST windows, and the share of each channel's 60-step sequence that is EWMA
warm-up. No training. CPU only. Output: out_a3.json.
"""
import json
from pathlib import Path

import numpy as np

import neural_trade  # noqa: F401
import tensorflow as tf
from neural_trade.core.config import Config
from neural_trade.data.processor import DataProcessor
from neural_trade.data.plan import make_plan
from neural_trade.data.windowing import frame_series, make_multichannel_windows
from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler
from neural_trade.models.registry import Models

REPO = Path("D:/Разобрать/nt/neural_trade")
OUT = Path(__file__).with_name("out_a3.json")
cfg = Config.from_yaml(REPO / "configs/default.yaml").override(
    CSV_PATH=str(REPO / "Bitcoin_BTCUSDT.csv"), N_FOLDS=100, MAX_SEQUENCE_COUNT=1500000,
    VAL_FRACTION=0.02, CAL_FRACTION=0.02, SHUFFLE_BUFFER=0, BATCH_SIZE=1024, EPOCHS=14, SEED=0)
tf.random.set_seed(0)
dp = DataProcessor(cfg)
df, close = dp.load_and_prepare_data()
plan = make_plan(cfg, df)
f = plan.fold(-96)
rng = np.random.default_rng(0)
tr_idx = np.sort(rng.choice(f.train, 2048, replace=False))
te_idx = np.sort(rng.choice(f.test, 2048, replace=False))
series = frame_series(cfg, df)
anchors = plan.anchors
Xtr = make_multichannel_windows(cfg, series, cfg.LOOKBACK, anchors=anchors[tr_idx])
Xte = make_multichannel_windows(cfg, series, cfg.LOOKBACK, anchors=anchors[te_idx])
close64 = close.astype(np.float64)
ytr_full = np.stack([close64[anchors[f.train] + h - 1] - close64[anchors[f.train] - 1] for h in cfg.HORIZON_STEPS], 1)
ts = fit_target_scaler(ytr_full)
# volume scale: train-mean over ALL train windows' volume channel = mean of the volume series over train span (approx by sample)
norm = WindowNormalizer.fit("window_relative", Xtr, ts, input_series=cfg.INPUT_SERIES)
lc_tr = Xtr[:, -1, cfg.INPUT_SERIES.index("close")]
lc_te = Xte[:, -1, cfg.INPUT_SERIES.index("close")]
Ntr = norm.transform(Xtr, lc_tr)
Nte = norm.transform(Xte, lc_te)

model = Models.build(cfg.MODEL_NAME, cfg)
ind_layer = model.get_layer("learnable_indicators")
sub = tf.keras.Model(model.inputs, ind_layer.output)
Itr = sub.predict(Ntr, batch_size=256, verbose=0)
Ite = sub.predict(Nte, batch_size=256, verbose=0)
names = []
for fam, insts, varmaps in ind_layer._families:
    n_out = None
    names.append((fam.name, len(varmaps)))
res = {"n_channels": int(Itr.shape[-1]), "families_instances": names,
       "input_abs_max_train_by_series": dict(zip(cfg.INPUT_SERIES, np.abs(Ntr).max(axis=(0, 1)).round(3).tolist())),
       "input_abs_max_test_by_series": dict(zip(cfg.INPUT_SERIES, np.abs(Nte).max(axis=(0, 1)).round(3).tolist())),
       "input_std_close_train_test": [float(Ntr[..., 3].std()), float(Nte[..., 3].std())],
       "vol_channel_mean_train_test": [float(Ntr[..., 4].mean()), float(Nte[..., 4].mean())],
       "vol_channel_p99_train_test": [float(np.percentile(Ntr[..., 4], 99)), float(np.percentile(Nte[..., 4], 99))]}
sd_tr = Itr.reshape(-1, Itr.shape[-1]).std(0)
sd_te = Ite.reshape(-1, Ite.shape[-1]).std(0)
mx = np.abs(Itr).reshape(-1, Itr.shape[-1]).max(0)
mean_tr = Itr.reshape(-1, Itr.shape[-1]).mean(0)
res["channel_std_train_min_med_max"] = [float(sd_tr.min()), float(np.median(sd_tr)), float(sd_tr.max())]
res["channel_absmax_train_max"] = float(mx.max())
res["channel_absmean_train_max"] = float(np.abs(mean_tr).max())
res["channel_std_ratio_test_over_train_pctl_5_50_95"] = np.percentile(sd_te / (sd_tr + 1e-12), [5, 50, 95]).round(3).tolist()
res["n_channels_std_over_10"] = int((sd_tr > 10).sum())
res["n_channels_std_below_0.1"] = int((sd_tr < 0.1).sum())
# per-step variability: the first 20 steps vs the last 20 steps (warm-up artefacts make early steps differ)
early = Itr[:, :20, :].reshape(-1, Itr.shape[-1]).std(0)
late = Itr[:, -20:, :].reshape(-1, Itr.shape[-1]).std(0)
res["channel_std_early20_over_late20_pctl_5_50_95"] = np.percentile(early / (late + 1e-12), [5, 50, 95]).round(3).tolist()
res["param_count"] = int(model.count_params())
OUT.write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, indent=1, default=str))
