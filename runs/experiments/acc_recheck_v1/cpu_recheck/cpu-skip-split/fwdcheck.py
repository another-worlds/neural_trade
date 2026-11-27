"""Forward-pass check: rebuild each cell's model from config.yaml + weights.h5 (current code), run it on an
evenly spaced subsample of the OOS block, read the tower logit and the skip logit layers, and compare
(1) the model's skip logit with the numpy skip part (features x kernel) and (2) tower + skip with the stored
raw direction logit (logit of direction_prob__h)."""
import json
import sys
from pathlib import Path

import numpy as np

import neural_trade  # noqa: F401  (CUDA DLLs / env before TF)
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.registries.models import Models
from neural_trade.training.artifacts import _pin_legacy_input

sys.path.insert(0, str(Path(__file__).parent))
from common import H, binance_cells, seed_cells, load_csv, skip_kernels, align_anchors, window_features, \
    model_windows, train_vol_scale, logit

N_SUB = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
cells = binance_cells() + seed_cells()
out = []
for c in cells:
    d = c["dir"]
    df = load_csv(c["csv"])
    z = np.load(d / "predictions_oos.npz", allow_pickle=True)
    a = align_anchors(df, z)
    scale = float(z["pred_scale"])
    vs, off = train_vol_scale(df, d, a)
    idx = np.linspace(0, len(a) - 1, N_SUB).astype(int)
    rec = dict(group=c["group"], fold=c["fold"], seed=c["seed"], cell=d.name, vol_scale=vs, anchor_offset=off)
    try:
        cfg = Config.from_yaml(d / "config.yaml")
        cfg = _pin_legacy_input(cfg, d / "config.yaml")
        tf.keras.backend.clear_session()
        model = Models.build(cfg.MODEL_NAME, cfg)
        model.load_weights(str(d / "weights.h5"), by_name=True)
        outs = []
        for h in H:
            outs += [model.get_layer(f"direction_{h}_logit").output, model.get_layer(f"direction_{h}_skip").output,
                     model.get_layer(f"direction_{h}").output]
        sub = tf.keras.Model(model.inputs, outs)
        X = model_windows(df, a[idx], scale, vs)
        res = sub.predict(X, batch_size=256, verbose=0)
        K = skip_kernels(d)
        F = window_features(df, a[idx], scale)
        for i, h in enumerate(H):
            tower, skipm, prob = (np.asarray(r, np.float64).reshape(-1) for r in res[3 * i:3 * i + 3])
            p_st = np.asarray(z["direction_prob__" + h])[idx]
            lg_st = logit(np.clip(p_st, 1e-12, 1 - 1e-12))
            skip_np = F @ K[h]
            sat = (p_st <= 0) | (p_st >= 1)
            ok = ~sat
            rec[h] = dict(
                max_err_skip_np_vs_model=float(np.max(np.abs(skip_np - skipm))),
                max_err_prob_model_vs_stored=float(np.max(np.abs(prob - p_st))),
                max_err_logit_tower_plus_skip_vs_stored=float(np.max(np.abs(tower[ok] + skipm[ok] - lg_st[ok]))),
                p99_err_logit=float(np.quantile(np.abs(tower[ok] + skipm[ok] - lg_st[ok]), 0.99)),
                max_err_deep_np_vs_model_tower=float(np.max(np.abs((lg_st[ok] - skip_np[ok]) - tower[ok]))),
                corr_tower_model_vs_deep_np=float(np.corrcoef(lg_st[ok] - skip_np[ok], tower[ok])[0, 1]),
                n_saturated=int(sat.sum()), sd_skip=float(skipm.std()), sd_tower=float(tower.std()))
        rec["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        rec["status"] = f"error: {type(e).__name__}: {e}"[:500]
    print(json.dumps(rec), flush=True)
    out.append(rec)
json.dump(out, open(Path(__file__).parent / "fwdcheck.json", "w"), indent=1)
