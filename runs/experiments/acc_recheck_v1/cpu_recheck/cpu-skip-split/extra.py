"""Per cell and horizon: the AUC of the skip part at the INITIAL kernel (initk.json) on the OOS block, the BCE
gradient direction of the skip kernel on the cal block at the stored weights (mean of (label - p) * features over
masked rows: the direction training would still push it), and its cosine with the kernel's actual movement and
with the trained lr8 kernel."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import neural_trade  # noqa: F401
from neural_trade.experiments.scorer import load_block
from neural_trade.metrics.direction_labels import direction_labels_np

sys.path.insert(0, str(Path(__file__).parent))
from common import H, binance_cells, seed_cells, load_csv, align_anchors, window_features

HERE = Path(__file__).parent
init = {(r["group"], r["fold"], r["seed"]): r for r in json.load(open(HERE / "initk.json"))}
split = {(r["group"], r["fold"], r["seed"]): r for r in json.load(open(HERE / "split_cells.json"))}


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


out = []
for c in binance_cells() + seed_cells():
    key = (c["group"], c["fold"], c["seed"])
    d = c["dir"]
    df = load_csv(c["csv"])
    zo = np.load(d / "predictions_oos.npz", allow_pickle=True)
    zc = np.load(d / "predictions_cal.npz", allow_pickle=True)
    fo, _, _ = load_block(d / "predictions_oos.npz")
    fc, _, _ = load_block(d / "predictions_cal.npz")
    scale = float(zo["pred_scale"])
    Fo = window_features(df, align_anchors(df, zo), scale)
    Fc = window_features(df, align_anchors(df, zc), scale)
    lo = direction_labels_np(fo.y, fo.last_close, 5.0)
    lc = direction_labels_np(fc.y, fc.last_close, 5.0)
    rec = dict(group=c["group"], fold=c["fold"], seed=c["seed"], h={})
    for h in H:
        k0 = np.asarray(init[key]["h"][h]["init"])
        k1 = np.asarray(init[key]["h"][h]["trained"])
        lab, m = lo[h]
        labc, mc = lc[h]
        pc = np.asarray(zc["direction_prob__" + h], float)
        g = ((labc - pc)[mc, None] * Fc[mc]).mean(0)
        k8 = np.asarray(split[key]["h"][h]["lr8_kernel_raw"])
        rec["h"][h] = dict(auc_skip_init=float(roc_auc_score(lab[m] > 0.5, (Fo @ k0)[m])),
                           auc_skip_trained=float(roc_auc_score(lab[m] > 0.5, (Fo @ k1)[m])),
                           cos_move_vs_calgrad=cos(k1 - k0, g), cos_move_vs_lr8=cos(k1 - k0, k8),
                           cos_init_vs_lr8=cos(k0, k8), cos_trained_vs_lr8=cos(k1, k8),
                           calgrad=g.tolist())
    print(key, " | ".join("%s init %.3f trained %.3f cos(move,grad) %+.2f cos(move,lr8) %+.2f cos(k,lr8) %+.2f" % (
        h, rec["h"][h]["auc_skip_init"], rec["h"][h]["auc_skip_trained"], rec["h"][h]["cos_move_vs_calgrad"],
        rec["h"][h]["cos_move_vs_lr8"], rec["h"][h]["cos_trained_vs_lr8"]) for h in H), flush=True)
    out.append(rec)
json.dump(out, open(HERE / "extra.json", "w"), indent=1)
