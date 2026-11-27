"""Fold layouts (calendar dates) of capacity_v1, loss_prune_v1, micro_l2 on the long file. No training."""
import json
import sys

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.experiments.dataset import data_layout

REPO = "D:/Разобрать/nt/neural_trade"
LONG = REPO + "/Bitcoin_BTCUSDT.csv"
SCEN = {
    "capacity_v1": dict(N_FOLDS=100, MAX_SEQUENCE_COUNT=1500000, VAL_FRACTION=0.02, CAL_FRACTION=0.02),
    "loss_prune_v1": dict(N_FOLDS=40, MAX_SEQUENCE_COUNT=1000000, VAL_FRACTION=0.02, CAL_FRACTION=0.02),
    "micro_l2": dict(N_FOLDS=2, MAX_SEQUENCE_COUNT=129600, VAL_FRACTION=0.1102, CAL_FRACTION=0.1102,
                     HORIZON_STEPS=[60, 120, 240], EXTENDED_TREND_PERIODS=[60, 120, 240]),
}
out = {}
for name, ov in SCEN.items():
    cfg = Config.from_yaml(REPO + "/configs/default.yaml")
    cfg.override(CSV_PATH=LONG, SHUFFLE_BUFFER=0, **ov)
    lay = data_layout(cfg)
    folds = []
    n = len(lay.folds)
    for i, f in enumerate(lay.folds):
        b = f["blocks"]
        folds.append({"fold_index": i - n, "fold_id": f["fold_id"],
                      **{f"{k}_first": b[k]["first_timestamp"] for k in b},
                      **{f"{k}_last": b[k]["last_timestamp"] for k in b},
                      **{f"{k}_n": b[k]["n"] for k in b}})
    out[name] = {"n_sequences": lay.n_sequences, "folds": folds}
    print(name, lay.n_sequences, len(folds), file=sys.stderr)
json.dump(out, open("D:/Разобрать/nt/acc_scratch/provenance/layouts.json", "w"), indent=1)
