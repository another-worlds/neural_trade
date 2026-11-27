"""Fold layout of the Binance BTC/USDT file with the package's own loader and split code (CPU, no windows built).

usage: python layout.py <out.json> [KEY=VALUE ...]   (values parsed as YAML)
"""
import json
import sys
import time

import neural_trade  # noqa: F401  (before tensorflow; puts CUDA DLLs on PATH)
import yaml

from neural_trade.core.config import Config
from neural_trade.experiments.dataset import data_layout, dataset_fingerprint

REPO = "D:/Разобрать/nt/neural_trade"
BIN = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"

base = Config.from_yaml(f"{REPO}/configs/default.yaml")
over = dict(CSV_PATH=BIN, FOLD_LAYOUT="timed", TRAIN_MINUTES=43200.0, VAL_MINUTES=30000.0, CAL_MINUTES=30000.0,
            TEST_MINUTES=14851.0, FOLD_SPACING_DAYS=14851.0 / 1440.0, N_FOLDS=40, SHUFFLE_BUFFER=0, BATCH_SIZE=1024,
            EPOCHS=14)
for arg in sys.argv[2:]:
    k, v = arg.split("=", 1)
    over[k] = yaml.safe_load(v)
d = base.to_dict() if hasattr(base, "to_dict") else {f: getattr(base, f) for f in base.field_names()}
d.update(over)
cfg = Config(**{k: v for k, v in d.items() if k in set(Config.field_names())})
cfg.validate() if hasattr(cfg, "validate") else None
t0 = time.time()
fp = dataset_fingerprint(cfg)
lay = data_layout(cfg)
print("overrides:", json.dumps(over))
print("fingerprint:", json.dumps(fp, default=str))
print("n_sequences:", lay.n_sequences, "usable folds:", lay.n_folds, f"({time.time() - t0:.1f}s)")
rows = []
for i, f in enumerate(lay.folds):
    idx = i - lay.n_folds
    b = f["blocks"]
    role = "test" if idx == -1 else "dev"
    rows.append(dict(FOLD_INDEX=idx, fold_id=f["fold_id"], role=role, gap=f["gap"],
                     planned_start=f.get("planned_start"),
                     **{f"{n}_{k}": b[n][k] for n in ("train", "val", "cal", "test")
                        for k in ("n", "first_timestamp", "last_timestamp", "n_dropped")}))
    print(f"{idx:>4} id{f['fold_id']:>3} {role:4} gap {f['gap']} | train {b['train']['n']:>6} "
          f"{b['train']['first_timestamp'][:16]}..{b['train']['last_timestamp'][:16]} | val {b['val']['n']:>6} "
          f"{b['val']['first_timestamp'][:16]}..{b['val']['last_timestamp'][:16]} | cal {b['cal']['n']:>6} "
          f"{b['cal']['first_timestamp'][:16]}..{b['cal']['last_timestamp'][:16]} | test {b['test']['n']:>6} "
          f"{b['test']['first_timestamp'][:16]}..{b['test']['last_timestamp'][:16]} | dropped "
          f"{sum(b[n]['n_dropped'] for n in b)}")
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    json.dump(dict(overrides=over, fingerprint=fp, n_sequences=lay.n_sequences, folds=rows), fh, indent=1,
              default=str)
