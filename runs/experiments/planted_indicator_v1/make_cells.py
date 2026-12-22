"""planted_indicator_v1: one scenario YAML per cell, and its line in the night's queue (SPEC "Arm, folds, seeds").

Run: python make_cells.py <arm> [<json overrides>]    e.g.  python make_cells.py default
The arm `default` is the shipped network with no override; another arm needs its own SPEC amendment first.
"""
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
DATA = "D:/Разобрать/nt/nt_hyp_data/planted"
STARTS = ["2025-10-27T16:46:00", "2025-11-27T15:19:00", "2025-12-28T13:52:00", "2026-01-28T12:25:00", "2026-02-28T10:58:00",
          "2026-03-31T09:31:00", "2026-05-01T08:04:00", "2026-06-01T06:37:00", "2026-07-02T05:10:00", "2026-07-22T20:12:00"]
# (market, fold, seed) in running order: every market gets one cell first
CELLS = [("X20", -9, 1), ("X35", -8, 5), ("R10", -10, 7), ("N0", -8, 10), ("X20", -7, 2), ("X20", -5, 3), ("X20", -3, 4),
         ("X35", -4, 6), ("R10", -6, 8), ("R10", -2, 9), ("N0", -4, 11)]


def spec(arm, market, fold, seed, overrides):
    name = f"{arm}_{market}"
    return dict(schema_version=1, name="planted_indicator_v1",
                description="hyp_night_v1: a network on a market with a planted rule (SPEC.md). One cell.",
                base_config=str(WT / "configs/default.yaml").replace("\\", "/"),
                overrides=dict(CSV_PATH=f"{DATA}/{market}.csv", FOLD_LAYOUT="timed", TRAIN_MINUTES=43200, VAL_MINUTES=30000,
                               CAL_MINUTES=30000, TEST_MINUTES=14851, FOLD_STARTS=STARTS, N_FOLDS=10, SHUFFLE_BUFFER=0,
                               BATCH_SIZE=1024, EPOCHS=14),
                variants={name: overrides}, folds=[fold], seeds=[seed],
                strategy=dict(name="calibrated_quantile", params={}), backtest={},
                run=dict(calibrate=True, save_artifacts=True))


if __name__ == "__main__":
    arm, over = sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    out = HERE / "cell_specs"
    out.mkdir(exist_ok=True)
    lines = []
    for market, fold, seed in CELLS:
        p = out / f"{arm}_{market}_f{fold}_s{seed}.yaml"
        p.write_text(yaml.safe_dump(spec(arm, market, fold, seed, over), sort_keys=False, allow_unicode=True), encoding="utf-8")
        lines.append(json.dumps(dict(id=f"planted_{arm}_{market}_f{fold}", study="planted_indicator_v1", est_min=6.5,
                                     timeout_min=45, spec=str(p).replace("\\", "/")), ensure_ascii=False))
    print("\n".join(lines))
