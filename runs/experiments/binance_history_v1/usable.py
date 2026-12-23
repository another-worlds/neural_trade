"""What does the project's own data code make of the downloaded history? Nothing is trained or scored.

    PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 python usable.py <data folder>

Reads the open file with the project's loader and cleaning, lets it drop every window that touches a missing minute (GAP_POLICY "drop"), and counts the folds of
the night's layout (30 days of training, 20.8 + 20.8 days to choose and calibrate, 14,851 scored minutes) that fit when no two folds share a minute, and when only
their training minutes must differ. The same day on the other exchange is the same evidence (check.py: since 2021 the moves over 15 minutes correlate by 0.99), so it
also counts the folds whose scored days no network study has scored on Bitstamp. Writes out/usable.json."""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LAYOUT = dict(FOLD_LAYOUT="timed", TRAIN_MINUTES=43200, VAL_MINUTES=30000, CAL_MINUTES=30000, TEST_MINUTES=14851)
WHOLE, NEXT = 118_288, 44_553                             # minutes from one fold to the next: nothing shared; no training minute shared
# days that network studies scored on Bitstamp: USED of other_years_s3/plan.py (capacity_v1, acc_recheck_v1, loss_prune_v1, long_360d_stab), and the 15 blocks of that study
USED = [("2023-01-11", "2023-03-07"), ("2023-12-06", "2024-03-04"), ("2025-06-23", "2025-07-21")]


def seen():
    """(first, end) of every stretch of days scored before, in minutes."""
    k = lambda q: np.datetime64(q, "m").astype("int64")  # noqa: E731
    blocks = json.loads((HERE.parent / "other_years_s3/folds.json").read_text(encoding="utf-8"))
    return [(k(a), k(b)) for a, b in USED] + [(k(f["day"]), k(f["day"]) + 1440 + LAYOUT["TEST_MINUTES"]) for f in blocks]


def main(data):
    from neural_trade.core.config import Config
    from neural_trade.data.plan import make_plan
    from neural_trade.data.processor import DataProcessor
    base = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    out = {}
    df = None
    for name, step in (("nothing shared", WHOLE), ("no training minute shared", NEXT)):
        cfg = Config(**{**base, **LAYOUT, "CSV_PATH": str(data / "BTCUSDT_1m_2017-08-17_2025-07-20.csv"), "N_FOLDS": 200, "FOLD_SPACING_DAYS": step / 1440})
        if df is None:
            df, close = DataProcessor(cfg).load_and_prepare_data()
            out["rows_read"] = len(df)
            assert np.isfinite(close).all() and len(close) == len(df)
        plan = make_plan(cfg, df)
        when = df["Date"].to_numpy().astype("datetime64[m]")                # the decision bar of a window is the last bar before its anchor
        first = [str(when[plan.grid_anchors[n["test"]["first"]] - 1]) for n in plan.nominal]
        lost = [n["test"]["dropped"] / n["test"]["n"] for n in plan.nominal]
        at = np.array([np.datetime64(x, "m").astype("int64") for x in first])
        new = np.array([all(a + LAYOUT["TEST_MINUTES"] <= lo or a >= hi for lo, hi in seen()) for a in at])
        year = np.array([int(x[:4]) for x in first])
        out[name] = dict(folds=len(plan.folds), not_scored_before=int(new.sum()), by_year={int(y): int(new[year == y].sum()) for y in np.unique(year)},
                         first_scored=first[0], last_scored=first[-1], scored_minutes_lost_to_holes=dict(most=round(max(lost), 4), folds_above_one_percent=sum(x > .01 for x in lost)))
        out["holes"] = {k: v for k, v in plan.gaps.items() if k != "flat_runs"}
        out["frozen_prices"] = plan.gaps["flat_runs"]
    print(json.dumps(out, indent=1, default=str))
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "usable.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
