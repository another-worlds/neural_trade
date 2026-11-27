"""Check the purge between adjacent blocks with the package's own plan (tscv on the capacity_v1 layout; timed on
the repo's 30-day Binance file): the last label bar of a block (anchor + max(H) - 1) must be before the first
input bar of the next block (anchor - LOOKBACK), and no block may overlap another. Also the autocorrelation of a
real stored P(up) series (capacity_v1 control fold -96), which sets how persistent the predictions are."""
import numpy as np
import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.data.processor import DataProcessor
from neural_trade.data.plan import make_plan
from neural_trade.evaluation.frame import PredictionFrame


def check(cfg, folds):
    df, _ = DataProcessor(cfg).load_and_prepare_data()
    plan = make_plan(cfg, df)
    L, mh = cfg.LOOKBACK, max(cfg.HORIZON_STEPS)
    for f in folds:
        fo = plan.fold(f)
        names = ("train", "val", "cal", "test")
        msg = []
        for a, b in zip(names, names[1:]):
            A, B = plan.anchors[getattr(fo, a)], plan.anchors[getattr(fo, b)]
            last_label = A.max() + mh - 1
            first_input = B.min() - L
            msg.append(f"{a}->{b}: last label bar {last_label}, first input bar {first_input}, "
                       f"margin {first_input - last_label} bars")
        print(cfg.FOLD_LAYOUT, f, " | ".join(msg))


if __name__ == "__main__":
    c = Config()
    for k, v in dict(CSV_PATH="D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv", N_FOLDS=100,
                     MAX_SEQUENCE_COUNT=1500000, VAL_FRACTION=0.02, CAL_FRACTION=0.02).items():
        setattr(c, k, v)
    check(c, [-96, -92])
    c2 = Config()
    c2.CSV_PATH = "D:/Разобрать/nt/neural_trade/binance_btcusdt_1min_ccxt.csv"
    check(c2, [-1, -2])
    c3 = Config()
    for k, v in dict(CSV_PATH="D:/Разобрать/nt/neural_trade/binance_btcusdt_1min_ccxt.csv", FOLD_LAYOUT="timed",
                     TRAIN_MINUTES=7 * 1440, VAL_MINUTES=1440, CAL_MINUTES=1440, TEST_MINUTES=1440,
                     N_FOLDS=3, FOLD_SPACING_DAYS=5).items():
        setattr(c3, k, v)
    c3.validate()
    check(c3, [-1, 0])
    fr = PredictionFrame.load_npz("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/"
                                  "20261006T075146Z-61014d0-d9a2d6d3-control__f-96__s0/predictions_oos.npz")
    for h in fr.horizons:
        p = fr.prob(h, False) - fr.prob(h, False).mean()
        ac = [float(p[k:] @ p[:-k] / (p @ p)) for k in (1, 15, 60, 240)]
        print(h, "P(up) autocorrelation at lags 1/15/60/240:", np.round(ac, 3))
