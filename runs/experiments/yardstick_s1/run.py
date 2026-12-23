"""yardstick_s1: see SPEC.md. python run.py <processes> -> out/rows.json"""
import ctypes
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ["NT_BLOCK_TF"] = "1"
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
CK = "D:/Разобрать/nt/neural_trade/runs/scenarios/"
FORECAST = ("calibrated_quantile", "threshold_spike", "enhanced_multi_horizon", "liberal", "edge_over_cost", "net_edge_kelly", "vol_target", "vol_regime_long", "gated_ta")
PRICE = ("buy_and_hold", "ta_ma_cross", "ta_rsi", "ta_bollinger")
ARMS = {"A": {"control": "funnel_night_v1_screen", "skipfix": "funnel_night_v1_screen", "hygiene": "funnel_night_v1_screen", "hyg_noLET": "funnel_night_v1_attrib", "hyg_noTIN": "funnel_night_v1_attrib",
              "hyg_noVC": "funnel_night_v1_attrib"}, "B": {"control": "funnel_night_v1_confirm", "hygiene": "funnel_night_v1_confirm"}}


def cells():
    F, J = json.load(open(HERE.parent / "seriesnet_s1/folds.json", encoding="utf-8")), []
    for t, arms in ARMS.items():
        for f in F[t]:
            for i, (arm, study) in enumerate(arms.items()):
                d = sorted(glob.glob(f"{CK}{study}/*-{arm}__f{f}__s*"), key=lambda d: d.rsplit("__s", 1)[1])
                assert d, (t, f, arm)
                J.append((t, int(f), arm, d[0], FORECAST + (PRICE if i == 0 else ())))
    return J


def one(a):
    """Every strategy of one cell at both costs, by the project's own engine."""
    from neural_trade.experiments.scorer import BlockSignals, load_block
    from neural_trade.strategy import build_backtest_config, build_strategy, run_backtest
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    t, f, arm, d, names = a
    cal, _, _ = load_block(Path(d) / "predictions_cal.npz")
    oos, bars, extra = load_block(Path(d) / "predictions_oos.npz")
    S, out = BlockSignals.build(cal, oos), []
    for name in names:
        r = dict(set=t, fold=f, arm="-" if name in PRICE else arm, strategy=name, cell=Path(d).name)
        for c in (0.0, 10.0):
            u = run_backtest(S.oos, bars, build_strategy(name, None, calibration=S.cal), build_backtest_config({"bar_minutes": float(extra["bar_minutes"]), "fee_bps": c})).summary
            r[f"{c:.0f}"] = dict(sharpe=float(u["sharpe_net"]), growth=float(np.log1p(max(u["total_return"], -1 + 1e-9))), n=int(u["n_trades"]))
        out.append(r)
    return out


if __name__ == "__main__":
    t0, J = time.time(), cells()
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        R = [r for q in ex.map(one, J) for r in q]
    json.dump(R, open(HERE / "out/rows.json", "w"), indent=0)
    print(f"{len(J)} cells, {len(R)} backtests at two costs, {time.time() - t0:.0f} s")
