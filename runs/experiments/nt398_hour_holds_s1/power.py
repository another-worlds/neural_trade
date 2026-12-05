"""nt398_hour_holds_s1: the power inputs of the pass rule, computed BEFORE the rule from fitting data only.

For each of the 14 dev blocks this reads the fold's own training block (the HAR logistic's fit, as NT-388) and
calibration block (every threshold), and simulates each rule's entries on the CALIBRATION block's bars alone, as the
engine would on that block (one position at a time, a time exit after H bars, an EOW close at the block's last bar).
It never indexes a bar of an OOS block: every row read is at or before the calibration block's last anchor, and a
trade that would run past that anchor is closed there (EOW), as on any block. No side is applied: each trade's move
enters only as its square (the noise of a side that is independent of the move), so no edge of any rule is computed.

Outputs power.json next to this file and prints the table the pass rule quotes. Run with CUDA_VISIBLE_DEVICES=-1,
PYTHONIOENCODING=utf-8 and PYTHONPATH=<this worktree>/src, from this folder.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nt388_big_moves_s1"))
import nt388_lib as L388  # noqa: E402  (vol_sizing_s1's cells and CSV; NT-388's price features and HAR fit)

V = L388.V
W = V.W
OOS_N = 14_851
CAL_N = 30_000
HOLDS = (60, 240)
LOOK = {60: 240, 240: 1440}          # the trailing-return lookback per hold (4 h and 24 h)
Q_GATE = 0.20                         # HAR gate: the top fifth of the cal block's score
P_Z = 0.80                            # REV: |z| at least its cal 0.8 quantile
CELLS0 = [c for c in V.CELLS if c[3] == 0]   # one cell per block (every arm is price-only)


def entries(cond: np.ndarray, hold: int):
    """Entry and exit bars of a one-position rule on a block of len(cond) bars, as run_backtest does it: a flat bar
    t <= n - 2 with cond[t] enters at t + 1; a time exit fills at bar e + hold; the book is flat at that bar's close
    and may decide again there; a trade with e + hold > n - 1 is closed at the last bar (EOW)."""
    n = len(cond)
    idx = np.flatnonzero(cond[: n - 1])
    out = []
    t = 0
    while True:
        k = np.searchsorted(idx, t)
        if k >= len(idx):
            break
        t = int(idx[k])
        e = t + 1
        x = e + hold
        if x <= n - 1:
            out.append((e, x, 0))
            t = x
        else:
            out.append((e, n - 1, 1))
            break
    return np.asarray(out, int).reshape(-1, 3)


def main():
    m = L388.Market388()
    df_open = __import__("pandas").read_csv(V.CSV, usecols=["open"])["open"].to_numpy(float)
    lc = np.log(m.C)
    rv1440 = m.F["RV"][1440]
    rules = []
    for H in HOLDS:
        rules += [("MOM", H), ("MOMG", H), ("REV", H), ("LONG", H), ("LONGG", H), ("LONGZ", H)]
    acc = {f"{r}@{H}": {"n": [], "s2": [], "abs": [], "eow": 0, "blocks": []} for r, H in rules}
    rows = []
    for c in CELLS0:
        meta = json.load(open(V.MAIN / "runs/scenarios" / c[1] / c[4] / "meta.json", encoding="utf-8"))
        b = meta["blocks"]
        har, a_train = m.har_fit(b["train"])
        a_cal = b["cal"]["start"] + W + np.arange(b["cal"]["n"])
        a_oos0 = b["test"]["start"] + W
        assert a_cal[-1] < a_oos0 and a_train[-1] + L388.STEP < a_cal[0], c
        assert len(a_cal) == CAL_N
        har_cal = har(m.F["HARX"][a_cal])
        tau = float(np.quantile(har_cal[np.isfinite(har_cal)], 1.0 - Q_GATE))
        gate = np.isfinite(har_cal) & (har_cal >= tau)
        o_cal = df_open[a_cal]
        c_last = m.C[a_cal[-1]]
        rows.append({"block": f"{c[0]}{c[2]}", "cal_first": str(m.TS.iloc[a_cal[0]]), "cal_last": str(m.TS.iloc[a_cal[-1]]),
                     "har_tau_q20": tau})
        for H in HOLDS:
            Lb = LOOK[H]
            r_L = lc[a_cal] - lc[a_cal - Lb]
            z = r_L / (np.sqrt(rv1440[a_cal]) * math.sqrt(Lb))
            zt = float(np.quantile(np.abs(z[np.isfinite(z)]), P_Z))
            zf = np.isfinite(z) & (np.abs(z) >= zt)
            side_ok = np.isfinite(r_L) & (r_L != 0)
            conds = {"MOM": side_ok, "MOMG": side_ok & gate, "REV": side_ok & zf,
                     "LONG": np.ones(CAL_N, bool), "LONGG": gate, "LONGZ": zf}
            for r, cond in conds.items():
                tr = entries(cond, H)
                # the move of each trade, from the entry bar's open to the exit bar's open (EOW: the last close)
                ex = np.where(tr[:, 2] == 1, c_last, o_cal[np.minimum(tr[:, 1], CAL_N - 1)])
                mv = ex / o_cal[tr[:, 0]] - 1.0
                a = acc[f"{r}@{H}"]
                a["n"].append(len(tr))
                a["s2"].append(float(np.sum((1e4 * mv) ** 2)))
                a["abs"].append(float(np.sum(np.abs(1e4 * mv))))
                a["eow"] += int(tr[:, 2].sum())
                a["blocks"].append(f"{c[0]}{c[2]}")
            rows[-1][f"rev_absz_q80_H{H}"] = zt
    scale = OOS_N / CAL_N
    t13 = float(stats.t.ppf(0.975, len(CELLS0) - 1))
    out = {"note": "fitting blocks only (train: HAR fit; cal: thresholds and the simulated entries); no OOS bar read; "
                   "no side applied (each trade's move enters as its square)",
           "oos_n": OOS_N, "cal_n": CAL_N, "scale_cal_to_oos": scale, "q_gate": Q_GATE, "p_z": P_Z, "lookback": LOOK,
           "blocks": rows, "rules": {}}
    print(f"{'rule':>10} {'trades/OOS block':>16} {'total (14)':>10} {'per day':>8} {'RMS bps':>8} {'mean|m| bps':>11} "
          f"{'hw boot':>8} {'hw fold-t':>9}")
    for key, a in acc.items():
        n = np.asarray(a["n"], float)
        s2 = np.asarray(a["s2"], float)
        N = n.sum()
        rms = math.sqrt(s2.sum() / N)
        mabs = float(np.sum(a["abs"]) / N)
        n_oos_block = n * scale                    # expected trades per OOS block (same rate per bar)
        N_oos = n_oos_block.sum()
        se_pooled = math.sqrt(s2.sum() * scale) / N_oos  # sum of squares scales with the trades
        hw_boot = 1.96 * se_pooled
        se_b = np.sqrt(s2 * scale) / np.maximum(n_oos_block, 1e-9)
        hw_fold = t13 * math.sqrt(np.mean(se_b ** 2)) / math.sqrt(len(n))
        per_day = N_oos / (len(n) * OOS_N / 1440)
        out["rules"][key] = {"trades_per_oos_block": float(n_oos_block.mean()), "trades_total_14": float(N_oos),
                             "trades_per_day": float(per_day), "rms_move_bps": rms, "mean_abs_move_bps": mabs,
                             "hw95_boot_bps": float(hw_boot), "hw95_fold_t_bps": float(hw_fold),
                             "cal_trades_by_block": a["n"], "eow_trades_cal": a["eow"]}
        print(f"{key:>10} {n_oos_block.mean():16.1f} {N_oos:10.0f} {per_day:8.2f} {rms:8.1f} {mabs:11.1f} "
              f"{hw_boot:8.2f} {hw_fold:9.2f}")
    json.dump(out, open(HERE / "power.json", "w", encoding="utf-8"), indent=1)
    print("power.json written")


if __name__ == "__main__":
    main()
