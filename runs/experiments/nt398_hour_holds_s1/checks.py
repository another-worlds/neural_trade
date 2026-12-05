"""nt398_hour_holds_s1: the checks before any result is read (README "Checks before any result is read", 1-4).

1. CQ-1 at cost 0 reproduces each of the 14 cells' stored backtest/sharpe_net and backtest/total_return (to 1e-9).
2. Every OOS anchor is a dev-fold anchor of its cell; timestamps and closes equal the CSV's; the CSV's sha256; the
   block ends before 2026-10-01; no CSV row after A-2's last anchor is kept in memory.
3. Causality: at 40 random anchors per block (numpy default_rng(39803)), r_240, r_1440, z_15, z_60, z_240, z_1440,
   the HAR score and the linear model's decision function (both holds), recomputed from the CSV rows up to the anchor
   alone, equal their full values (relative 1e-12); train labels end before the cal block, the cal block before OOS.
4. At the same anchors, RV_15, RV_60, RV_240 and RV_1440 equal an exact window sum (math.fsum) to a relative 1e-6 or
   an absolute 1e-16.
Check 5 (the engine) runs in run_screen.py after the arms. Writes checks.json; exit 1 on a failure. Computes no arm.
"""
import json
import math
import sys

import numpy as np

import nt398_lib as L

V = L.V


def rel(x, y):
    x, y = float(x), float(y)
    if x == y:
        return 0.0
    return abs(x - y) / max(abs(x), abs(y), 1e-300)


def main():
    out = {"pass_rule_commit": L.PASS_RULE_COMMIT, "csv_sha256": V.sha256_of(V.CSV)}
    ok_all = out["csv_sha256"] == V.CSV_SHA256
    m = L.Market398()
    out["last_row_kept"] = int(m.last_row)
    out["last_ts_kept"] = str(m.TS.iloc[-1])
    cut_ok = bool(len(m.C) == m.last_row + 1 and out["last_ts_kept"] < "2026-10-01")
    ok_all &= cut_ok
    rng = np.random.default_rng(39803)
    rows = []
    for c in L.CELLS0:
        bs = L.block_signals(c, m)
        bk = bs.block
        b = bk.meta["blocks"]
        n = b["test"]["n"]
        ext = bk.frame.meta["extra"]
        # ---- check 2
        anchors_ok = bool(np.array_equal(bk.a_oos, b["test"]["start"] + L.W + np.arange(n)))
        ts_csv = np.asarray([t.isoformat() for t in m.TS.iloc[bk.a_oos]], dtype=str)
        ts_ok = bool(np.array_equal(ts_csv, np.asarray(ext["anchor_timestamp"]).astype(str)))
        close_ok = bool(np.allclose(np.asarray(ext["bar_close"], float), m.C[bk.a_oos], rtol=0, atol=1e-9))
        bars_ok = bool(np.allclose(bk.bars.close, m.C[bk.a_oos], rtol=0, atol=1e-9)
                       and np.allclose(bk.bars.open, m.O[bk.a_oos], rtol=0, atol=1e-9))
        dev_ok = bool(str(ext["block"]) == "test" and str(bk.frame.split) == "dev" and bk.meta["engine"]["role"] == "dev"
                      and -10 <= bk.meta["engine"]["fold"] <= -2 and bk.meta["dataset"]["sha256"] == V.CSV_SHA256
                      and str(ts_csv[-1]) < "2026-10-01" and bk.a_oos[-1] <= m.last_row)
        breaks_ok = bk.bars.breaks is None
        # ---- check 1
        r0, _, _ = V.cq_default(bk, 0.0)
        d_sh = abs(r0.summary["sharpe_net"] - bk.scores["backtest/sharpe_net"])
        d_tr = abs(r0.summary["total_return"] - bk.scores["backtest/total_return"])
        # ---- check 3: block order (fits read only the past of the OOS block)
        order_ok = bool(bs.a_train[-1] + L.L388.STEP < bk.a_cal[0] and bk.a_cal[-1] < bk.a_oos[0])
        # ---- checks 3 and 4 at 40 random anchors
        idx = np.sort(rng.choice(n, size=40, replace=False))
        worst = {k: 0.0 for k in ("r240", "r1440", "z15", "z60", "z240", "z1440", "har", "lin60", "lin240")}
        worst.update(fsum_rel=0.0, fsum_abs=0.0)
        caus_ok, fsum_ok = True, True
        for i in idx:
            a = int(bk.a_oos[i])
            fe = L.features(m.C[: a + 1], m.hour[: a + 1], m.dow[: a + 1])
            pairs = [("r240", m.r[240][a], fe["r"][240][a]), ("r1440", m.r[1440][a], fe["r"][1440][a])]
            pairs += [(f"z{k}", m.z[k][a], fe["z"][k][a]) for k in (15, 60, 240, 1440)]
            pairs.append(("har", bs.har_oos[i], bs.har(fe["F"]["HARX"][a:a + 1])[0]))
            for H in L.HOLDS:
                pairs.append((f"lin{H}", bs.lin[H](m.LINX[a:a + 1])[0], bs.lin[H](fe["LINX"][a:a + 1])[0]))
            for k, x, y in pairs:
                d = rel(x, y)
                worst[k] = max(worst[k], d)
                caus_ok &= bool(np.isfinite(x) and np.isfinite(y) and d <= 1e-12)
            for k in (15, 60, 240, 1440):
                exact = math.fsum(float(v) * float(v) for v in m.F["r1"][a - k + 1: a + 1]) / k
                got = float(m.RV[k][a])
                d_abs = abs(got - exact)
                d_rel = d_abs / max(abs(exact), 1e-300)
                worst["fsum_rel"] = max(worst["fsum_rel"], d_rel)
                worst["fsum_abs"] = max(worst["fsum_abs"], d_abs)
                fsum_ok &= (d_rel <= 1e-6) or (d_abs <= 1e-16)
        good = (anchors_ok and ts_ok and close_ok and bars_ok and dev_ok and breaks_ok and order_ok and d_sh < 1e-9
                and d_tr < 1e-9 and caus_ok and fsum_ok)
        row = {"block": bk.key, "run_id": bk.run_id, "oos_first": str(ts_csv[0]), "oos_last": str(ts_csv[-1]),
               "n_oos": int(n), "anchors_ok": anchors_ok, "timestamps_ok": ts_ok, "closes_ok": close_ok,
               "bars_ok": bars_ok, "dev_ok": dev_ok, "no_breaks": breaks_ok, "cq1_abs_diff_sharpe": float(d_sh),
               "cq1_abs_diff_total_return": float(d_tr), "order_ok": order_ok,
               "train_last_label": str(m.TS.iloc[bs.a_train[-1] + L.L388.STEP]),
               "cal_first": str(m.TS.iloc[bk.a_cal[0]]), "cal_last": str(m.TS.iloc[bk.a_cal[-1]]),
               "causality_ok": bool(caus_ok), "fsum_ok": bool(fsum_ok), "worst_rel_diff": worst,
               "check_anchors": [int(x) for x in idx], "ok": bool(good)}
        rows.append(row)
        ok_all &= good
        print(f"{bk.key:>5} {row['oos_first']}..{row['oos_last']} anchors {anchors_ok} ts {ts_ok} closes {close_ok} "
              f"bars {bars_ok} dev {dev_ok} order {order_ok} |dSharpe| {d_sh:.1e} |dTR| {d_tr:.1e} causality {caus_ok} "
              f"fsum {fsum_ok} worst har {worst['har']:.1e} lin {max(worst['lin60'], worst['lin240']):.1e} "
              f"z {max(worst[k] for k in ('z15', 'z60', 'z240', 'z1440')):.1e} -> {'ok' if good else 'FAIL'}", flush=True)
    out["cut_ok"] = cut_ok
    out["blocks"] = rows
    out["all_ok"] = bool(ok_all)
    json.dump(out, open(L.HERE / "checks.json", "w", encoding="utf-8"), indent=1)
    print("csv sha256 ok:", out["csv_sha256"] == V.CSV_SHA256, "| cut at", out["last_ts_kept"], cut_ok,
          "| ALL CHECKS OK:", ok_all)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
