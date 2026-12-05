"""nt388_big_moves_s1: the checks before any result is read (README "Checks before any result is read", 1-4).

1. CQ-1 at cost 0 reproduces every cell's stored backtest/sharpe_net and backtest/total_return (to 1e-9).
2. Every OOS anchor is a dev-fold anchor of its cell; timestamps and closes equal the CSV's; the CSV's sha256; the
   block ends before 2026-10-01.
3. Causality: at 40 random anchors per block (numpy default_rng(38803)), the HAR score, RV_60 and z recomputed from the
   CSV rows up to the anchor alone equal their full-file values (relative 1e-12); train labels end before the cal
   block, and the cal block ends before the OOS block.
4. At the same anchors, the four RV_k equal an exact window sum (math.fsum) to a relative 1e-6 or an absolute 1e-16.
Check 5 (the engine) runs in run_screen.py after the arms. Prints differences only; writes checks.json; exit 1 on a
failure.
"""
import json
import math
import sys

import numpy as np

import nt388_lib as L

V = L.V


def close_rel(a, b, rel):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all(np.abs(a - b) <= rel * np.maximum(np.abs(a), np.abs(b))))


def main():
    out = {"pass_rule_commit": L.PASS_RULE_COMMIT, "csv_sha256": V.sha256_of(V.CSV)}
    ok_all = out["csv_sha256"] == V.CSV_SHA256
    m = L.Market388()
    rng = np.random.default_rng(38803)
    rows, seen_blocks = [], set()
    for c in L.CELLS:
        cs = L.cell_signals(c, m)
        cell = cs.cell
        meta, b = cell.meta, cell.meta["blocks"]
        n = b["test"]["n"]
        ext = cell.frame.meta["extra"]
        # ---- check 2 (vol_sizing_s1 checks.py check 3)
        anchors_ok = bool(np.array_equal(cell.a_oos, b["test"]["start"] + L.W + np.arange(n)))
        ts_csv = np.asarray([t.isoformat() for t in m.TS.iloc[cell.a_oos]], dtype=str)
        ts_ok = bool(np.array_equal(ts_csv, np.asarray(ext["anchor_timestamp"]).astype(str)))
        close_ok = bool(np.allclose(np.asarray(ext["bar_close"], float), m.C[cell.a_oos], rtol=0, atol=1e-9))
        dev_ok = bool(str(ext["block"]) == "test" and str(cell.frame.split) == "dev" and meta["engine"]["role"] == "dev"
                      and -10 <= meta["engine"]["fold"] <= -2 and meta["dataset"]["sha256"] == V.CSV_SHA256
                      and str(ts_csv[-1]) < "2026-10-01" and meta["engine"]["params"].get("VARIANCE_CONTEXT") is True)
        breaks_ok = cell.bars.breaks is None
        # ---- check 1 (vol_sizing_s1 checks.py check 1)
        r0, _, _ = V.cq_default(cell, 0.0)
        d_sh = abs(r0.summary["sharpe_net"] - cell.scores["backtest/sharpe_net"])
        d_tr = abs(r0.summary["total_return"] - cell.scores["backtest/total_return"])
        # ---- check 3: block order (fits read only the past of the OOS block)
        order_ok = bool(cs.a_train[-1] + L.STEP < cell.a_cal[0] and cell.a_cal[-1] < cell.a_oos[0])
        row = {"cell": f"{cell.block} s{cell.seed}", "run_id": cell.run_id, "oos_first": str(ts_csv[0]),
               "oos_last": str(ts_csv[-1]), "n_oos": int(n), "anchors_ok": anchors_ok, "timestamps_ok": ts_ok,
               "closes_ok": close_ok, "dev_ok": dev_ok, "no_breaks": breaks_ok,
               "cq1_abs_diff_sharpe": float(d_sh), "cq1_abs_diff_total_return": float(d_tr), "order_ok": order_ok,
               "train_last_label": str(m.TS.iloc[cs.a_train[-1] + L.STEP]), "cal_first": str(m.TS.iloc[cell.a_cal[0]]),
               "cal_last": str(m.TS.iloc[cell.a_cal[-1]])}
        good = (anchors_ok and ts_ok and close_ok and dev_ok and breaks_ok and order_ok and d_sh < 1e-9
                and d_tr < 1e-9)
        # ---- checks 3 and 4 at 40 random anchors, once per block (the price signals do not depend on the seed)
        if cell.block not in seen_blocks:
            seen_blocks.add(cell.block)
            idx = np.sort(rng.choice(n, size=40, replace=False))
            worst = {"har": 0.0, "rv60": 0.0, "z": 0.0, "fsum_rel": 0.0, "fsum_abs": 0.0}
            caus_ok, fsum_ok = True, True
            for i in idx:
                a = int(cell.a_oos[i])
                Fc = L.price_features(m.C[: a + 1], m.hour[: a + 1], m.dow[: a + 1])
                h_full = float(cs.score_oos["HAR"][i])
                h_cut = float(cs.har(Fc["HARX"][a:a + 1])[0])
                pairs = (("har", h_full, h_cut), ("rv60", m.F["RV"][60][a], Fc["RV"][60][a]),
                         ("z", m.F["z"][a], Fc["z"][a]))
                for k, x, y in pairs:
                    d = abs(x - y) / max(abs(x), abs(y), 1e-300)
                    worst[k] = max(worst[k], d)
                    caus_ok &= close_rel(x, y, 1e-12)
                caus_ok &= bool(np.array_equal(m.F["HARX"][a], Fc["HARX"][a]) or
                                close_rel(m.F["HARX"][a], Fc["HARX"][a], 1e-12))
                for k in (15, 60, 240, 1440):
                    exact = math.fsum(float(v) * float(v) for v in m.F["r1"][a - k + 1: a + 1]) / k
                    got = float(m.F["RV"][k][a])
                    d_abs = abs(got - exact)
                    d_rel = d_abs / max(abs(exact), 1e-300)
                    worst["fsum_rel"] = max(worst["fsum_rel"], d_rel)
                    worst["fsum_abs"] = max(worst["fsum_abs"], d_abs)
                    fsum_ok &= (d_rel <= 1e-6) or (d_abs <= 1e-16)
            row.update(causality_ok=bool(caus_ok), fsum_ok=bool(fsum_ok), worst_rel_diff=worst,
                       check_anchors=[int(x) for x in idx])
            good &= caus_ok and fsum_ok
        rows.append(row)
        ok_all &= good
        print(f"{row['cell']:>9} {row['oos_first']}..{row['oos_last']} anchors {anchors_ok} ts {ts_ok} closes {close_ok} "
              f"dev {dev_ok} order {order_ok} |dSharpe| {d_sh:.1e} |dTR| {d_tr:.1e}"
              + (f" causality {row['causality_ok']} fsum {row['fsum_ok']} worst {row['worst_rel_diff']}"
                 if "causality_ok" in row else "") + f" -> {'ok' if good else 'FAIL'}", flush=True)
    out["cells"] = rows
    out["all_ok"] = bool(ok_all)
    json.dump(out, open(L.HERE / "checks.json", "w", encoding="utf-8"), indent=1)
    print("csv sha256 ok:", out["csv_sha256"] == V.CSV_SHA256, "| ALL CHECKS OK:", ok_all)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
