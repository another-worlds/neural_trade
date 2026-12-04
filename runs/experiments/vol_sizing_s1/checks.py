"""vol_sizing_s1: the checks before any result is read (README "Checks before any result is read").

1. CQ-1 at cost 0 reproduces every cell's stored backtest/sharpe_net and backtest/total_return (to 1e-9).
2. HAR's h1 Spearman with |y_h1| reproduces funnel_night_v1/baselines_setB.json size_har on set B (to 1e-9).
3. Every OOS anchor is a dev-fold anchor of its cell and the block ends before 2026-10-01; the data file's sha256
   and the stored anchor timestamps match.
Prints differences only. Writes checks.json next to this file. Exit code 1 when a check fails.
"""
import json
import sys

import numpy as np
from scipy import stats

import vs1_lib as L


def main():
    out = {"csv_sha256": L.sha256_of(L.CSV)}
    ok_all = out["csv_sha256"] == L.CSV_SHA256
    mk = L.Market()
    base_b = json.load(open(L.MAIN / "runs/experiments/funnel_night_v1/baselines_setB.json", encoding="utf-8"))["rows"]
    rows = []
    for c in L.CELLS:
        cell = L.load_cell(c, mk)
        m, b = cell.meta, cell.meta["blocks"]
        n = b["test"]["n"]
        ext = cell.frame.meta["extra"]
        anchors_ok = bool(np.array_equal(cell.a_oos, b["test"]["start"] + L.W + np.arange(n)))
        ts_csv = np.asarray([t.isoformat() for t in mk.TS.iloc[cell.a_oos]], dtype=str)
        ts_ok = bool(np.array_equal(ts_csv, np.asarray(ext["anchor_timestamp"]).astype(str)))
        close_ok = bool(np.allclose(np.asarray(ext["bar_close"], float), mk.C[cell.a_oos], rtol=0, atol=1e-9))
        dev_ok = (str(ext["block"]) == "test" and str(cell.frame.split) == "dev" and m["engine"]["role"] == "dev"
                  and -10 <= m["engine"]["fold"] <= -2 and m["dataset"]["sha256"] == L.CSV_SHA256
                  and str(ts_csv[-1]) < "2026-10-01" and m["engine"]["params"].get("VARIANCE_CONTEXT") is True)
        r0, _, _ = L.cq_default(cell, 0.0)
        d_sh = abs(r0.summary["sharpe_net"] - cell.scores["backtest/sharpe_net"])
        d_tr = abs(r0.summary["total_return"] - cell.scores["backtest/total_return"])
        row = {"cell": f"{cell.block} s{cell.seed}", "run_id": cell.run_id, "oos_first": str(ts_csv[0]),
               "oos_last": str(ts_csv[-1]), "n_oos": int(n), "anchors_ok": anchors_ok, "timestamps_ok": ts_ok,
               "closes_ok": close_ok, "dev_ok": bool(dev_ok), "cq1_abs_diff_sharpe": float(d_sh),
               "cq1_abs_diff_total_return": float(d_tr)}
        if cell.set == "B":
            sp = float(stats.spearmanr(cell.har_oos[:, 1], np.abs(cell.frame.y[:, 1])).correlation)
            row["har_size_abs_diff"] = float(abs(sp - base_b[str(cell.fold)]["size_har"]))
        rows.append(row)
        good = (anchors_ok and ts_ok and close_ok and dev_ok and d_sh < 1e-9 and d_tr < 1e-9
                and row.get("har_size_abs_diff", 0.0) < 1e-9)
        ok_all &= good
        print(f"{row['cell']:>9} {row['oos_first']}..{row['oos_last']} anchors {anchors_ok} ts {ts_ok} closes {close_ok} "
              f"dev {dev_ok} |dSharpe| {d_sh:.1e} |dTR| {d_tr:.1e} |dHAR| {row.get('har_size_abs_diff', float('nan')):.1e}"
              f" -> {'ok' if good else 'FAIL'}", flush=True)
    out["cells"] = rows
    out["all_ok"] = bool(ok_all)
    json.dump(out, open(L.HERE / "checks.json", "w", encoding="utf-8"), indent=1)
    print("csv sha256 ok:", out["csv_sha256"] == L.CSV_SHA256, "| ALL CHECKS OK:", ok_all)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
