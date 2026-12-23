"""ind_skip_s2, after the independent check of 14:12: does the gain of 19 indicators over 8 returns outside the choice live on the jump of the last trade's price, and does training move the network away from its start on other days?
python later.py -> out/later.{json,txt}. (1) 261 Bitstamp blocks and the 23 Binance blocks that may be scored: the two logistics on the network's 30 training days, scored on today's move and on the move that starts one minute later.
(2) the 23 Binance blocks: the stored default network (one seed) minus its logistic start. Descriptive, no rule."""
import ctypes
import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP, OOS, LAY, TRAIN, H, DB, KEEP = HERE.parent, 14851, 103437, 43200, (10, 15, 20), 5e-4, {}


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def setup():
    if not KEEP:
        k = ctypes.windll.kernel32
        k.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
        k.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_void_p(0xFFFF0000))
        sys.path.insert(0, str(HERE))
        KEEP["r"] = module(EXP / "other_years_s3/report.py", "other_years_report")
        with np.load(PRICES) as z:
            KEEP["p"] = {q: z[q] for q in z.files}
    return KEEP["r"], KEEP["p"]


PRICES = Path("D:/Разобрать/nt/nt_hyp_data/luck/prices.npz")


def one(a):
    r, p = setup()
    m, key, s, net = a
    q = {k: p[f"{m}_{k}"][s - LAY - 200: s + OOS + 60] for k in ("open", "high", "low", "close", "volume")}
    c, tr, te = q["close"], np.arange(200, 200 + TRAIN), np.arange(200 + LAY, 200 + LAY + OOS)
    ahead = lambda i, h, w=0: c[i + w + h] - c[i + w]  # noqa: E731
    X, out = dict(start=r.S1.trailing(c), indicators=r.S1.indicators(q["open"], q["high"], q["low"], c, q["volume"])), dict(market=m, block=key)
    for wait, name in ((0, "today"), (1, "later")):                          # which move the logistic learns; "today" is what the network learns
        Z = {}
        for k, x in X.items():
            mu, sd = x[tr].mean(0), np.maximum(x[tr].std(0), 1e-3)
            Z[k] = []
            for h in H:
                v = ahead(tr, h, wait) / c[tr + wait]
                g = np.abs(v) > DB
                w = r.S1.newton(((x[tr] - mu) / sd)[g], (v[g] > 0).astype(float), r.S1.L2)
                Z[k].append((x[te] - mu) / sd @ w[:-1])
        for t, tn in ((0, "today"), (1, "later")):
            for k in X:
                out[f"{k}, learned on {name}, scored on {tn}"] = float(np.mean([r.auc(ahead(te, h, t) / c[te + t], Z[k][j]) for j, h in enumerate(H)]))
    if net:
        o = np.load(Path(net) / "predictions_oos.npz", allow_pickle=True)
        assert np.abs(c[te] / o["last_close"] - 1).max() < 1e-6, key
        for t, tn in ((0, "today"), (1, "later")):
            out[f"network, scored on {tn}"] = float(np.mean([r.auc(ahead(te, h, t) / c[te + t], o[f"direction_prob__h{j}"].astype(float)) for j, h in enumerate(H)]))
    return out


def main():
    r = module(EXP / "other_years_s3/report.py", "other_years_report")
    sys.path.insert(0, str(EXP / "deep_history_s1"))
    from prep import load
    P = {}
    f, _ = load("bitstamp")
    s0 = int(pd.Timestamp("2018-03-01").value // 60_000_000_000) - int(f["m"].iloc[0])
    P.update({f"bit_{k}": f[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")})
    d = pd.read_csv("D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv")
    P.update({f"bin_{k}": d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")})
    np.savez(PRICES, **P)
    cells = dict(module(EXP / "null_size_s1/run.py", "null_size_run").cells())
    J = [("bin", k, s, cells[k]) for k, s in r.C.blocks()[0]] + [("bit", k, s0 + k * OOS, None) for k in range(261)]
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(one, J, chunksize=4))
    json.dump(R, open(HERE / "out/later.json", "w", encoding="utf-8"), indent=0)
    boot = module(EXP / "fold_corr_s1/run.py", "fold_corr_run").boot
    L, B, N = [], [q for q in R if q["market"] == "bit"], [q for q in R if q["market"] == "bin"]
    old = json.load(open(HERE / "out/stage1.json", encoding="utf-8")) if (HERE / "out/stage1.json").exists() else {}
    gap = max(abs(q["start, learned on today, scored on today"] - np.mean(old[q["block"]]["trailing 8 (today)"])) for q in N if q["block"] in old)
    L.append(f"the start on {sum(q['block'] in old for q in N)} blocks against stage 1's stored AUC: largest difference {gap:.1e}")
    for learned in ("today", "later"):
        for scored in ("today", "later"):
            v = np.array([q[f"indicators, learned on {learned}, scored on {scored}"] - q[f"start, learned on {learned}, scored on {scored}"] for q in B])
            for name, x in (("261 Bitstamp blocks", v), ("since 2021", v[101:]), ("since 2023-06", v[187:])):
                b = boot(x)
                L.append(f"19 indicators - 8 returns, learned on {learned:5}, scored on {scored:5}, {name:20} {b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {(x > 0).sum()} of {len(x)}")
            x = np.array([q[f"indicators, learned on {learned}, scored on {scored}"] - q[f"start, learned on {learned}, scored on {scored}"] for q in N if q["block"][0] == "G"])
            b = r.ci(x)
            L.append(f"19 indicators - 8 returns, learned on {learned:5}, scored on {scored:5}, nine Binance blocks  {b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}")
    for scored in ("today", "later"):
        for name, sel in (("14 blocks of this study", "AB"), ("nine other Binance blocks", "G"), ("all 23", "ABG")):
            b = r.ci([q[f"network, scored on {scored}"] - q[f"start, learned on today, scored on {scored}"] for q in N if q["block"][0] in sel])
            L.append(f"default network (one seed) - its start, scored on {scored:5}, {name:26} {b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}, sd {b['sd']:.4f}")
    (HERE / "out/later.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
