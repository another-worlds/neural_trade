"""Which single last-bar feature carries the direction AUC? Sign fixed on the training block, AUC on OOS.
Also: lr13 without the 1-bar return (r1) and its AUC, to see how much is 1-bar reversal (bid-ask bounce).
Usage: python single_feat.py <out_json> <cell_dir> ...
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import recompute as R  # noqa: E402

from neural_trade.experiments.scorer import load_block  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

NAMES = ["r1", "r5", "r15", "r30", "r59", "rsi14", "bb_z20", "dist_ma60", "rv15", "rv59", "range15", "range60", "volz60"]


def run(cdir):
    cdir = Path(cdir)
    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    b = meta["blocks"]
    D = R.load_data(meta["dataset"]["path"])
    close, F = D["close"], D["feat"]["lr13"]
    fo, _, xo = load_block(cdir / "predictions_oos.npz")
    a_o = np.asarray(xo["anchor_bar"], int)
    off = int(a_o[0] - xo["sequence_index"][0])
    a_t = off + np.arange(b["train"]["start"], b["train"]["stop"])
    out = {"cell": cdir.name, "fold": b["fold"], "h": {}}
    for i, h in enumerate(fo.horizons):
        hs = int(fo.horizon_steps[i])
        lt, mt = R.labels(close[a_t + hs] - close[a_t], close[a_t], 5.0)
        lo, mo = R.labels(fo.y[:, i], fo.last_close, 5.0)
        r = {}
        for j, n in enumerate(NAMES):
            s = np.sign(R.auc(lt[mt], F[a_t][mt, j]) - 0.5) or 1.0
            r[f"auc_{n}"] = R.auc(lo[mo], s * F[a_o][mo, j])
            r[f"sign_{n}"] = float(s)
        keep = [j for j, n in enumerate(NAMES) if n != "r1"]
        sc = StandardScaler().fit(F[a_t][:, keep])
        m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(F[a_t][:, keep])[mt], lt[mt])
        r["auc_lr12_no_r1"] = R.auc(lo[mo], m.predict_proba(sc.transform(F[a_o][:, keep]))[mo, 1])
        sc = StandardScaler().fit(F[a_t])
        m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(F[a_t])[mt], lt[mt])
        r["auc_lr13"] = R.auc(lo[mo], m.predict_proba(sc.transform(F[a_o]))[mo, 1])
        r["coef_lr13"] = dict(zip(NAMES, [float(c) for c in m.coef_[0]]))
        # OOS share of zero 1-bar moves (price-grid discreteness)
        r1 = close[a_o] - close[a_o - 1]
        r["share_zero_1bar"] = float(np.mean(r1 == 0))
        r["lag1_autocorr_1bar_ret"] = float(np.corrcoef(np.diff(np.log(close[a_o[0] - 1:a_o[-1] + 1]))[1:],
                                                        np.diff(np.log(close[a_o[0] - 1:a_o[-1] + 1]))[:-1])[0, 1])
        out["h"][h] = r
    return out


def main():
    rows = []
    for c in sys.argv[2:]:
        rows.append(run(c))
        print(Path(c).name, flush=True)
        Path(sys.argv[1]).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
