"""unseen_days_s2: the size networks against HAR on the nine unseen blocks. Exploratory, written after the results of report.py.
HAR is `har_cal` of seriesnet_s1/run_s1.py: least squares on the log of the realised variance to come (past variance over 15, 60, 240 and
1440 minutes, the hour of the day), fitted on the block's 30,000 calibration minutes, one scale per horizon from the same minutes.
python har.py -> prints, out/har.json; first reproduces the stored HAR scores of the 14 seen blocks."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "deep_history_s1")]
import transfer_report as TR  # noqa: E402
from plan import BLOCKS, OUT  # noqa: E402

mk, H = TR.mk, TR.H


def har(s, a):
    """CRPSS of HAR at the rows ``a`` of the block that starts at ``s``, per horizon."""
    ca, tr = np.arange(s - 30079, s - 79), np.arange(s - 103437, s - 103437 + 43200)
    B = np.linalg.lstsq(mk.har_x(ca), np.log(mk.rv(ca) + 1e-12), rcond=None)[0]
    so, sc, y, yc, last, out = np.exp(mk.har_x(a) @ B / 2), np.exp(mk.har_x(ca) @ B / 2), mk.y(a), mk.y(ca), mk.close[a], []
    for i, h in enumerate(H):
        d = mk.close[tr + h] - mk.close[tr]
        c0 = np.mean(TR.crps(y[:, i] * last - d.mean(), np.full(len(a), d.std())))
        out.append(1.0 - float(np.mean(TR.crps(y[:, i] * last, TR.fit_k(yc[:, i], sc[:, i]) * so[:, i] * last))) / float(c0))
    return out


if __name__ == "__main__":
    off = max(abs(har(b["oos"][0], TR.rng(b["oos"]))[1] - TR.OLD[t][f]["res"]["var"]["har_cal"][1]) for t in TR.F for f, b in TR.F[t].items())
    print(f"the 14 seen blocks: stored HAR scores reproduced to {off:.1e}")
    assert off < 1e-6
    stored = json.load(open(HERE / "out/report.json", encoding="utf-8"))["blocks"]
    TR.RUN, TR.done = OUT, {json.loads(ln)["key"] for ln in open(OUT / "done.jsonl", encoding="utf-8")}
    G = [k for k in BLOCKS if k[0] == "G"]
    V = {k: har(BLOCKS[k], TR.pred("var_net_s0", k)[0])[1] for k in G}
    size, net = (np.array([stored[k]["size"][a][1] for k in G]) for a in ("size", "net"))
    h = np.array([V[k] for k in G])
    out = dict(reproduced_to=off, blocks=V, level=dict(har=float(h.mean()), size=float(size.mean()), net=float(net.mean())),
               tests={"size - har": dict(TR.paired(size - h, 0.), by_block=(size - h).round(5).tolist()), "har - net": dict(TR.paired(h - net, 0.), by_block=(h - net).round(5).tolist())})
    seen = json.load(open(HERE.parent / "deep_history_s1/out/extra.json", encoding="utf-8"))["size"].values()   # the 14 seen blocks, the same models
    for name, (a, b), d in (("size - har", ("pretrained mixer", "HAR"), size - h), ("har - net", ("HAR", "network, one scale"), h - net)):
        out["tests"][name + ", 23 blocks"] = TR.paired(np.r_[[r[a] - r[b] for r in seen], d], 0.)
    print({k: round(v, 4) for k, v in out["level"].items()})
    for k, r in out["tests"].items():
        print(f"{k:24s} {r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  up in {r['up']} of {r['n']}  break-even correlation {r['break_even_zero']}")
    json.dump(out, open(HERE / "out/har.json", "w", encoding="utf-8"), indent=1)
