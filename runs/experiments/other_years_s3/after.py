"""other_years_s3, written after the rules were applied (17:55): what carries V1's wide interval, and what training adds to the direction on all blocks that have cells. No rule; nothing here changes a verdict.

python after.py -> out/after.{json,txt}"""
import json

import numpy as np
from scipy.stats import spearmanr

from report import C, EXP, H, HERE, LAY, OOS, TRAIN, ci


def main():
    R, F = json.load(open(HERE / "out/scores.json", encoding="utf-8")), {f"b{f['block']}": f for f in json.load(open(HERE / "folds.json", encoding="utf-8"))}
    close, K = np.load(C.DEEP / "bitstamp/close.npy", mmap_mode="r"), list(R)
    spread = lambda a, b: float(np.std(np.log(np.asarray(close[a + H[1]:b + H[1]], float) / np.asarray(close[a:b], float))) * 1e4)  # noqa: E731
    B, L = {}, ["block, first scored day; spread of 15-minute moves in the training, calibration and scored minutes (bps); factor k of the head's sigma; CRPSS har - none, scale - none, har - scale"]
    for k in K:
        s, q = F[k]["oos"], R[k]
        B[k] = dict(day=q["day"], train=spread(s - LAY, s - LAY + TRAIN), cal=spread(s - 30079, s - 79), scored=spread(s, s + OOS), k=q["k"][1],
                    har=q["har"][1] - q["none"][1], scale=q["scale"][1] - q["none"][1], rest=q["har"][1] - q["scale"][1])
        L.append(f"  {k} {q['day']}  {B[k]['train']:5.1f} {B[k]['cal']:5.1f} {B[k]['scored']:5.1f}  k {B[k]['k']:.3f}  {B[k]['har']:+.4f} {B[k]['scale']:+.4f} {B[k]['rest']:+.4f}")
    v = lambda n: np.array([B[k][n] for k in K])  # noqa: E731
    top = np.argsort(v("har"))[-2:]
    change = np.abs(np.log(v("scored") / v("train")))
    out = dict(blocks=B, median={n: float(np.median(v(n))) for n in ("har", "scale", "rest")}, largest=[K[i] for i in top], share_of_two=float(v("har")[top].sum() / v("har").sum()),
               without_two=ci(np.delete(v("har"), top), .025), scale_without_two=ci(np.delete(v("scale"), top)),
               gain_and_change=[float(x) for x in spearmanr(change, v("har"))], k_and_change=[float(x) for x in spearmanr(v("cal") / v("train"), v("k"))])
    q = ci(v("har"), .025)
    out["blocks_for_V1"] = int(np.ceil(((2.2414 + .8416) * q["sd"] / (q["mean"] - .005)) ** 2))                   # normal approximation: 97.5 %, 4 cases of 5
    M = {(x["market"], x["block"]): x["R8"] for x in json.load(open(EXP / "memory_s1/out/blocks.json", encoding="utf-8"))}
    one = [x for x in json.load(open(EXP / "one_indicator_s1/out/blocks.json", encoding="utf-8")) if x["market"] == "bin"]
    for t, (m, w) in enumerate((("auc", "today"), ("auc_later", "later"))):
        b, o = [float(np.mean(x["network"][t]) - np.mean(M["bin", x["block"]][t])) for x in one], [float(np.mean(R[k][m]["network"]) - np.mean(R[k][m]["start"])) for k in K]
        out[f"training, {w}"] = {"23 Binance": ci(b), "15 other years": ci(o), "all 38": ci(b + o)}
    f = lambda c: f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] up {c['up']}/{c['n']}"  # noqa: E731
    L += ["", f"the two largest gains, {out['largest']}, hold {100 * out['share_of_two']:.0f}% of the sum; medians: " + ", ".join(f"{n} {x:+.4f}" for n, x in out["median"].items()),
          f"har - none without them, 97.5%: {f(out['without_two'])}; scale - none without them, 95%: {f(out['scale_without_two'])}",
          "rank correlation of HAR's gain with |log(scored / training spread)| {:.2f} (p {:.2f}); of k with calibration / training spread {:.2f} (p {:.2f})".format(*out["gain_and_change"], *out["k_and_change"]),
          f"blocks that V1 would need at this mean and spread, in 4 cases of 5: {out['blocks_for_V1']}", "",
          "direction, network - its start (mean of three horizons):", *(f"  {w} move: " + "; ".join(f"{n} {f(c)}" for n, c in out[f"training, {w}"].items()) for w in ("today", "later"))]
    (HERE / "out/after.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(out, open(HERE / "out/after.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
