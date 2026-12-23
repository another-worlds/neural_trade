"""forward_v1, after its independent check; decides nothing. python fresh.py -> out/fresh.json
How much of the formula's lead over the network's start is fresher training days, not the formula? The network learns from thirty days that end 42 days before the scored block, the formula from every minute up to one day before it.
The same start is trained here on 30 and on 85 days that end one day before the block, on the 23 Binance blocks that may be scored."""
import json

import forward as W
import numpy as np

LAYS = {"as the network has it: 30 days that end 42 days before": (W.LAY, W.TRAIN), "30 days that end one day before": (31 * W.DAY + 20, 30 * W.DAY), "85 days that end one day before": (86 * W.DAY + 20, 85 * W.DAY)}
NAMES = ("far pairs, today's move", "far pairs, one minute later", "all pairs, today's move", "all pairs, one minute later")


def main():
    load = lambda f: [q for q in json.load(open(W.EXP / f, encoding="utf-8")) if q["market"] == "bin"]  # noqa: E731
    with np.load(W.PRICES) as z:
        c = z["bin_close"].astype(float)
    known, start, out = load("auc_fair_s1/out/formula.json"), {q["block"]: q["start"] for q in load("direction_formula_s1/out/blocks.json")}, {}
    assert len(known) == 23
    for name, (W.LAY, W.TRAIN) in LAYS.items():                     # start_scores reads these two
        D = []
        for q in known:
            te = np.arange(start[q["block"]], start[q["block"]] + W.OOS)
            z = W.start_scores(c, te[0])
            move = [[W.F.answer(c, te, h, w) for h in W.F.HORIZONS] for w in (0, 1)]
            D.append([q["auc"]["formula"][w][k] - np.mean([a(move[w][j], z[j]) for j in range(3)]) for k, a in ((1, W.fair), (0, W.auc)) for w in (0, 1)])
        out[name] = {n: W.interval(np.array(D)[:, j], .95) for j, n in enumerate(NAMES)}
        print(name, "| formula - start:", "; ".join(f"{n} {i['mean']:+.4f} [{i['lo']:+.4f}, {i['hi']:+.4f}], {i['up']} of {i['n']}" for n, i in out[name].items()), flush=True)
    a, *_, b = (q[NAMES[0]]["mean"] for q in out.values())
    print(f"share of the lead that 85 fresh days take away: {1 - b / a:.0%}")
    json.dump(out, open(W.HERE / "out/fresh.json", "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
