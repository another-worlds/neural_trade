"""tail_reversal_s1: how far under water each trade of the walk-forward was at its worst minute. python depth.py -> out/depth.json

The trades are those of run.py (out/walk_forward.npz), bought and sold at the open; the worst minute uses the low for a long, the high for a short.
First run at 03:52 as an inline command; stored as a file at 10:13 and repeated: the same numbers."""
import json

import numpy as np
from run import HERE, market


def main():
    B, z = market("bitstamp"), np.load(HERE / "out" / "walk_forward.npz")
    t, g, H = z["minute"] - B["m"][0], z["gross"], z["hold"]
    o, h, lo = B["o"], B["h"], B["l"]
    side = np.where(np.sign((o[t + 1 + H] / o[t + 1] - 1) * g) >= 0, 1, -1)
    deep = np.array([lo[i + 1:i + 1 + k].min() / o[i + 1] - 1 if s > 0 else 1 - h[i + 1:i + 1 + k].max() / o[i + 1] for i, k, s in zip(t, H, side)])
    when = lambda k: str(np.datetime64(int(B["m"][k]), "m"))  # noqa: E731
    out = dict(median=float(np.median(deep)), worst=[dict(minute=when(t[j]), deepest=float(deep[j]), gross=float(g[j])) for j in np.argsort(deep)[:4]],
               won=float(np.mean(g > 20e-4)))
    (HERE / "out" / "depth.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(t)} trades; median deepest loss {out['median']:.4f}; won after 20 bps {out['won']:.3f}; worst", out["worst"])


if __name__ == "__main__":
    main()
