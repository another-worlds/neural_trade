"""state_search_s1, after its independent check; decides nothing. python luck.py -> out/luck.json
1. How strong does the best of the 10,556 rules look by luck? Real answers shifted in time by a random stretch, within the minutes that the search had, keep their overlap, clustering and drift but say nothing about
   the inputs; a coin loses all of that.
2. How much noisier are real answers than the made-up ones of the control? The same two scores (the formula, the formula and the made-up rule) on both kinds of answers, block by block."""
import json
import time

import numpy as np
import run as S

SHIFTS, COINS = 40, 10


def luck(a, b, y, w, g):
    """The strongest of the 10,556 partial correlations (Sums.search of run.py) for the real answers, for answers shifted in time within the same years, and for a coin."""
    n = len(y)
    off = g.integers(n // 20, n - n // 20, SHIFTS)
    Y = np.column_stack([y] + [np.roll(y, k) for k in off] + [g.choice((-1.0, 1.0), n) for _ in range(COINS)])
    Q, sw = S.Sums(Y.shape[1]), np.sqrt(w).astype("float32")[:, None]
    for j in np.array_split(np.arange(n), n // 20000 + 1):                 # every column is linear in the signed inputs, so the root of the weight goes there
        Q.add(a[j] * sw[j], b[j], Y[j] * sw[j])
    Q.W = float(w.sum())
    W, cx = Q.W, Q.CX.reshape(-1, 435)
    P = np.linalg.solve(Q.XX / W + 1e-3 * np.eye(435), cx.T / W)
    var = Q.C.ravel() / W
    left, num = var - np.einsum("ij,ji->i", cx, P) / W, (Q.CY.reshape(len(cx), -1) - P.T @ Q.XY) / W
    fair = left > np.maximum(.02 * var, 1e-3)
    return np.abs(np.where(fair[:, None], num / np.sqrt(np.maximum(left, 1e-9))[:, None], 0.0)).max(0)


def main():
    t0 = time.time()
    M, scale, a, b, y, when, jobs, _ = S.N.history(False)
    g, weight = np.random.default_rng(0), np.zeros(len(y))
    made = {k: q.Made(a, b, y) for k, q in (("member", S.N), ("neighbour", S.N2))}
    stored = json.load(open(S.HERE / "out/blocks.json", encoding="utf-8"))["found"]
    print(f"inputs {time.time() - t0:.0f} s, {len(y)} rows", flush=True)
    hi, last, searched, found, noise = 0, None, None, [], []
    for m, k, s in jobs:
        end = M[m]["minute"][s] - S.DAY - 20
        new = int(np.searchsorted(when, end))
        if last is not None:
            weight *= .5 ** ((end - last) / S.DAY / S.HALF)
        weight[hi:new] = 1                                                 # as in run.py
        hi, last = new, end
        if searched is None or end - searched >= S.AGAIN * S.DAY:
            z, day = luck(a[:hi], b[:hi], y[:hi], weight[:hi], g), str(np.datetime64(int(end), "m"))[:10]
            was = stored[len(found)]
            assert was["day"] == day and abs(abs(was["strength"][0]) - z[0]) < 1e-4, (was["day"], day, was["strength"][0], z[0])
            found.append(dict(day=day, rows=hi, real=float(z[0]), shifted=np.round(z[1:1 + SHIFTS], 5).tolist(), coin=np.round(z[1 + SHIFTS:], 5).tolist()))
            print(f"{day} best real {z[0]:.4f}, shifted {np.median(z[1:1 + SHIFTS]):.4f} (up to {z[1:1 + SHIFTS].max():.4f}), coin {np.median(z[1 + SHIFTS:]):.4f}, {time.time() - t0:.0f} s", flush=True)
            searched = end
        if m == "bit" and k > 100:
            te = np.arange(s, s + S.OOS)
            ta, tb = scale(M[m]["A"][te], M[m]["B"][te])
            v = M[m]["c"][te + 16] / M[m]["c"][te + 1] - 1
            far, row = np.abs(v) > 5e-4, {}
            for kind, q in made.items():
                fo, ge = q.parts(ta, tb)
                for w in S.N.WORTH:
                    x = (fo + q.size[w] * ge)[far]
                    up = [v[far] > 0] + [q.draw(fo, ge, w, d, 5000 + len(noise))[far] > 0 for d in range(S.N.DRAWS)]
                    row[f"{kind}, {w:g}"] = [S.auc(u, x) - S.auc(u, fo[far]) for u in up]
            noise.append(row)
    assert len(noise) == 160 and len(found) == 15
    G = dict(searches=found, noise={})
    for k in noise[0]:
        x = np.array([q[k] for q in noise])
        G["noise"][k] = dict(real=float(x[:, 0].std(ddof=1)), made=float(np.sqrt((x[:, 1:].var(0, ddof=1)).mean())), mean_real=float(x[:, 0].mean()))
        G["noise"][k]["times"] = G["noise"][k]["real"] / G["noise"][k]["made"]
    G["as_strong_by_luck"] = [int((np.array(q["shifted"]) >= q["real"]).sum()) for q in found]
    json.dump(G, open(S.HERE / "out/luck.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print(f"of {SHIFTS} shifted searches at least as strong as the real one, at each of the 15 dates: {G['as_strong_by_luck']}")
    for k, q in G["noise"].items():
        print(f"{k}: a block's gain scatters by {q['real']:.5f} on real answers, {q['made']:.5f} on made-up ones ({q['times']:.1f} times)")
    print(f"done, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
