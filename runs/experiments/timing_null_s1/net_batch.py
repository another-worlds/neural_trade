"""The training of policynet_s1's ``prodf`` network for many members at once: all networks of a year read the same rows, so the rows go through the processor once per step instead of
once per network. Same start values, same bootstrap, same loss, optimiser and stop rule as ``policy.fit``; the sums are added in another order, so the results differ in the last digits.
Two things made the first form slow: numbers too small for the normal format (one matrix product 90 times slower; they are set to zero here) and a new array for every product."""
import ctypes
import math

import numpy as np
import policy

K, CHUNK = math.sqrt(policy.HOURS_YEAR), 720                          # rows at a time: half a bootstrap block
COST, DELTA = np.float32(policy.COST), np.float32(policy.DELTA)


class Net:
    """S networks side by side: w [inputs, S], b [1, S], c [1, 4 S], A and B [inputs, 4 S]; member j owns the columns j, S + j, 2 S + j, 3 S + j."""

    def __init__(self, P):
        ctypes.CDLL("ucrtbase")._controlfp(0x01000000, 0x03000000)                                       # subnormal numbers become zero in this thread
        self.P, self.S = P, P["b"].shape[1]
        self.a, self.b, self.t, self.u = (np.empty((CHUNK, 4 * self.S), np.float32) for _ in range(4))
        self.v = np.empty((CHUNK, self.S), np.float32)

    def z(self, x, out):
        n, P, S = len(x), self.P, self.S
        a, b, t, v = self.a[:n], self.b[:n], self.t[:n], self.v[:n]
        np.matmul(x, P["A"], out=a)
        np.matmul(x, P["B"], out=b)
        np.matmul(x, P["w"], out=out)
        out += P["b"]
        np.multiply(a, b, out=t)
        for k in range(4):
            np.multiply(t[:, k * S:(k + 1) * S], P["c"][:, k * S:(k + 1) * S], out=v)
            out += v
        return out

    def position(self, x, out):
        self.z(x, out)
        np.negative(out, out=out)
        with np.errstate(over="ignore"):
            np.exp(out, out=out)
        out += 1.0
        return np.divide(1.0, out, out=out)

    def back(self, x, h, G):
        """Adds the gradient of sum(h * z) to G."""
        n, P, S = len(x), self.P, self.S
        a, b, t, u, xt = self.a[:n], self.b[:n], self.t[:n], self.u[:n], x.T
        np.matmul(x, P["A"], out=a)
        np.matmul(x, P["B"], out=b)
        for k in range(4):
            t[:, k * S:(k + 1) * S] = h
        G["w"] += xt @ h
        G["b"] += h.sum(0)
        np.multiply(a, t, out=u)
        G["c"] += np.einsum("ij,ij->j", u, b)
        u *= P["c"]
        G["B"] += xt @ u
        np.multiply(b, t, out=u)
        u *= P["c"]
        G["A"] += xt @ u


def positions(x, P):
    net, out = Net(P), np.empty((len(x), P["b"].shape[1]), np.float32)
    for i in range(0, len(x), CHUNK):
        net.position(x[i:i + CHUNK], out[i:i + CHUNK])
    return out


def fit(raw, r, year, l2s, seeds, steps=300, lr=0.03, block=60 * policy.DAY, every=10):
    """Networks for every pair (l2, seed), in that order. Returns (the standardisation, the parameters at the best step on the unseen blocks, that Sharpe ratio, the 95% quantile of the position, the pairs)."""
    x64 = raw.astype(np.float64)
    mu, sd = x64.mean(0).astype(np.float32), (x64.std(0) + 1e-6).astype(np.float32)
    x = np.ascontiguousarray(np.clip((raw - mu) / sd, -policy.CLIP, policy.CLIP), np.float32)
    n, D = x.shape
    pairs = [(a, s) for a in l2s for s in seeds]
    S, L = len(pairs), np.array([a for a, _ in pairs], np.float32)
    nets = [policy.Policy(products=4, learn_periods=False, seed=1000 * year + s) for _, s in pairs]
    P = dict(w=np.stack([q.p["w"] for q in nets], 1), b=np.zeros((1, S), np.float32), c=np.stack([q.p["c"] for q in nets], 1).reshape(1, 4 * S),
             A=np.stack([q.p["A"] for q in nets], 2).reshape(D, 4 * S), B=np.stack([q.p["B"] for q in nets], 2).reshape(D, 4 * S))
    P = {k: np.ascontiguousarray(v, np.float32) for k, v in P.items()}
    net, wide = Net(P), {k: (lambda v: v) if v.shape[1] == S else (lambda v: np.tile(v, 4)) for k, v in P.items()}
    nb = max(n // block, 3)
    assert block % CHUNK == 0
    first = np.arange(0, n, CHUNK)
    size = np.append(first[1:], n) - first
    W = np.stack([np.bincount(np.random.default_rng(1000 * year + s + 100).integers(0, nb, nb), minlength=nb) for _, s in pairs], 1)[np.minimum(first // block, nb - 1)]      # [chunks, S]
    V = (W == 0).astype(np.float64)
    V[:, V.sum(0) == 0] = 1.0
    nw, nv, r1 = size @ W, size @ V, r.astype(np.float32)[:, None]
    W32 = np.vstack([W, np.zeros((1, S))]).astype(np.float32)                                                             # the chunk after the last hour weighs nothing
    m1, m2 = {k: np.zeros_like(v) for k, v in P.items()}, {k: np.zeros_like(v) for k, v in P.items()}
    best, state = np.full(S, -9.0), {k: v.copy() for k, v in P.items()}
    p, gain, sg = np.empty((n + 1, S), np.float32), np.empty((n + 1, S), np.float32), np.zeros((n + 1, S), np.float32)      # sg is COST * the slope of the traded amount
    gain[n] = 0.0
    d, ab, w = (np.empty((CHUNK, S), np.float32) for _ in range(3))
    f, g = np.empty((CHUNK + 1, S), np.float32), np.empty((CHUNK, S), np.float32)
    for it in range(steps + 1):
        s1, s2 = np.empty((len(first), S)), np.empty((len(first), S))
        for j, i in enumerate(first):
            c = x[i:i + CHUNK]
            k = len(c)
            q, d_, ab_, w_, y, s_ = net.position(c, p[i + 1:i + 1 + k]), d[:k], ab[:k], w[:k], gain[i:i + k], sg[i:i + k]
            if i == 0:
                p[0] = p[1]
            np.subtract(q, p[i:i + k], out=d_)
            np.multiply(d_, d_, out=ab_)
            ab_ += DELTA * DELTA
            np.sqrt(ab_, out=ab_)
            np.divide(d_, ab_, out=s_)
            s_ *= COST
            np.multiply(q, r1[i:i + k], out=y)
            ab_ -= DELTA
            ab_ *= COST
            y -= ab_
            s1[j] = y.sum(0, dtype=np.float64)
            np.multiply(y, y, out=w_)
            s2[j] = w_.sum(0, dtype=np.float64)
        if it % every == 0 and it > 0:
            mv = (V * s1).sum(0) / nv
            v = K * mv / (np.sqrt(np.maximum((V * s2).sum(0) / nv - mv * mv, 0.0)) + 1e-12)
            up = v > best
            best = np.where(up, v, best)
            for k in P:
                state[k][:, wide[k](up)] = P[k][:, wide[k](up)]
        if it == steps:
            break
        m = (W * s1).sum(0) / nw
        s2 = np.maximum((W * s2).sum(0) / nw - m * m, 0.0)
        s = np.sqrt(s2) + 1e-9
        k1 = K / nw * m / (s * s2 + 1e-18)                                                                            # the slope in the hourly gain y: W (k0 + k1 y)
        k0, k1 = (-K / nw / s - k1 * m).astype(np.float32), k1.astype(np.float32)
        G = {k: np.zeros_like(q) for k, q in P.items()}
        for j, i in enumerate(first):
            c = x[i:i + CHUNK]
            k = len(c)
            f_, g_, w_, q = f[:k + 1], g[:k], w[:k], p[i + 1:i + 1 + k]
            np.multiply(gain[i:i + k + 1], k1, out=f_)                                                                # one row more: the next hour pays for this hour's change
            f_ += k0
            f_[:k] *= W32[j]
            f_[k] *= W32[j + 1]
            np.subtract(r1[i:i + k], sg[i:i + k], out=g_)
            g_ *= f_[:k]
            np.multiply(f_[1:], sg[i + 1:i + k + 1], out=w_)
            g_ += w_
            g_ *= q
            np.subtract(1.0, q, out=w_)
            g_ *= w_
            net.back(c, g_, G)
        for k in ("w", "c", "A", "B"):
            G[k] += 2 * wide[k](L) * P[k]
        sq = {k: (q.astype(np.float64) ** 2).sum(0) for k, q in G.items()}
        gn = np.sqrt(sq["w"] + sq["b"] + (sq["c"] + sq["A"] + sq["B"]).reshape(4, S).sum(0))
        cut = np.where(gn > 5.0, 5.0 / np.maximum(gn, 1e-12), 1.0).astype(np.float32)
        c1, c2 = 1 - 0.9 ** (it + 1), 1 - 0.999 ** (it + 1)
        for k in P:
            y = G[k] * wide[k](cut)
            m1[k] = 0.9 * m1[k] + 0.1 * y
            m2[k] = 0.999 * m2[k] + 0.001 * y * y
            P[k] -= (lr * (m1[k] / c1) / (np.sqrt(m2[k] / c2) + 1e-8)).astype(np.float32)
    return (mu, sd), state, np.round(best, 3), np.quantile(positions(x, state), 0.95, axis=0), pairs
