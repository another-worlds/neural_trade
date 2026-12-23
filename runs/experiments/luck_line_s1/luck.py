"""How good does the best of many trials look by luck alone? The check of luck_line_s1, for any set of trials scored on the same minutes.

best_by_luck(own, blocks): the profits of the trials, minute by minute, against the same minutes with the direction of every one drawn at random. Numpy only."""
import numpy as np

YEAR = 525_600.0


def sharpes(own, blocks):
    """Mean over the blocks of the yearly Sharpe ratio of every row of bar returns; a block without a trade counts as zero, as the engine has it."""
    out = np.zeros(own.shape[0])
    for a, b in blocks:
        x = own[:, a:b]
        sd = x.std(1)
        out += np.where(sd > 0, x.mean(1) / np.where(sd > 0, sd, 1.0), 0.0) * YEAR ** 0.5
    return out / len(blocks)


def best_by_luck(own, blocks, draws=2000, seed=0, level=0.05, rows=None):
    """``own`` [trials, minutes]: the return of every trial in every minute (position x market move, at cost 0), all on the same minutes. Under luck alone the direction of a minute is a fair coin, the same
    coin for every trial, so its rows are multiplied by one random sign per minute. Returns the real best, the average best by luck, the line that luck passes in ``level`` of the draws, and p.
    ``rows`` [trials]: the setting each trial belongs to, when a setting was trained from several seeds; a setting then scores the mean of its trials, as the leaderboard counts."""
    own = np.asarray(own, dtype=np.float32)
    G = np.eye(len(own)) if rows is None else (np.asarray(rows)[:, None] == np.arange(max(rows) + 1)) / np.bincount(rows)
    real = sharpes(own.astype(float), blocks) @ G
    g = np.random.default_rng(seed)
    total = np.zeros((draws, own.shape[0]))
    for a, b in blocks:
        x, n = own[:, a:b], b - a
        s2 = (x.astype(float) ** 2).sum(1) / n
        for i in range(0, draws, 250):
            m = min(250, draws - i)
            s = g.integers(0, 2, size=(m, n), dtype=np.int8).astype(np.float32) * 2 - 1
            mean = (s @ x.T).astype(float) / n
            var = s2[None] - mean ** 2
            total[i:i + m] += np.where(var > 0, mean / np.sqrt(np.where(var > 0, var, 1.0)), 0.0) * YEAR ** 0.5
    best = (total @ G).max(1) / len(blocks)
    return dict(best=float(real.max()), which=int(real.argmax()), luck_mean=float(best.mean()), line=float(np.quantile(best, 1 - level)), p=float((1 + np.sum(best >= real.max())) / (1 + draws)))
