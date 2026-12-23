"""Numpy-only sanity check of the DM rule (no TensorFlow: imports only neural_trade.metrics.statistics)."""
import math
import sys

import numpy as np
from scipy import stats

from neural_trade.metrics.statistics import (DM_CHUNKS, DM_MIN_CHUNK, batch_means_t, dm_chunks, dm_z,
                                             t_to_normal_z)

assert "tensorflow" not in sys.modules
rng = np.random.default_rng(21)
n, h = 8000, 15
e = rng.normal(0, 1, n + h)
diff = 0.02 + np.convolve(e, np.ones(h) / h, mode="valid")[:n]
K = DM_CHUNKS
means = np.array([c.mean() for c in np.array_split(diff, K)])
t = diff.mean() / (means.std(ddof=1) / math.sqrt(K))
assert np.allclose(batch_means_t(diff, K), (t, K - 1))
p = 2 * stats.t.sf(abs(t), K - 1)
want = math.copysign(stats.norm.isf(p / 2), t)
got = dm_z(np.zeros(n), diff, h)
print("pin", got, want)
assert abs(got - want) < 1e-9 * abs(want)
gappy = diff.copy()
gappy[::3] = np.nan
kept = gappy[np.isfinite(gappy)]
Kg = dm_chunks(kept.size, h)
print("gappy K", Kg, kept.size)
assert Kg == kept.size // DM_MIN_CHUNK == 7
print([dm_chunks(m, 15) for m in (100_000, 7236, 7199, 4500, 3000, 1440, 1439)])
assert [dm_chunks(m, 15) for m in (100_000, 7236, 7199, 4500, 3000, 1440, 1439)] == [10, 10, 9, 6, 4, 2, 1]
assert dm_chunks(43_200, 1440) == 10 and dm_chunks(4000, 1440) == 2
assert dm_chunks(7236, 15, chunks=5) == 5 and dm_chunks(75, 15, min_chunk=1) == 5
assert dm_z(np.zeros(1439), diff[:1439], h) is None
t2 = batch_means_t(diff[:1440], 2)[0]
assert abs(dm_z(np.zeros(1440), diff[:1440], h) - t_to_normal_z(t2, 1)) < 1e-12
assert dm_z(np.zeros(75), diff[:75], h) is None
assert dm_z(np.zeros(75), diff[:75], h, min_chunk=1) is not None
assert dm_z(np.zeros(20), np.ones(20), 15, min_chunk=1) is None
assert dm_z(np.zeros(2000), np.ones(2000), 1) is None
try:
    dm_z(np.zeros(n), diff, h, lag=30, min_chunk=720)
    raise AssertionError("no ValueError")
except ValueError:
    pass
far = [t_to_normal_z(x, K - 1) for x in (1e3, 1e8, 1e40, 1e200)]
print("far", far)
assert all(math.isfinite(z) for z in far) and far == sorted(far) and far[0] > 8
for df in (1, 2, 3, 9):
    c = stats.t.ppf(0.975, df)
    assert abs(t_to_normal_z(c, df) - 1.959964) < 1e-6, df
print("ok; tensorflow loaded:", "tensorflow" in sys.modules)
