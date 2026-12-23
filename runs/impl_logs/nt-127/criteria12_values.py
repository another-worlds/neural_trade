"""The numbers behind the committed test of criteria 1 and 2 (tests/test_eval_metrics.py::
test_dm_z_holds_its_size_under_persistent_volatility_and_still_finds_an_oracle_sigma): the same draws, printed.
Numpy-only (TensorFlow blocked by no_tf_plugin).

    PYTHONPATH=<checkout>/src;<this folder> python criteria12_values.py
"""
import sys
from pathlib import Path

import numpy as np

import no_tf_plugin  # noqa: F401  (installs the blocker and the stubs)

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))      # the checkout (tests/ is imported from it)
from tests.test_eval_metrics import _sv_block  # noqa: E402

from neural_trade.evaluation.report import DM_LAG_PER_STEP, dm_z, gaussian_crps, gaussian_nll  # noqa: E402

draws, h = 400, 15
for n, seed in ((7236, 127), (3000, 1271)):
    y, oracle, const, fa, fb = _sv_block(np.random.default_rng(seed), draws, n, h)
    for loss in (gaussian_crps, gaussian_nll):
        d = loss(y, 0.0, fb) - loss(y, 0.0, fa)
        z = np.array([dm_z(np.zeros(n), row, h) for row in d])
        z_old = np.array([dm_z(np.zeros(n), row, h, lag=DM_LAG_PER_STEP * h) for row in d])
        line = (f"n {n} {loss.__name__}: size {np.mean(np.abs(z) >= 1.96):.4f} (criterion 1: <= 0.08); "
                f"the Bartlett lag-2h rule {np.mean(np.abs(z_old) >= 1.96):.4f}")
        if n == 7236:
            gain = loss(y, 0.0, np.full_like(y, const)) - loss(y, 0.0, oracle)
            zp = np.array([dm_z(np.zeros(n), row, h) for row in gain])
            line += f"; oracle power {np.mean(zp >= 1.96):.4f} (criterion 2: >= 0.80), median z {np.median(zp):.2f}"
        print(line, flush=True)
print("tensorflow loaded:", "tensorflow" in sys.modules)
