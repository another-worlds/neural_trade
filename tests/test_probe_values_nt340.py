"""NT-340: the gradient probe takes one backward pass per term over all variables, split by group.

The values must equal what the old probe (one pass per term per group, 1f97e4ce) logged. The fixture
`fixtures/nt340_probe_values.json` was written by that code from `probe_cell_values()` in a separate
process; the test recomputes it and compares every `probe_*` key.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

FIXTURE = Path(__file__).parent / "fixtures" / "nt340_probe_values.json"


def probe_cell_values():
    """probe_* logs after 2 probed steps of linear_indicators (trunk, head and indicator groups all
    non-empty), fixed seed and batches, probe forwarded with training=False."""
    from neural_trade.core.config import Config
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.utils.seeding import seed_everything

    seed_everything(5)
    tf.keras.backend.clear_session()
    cfg = Config(MODEL_NAME="linear_indicators", PROBE_GRADIENTS=True, PROBE_EVERY=1, TRUNK_INPUT_NORM="none", VARIANCE_CONTEXT=False,
                 LAMBDA_CRPS=0.2, LAMBDA_SOFT_ECE=0.2, LAMBDA_T_PERP=0.1, LAMBDA_CASIMIR=0.1,
                 LAMBDA_HD=0.1, LAMBDA_IFE=0.1, LAMBDA_VAC_OVERFLOW=0.1)
    base = Models.build(cfg.MODEL_NAME, cfg)
    m = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg,
                         inputs=base.inputs, outputs=base.outputs)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    rng = np.random.default_rng(3)
    in_shape = base.input_shape[1:]
    for _ in range(2):
        x = tf.constant(rng.normal(0, 1, size=(16,) + tuple(in_shape)).astype(np.float32))
        y = tf.constant(rng.normal(0, 1, size=(16, 3)).astype(np.float32))
        lc = tf.constant((110_000.0 + rng.normal(0, 500, size=(16, 1))).astype(np.float32))
        ext = tf.constant(rng.normal(0, 200, size=(16, 3)).astype(np.float32))
        m.train_step((x, y, lc, ext))
    logs = m.train_epoch_logs()
    return {k: float(v) for k, v in logs.items() if k.startswith("probe_")}


def test_probe_values_equal_the_old_per_group_probe_within_float32_rounding():
    ref = json.loads(FIXTURE.read_text())
    new = probe_cell_values()
    assert set(new) == set(ref)
    assert any(k.endswith("_indicator") for k in ref) and any(k.endswith("_head") for k in ref)
    # float32 sums in a different order: a few ULP of the 1.0-sized norms, which shows in cosines and shares of small
    # value (cancellation). The fixture was written on Windows, this project's machine, where the new probe matches it
    # to about 1e-6, so the check there stays sharp. CI's Linux kernels reduce in another order and move the cosines by
    # up to 5e-4 (CI runs 46997067853 and 47007026795: probe_cos_coherence_indicator 0.31500 against 0.31450), so
    # elsewhere only a gross defect is caught (QA of NT-340: the stack built outside the tape gave 0.0 against 0.0614).
    # NT-346 replaces the fixture with the old per-group probe computed in the test, exact on every platform.
    rel, abs_ = (4e-6, 1e-6) if sys.platform == "win32" else (2e-2, 2e-3)
    for k, r in ref.items():
        assert new[k] == pytest.approx(r, rel=rel, abs=abs_), k
