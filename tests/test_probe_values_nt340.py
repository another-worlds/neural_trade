"""NT-340: the gradient probe takes one backward pass per term over all variables, split by group.

The values must equal what the old probe (one pass per term per group, 1f97e4ce) logged. The fixture
`fixtures/nt340_probe_values.json` was written by that code from `probe_cell_values()` in a separate
process; the test recomputes it and compares every `probe_*` key.
"""
import json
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
    # float32 sums in a different order: a few ULP of the 1.0-sized norms, which shows in cosines
    # and shares of small value (cancellation). On this machine the gap is about 1e-6, but the fixture was written on
    # Windows and CI's Linux kernels differ by about 1e-5 on the cosines (CI run 46997067853:
    # probe_conflict_mean_indicator 0.0492358 against 0.0492260). A real defect moves a value by 1e-2 or more
    # (QA of NT-340: the stack built outside the tape gave 0.0 against 0.0614), so 1e-3 relative + 1e-4 absolute keeps
    # the test sharp across platforms.
    for k, r in ref.items():
        assert new[k] == pytest.approx(r, rel=1e-3, abs=1e-4), k
