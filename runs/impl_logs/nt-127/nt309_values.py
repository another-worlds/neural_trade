"""The NT-309 regime test's DM z under the new rule, numpy-only (TensorFlow blocked by no_tf_plugin).

    PYTHONPATH=<checkout>/src;<this folder> python nt309_values.py
"""
import sys
from pathlib import Path

import no_tf_plugin  # noqa: F401  (installs the blocker and the stubs)

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))      # the checkout (tests/ is imported from it)
from tests.test_nt309_honest_baselines import _arrays, _network_frame  # noqa: E402

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.evaluation.baselines import BaselineSet, attach_reference_context  # noqa: E402
from neural_trade.evaluation.report import DM_LAG_PER_STEP, _sample_loss, dm_z, evaluate  # noqa: E402
from neural_trade.metrics.direction_labels import direction_labels_np  # noqa: E402
from neural_trade.metrics.statistics import dm_chunks  # noqa: E402

arrays = _arrays()
steps = (10, 15, 20)
base = BaselineSet.fit(arrays["train"]["X"], arrays["train"]["y"], arrays["train"]["last_close"], 0.0,
                       horizon_steps=steps).fit_references(arrays, steps)
test = attach_reference_context(_network_frame(arrays), arrays, "test")
report = evaluate(test, Config(DIR_DEADBAND_BPS=0.0), baselines=base)
labels = direction_labels_np(test.y, test.last_close, 0.0)
frames = base.predict(test)
print("n", len(test), "K", [dm_chunks(len(test), s) for s in steps])
for name in ("rv_gauss", "har"):
    for i, h in enumerate(("h0", "h1", "h2")):
        mg = report.baseline_margins[name]["variance/crps"][h]
        lm = _sample_loss(test, i, "variance", "crps", labels)
        lb = _sample_loss(frames[name], i, "variance", "crps", labels)
        old = dm_z(lm, lb, steps[i], lag=DM_LAG_PER_STEP * steps[i])
        print(f"{name} variance/crps {h}: new {mg['dm_z']!r}  old rule {old:.4f}")
print("tensorflow loaded:", "tensorflow" in sys.modules)
