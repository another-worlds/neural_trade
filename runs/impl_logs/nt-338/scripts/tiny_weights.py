"""NT-338 repair round 1, point 3: where does the census's tolerance-based detection stop seeing a loss weight? Each of
the weights that only the total and the gradients carry (their raw term is logged unweighted) alone at 1e-4 and 1e-6
of the reference config (configs/default.yaml), the census of that knob only, in this process.
Usage: python tiny_weights.py <checkout>
"""
import sys
import time
from pathlib import Path

import neural_trade  # noqa: F401
import tensorflow as tf
from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

base = Config.from_yaml(Path(sys.argv[1]) / "configs" / "default.yaml")
for name in ("LAMBDA_COHERENCE", "LAMBDA_CRPS", "LAMBDA_NLL_OUTER", "LAMBDA_VAR", "LAMBDA_DIR", "LAMBDA_DIR_OUTER"):
    for value in (1e-4, 1e-6):
        t0 = time.perf_counter()
        res = pf.census(base.copy(**{name: value}), fields=[name])
        row = res["fields"][name]
        print(f"{name:18s} {value:7.0e} {time.perf_counter() - t0:5.1f} s -> {row['status']}@{row.get('stage')} "
              f"{(row.get('effect') or {}).get('observable', '')}; findings {[f['kind'] for f in res['findings']]}",
              flush=True)
        tf.keras.backend.clear_session()
