"""NT-338 repair round 1: after the constructor's loss-weight reads are recorded, does any knob still get a false
no_effect when its weight is small against the others? The knob census of the reference config (configs/default.yaml)
at extreme continuous values (each loss weight alone at 0.01 or 0.001, a few joint corners), in this process, every
continuous knob. Prints each variant's findings and the knobs whose (status, stage) differs from the reference.
Usage: python extreme_weights.py <checkout>
"""
import sys
import time
from pathlib import Path

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

checkout = Path(sys.argv[1])
base = Config.from_yaml(checkout / "configs" / "default.yaml")
knobs = list(pf.continuous_knobs())
weights = [n for n in knobs if n.startswith("LAMBDA_") and getattr(base, n) != 0.0 and n != "LAMBDA_VAC"]
variants = [("reference", {})]
for n in weights:
    variants.append((f"{n} x0.01", {n: getattr(base, n) * 0.01}))
variants += [
    ("B corner", dict(LAMBDA_DIR=0.1, LAMBDA_DIR_OUTER=0.1, LAMBDA_CRPS=10.0, LAMBDA_VAR=10.0, LAMBDA_NLL_OUTER=10.0,
                      LAMBDA_POINT=10.0, LAMBDA_SHORT=10.0, LAMBDA_LONG=10.0)),
    ("total-observed x0.01", {n: getattr(base, n) * 0.01 for n in ("LAMBDA_COHERENCE", "LAMBDA_CRPS", "LAMBDA_DIR",
                                                                  "LAMBDA_DIR_OUTER", "LAMBDA_NLL_OUTER", "LAMBDA_VAR")}),
    ("every weight x0.01, point x100", {**{n: getattr(base, n) * 0.01 for n in weights},
                                       "LAMBDA_POINT": 100.0, "LAMBDA_SHORT": 100.0, "LAMBDA_LONG": 100.0}),
    ("coherence 0.001", {"LAMBDA_COHERENCE": 0.001}),
]
ref = None
for label, changes in variants:
    cfg = base.copy(**changes)
    t0 = time.perf_counter()
    res = pf.census(cfg, fields=knobs)
    rows = {n: (r["status"], r.get("stage")) for n, r in res["fields"].items()}
    ref = ref or rows
    diff = {n: (ref[n], rows[n]) for n in rows if rows[n][0] != ref[n][0]}
    print(f"{label:34s} {time.perf_counter() - t0:5.1f} s findings {[(f['kind'], f['field']) for f in res['findings']]}"
          f"; status differing from the reference: {diff or 'none'}", flush=True)
