"""NT-338 criterion 3, the premise of the shared knob census: a knob's census outcome (status and stage) does not depend
on the continuous values, as long as every continuous knob keeps its zero or non-zero state. Computes the knob census
of the reference config (configs/default.yaml) and of continuous variants of it, each cold and unshared (its own cache
directory), and compares every knob's (status, stage) with the reference's. Variants that share the reference's
census_key would be served its census; the last variant moves VACUUM_E_MAX to 5, a threshold whose value decides
whether a term is live at initialisation, to probe the abstraction's known limit. Run with PYTHONPATH=<tree>/src.
Usage: python share_soundness.py <checkout> <scratch dir>
"""
import os
import shutil
import sys
import time
from pathlib import Path

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

checkout, scratch = Path(sys.argv[1]), Path(sys.argv[2])
os.environ.pop(pf.CENSUS_ENV, None)
base = Config.from_yaml(checkout / "configs" / "default.yaml")
weights = {n: getattr(base, n) for n in pf.continuous_knobs() if n.startswith("LAMBDA_") and getattr(base, n) != 0.0
           and n not in ("LAMBDA_VAC",)}
variants = [
    ("reference", {}),
    ("LR x10", {"LR": base.LR * 10}),
    ("LR x0.1", {"LR": base.LR * 0.1}),
    ("loss weights x10", {n: v * 10 for n, v in weights.items()}),
    ("loss weights x0.1", {n: v * 0.1 for n, v in weights.items()}),
    ("betas 0.5 / 0.9, multipliers 1", {"ADAM_BETA1": 0.5, "ADAM_BETA2": 0.9, "INDICATOR_LR_MULT": 1.0,
                                        "INDICATOR_GRAD_MULT": 1.0, "DIRECTION_SKIP_L2": 1e-2}),
    ("RHO_MAX 0.5, T_PERP weights x3", {"RHO_MAX": 0.5, "LAMBDA_T_PERP": base.LAMBDA_T_PERP * 3}),
    ("VACUUM_E_MAX 5 (a threshold)", {"VACUUM_E_MAX": 5.0}),
]
ref_rows, ref_key = None, None
for label, changes in variants:
    cfg = base.copy(**changes)
    cache = scratch / "share_soundness_cache" / label.split()[0]
    if cache.exists():
        shutil.rmtree(cache)
    os.environ[pf.CACHE_ENV] = str(cache)
    t0 = time.perf_counter()
    res = pf.run_census(cfg, maths=False, use_cache=False)
    rows = {n: (r["status"], r.get("stage")) for n, r in res["fields"].items()}
    key = pf.census_key(cfg)
    if ref_rows is None:
        ref_rows, ref_key = rows, key
    diff = {n: (ref_rows.get(n), rows.get(n)) for n in sorted(set(ref_rows) | set(rows)) if ref_rows.get(n) != rows.get(n)}
    findings = [(f["kind"], f["field"]) for f in res["findings"]]
    print(f"{label:34s} shares the reference's key: {key == ref_key!s:5s} {time.perf_counter() - t0:5.1f} s "
          f"status {res['status']}; findings {findings}; (status, stage) differing from the reference: {diff or 'none'}",
          flush=True)
