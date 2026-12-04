"""NT-338 scratch: the census on the tests' tiny close-only config (tests/conftest.py tiny_close_only_config), the hinge
knobs and one knob per stage, in this process; prints each row."""
import json
import sys
import time

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

sys.path.insert(0, "D:/Разобрать/nt/nt_338")
from tests.conftest import PRE_D073  # noqa: E402


def tiny():
    cfg = Config()
    cfg.EPOCHS, cfg.BATCH_SIZE, cfg.MAX_SEQUENCE_COUNT, cfg.PATIENCE, cfg.EARLY = 1, 16, 600, 1, 1
    cfg.validate()
    cfg.INPUT_SERIES = ["close"]
    for k, v in PRE_D073.items():
        setattr(cfg, k, v)
    cfg.INDICATOR_FAMILIES = {}
    cfg.MA_SPANS, cfg.MACD_SETTINGS, cfg.RSI_PERIODS, cfg.BB_PERIODS = [5], [{"fast": 12, "slow": 26, "signal": 9}], [14], [20]
    cfg.validate()
    return cfg


fields = sys.argv[1:] or ["LAMBDA_VAC", "LAMBDA_IFE", "RHO_MAX", "LAMBDA_CASIMIR", "INDICATOR_GRAD_MULT", "LR",
                          "WEIGHT_DECAY", "LAMBDA_TREND_OUTER", "LAMBDA_DIR_ALIGN", "LAMBDA_POINT"]
cfg = tiny()
t0 = time.perf_counter()
res = pf.census(cfg, fields=fields)
print(f"census {time.perf_counter() - t0:.1f} s; findings: {[(f['kind'], f['field']) for f in res['findings']]}")
for name, row in res["fields"].items():
    eff = row.get("effect") or {}
    print(f"  {name:22s} {row['status']:18s} {row.get('stage', ''):16s} {row.get('seconds', '')!s:7s} "
          f"{eff.get('observable', '')[:30]:30s} {eff.get('base', '')!s:.12} -> {eff.get('variant', '')!s:.12}")
