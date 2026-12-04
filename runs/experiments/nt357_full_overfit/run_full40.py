"""Wrapper: run NT-357's inject_overfit.py with MONITOR_MODE 'soft' (the script sets only MONITOR_THRESHOLDS v3)."""
import runpy
import sys

import neural_trade  # noqa: F401
from neural_trade.core import config as cfg_mod

_real_validate = cfg_mod.Config.validate


def _validate(self, *a, **k):
    self.MONITOR_MODE = "soft"
    return _real_validate(self, *a, **k)


cfg_mod.Config.validate = _validate
script = "D:/Разобрать/nt/nt_exp_357/runs/impl_logs/nt-357/inject_overfit.py"
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
