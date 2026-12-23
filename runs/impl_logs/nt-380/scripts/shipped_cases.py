"""NT-363: the number of census cases of tests/test_preflight_configs.py's slow test (the shipped configurations, one per
distinct census and maths key), with the training monitor's fields out of the keys (NT-363) and in them (before).

Usage: python shipped_cases.py <checkout>
"""
import sys
from pathlib import Path

tree = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(tree / "src"))
sys.path.insert(0, str(tree / "tests"))
import neural_trade  # noqa: E402,F401
from neural_trade.training import preflight as pf  # noqa: E402

import test_preflight_configs as tpc  # noqa: E402

now = tpc._shipped()
pf._NO_KEY = pf._NO_KEY - {"MONITOR_MODE", "MONITOR_THRESHOLDS"}
before = tpc._shipped()
print(f"census cases with the monitor fields out of the keys (NT-363): {len(now)}")
print(f"census cases with them in the keys (before NT-363):           {len(before)}")
extra = sorted({label for label, _cfg in before} - {label for label, _cfg in now})
print("the cases the monitor fields alone added:", extra)
