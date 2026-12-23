"""Write tests/data/nt149_backtest_digests.json from the CURRENT code (NT-149's fixture; run it before the speed
commit, never after it).

    python runs/impl_logs/nt-081/make_nt149_fixture.py <repo root>
"""
import importlib.util
import json
import platform
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location("bitwise", root / "tests" / "test_backtest_bitwise.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
from neural_trade.strategy import Strategies  # noqa: E402

sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
digests = mod.compute()
doc = {"written_by": "runs/impl_logs/nt-081/make_nt149_fixture.py", "code": f"{sha} (before the NT-149 speed commit)",
       "strategies": sorted(Strategies.list_names()), "digests": digests, "platform": platform.system()}
mod.FIXTURE.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
print(f"wrote {len(digests)} digests of {len(doc['strategies'])} strategies at {sha} -> {mod.FIXTURE}")
