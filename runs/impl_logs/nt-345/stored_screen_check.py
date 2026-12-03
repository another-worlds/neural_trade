"""NT-345: resuming the stored example_6h screen (record written before NT-323) on a scratch copy of its directory is
refused with the message, and nothing is written. CPU, stub trainer (no training)."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import neural_trade  # noqa: F401  (before tensorflow)
from neural_trade.experiments.screen import ScreenError, ScreenSpec, merge_results, run_screen

root = Path(__file__).resolve().parents[3]
store = Path(tempfile.mkdtemp(prefix="nt345_")) / "runs"
shutil.copytree(root / "runs" / "screens" / "example_6h", store / "screens" / "example_6h")
before = sorted((p.name, p.read_bytes()) for p in (store / "screens" / "example_6h").iterdir())
spec = ScreenSpec.from_yaml(root / "configs" / "screens" / "example_6h.yaml")
print("spec.base().VARIANCE_CONTEXT =", spec.base().VARIANCE_CONTEXT)
print("stored rows:", len(merge_results(store, "example_6h")))
calls = []
try:
    run_screen(spec, store=store, trainer=lambda *a, **k: calls.append(1))
    print("NOT REFUSED")
    sys.exit(1)
except ScreenError as exc:
    print("refused:", exc)
after = sorted((p.name, p.read_bytes()) for p in (store / "screens" / "example_6h").iterdir())
print("trainer calls:", len(calls), "| directory unchanged:", before == after)
shutil.rmtree(store.parent)
