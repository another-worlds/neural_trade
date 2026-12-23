"""NT-392 / NT-394 / NT-136: the branch's three measurements in one process (one start through the machine's gate).

1. warmup_reach.py --mode final: the warm-up reach of the real code, Config.INDICATOR_WARMUP off and fill
   -> warmup_reach_final.json;
2. scale_measure.py: NT-136 criterion 2, channel RMS and Bi-GRU gate pre-activations, switch off and on and at the
   composition corners -> scale_measure.json;
3. op_count.py: the layer's graph size and CPU time per switch -> op_count_branch.json (the base commit's numbers
   come from a separate run of op_count.py with PYTHONPATH on the base's src -> op_count_base.json).

Usage: python measure_branch.py [--skip reach,scale,ops]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"nt392_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(skip):
    t0 = time.time()
    if "reach" not in skip:
        _load("warmup_reach").main(str(HERE / "warmup_reach_final.json"), "final", 512)
        print(f"[measure_branch] reach done at {time.time() - t0:.0f} s", flush=True)
    if "scale" not in skip:
        _load("scale_measure").main(str(HERE / "scale_measure.json"))
        print(f"[measure_branch] scale done at {time.time() - t0:.0f} s", flush=True)
    if "ops" not in skip:
        _load("op_count").main(str(HERE / "op_count_branch.json"))
        print(f"[measure_branch] ops done at {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="")
    main({s for s in ap.parse_args().skip.split(",") if s})
