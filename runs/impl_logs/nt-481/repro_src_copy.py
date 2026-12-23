"""NT-481 criterion 4: why the NT-103 trainer test failed with a missing file in QA's mutation runs (QA of NT-103, F6).

QA's harness (D:/Разобрать/nt/nt_scratch_1223/qa103/run_mutants.sh) copied src/ alone for each mutant and ran the tests
with ``-o pythonpath=<copy>/src``. The monitor's default thresholds 'v2' resolve under the project root of the IMPORTED
package (core.config.monitor_thresholds_file: ``_PROJECT_ROOT = Path(core/config.py).resolve().parents[3]``), and a copy
of src/ has no configs/ beside it, so ``load_thresholds`` failed in ``read_bytes`` ("pathlib open ... 'rb'").

Run with PYTHONPATH pointing at a copy of src/ alone (no TensorFlow is imported):
    NT_BLOCK_TF=1 PYTHONPATH=<copy>/src python repro_src_copy.py <checkout>
It prints where 'v2' resolves from the copy, whether that file exists, the error ``read_bytes`` raises there, and that
the path the trainer tests now pass (``<checkout>/configs/monitor_thresholds_v2.yaml``) resolves to an existing file
with the frozen v2 sha256.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import neural_trade.core.config as config_mod
from neural_trade.core.config import monitor_thresholds_file

checkout = Path(sys.argv[1])
print("imported core.config from:", config_mod.__file__)
print("project root it derives:  ", config_mod._PROJECT_ROOT)
v2 = monitor_thresholds_file("v2")
print("'v2' resolves to:         ", v2, "| exists:", v2.exists())
try:
    v2.read_bytes()
    print("read_bytes: ok")
except OSError as exc:
    print("read_bytes raises:        ", type(exc).__name__, exc)
pinned = monitor_thresholds_file(str(checkout / "configs" / "monitor_thresholds_v2.yaml"))
raw = pinned.read_bytes().replace(b"\r\n", b"\n")
print("pinned path resolves to:  ", pinned, "| exists:", pinned.exists())
print("pinned sha256:            ", hashlib.sha256(raw).hexdigest())
