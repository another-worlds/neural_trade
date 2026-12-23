"""NT-382: write the replay of v1-v6 on the development cells, with the monitor code on PYTHONPATH.

The replay is ``tests/test_monitor_grace_nt382.py``'s own (``replay_all``), so the test compares like with like. Run
once on the code before NT-382 (68bfe934: its ``src`` and ``configs`` and ``scripts/calibrate_monitor.py``, extracted
with ``git archive`` into ``--base``), with that folder as the working directory so the v4-v6 paths resolve to its
``configs``; and again after the change (``--base`` the worktree) to show the bytes:

    PYTHONPATH=<base>/src CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python \\
        runs/impl_logs/nt-382/write_replay_fixture.py --base <base> --out <file.json.gz> --label before

Appends to ``runs/impl_logs/nt-382/replay_<label>.txt``: the monitor and calibrate_monitor files used and their
sha256, the sha256 of the uncompressed JSON, and the replay's counts.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def _sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="the checkout (or extracted tree) whose src, configs and "
                                                  "scripts/calibrate_monitor.py are replayed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="before")
    a = ap.parse_args(argv)
    base = Path(a.base).resolve()
    out = Path(a.out).resolve()
    spec = importlib.util.spec_from_file_location("t382", REPO / "tests" / "test_monitor_grace_nt382.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import neural_trade.training.monitor as monitor

    src = Path(monitor.__file__).resolve()
    assert src.is_relative_to(base), f"the monitor imported is {src}, not {base}'s (set PYTHONPATH)"
    cm_path = base / "scripts" / "calibrate_monitor.py"
    cm = mod._calibrate_monitor(cm_path)
    cwd = os.getcwd()
    os.chdir(base)                       # v4-v6 by relative path: the base's configs, as pytest reads the worktree's
    try:
        sha_json = mod.write_fixture(out, cm=cm, runs=REPO / "runs")
    finally:
        os.chdir(cwd)
    data = json.loads(gzip.decompress(out.read_bytes()).decode("utf-8"))
    reps = data["replays"]
    n_vals = sum(len(v) for r in reps.values() for v in r["values"].values())
    n_alarms = sum(len(r["alarms"]) for r in reps.values())
    n_fired = sum(1 for r in reps.values() for d in r["fired"] if d in mod.GRACE)
    lines = [f"label {a.label}", f"monitor.py {src} sha256 {_sha_lf(src)}",
             f"calibrate_monitor.py {cm_path} sha256 {_sha_lf(cm_path)}",
             f"output {out} ({out.stat().st_size} bytes)", f"uncompressed JSON sha256 {sha_json}",
             f"replays {len(reps)} (cells {len(data['inputs'])} x files {sorted(data['files'])})",
             f"epoch-detector values {n_vals}; alarms (skipped lines included) {n_alarms}; "
             f"(cell, file) pairs where gap_growth or val_far_below_baseline fired {n_fired}"]
    for v, f in sorted(data["files"].items()):
        lines.append(f"  file {v}: {f['spec']} sha256 {f['sha256']}")
    text = "\n".join(lines) + "\n"
    print(text)
    with open(HERE / f"replay_{a.label}.txt", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
