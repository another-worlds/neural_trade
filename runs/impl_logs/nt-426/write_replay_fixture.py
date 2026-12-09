"""NT-426: write the replay of v1-v5 on NT-356's 19 done cells, with the monitor code this checkout's src holds.

The replay is ``tests/test_monitor_lr_clock_nt426.py``'s own (``replay_all``), so the test compares like with like.
Run once on the code before NT-426 (f400f53e) to write the fixture, and again after the change to show the bytes:

    PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python \
        runs/impl_logs/nt-426/write_replay_fixture.py --out <file.json.gz> [--label before|after]

Prints and appends to ``runs/impl_logs/nt-426/replay_<label>.txt``: the git HEAD, the sha256 of
``src/neural_trade/training/monitor.py``, the sha256 of the uncompressed JSON, and the replay's counts.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="before")
    a = ap.parse_args(argv)
    spec = importlib.util.spec_from_file_location("t426", REPO / "tests" / "test_monitor_lr_clock_nt426.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import neural_trade.training.monitor as monitor

    src = Path(monitor.__file__).resolve()
    assert src.is_relative_to(REPO), f"the monitor imported is {src}, not this checkout's (set PYTHONPATH)"
    sha_json = mod.write_fixture(Path(a.out))
    data = json.loads(gzip.decompress(Path(a.out).read_bytes()).decode("utf-8"))
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=REPO, capture_output=True,
                           text=True).stdout.strip()
    reps = data["replays"]
    n_vals = sum(len(v) for r in reps.values() for v in r["values"].values())
    n_steps = sum(len(v) for r in reps.values() for v in r["step_values"].values())
    n_alarms = sum(len(r["alarms"]) for r in reps.values())
    n_gs = sum(1 for r in reps.values() for n in mod.GRAD_SHARE for x in r["grad_share_per_epoch"][n]
               if isinstance(x, list))
    lines = [f"label {a.label}", f"git HEAD {head}", f"src changes not committed: {dirty or 'none'}",
             f"monitor.py {src.relative_to(REPO).as_posix()} sha256 {_sha_lf(src)}",
             f"output {a.out}", f"uncompressed JSON sha256 {sha_json}",
             f"replays {len(reps)} (cells {len(data['inputs'])} x files {sorted(data['files'])})",
             f"epoch-detector values {n_vals}; step-detector values {n_steps}; alarms (skipped lines included) "
             f"{n_alarms}; grad_share_* epochs evaluated {n_gs}"]
    for v, f in sorted(data["files"].items()):
        lines.append(f"  file {v}: {f['spec']} sha256 {f['sha256']}")
    text = "\n".join(lines) + "\n"
    print(text)
    with open(HERE / f"replay_{a.label}.txt", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")
    return 0


def _sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
