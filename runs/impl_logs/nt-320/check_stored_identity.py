"""NT-320 criterion 1: the resume identity (NT-083, ``experiments.scenario.config_hash_of_dir``) of every stored run
directory in git is the same before and after the change.

Usage, from the worktree: ``python runs/impl_logs/nt-320/check_stored_identity.py <base sha> <scratch dir>``. It
extracts the base commit's ``src/`` into the scratch directory (``git archive``), then computes the hash of every
tracked run directory with a ``config.yaml`` twice, in two processes: once with the base's source and once with this
checkout's, and compares. No TensorFlow is imported. Prints the counts and every directory whose hash differs.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

_CHILD = r"""
import json, sys
from pathlib import Path
from neural_trade.experiments.scenario import config_hash_of_dir
out = {}
for d in json.loads(sys.stdin.read()):
    out[d] = config_hash_of_dir(Path(d))
print(json.dumps(out))
"""


def _hashes(src: Path, dirs) -> dict:
    env = {**__import__("os").environ, "PYTHONPATH": str(src), "PYTHONIOENCODING": "utf-8"}
    res = subprocess.run([sys.executable, "-c", _CHILD], input=json.dumps(dirs), capture_output=True, text=True,
                         env=env, cwd=str(ROOT), check=True, encoding="utf-8")
    return json.loads(res.stdout.strip().splitlines()[-1])


def main(base: str, scratch: str) -> int:
    scratch = Path(scratch)
    base_src = scratch / f"base_src_{base[:8]}"
    if not (base_src / "src" / "neural_trade").is_dir():
        blob = subprocess.run(["git", "archive", base, "src"], cwd=ROOT, capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            tar.extractall(base_src)
    files = subprocess.run(["git", "ls-files", "runs"], cwd=ROOT, capture_output=True, text=True, check=True,
                           encoding="utf-8").stdout.splitlines()
    dirs = sorted({str((ROOT / f).parent) for f in files if f.endswith("/config.yaml")})
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    before = _hashes(base_src / "src", dirs)
    after = _hashes(ROOT / "src", dirs)
    differ = [d for d in dirs if before[d] != after[d]]
    readable = sum(1 for d in dirs if before[d] is not None)
    print(f"base {base}, head {head.strip()}")
    print(f"stored run directories with a config.yaml in git: {len(dirs)}; identity computable at the base: {readable}")
    print(f"same identity hash before and after: {len(dirs) - len(differ)}; different: {len(differ)}")
    for d in differ:
        print(f"  DIFFERS {Path(d).relative_to(ROOT)}: {before[d]} -> {after[d]}")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
