"""NT-374: the CI shard plan, computed with the exact selection code of .github/workflows/ci.yml.

    python runs/impl_logs/nt-374/shard_plan.py weights JUNIT.xml [JUNIT.xml ...]
        per-file seconds from junit files (sum of testcase times), printed as the WEIGHTS lines for ci.yml
    python runs/impl_logs/nt-374/shard_plan.py plan JUNIT.xml [JUNIT.xml ...]
        runs ci.yml's own selection step for every shard and prints each shard's files and its total
        of the measured seconds from the junit files

Run from the repository root. The selection step is read from the workflow (the step named
"Select this shard's test files", its python heredoc), so this script checks what CI runs.
"""
from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import yaml

STEP = "Select this shard's test files"


def file_of(classname: str) -> str:
    parts = classname.split(".")
    for cut in range(len(parts), 0, -1):
        cand = Path(*parts[:cut]).with_suffix(".py")
        if cand.exists():
            return cand.as_posix()
    raise SystemExit(f"no file for classname {classname!r}")


def per_file_seconds(junits) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for j in junits:
        for case in ET.parse(j).getroot().iter("testcase"):
            out[file_of(case.get("classname"))] += float(case.get("time") or 0.0)
    return dict(out)


def workflow():
    return yaml.safe_load(Path(".github/workflows/ci.yml").read_text(encoding="utf-8"))


def selection_script() -> str:
    for step in workflow()["jobs"]["unit"]["steps"]:
        if step.get("name") == STEP:
            run = step["run"]
            body = run.split("<<'PY'", 1)[1].split("\n", 1)[1]
            return body.rsplit("\nPY", 1)[0]
    raise SystemExit(f"step {STEP!r} not found")


def shard_count() -> int:
    return len(workflow()["jobs"]["unit"]["strategy"]["matrix"]["shard"])


def ignores_for(k: int, n: int) -> list[str]:
    env = dict(os.environ, NT_SHARDS=str(n), NT_SHARD=str(k))
    res = subprocess.run([sys.executable, "-c", selection_script()], env=env, capture_output=True, text=True,
                         check=True)
    return [line.split("=", 1)[1] for line in res.stdout.split()]


def all_files() -> list[str]:
    return sorted(p.as_posix() for p in Path("tests").rglob("*.py") if p.name not in ("conftest.py", "__init__.py"))


def main(argv) -> int:
    mode, junits = argv[0], argv[1:]
    secs = per_file_seconds(junits)
    if mode == "weights":
        for f, s in sorted(secs.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f'    "{f}": {s:.0f},')
        print(f"# total {sum(secs.values()):.0f} s over {len(secs)} files")
        return 0
    n = shard_count()
    files = all_files()
    total = sum(secs.values())
    seen: dict[str, int] = {}
    for k in range(1, n + 1):
        ign = set(ignores_for(k, n))
        mine = [f for f in files if f not in ign]
        for f in mine:
            if f in seen:
                raise SystemExit(f"{f} in shard {seen[f]} and {k}")
            seen[f] = k
        t = sum(secs.get(f, 0.0) for f in mine)
        print(f"shard {k}/{n}: {len(mine):3d} files, measured {t:7.0f} s ({100 * t / total:5.1f}% of {total:.0f} s)")
        for f in sorted(mine, key=lambda f: -secs.get(f, 0.0)):
            print(f"    {secs.get(f, 0.0):7.1f}  {f}")
    missing = [f for f in files if f not in seen]
    print(f"files {len(files)}, assigned {len(seen)}, missing {missing}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
