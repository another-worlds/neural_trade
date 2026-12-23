"""NT-444: scripts/presentation/extract_math.py now reads a screen row's clip numbers through screen.clip_fields. Over the
committed l1 rows its screens() must give the same data as the script before the change (a161e0a9, which read the old
names directly), both run now on the same rows. Writes nothing in the repository."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("D:/Разобрать/nt/nt_444")
SCR = Path("D:/Разобрать/nt/nt_scratch_1223/nt444")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old_src = subprocess.run(["git", "show", "a161e0a9:scripts/presentation/extract_math.py"], cwd=ROOT,
                         capture_output=True, check=True).stdout
(SCR / "extract_math_before.py").write_bytes(old_src)
before = load("extract_math_before", SCR / "extract_math_before.py")
before.REPO = ROOT   # its REPO comes from its own path, which is the scratch folder here
after = load("extract_math_after", ROOT / "scripts" / "presentation" / "extract_math.py")
assert before.REPO == after.REPO == ROOT, (before.REPO, after.REPO)
old_rows = json.loads(json.dumps(before.screens()))
new_rows = json.loads(json.dumps(after.screens()))
print(f"rows: before {len(old_rows)}, after (through clip_fields) {len(new_rows)}")
diff = [i for i, (a, b) in enumerate(zip(old_rows, new_rows)) if a != b]
print(f"rows that differ: {len(diff)}; rows with a clipped share: {sum(r['clipped'] is not None for r in new_rows)}")
ok = len(old_rows) == len(new_rows) and not diff
print("EQUAL" if ok else f"DIFFERENT, first rows {diff[:5]}")
sys.exit(0 if ok else 1)
