"""NT-315: list score_baseline.py's outputs on the base source (base_a, e6b78185 at 02:01) and on the branch
(branch_a, 02:11, the scorer refactor), file by file with their sha256, and whether each pair is equal.

    python bit_identity_listing.py <out.txt>
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
base, branch = HERE / "base_a", HERE / "branch_a"


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


files = sorted({p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}
               | {p.relative_to(branch).as_posix() for p in branch.rglob("*") if p.is_file()})
lines = ["score_result on the base source (base_a) against the branch (branch_a): every output file, sha256", ""]
same = 0
for rel in files:
    a, b = base / rel, branch / rel
    da = digest(a) if a.is_file() else "(missing)"
    db = digest(b) if b.is_file() else "(missing)"
    ok = da == db
    same += ok
    lines.append(f"{'same' if ok else 'DIFFERENT':9s} {rel:55s} {da[:16]} {db[:16]} {a.stat().st_size if a.is_file() else 0:>9d} B")
lines += ["", f"{same} of {len(files)} files identical"]
Path(sys.argv[1]).write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
