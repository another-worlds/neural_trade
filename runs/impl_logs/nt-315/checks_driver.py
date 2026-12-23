"""NT-315: the identity proof on the branch and the two CPU runs, in one process (one gate start).

    python checks_driver.py            (PYTHONPATH = pre_merge/src: the branch at 12374756, before the merge of remediation/plan)

1. identity_baseline.py on the branch -> identity_branch.json, compared with identity_base.json (recorded at 02:00 on the
   unchanged source e6b78185): every scenario's spec hash, settings hash, to_dict, settings, cell keys, config hashes and
   run names, and every compare spec's hash; the difference goes to identity_diff.txt.
2. score_baseline.py on the branch -> branch_final/, file by file against base_a/ (the same script on e6b78185 at
   02:01) -> bit_identity_final.txt: score_result's outputs unchanged by the refactor.
3. cpu_runs.py cpu_out a b (the seed ensembles of capacity_v1 and funnel_night_v1_confirm from stored predictions).
"""
import json
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "D:/Разобрать/nt/nt_scratch_1223/nt315/pre_merge"


def flat(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{prefix}/{k}"))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flat(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


sys.argv = [str(HERE / "identity_baseline.py"), REPO, str(HERE / "identity_branch.json")]
runpy.run_path(str(HERE / "identity_baseline.py"), run_name="__main__")
base = json.loads((HERE / "identity_base.json").read_text(encoding="utf-8"))
branch = json.loads((HERE / "identity_branch.json").read_text(encoding="utf-8"))
fb = {k: v for k, v in flat(base).items() if not k.startswith("/source")}
fn = {k: v for k, v in flat(branch).items() if not k.startswith("/source")}
diff = sorted(set(fb) ^ set(fn)) + sorted(k for k in set(fb) & set(fn) if fb[k] != fn[k])
n_cells = sum(len(v.get("cells", {})) for v in branch["scenarios"].values())
n_err = sum("error" in v for v in branch["scenarios"].values())
lines = [f"identity: base {base['source']} (02:00, e6b78185) against branch {branch['source']}",
         f"  scenario specs {len(branch['scenarios'])} ({n_err} not buildable), cells {n_cells}, "
         f"compare specs {len(branch['compares'])}; compared values {len(fb)}",
         f"  differing values: {len(diff)}"] + [f"    {k}: {fb.get(k)!r} -> {fn.get(k)!r}" for k in diff[:50]]
(HERE / "identity_diff.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines), flush=True)

# score_result on the branch's final source again (branch_final), file by file against the base's outputs (base_a)
import hashlib  # noqa: E402
import shutil  # noqa: E402

final = HERE / "branch_final"
if final.exists():
    shutil.rmtree(final)          # this script's own output of an earlier attempt
sys.argv = [str(HERE / "score_baseline.py"), str(final)]
runpy.run_path(str(HERE / "score_baseline.py"), run_name="__main__")
base_dir = HERE / "base_a"
rels = sorted({p.relative_to(base_dir).as_posix() for p in base_dir.rglob("*") if p.is_file()}
              | {p.relative_to(final).as_posix() for p in final.rglob("*") if p.is_file()})


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "(missing)"


rows = [(rel, _sha(base_dir / rel), _sha(final / rel)) for rel in rels]
out = ["score_result on the base source e6b78185 (base_a, 02:01) against the branch's final source (branch_final): "
       "every output file, sha256", ""]
out += [f"{'same' if a == b else 'DIFFERENT':9s} {rel:55s} {a[:16]} {b[:16]}" for rel, a, b in rows]
out += ["", f"{sum(a == b for _, a, b in rows)} of {len(rows)} files identical"]
(HERE / "bit_identity_final.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out), flush=True)

sys.argv = [str(HERE / "cpu_runs.py"), str(HERE / "cpu_out"), "a", "b"]
runpy.run_path(str(HERE / "cpu_runs.py"), run_name="__main__")
