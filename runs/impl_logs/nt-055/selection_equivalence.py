"""Old inline selection (ci.yml at d4eb3748) against scripts/ci_shards.py select, for every shard."""
import os, subprocess, sys
old_yml = subprocess.run(["git", "show", "d4eb3748:.github/workflows/ci.yml"], capture_output=True, text=True, encoding="utf-8").stdout
body = old_yml.split("<<'PY'", 1)[1].split("\n", 1)[1].split("\n          PY", 1)[0]
body = "\n".join(l[10:] for l in body.splitlines())
ns = {}
exec("WEIGHTS = " + body.split("WEIGHTS = ", 1)[1].split("DEFAULT = 3")[0], ns)
sys.path.insert(0, "scripts")
import ci_shards
print("weights equal:", ns["WEIGHTS"] == ci_shards.WEIGHTS, len(ns["WEIGHTS"]))
same = True
for k in range(1, 6):
    env = dict(os.environ, NT_SHARDS="5", NT_SHARD=str(k))
    a = subprocess.run([sys.executable, "-c", body], env=env, capture_output=True, text=True).stdout
    b = subprocess.run([sys.executable, "scripts/ci_shards.py", "select"], env=env, capture_output=True, text=True).stdout
    print(f"shard {k}: old {len(a.split())} ignores, new {len(b.split())} ignores, identical {a == b}")
    same &= a == b
print("ALL IDENTICAL" if same else "DIFFER")
