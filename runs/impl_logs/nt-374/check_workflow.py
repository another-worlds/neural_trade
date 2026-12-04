"""NT-374 evidence 4: ci.yml parses with PyYAML, every `needs` names a job, and every artifact the coverage job
downloads is one the unit shards upload."""
from __future__ import annotations

import fnmatch
import sys
from pathlib import Path

import yaml

wf = yaml.safe_load(Path(".github/workflows/ci.yml").read_text(encoding="utf-8"))
jobs = wf["jobs"]
ok = True
print("jobs:", ", ".join(jobs))
for name, job in jobs.items():
    needs = job.get("needs", [])
    needs = [needs] if isinstance(needs, str) else needs
    for n in needs:
        good = n in jobs
        ok &= good
        print(f"  {name} needs {n}: {'ok' if good else 'MISSING'}")
    print(f"  {name}: timeout-minutes {job.get('timeout-minutes')}")
shards = jobs["unit"]["strategy"]["matrix"]["shard"]
uploads = []
for step in jobs["unit"]["steps"]:
    if str(step.get("uses", "")).startswith("actions/upload-artifact"):
        tmpl = step["with"]["name"]
        uploads += [tmpl.replace("${{ matrix.shard }}", str(s)) for s in shards]
print("unit uploads:", uploads)
for job in ("coverage",):
    for step in jobs[job]["steps"]:
        if str(step.get("uses", "")).startswith("actions/download-artifact"):
            pat = step["with"]["pattern"]
            hit = sorted(u for u in uploads if fnmatch.fnmatch(u, pat))
            good = len(hit) == len(shards) and all(h.startswith("coverage-data-") for h in hit)
            ok &= good
            print(f"  {job} downloads pattern {pat!r} -> {hit}: {'ok' if good else 'MISMATCH'}")
uses = sorted({s["uses"] for j in jobs.values() for s in j["steps"] if "uses" in s})
print("actions used:", uses)
print("RESULT", "ok" if ok else "FAIL")
sys.exit(0 if ok else 1)
