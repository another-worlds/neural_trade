"""Scan every committed version (hash and date only; commit subjects are not printed) of the legacy inference.ipynb (all refs) for direction/AUC/win-rate numbers."""
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
REPO_ROOT = _HERE.parents[3]          # docs/presentation/strategy_vision/scripts -> repo root
DATA_DIR = _HERE.parent / "data"     # outputs live next to the page builder
import json, re, subprocess, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
REPO = str(REPO_ROOT)
def git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True).stdout.decode("utf-8", "replace")
revs = git("log", "--all", "--format=%h %ad", "--date=short", "--", "inference.ipynb", "notebooks/01_training.ipynb").splitlines()
print(len(revs), "revisions")
pat = re.compile(r"(dir_acc|ROC-AUC|AUC|Accuracy:|Win Rate|win rate|Sharpe|Total Return|hit)", re.I)
seen = set()
for line in revs[:60]:
    h = line.split()[0]
    for path in ("inference.ipynb", "notebooks/01_training.ipynb"):
        raw = git("show", f"{h}:{path}")
        if not raw.strip().startswith("{"):
            continue
        try:
            nb = json.loads(raw)
        except Exception:
            continue
        hits = []
        for c in nb.get("cells", []):
            for o in c.get("outputs", []):
                txt = "".join(o.get("text", [])) if "text" in o else "".join(o.get("data", {}).get("text/plain", []))
                for l in txt.splitlines():
                    if pat.search(l) and any(ch.isdigit() for ch in l) and len(l) < 160:
                        hits.append(l.strip())
        key = (path, tuple(hits[:6]))
        if hits and key not in seen:
            seen.add(key)
            print("==", line[:90], path)
            for l in hits[:8]:
                print("    ", l)
