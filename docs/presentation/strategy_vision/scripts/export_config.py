"""Export every Config field (effective default from configs/default.yaml, group, doc, unit, range, choices) to JSON
for the strategy HTML's control panel. Also lists the original (master) Config names for the mapping."""
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
REPO_ROOT = _HERE.parents[3]          # docs/presentation/strategy_vision/scripts -> repo root
DATA_DIR = _HERE.parent / "data"     # outputs live next to the page builder
import dataclasses, json, sys, io, re, subprocess
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(REPO_ROOT / "src"))
import neural_trade  # noqa: F401  (puts CUDA DLLs on PATH; harmless on CPU)
from neural_trade.core.config import Config

REPO = str(REPO_ROOT)
cfg = Config.from_yaml(REPO + r"\configs\default.yaml")
base = Config()
yaml_keys = set()
for line in open(REPO + r"\configs\default.yaml", encoding="utf-8"):
    m = re.match(r"^([A-Z][A-Z0-9_]*)\s*:", line)
    if m:
        yaml_keys.add(m.group(1))

def jsonable(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        return repr(v)

fields = []
for f in dataclasses.fields(Config):
    md = dict(f.metadata)
    if not md:
        continue
    val = getattr(cfg, f.name)
    fields.append({
        "name": f.name,
        "group": md.get("group"),
        "doc": md.get("doc"),
        "unit": md.get("unit"),
        "min": md.get("minimum"), "max": md.get("maximum"),
        "step": md.get("step"), "log": md.get("log"),
        "choices": list(md["choices"]) if md.get("choices") else None,
        "tunable": md.get("tunable"), "deprecated": md.get("deprecated"),
        "default": jsonable(val),
        "in_default_yaml": f.name in yaml_keys,
        "type": type(val).__name__,
    })

# original Config names (master model.py class Config)
src = subprocess.run(["git", "-C", REPO, "show", "master:model.py"], capture_output=True).stdout.decode("utf-8", "replace")
m = re.search(r"^class Config:(.*?)^class ", src, flags=re.S | re.M)
orig = {}
if m:
    for line in m.group(1).splitlines():
        mm = re.match(r"^\s{4}([A-Z][A-Z0-9_]*)\s*=\s*(.+?)\s*(#.*)?$", line)
        if mm:
            orig[mm.group(1)] = mm.group(2).strip()
out = {"n_fields": len(fields), "fields": fields, "original_config": orig}
path = str(DATA_DIR / "config_fields.json")
json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
groups = {}
for f in fields:
    groups[f["group"]] = groups.get(f["group"], 0) + 1
print("fields", len(fields), "groups", groups)
print("original names", len(orig), "shared with today:", sorted(set(orig) & {f['name'] for f in fields})[:80])
