"""Export every registered strategy (name, tags, docstring first line, dataclass params with defaults and search ranges)
and the BacktestConfig fields to JSON for the control panel."""
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
REPO_ROOT = _HERE.parents[3]          # docs/presentation/strategy_vision/scripts -> repo root
DATA_DIR = _HERE.parent / "data"     # outputs live next to the page builder
import dataclasses, json, sys, io, inspect
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(REPO_ROOT / "src"))
import neural_trade  # noqa: F401
from neural_trade.registries import load_all
load_all()
from neural_trade.strategy.strategies import Strategies
from neural_trade.strategy import backtest as bt

def jsonable(v):
    try:
        json.dumps(v); return v
    except TypeError:
        return repr(v)

out = {"strategies": [], "backtest": []}
listing = Strategies.list()
meta = {d["name"]: d for d in listing}
names = list(meta)
for name in names:
    try:
        cls = Strategies.get(name)
    except Exception as e:
        print("skip", name, e); continue
    entry = {"name": name, "doc": (inspect.getdoc(cls) or "").split("\n")[0][:300], "params": []}
    if dataclasses.is_dataclass(cls):
        for f in dataclasses.fields(cls):
            if f.name.startswith("_"):
                continue
            default = f.default if f.default is not dataclasses.MISSING else (
                f.default_factory() if f.default_factory is not dataclasses.MISSING else None)
            entry["params"].append({"name": f.name, "default": jsonable(default),
                                    "search": dict(f.metadata.get("search", {})) or None})
    out["strategies"].append(entry)
BC = getattr(bt, "BacktestConfig", None)
if BC is not None and dataclasses.is_dataclass(BC):
    for f in dataclasses.fields(BC):
        default = f.default if f.default is not dataclasses.MISSING else (
            f.default_factory() if f.default_factory is not dataclasses.MISSING else None)
        out["backtest"].append({"name": f.name, "default": jsonable(default)})
json.dump(out, open(str(DATA_DIR / "strategies.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for s in out["strategies"]:
    print(s["name"], s.get("tags"), "|", ", ".join(f"{p['name']}={p['default']}{'~' if p['search'] else ''}" for p in s["params"])[:300])
print("backtest:", ", ".join(f"{b['name']}={b['default']}" for b in out["backtest"])[:600])
