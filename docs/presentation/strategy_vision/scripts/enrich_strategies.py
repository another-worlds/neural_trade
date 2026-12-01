"""Add descriptions, tags and BacktestConfig fields to strategies.json (idempotent)."""
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
REPO_ROOT = _HERE.parents[3]          # docs/presentation/strategy_vision/scripts -> repo root
DATA_DIR = _HERE.parent / "data"     # outputs live next to the page builder
import json, dataclasses, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(REPO_ROOT / "src"))
import neural_trade  # noqa: F401
from neural_trade.registries import load_all
load_all()
from neural_trade.strategy.strategies import Strategies
from neural_trade.strategy.backtest import BacktestConfig
p = str(DATA_DIR / "strategies.json")
d = json.load(open(p, encoding="utf-8"))
meta = {m["name"]: m for m in Strategies.list()}
for s in d["strategies"]:
    m = meta.get(s["name"], {})
    s["doc"] = m.get("description", s.get("doc", ""))
    s["tags"] = list(m.get("tags", []))
inst = BacktestConfig()
d["backtest"] = [{"name": f.name, "default": getattr(inst, f.name)} for f in dataclasses.fields(BacktestConfig)]
json.dump(d, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=repr)
print(len(d["strategies"]), "strategies;", len(d["backtest"]), "backtest fields")
