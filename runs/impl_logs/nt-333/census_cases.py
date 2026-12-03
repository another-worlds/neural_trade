"""Which shipped configurations tests/test_preflight_configs.py collects, with the scenarios' MONITOR_THRESHOLDS pins
as committed and with the pins removed (the field at its default): the pins' effect on the slow census cases."""
import sys
from pathlib import Path

WT = Path(sys.argv[1])
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.experiments.scenario import Scenario  # noqa: E402
from neural_trade.training import preflight as pf  # noqa: E402

CONFIGS = WT / "configs"


def shipped(unpin: bool):
    found = {}
    for path in (CONFIGS / "default.yaml", CONFIGS / "ci.yaml"):
        cfg = Config.from_yaml(path)
        found.setdefault(pf.census_key(cfg), f"configs/{path.name}")
    for path in sorted((CONFIGS / "scenarios").glob("*.yaml")):
        for conf in Scenario.from_yaml(path).configurations():
            cfg = conf.config.copy(MONITOR_THRESHOLDS="v2") if unpin else conf.config
            found.setdefault(pf.census_key(cfg), f"scenarios/{path.name}:{conf.name}")
    return set(found.values())


pinned, unpinned = shipped(False), shipped(True)
print("cases with the pins:", len(pinned), "| with the field at its default:", len(unpinned))
print("only with the pins:", sorted(pinned - unpinned))
print("only without:", sorted(unpinned - pinned))
