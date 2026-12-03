"""NT-325 criterion 9: every shipped configuration passes the preflight's knob census, or declares its inactive
fields with a reason (Config ``inactive_when``).

The configurations: ``configs/default.yaml``, ``configs/ci.yaml`` and every configuration (variant and grid point) of
every scenario under ``configs/scenarios/``. Configurations that differ only in the census-irrelevant fields (folds,
seeds, data layout, epochs: ``preflight._NO_KEY``) are one census. Each runs the real path (CPU subprocesses, about
25 s cold), so this is a slow test; the results are cached by ``preflight.census_key``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from neural_trade.core.config import Config
from neural_trade.experiments.scenario import Scenario
from neural_trade.training import preflight as pf

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def _shipped():
    found = {}
    for path in (CONFIGS / "default.yaml", CONFIGS / "ci.yaml"):
        cfg = Config.from_yaml(path)
        found.setdefault(pf.census_key(cfg), (f"configs/{path.name}", cfg))
    for path in sorted((CONFIGS / "scenarios").glob("*.yaml")):
        for conf in Scenario.from_yaml(path).configurations():
            found.setdefault(pf.census_key(conf.config), (f"scenarios/{path.name}:{conf.name}", conf.config))
    return sorted(found.values(), key=lambda item: item[0])


SHIPPED = _shipped()


def test_the_shipped_configurations_are_collected():
    labels = [label for label, _ in SHIPPED]
    assert "configs/default.yaml" in labels and len(SHIPPED) >= 20


@pytest.mark.slow
@pytest.mark.parametrize("label,cfg", SHIPPED, ids=[label for label, _ in SHIPPED])
def test_the_shipped_configuration_passes_the_preflight_census(label, cfg, monkeypatch):
    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    res = pf.run_census(cfg, workers=2)
    assert res["status"] == "done", res.get("reason")
    # NT-326: the maths checks run in the same call; a note (the direction head starting away from ln 2, the
    # pre-D-073 configurations) is not a block
    blocking = [f for f in res["findings"] if f.get("level", "violation") == "violation"]
    assert blocking == [], "\n".join(f["message"] for f in blocking)
    assert "maths" in res and res["maths"]["thresholds_sha256"]
    statuses = {row["status"] for row in res["fields"].values()}
    assert statuses <= {"effect", "declared_inactive", "exempt", "not_moved"}, statuses
