"""NT-323 (D-073): the hygiene bundle becoming the default changes the resume identity (NT-083) of old cells.

``funnel_night_v1_screen`` was run with ``control: {}`` (the old defaults) and ``hygiene`` (the bundle set
explicitly). Planned against its stored cells under the new defaults, the control cells no longer match what
``{}`` now means (so they are pending and would be retrained), and the hygiene cells still match (done).
Skipped when the stored cells or the scenario's Binance file are not on this machine (the plan builds the folds).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "configs" / "scenarios" / "funnel_night_v1_screen.yaml"
STORE = REPO / "runs"


def test_old_control_cells_pending_hygiene_cells_done_under_new_defaults():
    import yaml
    csv = Path(yaml.safe_load(SPEC.read_text(encoding="utf-8"))["overrides"]["CSV_PATH"])
    if not csv.exists() or not (STORE / "scenarios" / "funnel_night_v1_screen").is_dir():
        pytest.skip("the funnel_night_v1 Binance file or its stored cells are not on this machine")
    from neural_trade.experiments.runner import Runner, plan_table
    from neural_trade.experiments.store import RunStore

    runner = Runner.from_spec(SPEC, store=RunStore(STORE, None))
    states = Counter((c["configuration"], c["state"]) for c in plan_table(runner.plan()))
    assert states[("hygiene", "done")] == 9, states
    assert states[("control", "pending")] == 9 and states[("control", "done")] == 0, states
