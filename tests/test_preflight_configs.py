"""NT-325 criterion 9: every shipped configuration passes the preflight's knob census, or declares its inactive
fields with a reason (Config ``inactive_when``).

The configurations: ``configs/default.yaml``, ``configs/ci.yaml`` and every configuration (variant and grid point) of
every scenario under ``configs/scenarios/``. Configurations that differ only in the census-irrelevant fields (folds,
seeds, data layout, epochs: ``preflight._NO_KEY``) are one check. Each runs the real path (CPU subprocesses, about
25 s cold), so this is a slow test. The knob census is cached by ``preflight.census_key``, which configurations that
differ only in continuous knob values share (NT-338); the maths at initialisation by ``preflight.maths_key``, the exact
values, so every configuration listed here still has its maths checked.
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import time
from pathlib import Path

import pytest

from neural_trade.core.config import Config
from neural_trade.experiments.scenario import Scenario
from neural_trade.training import preflight as pf

CONFIGS = Path(__file__).resolve().parent.parent / "configs"

# NT-131: building SHIPPED below computes knob keys, which import TensorFlow, so even collecting this module needs it
pytestmark = pytest.mark.tf


def _keys(cfg):
    return pf.census_key(cfg), pf.maths_key(cfg)


def _shipped():
    found = {}
    for path in (CONFIGS / "default.yaml", CONFIGS / "ci.yaml"):
        cfg = Config.from_yaml(path)
        found.setdefault(_keys(cfg), (f"configs/{path.name}", cfg))
    for path in sorted((CONFIGS / "scenarios").glob("*.yaml")):
        for conf in Scenario.from_yaml(path).configurations():
            found.setdefault(_keys(conf.config), (f"scenarios/{path.name}:{conf.name}", conf.config))
    return sorted(found.values(), key=lambda item: item[0])


SHIPPED = _shipped()


#: a slot older than this is free even when its owner cannot be checked (no census here takes a minute and a half)
_SLOT_STALE_S = 1800


def _slot_is_stale(slot: Path) -> bool:
    """The slot's owner (the PID written in it) has died, or the slot is older than ``_SLOT_STALE_S``. Without
    psutil only the age counts. A slot that is empty or unreadable (its owner is writing its PID) is not stale."""
    try:
        age = time.time() - slot.stat().st_mtime
        pid = int(slot.read_text(encoding="ascii").strip() or 0)
    except (OSError, ValueError):
        return False
    if age > _SLOT_STALE_S:
        return True
    try:
        import psutil
    except ImportError:
        return False
    return bool(pid) and not psutil.pid_exists(pid)


@contextlib.contextmanager
def _at_most_two_censuses_at_a_time():
    """Each census here is 2 knob shards (``workers=2``) and 2 maths subprocesses (NT-326), up to about 2 GB each:
    eight xdist workers starting one each exhausted the commit limit (``ResourceExhaustedError``, an out-of-memory in
    a layer that needs 20 MB). A cross-process lock keeps at most two censuses running at once: two slot files, each
    created exclusively and holding its owner's PID, released in a ``finally``. A slot whose owner has died (a killed
    worker or session) is free at once when psutil is importable, otherwise after ``_SLOT_STALE_S``. Two waiters that
    see the same stale slot at the same moment can, in a narrow window, both take it: then three censuses run at once
    for a while, never a deadlock."""
    root = Path(tempfile.gettempdir()) / "nt_preflight_census_slots"
    root.mkdir(exist_ok=True)
    held = None
    while held is None:
        for slot in (root / "0.lock", root / "1.lock"):
            if slot.exists() and _slot_is_stale(slot):
                with contextlib.suppress(OSError):
                    slot.unlink()
            try:
                fd = os.open(slot, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except OSError:
                continue
            with os.fdopen(fd, "w", encoding="ascii") as fh:
                fh.write(str(os.getpid()))
            held = slot
            break
        else:
            time.sleep(2.0)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            held.unlink()


def test_a_census_slot_is_stale_only_when_its_owner_died_or_it_is_old(tmp_path):
    import subprocess
    import sys
    psutil = pytest.importorskip("psutil")
    slot = tmp_path / "0.lock"
    slot.write_text(str(os.getpid()), encoding="ascii")
    assert not _slot_is_stale(slot)                    # its owner is alive
    slot.write_text("", encoding="ascii")
    assert not _slot_is_stale(slot)                    # its owner is still writing its PID
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    pid = child.pid
    child.wait()
    del child
    if psutil.pid_exists(pid):
        pytest.skip("the exited child is still listed by the OS")
    slot.write_text(str(pid), encoding="ascii")
    assert _slot_is_stale(slot)                        # its owner has exited: free at once, not after 30 minutes
    slot.write_text(str(os.getpid()), encoding="ascii")
    old = time.time() - _SLOT_STALE_S - 60
    os.utime(slot, (old, old))
    assert _slot_is_stale(slot)                        # too old, whoever holds it


def test_the_shipped_configurations_are_collected():
    labels = [label for label, _ in SHIPPED]
    assert "configs/default.yaml" in labels and len(SHIPPED) >= 20


def test_the_monitor_fields_add_no_census_case(monkeypatch):
    """NT-363: configurations that differ only in the training monitor's mode or thresholds file (a study's
    ``MONITOR_MODE: soft``, ``monitor_v2_noprobe``'s v1 pin) are one census case, not one each: with the two fields in
    the keys the list is longer, and it holds no census the shorter list lacks."""
    monkeypatch.setattr(pf, "_NO_KEY", pf._NO_KEY - {"MONITOR_MODE", "MONITOR_THRESHOLDS"})
    keyed = _shipped()
    monkeypatch.undo()
    assert len(SHIPPED) < len(keyed), (len(SHIPPED), len(keyed))
    assert {_keys(cfg) for _label, cfg in keyed} == {_keys(cfg) for _label, cfg in SHIPPED}


@pytest.mark.slow
@pytest.mark.parametrize("label,cfg", SHIPPED, ids=[label for label, _ in SHIPPED])
def test_the_shipped_configuration_passes_the_preflight_census(label, cfg, monkeypatch):
    monkeypatch.delenv(pf.CENSUS_ENV, raising=False)
    with _at_most_two_censuses_at_a_time():
        res = pf.run_census(cfg, workers=2)
    assert res["status"] == "done", res.get("reason")
    # NT-326: the maths checks run in the same call; a note (the direction head starting away from ln 2, the
    # pre-D-073 configurations) is not a block
    blocking = [f for f in res["findings"] if f.get("level", "violation") == "violation"]
    assert blocking == [], "\n".join(f["message"] for f in blocking)
    assert "maths" in res and res["maths"]["thresholds_sha256"]
    statuses = {row["status"] for row in res["fields"].values()}
    assert statuses <= {"effect", "declared_inactive", "exempt", "not_moved"}, statuses
