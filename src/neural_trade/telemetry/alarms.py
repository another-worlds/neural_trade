"""Training alarms: the record format and the append-only ``alarms.jsonl`` (NT-327, D-074).

One JSON object per line: ``time``, ``step`` (optimizer steps seen by the monitor), ``epoch`` (1-based; 0 before
the first epoch ends), ``detector``, ``severity`` (``hard`` stops the run, ``soft`` is recorded and reported,
``skipped`` records that a detector could not be evaluated, for example no baseline), ``value``, ``threshold``,
``op`` (``gt``: alarm when the value is above the threshold; ``lt``: below), ``cause`` (the likely cause) and
``check`` (what to look at). Writing never raises: a failed write is counted and logged, like the epoch
telemetry (``telemetry.epoch_logger``).
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

ALARMS_FILE = "alarms.jsonl"
HARD, SOFT, SKIPPED = "hard", "soft", "skipped"


@dataclass
class Alarm:
    detector: str
    severity: str
    step: int
    epoch: int
    value: Optional[float]
    threshold: Optional[float]
    op: str = "gt"
    cause: str = ""
    check: str = ""
    detail: str = ""
    time: float = 0.0

    def to_json(self) -> str:
        d = asdict(self)
        for k in ("value", "threshold"):
            v = d[k]
            d[k] = None if v is None or not math.isfinite(float(v)) else float(v)
        d["value_nonfinite"] = self.value is not None and not math.isfinite(float(self.value))
        return json.dumps(d, allow_nan=False)


class AlarmLog:
    """Append-only ``alarms.jsonl`` in a run directory (``None``: keep nothing on disk, only in memory)."""

    def __init__(self, run_dir=None):
        self.path = Path(run_dir) / ALARMS_FILE if run_dir is not None else None
        self.alarms: List[Alarm] = []
        self.n_errors = 0

    def write(self, alarm: Alarm) -> None:
        alarm.time = alarm.time or time.time()
        self.alarms.append(alarm)
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(alarm.to_json() + "\n")
        except Exception:                       # telemetry never takes training down
            self.n_errors += 1
            _log.warning("AlarmLog: could not write %s", self.path, exc_info=True)


def read_alarms(path) -> List[Dict[str, Any]]:
    """Load an ``alarms.jsonl`` (a run directory is accepted too); malformed lines are skipped; a missing file is []."""
    p = Path(path)
    if p.is_dir():
        p = p / ALARMS_FILE
    out: List[Dict[str, Any]] = []
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def alarm_summary(alarms) -> Dict[str, Any]:
    """Counts for a report or a leaderboard row: ``hard`` and ``soft`` alarm counts, the detectors that fired
    (each once, worst severity first) and the detectors that were skipped. ``alarms`` is a list of records
    (``read_alarms``) or of :class:`Alarm`."""
    recs = [asdict(a) if isinstance(a, Alarm) else dict(a) for a in alarms or ()]
    fired: Dict[str, str] = {}
    skipped: List[str] = []
    for a in recs:
        sev, det = a.get("severity"), str(a.get("detector"))
        if sev == SKIPPED:
            if det not in skipped:
                skipped.append(det)
        elif sev in (HARD, SOFT) and fired.get(det) != HARD:
            fired[det] = sev
    return {"hard": sum(1 for a in recs if a.get("severity") == HARD),
            "soft": sum(1 for a in recs if a.get("severity") == SOFT),
            "detectors": dict(sorted(fired.items(), key=lambda kv: (kv[1] != HARD, kv[0]))),
            "skipped": skipped}


__all__ = ["ALARMS_FILE", "Alarm", "AlarmLog", "HARD", "SOFT", "SKIPPED", "alarm_summary", "read_alarms"]
