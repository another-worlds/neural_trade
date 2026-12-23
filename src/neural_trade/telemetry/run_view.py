"""Read a run directory while it trains (or after): the data behind the live training panel (NT-328, D-074).

:class:`RunView` attaches to any run directory, a notebook-01 run, an experiment-engine cell or a run another
process is training right now. It only reads, never writes, and tolerates a missing or half-written file (a
line without its newline is left for the next refresh). The JSONL files are read incrementally, from the byte
offset the last refresh stopped at, so a refresh of a long run costs what was appended since the last one.

The files (all written by the trainer's telemetry; a view of a signal that is absent is "not logged", with the
reason in :meth:`RunView.not_logged`):

* ``metrics.jsonl`` - one row per epoch (``telemetry.epoch_logger``): losses per term, NT-037's gradient norms,
  clip counts, term value shares, loss weights, learning rates, learned periods, validation metrics;
* ``steps.jsonl`` and ``probe.jsonl`` - the training monitor's window losses and output probe (NT-327, NT-328);
* ``alarms.jsonl`` and ``monitor.json`` - the monitor's alarms and its thresholds file (NT-327);
* ``status.json``, ``control.jsonl`` - the run's status and the user's Pause / Resume / Stop (notebook session);
* ``config.yaml`` - the run's configuration (horizon labels, the number of epochs).
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import yaml

from neural_trade.core.config import MONITOR_THRESHOLDS_FILES, STORED_CONFIG_FILL
from neural_trade.telemetry.alarms import HARD, SKIPPED, SOFT

_log = logging.getLogger(__name__)

_FILES = ("metrics.jsonl", "steps.jsonl", "probe.jsonl", "alarms.jsonl", "control.jsonl", "status.json",
          "monitor.json", "config.yaml")
_ROOT = Path(__file__).resolve().parents[3]
#: The thresholds file of a run whose monitor.json predates NT-333's ``thresholds_file``: the one every run used then
#: (v1), as ``STORED_CONFIG_FILL`` reads a stored config without ``MONITOR_THRESHOLDS``. Relative to the checkout.
PRE_NT333_THRESHOLDS = MONITOR_THRESHOLDS_FILES[STORED_CONFIG_FILL["MONITOR_THRESHOLDS"]]
#: That file in this checkout: what :attr:`RunView.thresholds` reads for such a record. It is no longer a fallback for a
#: run that recorded no file (NT-366): that run's view has no thresholds, so the panel draws no threshold lines.
THRESHOLDS_FILE = _ROOT / PRE_NT333_THRESHOLDS


class _Tail:
    """An append-only JSONL file read incrementally: complete lines only, malformed lines skipped."""

    def __init__(self, path: Path):
        self.path = path
        self.offset = 0
        self.items: List[Dict[str, Any]] = []

    def refresh(self) -> bool:
        try:
            size = self.path.stat().st_size
        except OSError:
            return False
        if size < self.offset:                       # the file was rewritten: start again
            self.offset, self.items = 0, []
        if size == self.offset:
            return False
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                chunk = f.read()
        except OSError:
            return False
        end = chunk.rfind(b"\n")
        if end < 0:                                  # no complete line yet
            return False
        self.offset += end + 1
        grew = False
        for line in chunk[:end].decode("utf-8", "replace").splitlines():
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                self.items.append(obj)
                grew = True
        return grew


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


class RunView:
    """The live view of one run directory; call :meth:`refresh` to pick up what was appended."""

    def __init__(self, run_dir, *, stale_after: float = 300.0):
        self.run_dir = Path(run_dir)
        if not self.run_dir.is_dir():
            raise FileNotFoundError(f"{self.run_dir} is not a run directory")
        self.stale_after = float(stale_after)
        self._tails = {n: _Tail(self.run_dir / n) for n in ("metrics.jsonl", "steps.jsonl", "probe.jsonl",
                                                            "alarms.jsonl", "control.jsonl")}
        self.status: Dict[str, Any] = {}
        self.monitor: Dict[str, Any] = {}
        self._config: Optional[Dict[str, Any]] = None
        self._thresholds: Optional[Dict[str, Any]] = None
        self.last_change = 0.0                       # newest mtime among the run's files (seconds since the epoch)
        self.n_refresh = 0
        self.refresh()

    # ------------------------------------------------------------------ reading
    def refresh(self) -> bool:
        """Read what is new; True when anything changed."""
        changed = False
        for t in self._tails.values():
            changed |= t.refresh()
        for name, attr in (("status.json", "status"), ("monitor.json", "monitor")):
            obj = _read_json(self.run_dir / name) or {}
            if obj != getattr(self, attr):
                setattr(self, attr, obj)
                changed = True
                if attr == "monitor":
                    self._thresholds = None      # read again from the file the new record names (NT-333)
        newest = 0.0
        for n in _FILES:
            try:
                newest = max(newest, (self.run_dir / n).stat().st_mtime)
            except OSError:
                continue
        self.last_change = newest
        self.n_refresh += 1
        return changed

    @property
    def rows(self) -> List[Dict[str, Any]]:
        """Epoch rows of ``metrics.jsonl``."""
        return self._tails["metrics.jsonl"].items

    @property
    def steps(self) -> List[Dict[str, Any]]:
        """The monitor's window losses (``steps.jsonl``)."""
        return self._tails["steps.jsonl"].items

    @property
    def probe(self) -> List[Dict[str, Any]]:
        """The monitor's per-epoch output probe (``probe.jsonl``)."""
        return self._tails["probe.jsonl"].items

    @property
    def alarms(self) -> List[Dict[str, Any]]:
        return self._tails["alarms.jsonl"].items

    @property
    def control(self) -> List[Dict[str, Any]]:
        return self._tails["control.jsonl"].items

    @property
    def config(self) -> Dict[str, Any]:
        """The run's ``config.yaml`` as a dict (empty when absent or unreadable)."""
        if self._config is None:
            try:
                obj = yaml.safe_load((self.run_dir / "config.yaml").read_text(encoding="utf-8"))
                self._config = obj if isinstance(obj, dict) else {}
            except (OSError, yaml.YAMLError):
                self._config = {}
        return self._config

    @property
    def display_config(self):
        """What ``theme.horizon_label`` reads: the run's HORIZON_STEPS."""
        return SimpleNamespace(HORIZON_STEPS=self.config.get("HORIZON_STEPS"))

    @property
    def horizons(self) -> Tuple[str, ...]:
        """The horizon keys (h0, h1, ...) the run's logs carry, in order."""
        idx = set()
        rx = re.compile(r"^(?:val_)?(?:point|dir_loss|nll|crps)_h(\d+)$")
        for r in self.rows[-1:] or []:
            idx |= {int(m.group(1)) for k in r if (m := rx.match(str(k)))}
        for p in self.probe[-1:]:
            idx |= {int(k[1:]) for k in (p.get("p_up") or {}) if k[1:].isdigit()}
        if not idx and self.config.get("HORIZON_STEPS"):
            idx = set(range(len(self.config["HORIZON_STEPS"])))
        return tuple(f"h{i}" for i in sorted(idx))

    @property
    def total_epochs(self) -> Optional[int]:
        try:
            return int(self.config.get("EPOCHS"))
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------------ state
    @property
    def thresholds_file(self) -> Optional[str]:
        """The thresholds file the run's monitor read, as ``monitor.json`` records it (``thresholds_file``, relative to
        the checkout; NT-333). A monitor.json written before that field existed means the file every run used then
        (:data:`PRE_NT333_THRESHOLDS`, v1). None when the monitor did not run here (no monitor.json) or read a set built
        in memory (the field recorded as null)."""
        if not self.monitor:
            return None
        if "thresholds_file" in self.monitor:
            return str(self.monitor["thresholds_file"]) if self.monitor["thresholds_file"] else None
        return PRE_NT333_THRESHOLDS

    @property
    def thresholds(self) -> Dict[str, Any]:
        """The detectors of the thresholds file the run recorded (``monitor.json``): its full path; when that path is
        gone (another machine, a moved checkout), :attr:`thresholds_file` in this checkout (NT-333; a record from before
        that field means v1). ``{}`` when the run recorded no file - no monitor.json, or ``thresholds_file`` null for a
        set built in memory - or when the file cannot be read: the panel then draws no threshold lines, where it used to
        draw v1's under a subtitle that says "not recorded" (NT-366)."""
        if self._thresholds is None:
            cands = []
            if self.monitor.get("thresholds_path"):
                cands.append(Path(str(self.monitor["thresholds_path"])))
            if self.thresholds_file:
                cands.append(_ROOT / self.thresholds_file)
            self._thresholds = {}
            for p in cands:
                try:
                    obj = yaml.safe_load(p.read_text(encoding="utf-8"))
                except (OSError, yaml.YAMLError):
                    continue
                if isinstance(obj, dict) and isinstance(obj.get("detectors"), dict):
                    self._thresholds = obj["detectors"]
                    break
        return self._thresholds

    def state(self, now: Optional[float] = None) -> Tuple[str, str]:
        """``(state, text)``. States, in the order they are decided:

        * ``stopped by alarm`` - a hard alarm fired; for a launched run its session also records ``failed`` with the
          ``HardAlarmError`` the monitor raised, which is this state, not ``failed`` (NT-342);
        * ``failed`` - the launching session recorded an error;
        * ``stopped by user`` - a Stop ended the training early;
        * ``stopping`` - Stop pressed, the run is still ending;
        * ``finished`` - ``status.json`` says done (for a launched run fit has ended; the panel shows "evaluating" while
          its session still runs);
        * ``paused``;
        * ``stalled`` - no file of the run changed for ``stale_after`` seconds and it never said it is done: a crashed
          or abandoned run, also one that stopped writing while ``paused`` or ``stopping`` (NT-342: a kernel that died
          while paused);
        * ``training``; ``idle`` when the directory holds no training data at all.

        A Stop pressed after fit (``stop_after_fit``) or one fit never applied (``stop_unused``) is not a stop."""
        now = time.time() if now is None else now
        n = len(self.rows)
        hard = next((a for a in self.alarms if a.get("severity") == HARD), None)
        acts = [c.get("action") for c in self.control]
        err = next((c.get("error") for c in reversed(self.control) if c.get("action") == "failed"), None)
        if hard is not None and (err is None or str(err).startswith("HardAlarmError")):
            return "stopped by alarm", (f"hard alarm '{hard.get('detector')}' at step {hard.get('step')}, "
                                        f"epoch {hard.get('epoch')}")
        if err is not None:
            return "failed", f"the training raised: {err}"
        if self.status.get("stopped_by_user") or "stopped" in acts:
            return "stopped by user", f"stopped by the user after {n} epoch(s)"
        stop_acts = [a for a in acts if a in ("stop", "stop_unused")]
        live = None
        if stop_acts and stop_acts[-1] == "stop":
            live = ("stopping", "Stop was pressed: finishing the current batch, then evaluating")
        elif self.status.get("done"):
            return "finished", f"finished, {self.status.get('epochs_completed', n)} epoch(s)"
        else:
            pr = [a for a in acts if a in ("pause", "resume")]
            if pr and pr[-1] == "pause":
                live = ("paused", f"paused after {n} epoch(s)")
        if live is None and not (n or self.steps or self.status or self.last_change):
            return "idle", "no training data in this run directory"
        age = now - self.last_change if self.last_change else float("inf")
        if age > self.stale_after:
            was = f" while {live[0]}" if live else ""
            return "stalled", (f"no file of the run changed for {age / 60:.1f} min{was} and it never reported it is done "
                               f"(a crashed or abandoned run; the rule is {self.stale_after / 60:g} min)")
        if live is not None:
            return live
        return "training", f"{n} epoch(s) done" + (f" of {self.total_epochs}" if self.total_epochs else "")

    def not_logged(self) -> Dict[str, str]:
        """For each live view, why it has nothing to draw ('' when it has data): the reason is shown instead of
        an empty panel."""
        rows, out = self.rows, {}
        last = rows[-1] if rows else {}

        def any_key(*pref) -> bool:
            return any(str(k).startswith(pref) for k in last)

        out["losses"] = "" if (rows or self.steps) else "no epoch finished yet and no step losses (steps.jsonl)"
        out["gradients"] = "" if any_key("grad_global_norm", "grad_clip_steps", "lr_used") else (
            "no gradient health fields (NT-037) in metrics.jsonl: a run from before NT-037 or with the logger off")
        out["saturation"] = "" if (self.probe or any_key("var_at_floor", "val_pred_up_rate")) else (
            "no output probe (probe.jsonl) and no var_at_floor / pred_up_rate columns: a run without the training "
            "monitor (NT-327)")
        out["distributions"] = "" if self.probe else (
            "no probe.jsonl: the run was trained without the training monitor, or before NT-328 added the histograms")
        out["baselines"] = "" if any_key("val_dir_loss_h", "val_true_up_rate_h") else (
            "no validation direction columns (val_dir_loss_h*, val_true_up_rate_h*) in metrics.jsonl")
        out["alarms"] = "" if (self.monitor or self.alarms) else (
            "no monitor.json or alarms.jsonl: the run was trained without the training monitor (NT-327)")
        return out

    def alarm_counts(self) -> Dict[str, int]:
        return {"hard": sum(1 for a in self.alarms if a.get("severity") == HARD),
                "soft": sum(1 for a in self.alarms if a.get("severity") == SOFT),
                "skipped": sum(1 for a in self.alarms if a.get("severity") == SKIPPED)}


def find_runs(root, *, include_engine: bool = True, limit: int = 20) -> List[Path]:
    """Run directories under ``root`` (a ``metrics.jsonl``, ``steps.jsonl`` or ``config.yaml`` with a
    ``status.json`` beside it), newest change first. Unlike ``notebook.runs.servable_runs`` this finds a run that
    has no serving bundle yet, because it is still training."""
    root = Path(root)
    if not root.is_dir():
        return []
    found = {}
    for name in ("status.json", "steps.jsonl", "metrics.jsonl"):
        for p in root.rglob(name):
            d = p.parent
            if d.name in ("artifacts", "calibration"):
                continue
            if not include_engine and "scenarios" in d.relative_to(root).parts[:1]:
                continue
            try:
                found[d] = max(found.get(d, 0.0), p.stat().st_mtime)
            except OSError:
                continue
    return [d for d, _ in sorted(found.items(), key=lambda kv: kv[1], reverse=True)][:limit]


__all__ = ["PRE_NT333_THRESHOLDS", "RunView", "THRESHOLDS_FILE", "find_runs"]
