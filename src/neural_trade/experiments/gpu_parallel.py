"""Parallel GPU cells (NT-422): the allowed N per layout, the card-memory rule, and the step-rate collapse watch.

NT-356 (``runs/experiments/monitor_v5/REPORT.md``, deviation 1) launched two cells of the Binance timed layout at once.
Each TensorFlow process grew its pool to the 9,404 MB device limit TensorFlow created (``TF_FORCE_GPU_ALLOW_GROWTH``
lets a pool grow up to that limit, not beyond what the process asks for), 18,808 MB together on a 12,282 MiB card.
No out-of-memory error was raised (likely the Windows driver's system-memory fallback) and each cell ran at about half
speed. The global record of NT-035 (``parallel_n.json``, N = 3) was measured on the reference layout before D-047.
Three guards follow, used by the sweep's ``--parallel N`` (``experiments.sweep``):

1. **The allowed N per layout** (:func:`load_parallel_record`). The record file
   (:data:`DEFAULT_LAYOUT_RECORD`) names layouts by Config keys, as the monitor thresholds file does (NT-357,
   :func:`neural_trade.training.monitor.match_layout`). Each layout has its ``allowed_n``, the GPU memory one cell needs
   (``per_cell_gpu_mib``, measured) and its source; the reference entry keeps NT-035's record (its file, its N and its
   utilisation levels). A layout without an entry, or a config the file does not match, gets N = 1. A file in NT-035's
   flat format (``allowed_n`` at the top) is still read as one global record, as before.
2. **The card-memory rule** (:func:`memory_check`), before any cell of N > 1 starts: N x the per-cell need plus the
   memory already used on the card (at least :data:`DESKTOP_RESERVE_MIB`, the desktop) must fit the card's total
   memory (``nvidia-smi``, through :func:`neural_trade.utils.gpu_regime.query_gpus`), else the launch is refused. The
   per-cell need is the record's measured value; a flat record's N = 1 peak stands in for it with the desktop's idle
   :data:`DESKTOP_IDLE_MIB` taken off (the peak includes the desktop, which the rule's reserve already counts, NT-424);
   without either, a cell is taken to need TensorFlow's pool, which can grow to all the card's free memory, so N > 1
   is refused. A CPU run (``CUDA_VISIBLE_DEVICES=-1``) has no card and skips the rule; a GPU run whose card cannot be
   read uses the record's ``card_mib``, else refuses. **Batch size** (NT-424): the need was measured at the record's
   ``per_cell_batch_size``; for a larger batch it is scaled in proportion (:func:`scale_for_batch`). This is an
   estimate and an upper bound: the activations grow with the batch, the weights, optimizer slots and the CUDA context
   do not. A smaller batch keeps the measured need.
3. **The step-rate collapse watch** (:class:`StepRateWatch`, :class:`StepRateMonitor`), while N > 1 cells run: a cell
   whose ``sec_per_step`` stays above :data:`COLLAPSE_SLOWDOWN` (1.5) x a lone cell's of the same setup for at least
   :data:`COLLAPSE_HOLD_S` seconds is a collapse. It is recorded, and the sweep launches no further parallel batch (it
   goes on one cell at a time). The readings are each running cell's last epoch in ``metrics.jsonl``
   (``sec_per_step``, ``epoch_seconds``, ``time``), so the training step itself is untouched (D-018). A cell's first
   epoch is not judged: it carries the graph build (NT-356: 125 s alone against 37-39 s for epochs 1 and 2). A
   finished cell (``result.json``, or ``status.json`` done) stops counting.

   **Why 1.5x** (NT-424, NT-425; NT-422 drew the line at 1/N of the lone rate, which did not fire at NT-356's incident
   at N = 2). The incident's 1.85x is an EPOCH-0 ratio: the overlapped cell's epoch 0 took 232.4 s against 125.4 s for
   the same layout alone (``monitor_v5/REPORT.md`` deviation 1), graph build included; its epochs 1 and 2 ran alone,
   so the steady-state slowdown of two overlapped cells was never measured. It is inferred to be at least as large,
   the graph build being host work the overlap slows less than GPU steps; that is an inference, not a measurement.
   Healthy parallel cells measured per-process 0.95x (N = 2) and 1.06x (N = 3) of a lone cell's sec/step, with a lone
   sd of about 10% (NT-035, ``gpu_measurements_v1/REPORT.md`` part A). 1.5x is more than four lone sd above the
   healthy readings and below the incident's ratio. A false alarm costs only the parallel gain (1.24-1.33x of
   throughput, NT-035): the sweep goes on one cell at a time, no number changes.
   One known source of false alarms: a lone baseline measured in the machine's other speed regime (NT-415, about
   1.5-1.6x apart). Since NT-425 each cell is judged against a lone run of its own PCIe link state (``env.json``'s
   ``gpu_regime``) when one exists, and the event says ``regime: "unknown"`` when none does.

   **Which runs are lone** (NT-425): a sweep's trials by their ``sweep.json`` (``sweep.parallel_cells``), any run by
   its record ``env.json["parallel"]["cells"]``, written from ``NT_PARALLEL_CELLS`` (``run_context.PARALLEL_ENV``):
   the sweep sets it for its trial processes, and a study driver that trains cells side by side must set it for each.
   A run without the mark counts as lone (``sweep.lone_runs`` says why).
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

DEFAULT_LAYOUT_RECORD = "runs/experiments/gpu_measurements_v1/parallel_by_layout.json"
#: GPU memory kept for the desktop when the card's use cannot be read (NT-035: "the desktop alone reads fb ~1000-1100")
DESKTOP_RESERVE_MIB = 1100.0
#: the desktop's idle memory at the low end of NT-035's reading, taken off a flat record's N = 1 peak
DESKTOP_IDLE_MIB = 1000.0
#: a cell is collapsed when its sec_per_step is above this multiple of a lone cell's (module docstring, "Why 1.5x")
COLLAPSE_SLOWDOWN = 1.5
#: a collapse must last this long (seconds), measured from the start of the cell's first slow epoch
COLLAPSE_HOLD_S = 120.0
#: the watch reads the running cells this often (seconds)
WATCH_POLL_S = 15.0
#: epochs not judged at the start of each cell (the first carries the graph build)
SKIP_EPOCHS = 1
COLLAPSE = "step_rate_collapse"


def _cpu_only() -> bool:
    return os.environ.get("CUDA_VISIBLE_DEVICES", None) == "-1"


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ------------------------------------------------------------------ (1) the allowed N per layout
def _setup_batch(setup: Any) -> Optional[int]:
    """The ``BATCH_SIZE <n>`` a record's setup text names, else None."""
    import re

    m = re.search(r"BATCH_SIZE\s+(\d+)", str(setup or ""))
    return int(m.group(1)) if m else None


def _flat(doc: Mapping[str, Any], path: Path) -> Dict[str, Any]:
    """NT-035's flat record: one global N and its utilisation levels. Its N = 1 peak includes the desktop, so the
    per-cell need is that peak less :data:`DESKTOP_IDLE_MIB` (the rule adds the desktop back as its reserve)."""
    util = doc.get("utilization") or {}
    peak1 = _num((util.get("1") or {}).get("peak_fb_mb"))
    per_cell = None if peak1 is None else max(peak1 - DESKTOP_IDLE_MIB, 0.0)
    return {"allowed_n": int(doc.get("allowed_n", 1)), "utilization": util, "setup": doc.get("setup"),
            "measured_utc": doc.get("measured_utc"), "path": str(path), "found": True, "layout": None,
            "per_cell_gpu_mib": per_cell,
            "per_cell_source": (f"the record's N = 1 peak memory {peak1:.0f} MB less the desktop's idle "
                                f"{DESKTOP_IDLE_MIB:.0f} MB" if peak1 is not None else None),
            "per_cell_batch_size": _num(doc.get("per_cell_batch_size")) or _setup_batch(doc.get("setup")),
            "history": list(doc.get("history") or []), "card_mib": _num(doc.get("card_mib"))}


def load_parallel_record(path, config=None) -> Dict[str, Any]:
    """The parallel record for ``config``'s layout (module docstring, point 1). Keys: ``allowed_n``,
    ``utilization`` (NT-035's levels per N, or {}), ``setup``, ``measured_utc``, ``path``, ``found``, ``layout`` (the
    matched layout's name, or None), ``per_cell_gpu_mib`` and ``per_cell_source`` (None when not measured),
    ``card_mib`` (the card the record was measured on, or None). No file, no matching layout or no config means
    ``allowed_n`` 1 and ``found`` False."""
    p = Path(path) if path else None
    none = {"allowed_n": 1, "utilization": {}, "path": str(p) if p else None, "found": False, "layout": None,
            "per_cell_gpu_mib": None, "per_cell_source": None, "per_cell_batch_size": None, "history": [],
            "card_mib": None}
    if p is None or not p.is_file():
        return none
    doc = json.loads(p.read_text(encoding="utf-8"))
    if "layouts" not in doc:
        return _flat(doc, p)
    card = _num(doc.get("card_mib"))
    none.update(card_mib=card, layouts=sorted(doc["layouts"]))
    if config is None:
        return {**none, "note": "no config given: the layout is unknown, so N = 1"}
    from neural_trade.training.monitor import match_layout

    name = match_layout({k: (v or {}).get("keys") or {} for k, v in doc["layouts"].items()}, config)
    if name is None:
        return {**none, "note": f"the config matches none of the record's layouts {sorted(doc['layouts'])}: N = 1"}
    entry = doc["layouts"][name]
    out = {**none, "found": True, "layout": name, "allowed_n": int(entry.get("allowed_n", 1)),
           "setup": entry.get("setup"), "measured_utc": entry.get("measured_utc"),
           "per_cell_gpu_mib": _num(entry.get("per_cell_gpu_mib")), "per_cell_source": entry.get("per_cell_source"),
           "per_cell_batch_size": _num(entry.get("per_cell_batch_size")), "history": list(entry.get("history") or []),
           "source": entry.get("source")}
    if entry.get("record"):                       # the layout keeps an older record (its levels, setup and time)
        rp = Path(entry["record"])
        rp = rp if rp.is_absolute() else p.parent / rp
        old = _flat(json.loads(rp.read_text(encoding="utf-8")), rp)
        out.update(utilization=old["utilization"], record=str(rp),
                   setup=out["setup"] or old["setup"], measured_utc=out["measured_utc"] or old["measured_utc"])
        if out["per_cell_gpu_mib"] is None:
            out.update(per_cell_gpu_mib=old["per_cell_gpu_mib"], per_cell_source=old["per_cell_source"])
        if out["per_cell_batch_size"] is None:
            out["per_cell_batch_size"] = old["per_cell_batch_size"]
    return out


def scale_for_batch(record: Mapping[str, Any], batch_size: Optional[float], *,
                    measured_batch: Optional[float] = None) -> Dict[str, Any]:
    """The record with its per-cell need scaled to ``batch_size`` (module docstring, point 2): in proportion above the
    measured batch (``per_cell_batch_size``, else ``measured_batch``, the base config's batch), unchanged at or below
    it. An estimate and an upper bound; the source text says so. Unchanged when either batch or the need is unknown."""
    out = dict(record)
    need = _num(out.get("per_cell_gpu_mib"))
    at = _num(out.get("per_cell_batch_size")) or _num(measured_batch)
    b = _num(batch_size)
    if need is None or at is None or b is None or b <= at:
        return out
    out["per_cell_gpu_mib"] = need * b / at
    out["per_cell_source"] = (f"{need:.0f} MiB measured at BATCH_SIZE {at:.0f} ({out.get('per_cell_source')}), scaled "
                              f"to BATCH_SIZE {b:.0f} in proportion: an estimate, an upper bound (NT-424)")
    out["scaled_from"] = {"per_cell_gpu_mib": need, "batch_size": at, "to_batch_size": b}
    return out


# ------------------------------------------------------------------ (2) the card-memory rule
def read_card_memory(*, smi_cmd: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """The card's total and used memory (MiB) of GPU 0, read once. ``status``: ``ok``, ``cpu`` (a CPU run, no card)
    or ``failed`` (with ``error``)."""
    if _cpu_only():
        return {"status": "cpu", "note": "CUDA_VISIBLE_DEVICES=-1: a CPU run, no card"}
    from neural_trade.utils.gpu_regime import query_gpus

    try:
        rows = query_gpus(["memory.total", "memory.used", "name"], ["total_mib", "used_mib", "name"],
                          ints={"total_mib", "used_mib"}, smi_cmd=smi_cmd)
    except Exception as exc:  # noqa: BLE001 - a failed reading is recorded, and the rule falls back
        return {"status": "failed", "error": f"{exc!r}"}
    row = rows[0]
    if row.get("total_mib") is None:
        return {"status": "failed", "error": f"nvidia-smi gave no total memory: {row}"}
    return {"status": "ok", "total_mib": float(row["total_mib"]),
            "used_mib": None if row.get("used_mib") is None else float(row["used_mib"]), "name": row.get("name")}


def memory_check(n: int, record: Mapping[str, Any], card: Mapping[str, Any]) -> Dict[str, Any]:
    """Whether ``n`` cells fit the card (module docstring, point 2). Returns the decision with its numbers: ``ok``,
    ``reason`` (when refused), ``rule``, ``n``, ``per_cell_mib``, ``per_cell_source``, ``reserve_mib``, ``total_mib``,
    ``need_mib`` and ``max_n`` (the largest N that fits; 0 when even one cell does not)."""
    rule = ("n x per-cell GPU memory + the memory in use now (at least the desktop's "
            f"{DESKTOP_RESERVE_MIB:.0f} MiB) <= the card's total memory")
    out: Dict[str, Any] = {"n": int(n), "rule": rule, "card": dict(card)}
    if n <= 1:
        return {**out, "ok": True, "note": "one cell: the rule applies to N > 1 only"}
    if card.get("status") == "cpu":
        return {**out, "ok": True, "note": "a CPU run: no card to over-fill"}
    total = _num(card.get("total_mib")) if card.get("status") == "ok" else None
    total_source = "nvidia-smi"
    if total is None:
        total, total_source = _num(record.get("card_mib")), "the record's card_mib (nvidia-smi was not read)"
    if total is None:
        return {**out, "ok": False, "reason": f"the card's memory is unknown (nvidia-smi: {card.get('error')}; the "
                                              "record names no card_mib): N > 1 is refused"}
    used = _num(card.get("used_mib")) if card.get("status") == "ok" else None
    reserve = max(DESKTOP_RESERVE_MIB, used or 0.0)
    per_cell, source = _num(record.get("per_cell_gpu_mib")), record.get("per_cell_source")
    if per_cell is None:
        per_cell = max(total - reserve, 0.0)
        source = ("not measured for this layout: TensorFlow's pool, which can grow to all the card's free memory "
                  "(NT-356: 9,404 MB of a 12,282 MiB card)")
    need = n * per_cell + reserve
    max_n = int((total - reserve) // per_cell) if per_cell > 0 else 0
    out.update(per_cell_mib=per_cell, per_cell_source=source, reserve_mib=reserve, used_mib=used, total_mib=total,
               total_source=total_source, need_mib=need, max_n=max_n)
    if need > total:
        return {**out, "ok": False,
                "reason": (f"{n} cells need {n} x {per_cell:.0f} MiB ({source}) + {reserve:.0f} MiB in use = "
                           f"{need:.0f} MiB, over the card's {total:.0f} MiB ({total_source}); at most N = "
                           f"{max(max_n, 1)} fits")}
    return {**out, "ok": True}


# ------------------------------------------------------------------ (3) the step-rate collapse watch
class StepRateWatch:
    """Pure: fed the running cells' last epochs, it names the first collapse (module docstring, point 3).

    ``lone_sec_per_step``: a lone cell's seconds per step on this setup. ``lone_for(cell)``: instead, each cell's own
    baseline (a lone cell of that cell's setup, NT-424), or None for a cell with no baseline, which is then not judged.
    ``n``: the cells running at once (recorded). The line is ``slowdown`` (:data:`COLLAPSE_SLOWDOWN`) x the lone
    ``sec_per_step``; ``ratio`` (a step-rate ratio) overrides it as ``1 / ratio``.
    A reading is ``{"epoch": int, "sec_per_step": float, "epoch_seconds": float, "time": float, "done": bool}`` (one
    cell's last epoch, as ``metrics.jsonl`` writes it; ``time`` is the wall clock at the epoch's end; ``done`` when the
    cell has finished)."""

    def __init__(self, lone_sec_per_step: Optional[float], n: int, *, ratio: Optional[float] = None,
                 slowdown: float = COLLAPSE_SLOWDOWN, hold_s: float = COLLAPSE_HOLD_S, skip_epochs: int = SKIP_EPOCHS,
                 lone_for: Optional[Callable[[str], Optional[float]]] = None):
        if lone_for is None and (not lone_sec_per_step or lone_sec_per_step <= 0):
            raise ValueError(f"lone_sec_per_step must be > 0, got {lone_sec_per_step!r}")
        self.lone = float(lone_sec_per_step) if lone_sec_per_step else None
        self.lone_for = lone_for
        self.n = int(n)
        self.slowdown = 1.0 / float(ratio) if ratio is not None else float(slowdown)
        self.ratio = 1.0 / self.slowdown
        self.hold_s = float(hold_s)
        self.skip_epochs = int(skip_epochs)
        self.line_sec_per_step = self.lone * self.slowdown if self.lone else None
        self._slow_since: Dict[str, float] = {}
        self._last: Dict[str, Mapping[str, Any]] = {}
        self.event: Optional[Dict[str, Any]] = None

    def _lone_of(self, cell: str) -> Optional[float]:
        if self.lone_for is None:
            return self.lone
        v = _num(self.lone_for(cell))
        return v if v and v > 0 else None

    def observe(self, readings: Mapping[str, Mapping[str, Any]], now: float) -> Optional[Dict[str, Any]]:
        """Take the cells' latest readings at wall time ``now``; returns the collapse event once there is one."""
        judged = {}
        for cell in list(self._slow_since):
            if cell not in readings:
                self._slow_since.pop(cell)            # no longer read: it does not count toward the hold
        for cell, r in readings.items():
            epoch, sps, lone = r.get("epoch"), _num(r.get("sec_per_step")), self._lone_of(cell)
            if r.get("done"):
                self._slow_since.pop(cell, None)      # a finished cell stops counting (NT-424)
                continue
            if epoch is None or int(epoch) < self.skip_epochs or sps is None or lone is None:
                continue                              # not judged: the first epoch, no timing yet, or no baseline
            judged[cell] = (int(epoch), sps, r, lone)
            self._last[cell] = dict(r)
        for cell, (epoch, sps, r, lone) in judged.items():
            line = lone * self.slowdown
            if sps <= line:
                self._slow_since.pop(cell, None)      # a fast epoch ends the slow stretch
                continue
            t_end = _num(r.get("time")) or now
            start = t_end - (_num(r.get("epoch_seconds")) or 0.0)
            since = self._slow_since.setdefault(cell, start)
            if self.event is None and now - since >= self.hold_s:
                self.event = {"kind": COLLAPSE, "cell": cell, "n": self.n, "epoch": int(epoch),
                              "sec_per_step": sps, "lone_sec_per_step": lone,
                              "rate_ratio": lone / sps, "line_ratio": self.ratio, "slowdown_line": self.slowdown,
                              "slow_for_s": round(now - since, 1), "hold_s": self.hold_s,
                              "rule": (f"sec_per_step above {self.slowdown:.3g} x a lone cell's of the same setup "
                                       f"({line:.4g} s against {lone:.4g} s alone) for at least {self.hold_s:g} s, "
                                       f"epochs from {self.skip_epochs} on, finished cells not counted"),
                              "readings": {k: dict(v) for k, v in self._last.items()}}
        return self.event


def read_cell_epochs(scenario_dir, variants: Iterable[str], since: float) -> Dict[str, Dict[str, Any]]:
    """Each running (or just finished) cell's last epoch: the run directories under ``scenario_dir`` of the given
    variants (``<run id>-<variant>__f..__s..``) whose last ``metrics.jsonl`` record is from ``since`` (wall time) on.
    Never raises; an unreadable file is skipped."""
    out: Dict[str, Dict[str, Any]] = {}
    root = Path(scenario_dir)
    tags = [f"-{v}__" for v in variants]
    try:
        dirs = [d for d in root.iterdir() if d.is_dir() and any(t in d.name for t in tags)]
    except OSError:
        return out
    for d in dirs:
        try:
            lines = (d / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
            rec = json.loads(lines[-1]) if lines else None
        except (OSError, ValueError):
            continue
        if not rec or (_num(rec.get("time")) or 0.0) < since:
            continue
        out[d.name] = {k: rec.get(k) for k in ("epoch", "sec_per_step", "epoch_seconds", "time", "n_steps")}
        out[d.name]["done"] = (d / "result.json").is_file() or _status_done(d)
    return out


def _status_done(run_dir: Path) -> bool:
    try:
        return bool(json.loads((run_dir / "status.json").read_text(encoding="utf-8")).get("done"))
    except (OSError, ValueError, AttributeError):
        return False


class StepRateMonitor:
    """Runs a :class:`StepRateWatch` on a thread while a batch of cells runs: ``read()`` gives the readings
    (default: :func:`read_cell_epochs`), every ``poll_s`` seconds and once more at :meth:`stop`, which returns the
    collapse event or None. ``clock`` is the wall clock (tests pass a fake one)."""

    def __init__(self, watch: StepRateWatch, read: Callable[[], Mapping[str, Mapping[str, Any]]], *,
                 poll_s: float = WATCH_POLL_S, clock: Callable[[], float] = time.time):
        self.watch, self.read, self.poll_s, self.clock = watch, read, float(poll_s), clock
        self._stop: Optional[threading.Event] = None
        self._thread: Optional[threading.Thread] = None
        self.polls = 0

    def _poll(self) -> None:
        try:
            self.watch.observe(self.read(), self.clock())
            self.polls += 1
        except Exception as exc:  # noqa: BLE001 - a failed reading never stops the batch
            logger.debug("step-rate watch reading failed: %r", exc)

    def start(self) -> "StepRateMonitor":
        self._stop = threading.Event()

        def loop():
            while not self._stop.wait(self.poll_s):
                self._poll()

        self._thread = threading.Thread(target=loop, daemon=True, name="step-rate-watch")
        self._thread.start()
        return self

    def stop(self) -> Optional[Dict[str, Any]]:
        if self._stop is not None:
            self._stop.set()
            self._thread.join(timeout=15)
        self._poll()
        return self.watch.event


__all__ = ["COLLAPSE", "COLLAPSE_HOLD_S", "COLLAPSE_SLOWDOWN", "DEFAULT_LAYOUT_RECORD", "DESKTOP_IDLE_MIB",
           "DESKTOP_RESERVE_MIB", "SKIP_EPOCHS", "WATCH_POLL_S", "StepRateMonitor", "StepRateWatch", "load_parallel_record",
           "memory_check", "read_card_memory", "read_cell_epochs", "scale_for_batch"]
