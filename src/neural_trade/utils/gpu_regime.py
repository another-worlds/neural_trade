"""The machine's GPU regime at the start of a run (NT-416): the PCIe link under load and a synced-call latency.

NT-415 found two regimes of this machine about 1.6x apart in epoch time, and a candidate cause: under load the GPU's
PCIe link ran at gen 1 x8 (its maximum is gen 4 x16), host-to-device copies reached 0.81 GB/s and a tiny synced GPU
call took 336 us (``runs/experiments/nt415_epoch_time/pcie_probe.py``). ``RunContext.create`` writes this reading into
``env.json`` under ``"gpu_regime"``, so a run's timing (D-018) or a GPU budget can be read against its regime
(``docs/RUNBOOK.md`` "GPU rules").

How it is taken (about 0.35 s on this machine, 0.7 s when it reads twice; once per run, never per step):

1. one call of a tiny ``tf.function`` on ``/GPU:0`` (``reduce_sum(matmul(a, a))``, ``a`` a 256 x 256 float32
   constant, read back with ``.numpy()``: the call NT-415's probe timed) builds it; its time is ``init_s`` (it
   includes the GPU context's creation when this is the process's first GPU op, which training would pay anyway);
2. the same call repeats for ``WARMUP_S`` seconds, so the GPU leaves its idle state (the idle link drops to gen 1);
3. ``nvidia-smi --query-gpu`` runs ONCE while the calls go on: the link generation and width, their maxima, the
   P-state, the SM clock and the utilisation, all from one sample, so the record shows whether the GPU was busy when
   the link was read. When that sample shows an idle P-state (P5 or higher: the GPU has not ramped up yet), the calls
   go on for another ``WARMUP_S`` and the link is read once more (``readings: 2``, the first sample kept in
   ``first_reading``);
4. the call latency is the median over the calls after the first ``WARMUP_S / 3`` seconds;
5. ``loaded`` says whether the link was read under load (NT-419): ``False`` when the final sample is still at P5 or
   deeper, and then ``status`` is ``partial`` with a ``reason`` (an idle link drops to gen 1 on any machine, so such a
   reading says nothing about the regime); ``True`` at P0-P4; ``None`` when the link was not read.

No random op runs (the global seed's counter is untouched), and nothing is read on a run without a GPU: such a run
records ``status: "no_gpu"``. A failed reading never fails the run; it is recorded with its error.
Set ``NT_GPU_REGIME=off`` to skip the reading (``status: "skipped"``).
"""
from __future__ import annotations

import logging
import os
import statistics
import subprocess
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

log = logging.getLogger(__name__)

SCHEMA = 1
#: the command that reads the link; tests point it at a stub
SMI_CMD: List[str] = ["nvidia-smi"]
#: nvidia-smi fields, in this order; the name goes last because it is the only free-text field
SMI_FIELDS = ("index", "timestamp", "pci.bus_id", "pstate", "clocks.sm", "utilization.gpu", "pcie.link.gen.current",
              "pcie.link.gen.max", "pcie.link.width.current", "pcie.link.width.max", "name")
_KEYS = ("index", "smi_timestamp", "bus_id", "pstate", "clocks_sm_mhz", "utilization_gpu_pct", "link_gen",
         "link_gen_max", "link_width", "link_width_max", "name")
_INTS = {"index", "clocks_sm_mhz", "utilization_gpu_pct", "link_gen", "link_gen_max", "link_width", "link_width_max"}
WARMUP_S = 0.3
SMI_TIMEOUT_S = 3.0
CALL_METHOD = ("tf.function reduce_sum(matmul(a, a)) on /GPU:0, a = 256x256 float32 constant, .numpy() after each "
               "call (the call of NT-415's pcie_probe.py); median over the calls after the first third of the warm-up")
_CALL_CACHE: Dict[str, Callable[[], Any]] = {}


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _tf_synced_call() -> Callable[[], Any]:
    """A tiny GPU call that waits for its result (cached per process, so a runner's later cells do not retrace)."""
    if "tf" not in _CALL_CACHE:
        import numpy as np
        import tensorflow as tf

        with tf.device("/GPU:0"):
            a = tf.constant(np.full((256, 256), 1.0 / 256, dtype=np.float32))

        @tf.function
        def _f(x):
            with tf.device("/GPU:0"):
                return tf.reduce_sum(tf.matmul(x, x))

        _CALL_CACHE["tf"] = lambda: _f(a).numpy()
    return _CALL_CACHE["tf"]


def _list_gpus() -> List[str]:
    import tensorflow as tf

    return [d.name for d in tf.config.list_physical_devices("GPU")]


def _value(key: str, text: str, ints=_INTS):
    text = text.strip()
    if not text or text.startswith("[") or text.upper() == "N/A":    # [N/A], [Not Supported]
        return None
    if key in ints:
        try:
            return int(float(text))
        except ValueError:
            return None
    return text


def _idle(row: Dict[str, Any]) -> bool:
    """True when a sample's P-state is an idle one (P5 and below in performance; the GPU under load sits at P0-P2)."""
    p = row.get("pstate")
    try:
        return int(str(p).lstrip("Pp")) >= 5
    except (TypeError, ValueError):
        return False


def parse_query(stdout: str, keys: Sequence[str], ints=frozenset()) -> List[Dict[str, Any]]:
    """One dict per GPU (``keys`` in the order of the queried fields) from ``nvidia-smi --query-gpu=...
    --format=csv,noheader,nounits``; ``ints`` are the keys read as integers. Only the last field may hold a comma."""
    rows = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",", len(keys) - 1)]
        if len(parts) != len(keys):
            raise ValueError(f"nvidia-smi line has {len(parts)} fields, expected {len(keys)}: {line!r}")
        rows.append({k: _value(k, v, ints) for k, v in zip(keys, parts)})
    if not rows:
        raise ValueError("nvidia-smi printed no GPU line")
    return rows


def parse_smi(stdout: str) -> List[Dict[str, Any]]:
    """One dict per GPU from ``nvidia-smi --query-gpu=<SMI_FIELDS> --format=csv,noheader,nounits``."""
    rows = parse_query(stdout, _KEYS, _INTS)
    for row in rows:
        g, gm, w, wm = row["link_gen"], row["link_gen_max"], row["link_width"], row["link_width_max"]
        row["link_full"] = None if None in (g, gm, w, wm) else bool(g >= gm and w >= wm)
    return rows


def query_gpus(fields: Sequence[str], keys: Optional[Sequence[str]] = None, *, ints=frozenset(),
               smi_cmd: Optional[Sequence[str]] = None, timeout_s: float = SMI_TIMEOUT_S) -> List[Dict[str, Any]]:
    """One ``nvidia-smi --query-gpu`` call (no load, no timing): one dict per GPU, keyed by ``keys`` (default: the
    field names). Raises on a failed call or an unreadable line (NT-422 reads the card's memory with it)."""
    keys = list(keys or fields)
    cmd = list(smi_cmd or SMI_CMD) + ["--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[:300]}")
    return parse_query(proc.stdout, keys, ints)


def gpu_regime(gpus: Optional[Sequence[str]] = None, *, make_call: Optional[Callable[[], Callable[[], Any]]] = None,
               smi_cmd: Optional[Sequence[str]] = None, warmup_s: float = WARMUP_S,
               smi_timeout_s: float = SMI_TIMEOUT_S) -> Dict[str, Any]:
    """The regime record for ``env.json`` (module docstring). Never raises.

    ``gpus``: the visible GPU names (``fingerprint()["gpus"]``); None lists them. ``make_call`` builds the synced call
    and ``smi_cmd`` is the nvidia-smi command; both are for tests (a stubbed GPU, a stubbed nvidia-smi)."""
    t0 = time.perf_counter()
    rec: Dict[str, Any] = {"schema": SCHEMA, "started_utc": _utc(),
                           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}

    def done(status: str, **extra) -> Dict[str, Any]:
        rec.update(status=status, **extra)
        rec["seconds"] = round(time.perf_counter() - t0, 4)
        return rec

    if os.environ.get("NT_GPU_REGIME", "").strip().lower() in ("0", "off", "skip", "false", "no"):
        return done("skipped", gpu=None, reason="NT_GPU_REGIME is off")
    try:
        gpus = list(_list_gpus() if gpus is None else gpus)
    except Exception as exc:  # noqa: BLE001 - recording never fails a run
        return done("failed", gpu=None, error=f"listing GPUs: {exc!r}")
    rec["gpu"] = bool(gpus)
    if not gpus:
        return done("no_gpu")

    pcie: Dict[str, Any] = {"status": "failed"}
    call_rec: Dict[str, Any] = {"status": "failed", "method": CALL_METHOD}
    rec.update(pcie=pcie, synced_call=call_rec)
    try:
        call = (make_call or _tf_synced_call)()
        t_init = time.perf_counter()
        call()
        rec["init_s"] = round(time.perf_counter() - t_init, 4)
    except Exception as exc:  # noqa: BLE001
        call_rec["error"] = f"{exc!r}"
        call = None
    durations: List[float] = []
    t_load = time.perf_counter()

    def one_call() -> None:
        t = time.perf_counter()
        call()
        if t - t_load >= warmup_s / 3:
            durations.append(time.perf_counter() - t)

    def busy_until(deadline: float) -> None:
        while time.perf_counter() < deadline:
            one_call()

    def read_smi(cmd: List[str]) -> List[Dict[str, Any]]:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        t_smi = time.perf_counter()
        try:
            while proc.poll() is None and time.perf_counter() - t_smi < smi_timeout_s:
                if call is not None:
                    one_call()
                else:
                    time.sleep(0.005)
            if proc.poll() is None:
                raise TimeoutError(f"nvidia-smi did not answer within {smi_timeout_s:g} s")
            out, err = proc.communicate()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        pcie["seconds"] = round(pcie.get("seconds", 0.0) + time.perf_counter() - t_smi, 4)
        if proc.returncode != 0:
            raise RuntimeError(f"nvidia-smi exit {proc.returncode}: {(err or out).strip()[:300]}")
        return parse_smi(out)

    try:
        if call is not None:
            busy_until(t_load + warmup_s)
        cmd = list(smi_cmd or SMI_CMD) + ["--query-gpu=" + ",".join(SMI_FIELDS), "--format=csv,noheader,nounits"]
        pcie["method"] = (" ".join(cmd) + ", " + (f"while this process ran the synced call on /GPU:0 "
                          f"({warmup_s:g} s of warm-up before it; read once more after another {warmup_s:g} s "
                          f"when the first sample shows an idle P-state)" if call is not None
                          else "once, with NO load from this process (the synced call failed)"))
        pcie["taken_utc"] = _utc()
        rows = read_smi(cmd)
        pcie["readings"] = 1
        if call is not None and any(_idle(r) for r in rows):
            pcie["first_reading"] = rows        # the GPU had not left its idle state yet: load it longer, read again
            busy_until(time.perf_counter() + warmup_s)
            pcie["taken_utc"] = _utc()
            rows = read_smi(cmd)
            pcie["readings"] = 2
        pcie["gpus"] = rows
        pcie["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        pcie["error"] = f"{exc!r}"
    if call is not None:
        try:
            if not durations:       # nvidia-smi failed at once: time a few calls on their own
                while time.perf_counter() - t_load < warmup_s * 4 / 3:
                    one_call()
            call_rec.update(status="ok", taken_utc=_utc(), n_calls=len(durations),
                            median_us=round(1e6 * statistics.median(durations), 1),
                            p10_us=round(1e6 * _quantile(durations, 0.1), 1),
                            p90_us=round(1e6 * _quantile(durations, 0.9), 1))
        except Exception as exc:  # noqa: BLE001
            call_rec["error"] = f"{exc!r}"
    ok = [pcie["status"] == "ok", call_rec["status"] == "ok"]
    status = "ok" if all(ok) else ("partial" if any(ok) else "failed")
    rec["loaded"] = _loaded(pcie)
    if rec["loaded"] is False:
        idle = [r.get("pstate") for r in pcie.get("gpus") or [] if _idle(r)]
        rec["reason"] = (f"the final nvidia-smi sample found the GPU idle ({', '.join(map(str, idle))}): the link is "
                         f"an idle reading (an idle link drops to gen 1 on any machine), not the regime under load")
        if status == "ok":
            status = "partial"
    rec = done(status)
    _log(rec)
    return rec


def _loaded(pcie: Dict[str, Any]) -> Optional[bool]:
    """Whether the link was read under load (NT-419): False when the final sample of any GPU is at P5 or deeper, True
    when every GPU's final sample is at P0-P4, None when the link was not read or a P-state is missing."""
    rows = pcie.get("gpus") if pcie.get("status") == "ok" else None
    if not rows:
        return None
    if any(_idle(r) for r in rows):
        return False
    if any(r.get("pstate") is None for r in rows):
        return None
    return True


def _quantile(values: Sequence[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def _log(rec: Dict[str, Any]) -> None:
    try:
        g = (rec.get("pcie") or {}).get("gpus") or [{}]
        g = g[0]
        log.info("GPU regime (%s): PCIe gen %s x%s (max gen %s x%s, %s, %s%% util) ; synced call %s us ; %.2f s%s",
                 rec.get("status"), g.get("link_gen"), g.get("link_width"), g.get("link_gen_max"),
                 g.get("link_width_max"), g.get("pstate"), g.get("utilization_gpu_pct"),
                 (rec.get("synced_call") or {}).get("median_us"), rec.get("seconds", 0.0),
                 f" ; NOT LOADED: {rec['reason']}" if rec.get("reason") else "")
    except Exception as exc:  # noqa: BLE001 - a log line never fails a run
        log.debug("GPU regime log line failed: %r", exc)


def describe(rec: Optional[Dict[str, Any]]) -> str:
    """One line for a stored ``env.json["gpu_regime"]`` (RUNBOOK "GPU rules")."""
    if not rec:
        return "no GPU regime recorded (a run before NT-416)"
    status = rec.get("status")
    if status in ("no_gpu", "skipped"):
        return status
    g = ((rec.get("pcie") or {}).get("gpus") or [{}])[0]
    link = (f"PCIe gen {g.get('link_gen')} x{g.get('link_width')} of gen {g.get('link_gen_max')} "
            f"x{g.get('link_width_max')} at {g.get('pstate')}, {g.get('utilization_gpu_pct')}% util"
            if g else f"PCIe not read ({(rec.get('pcie') or {}).get('error')})")
    lat = (rec.get("synced_call") or {}).get("median_us")
    line = f"{status}: {link}; synced call {lat if lat is not None else 'not read'} us"
    if rec.get("loaded") is False:
        line = f"{status}: NOT LOADED, the GPU was idle at the final sample (an idle reading, not the regime); "                + line[len(status) + 2:]
    return line
