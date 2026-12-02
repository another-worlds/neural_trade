"""Measure the training monitor's cost (NT-327 acceptance 4: at most 2% of ``sec_per_step``; D-018, D-026).

Trains the DEFAULT network (OHLCV, all families, the reference window) for a few epochs on CPU with a real
monitor attached, and reads the monitor's own timers (``TrainingMonitor.epoch_costs``): per epoch, the wall time,
the number of steps, the seconds the batch hook spent (one scalar read every ``every_steps`` batches) and the seconds
the epoch-end hook spent (detectors plus the output probe). The first epoch is dropped (it includes the one-off
tracing of the probe's forward pass). Reported twice:

* on this CPU run: monitor seconds / epoch wall seconds, which is the per-step overhead as a fraction of a step;
* projected on the GPU: the monitor's CPU seconds (an upper bound: a GPU forward pass of 256 windows is not
  slower) against a stored GPU run's ``sec_per_step`` and ``n_steps`` (``--gpu-run``: a metrics.jsonl path).

    PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 python scripts/measure_monitor_cost.py --out cost.md \\
        --gpu-run <runs>/.../metrics.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--gpu-run", default=None, help="a stored GPU run's metrics.jsonl (sec_per_step, n_steps)")
    args = ap.parse_args(argv)

    import pandas as pd

    import neural_trade.training.trainer as trainer_mod
    from neural_trade.core.config import Config
    from neural_trade.training.monitor import TrainingMonitor, load_thresholds

    rng = np.random.default_rng(0)
    close = (110_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=4000)))).astype(np.float64)
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 15.0, size=close.shape[0]))
    bars = pd.DataFrame({"datetime": pd.date_range("2025-10-11 02:30:00", periods=close.shape[0], freq="1min", tz="UTC"),
                         "open": open_, "high": np.maximum(open_, close) + spread,
                         "low": np.minimum(open_, close) - spread, "close": close,
                         "volume": rng.gamma(2.0, 20.0, size=close.shape[0])})
    csv = Path(tempfile.mkdtemp(prefix="nt327_cost_")) / "bars.csv"
    bars.to_csv(csv, index=False)

    made = []
    th = load_thresholds()

    def build(cfg, run_dir=None, *, val_x=None, val_y=None, run_id=None, thresholds_path=None):
        m = TrainingMonitor(None, thresholds=th, probe_x=np.asarray(val_x)[:th.probe_samples],
                            probe_y=np.asarray(val_y)[:th.probe_samples])
        made.append(m)
        return m

    trainer_mod.build_monitor = build
    cfg = Config()
    cfg.EPOCHS, cfg.BATCH_SIZE, cfg.MAX_SEQUENCE_COUNT = args.epochs, 32, 1500
    cfg.PATIENCE = cfg.EARLY = 50
    cfg.CSV_PATH = str(csv)
    cfg.validate()
    trainer_mod.train_and_evaluate(config=cfg, epochs=args.epochs, force=True, calibrate=False, fit_calibration=False,
                                   save_artifacts=False)
    mon = made[-1]
    ec = mon.epoch_costs[1:]                                   # drop the epoch that traces the probe
    wall = sum(e["epoch_wall_s"] for e in ec)
    steps = sum(e["steps"] for e in ec)
    mon_s = sum(e["monitor_batch_s"] + e["monitor_epoch_end_s"] for e in ec)
    sec_step = wall / steps
    per_epoch_end = statistics.median(e["monitor_epoch_end_s"] for e in ec)
    per_batch_read = mon.seconds_batch / max(mon.n_batch_calls, 1)
    lines = ["# Training monitor cost (NT-327)", "",
             f"Default network (OHLCV, all families), CPU, batch {cfg.BATCH_SIZE}, probe {th.probe_samples} windows, "
             f"`every_steps` {th.every_steps}; epochs 2..{args.epochs} ({steps} steps).", "",
             f"- step time on this CPU run: {sec_step:.4f} s/step (epoch wall time / steps, validation included)",
             f"- batch hook: {per_batch_read * 1e3:.3f} ms per call, one call per {th.every_steps} steps",
             f"- epoch-end hook (detectors + probe forward pass): median {per_epoch_end * 1e3:.1f} ms per epoch",
             f"- monitor seconds / epoch wall seconds (the amortised per-step overhead): {100 * mon_s / wall:.3f}%", ""]
    ratio_gpu = None
    if args.gpu_run:
        rows = [json.loads(x) for x in Path(args.gpu_run).read_text(encoding="utf-8").splitlines() if x.strip()]
        sps = statistics.median(r["sec_per_step"] for r in rows if r.get("sec_per_step"))
        n_steps = statistics.median(r["n_steps"] for r in rows if r.get("n_steps"))
        per_step = (per_batch_read / th.every_steps) + per_epoch_end / n_steps
        ratio_gpu = per_step / sps
        lines += [f"Projected on the GPU, against `{args.gpu_run}`: sec_per_step median {sps:.4f} s, n_steps median "
                  f"{n_steps:g} per epoch. Monitor CPU seconds per step = {per_batch_read * 1e3:.3f} ms / {th.every_steps} "
                  f"+ {per_epoch_end * 1e3:.1f} ms / {n_steps:g} = {per_step * 1e3:.3f} ms, "
                  f"{100 * ratio_gpu:.3f}% of a step (limit 2%; an upper bound, the probe forward pass is faster on "
                  "the GPU).", ""]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if (mon_s / wall < 0.02 and (ratio_gpu is None or ratio_gpu < 0.02)) else 1


if __name__ == "__main__":
    sys.exit(main())
