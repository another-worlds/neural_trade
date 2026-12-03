"""NT-333 criterion 5, confirmed on real CPU trainings (not a test): a default run is watched with v2, and a run whose
Config comes from a stored config without MONITOR_THRESHOLDS is watched with v1. Each run's monitor.json is printed.

Tiny layout of scripts/golden_run.py (the bundled 30-day file, 3,000 sequences, batch 64, 2 epochs), the default
network otherwise, on the CPU, through train_and_evaluate with a RunContext (so monitor.json is written).

    python confirm_runs.py <worktree> <out dir>
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
WT, OUT = Path(sys.argv[1]), Path(sys.argv[2])

import neural_trade  # noqa: E402,F401  (CUDA DLLs on PATH before TensorFlow)
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.experiments.run_context import RunContext  # noqa: E402
from neural_trade.training.monitor import FROZEN_SHA256, build_monitor  # noqa: E402
from neural_trade.training.trainer import train_and_evaluate  # noqa: E402

TINY = {"CSV_PATH": str(WT / "binance_btcusdt_1min_ccxt.csv"), "MAX_SEQUENCE_COUNT": 3000, "BATCH_SIZE": 64,
        "EPOCHS": 2}


def train(cfg: Config, name: str) -> dict:
    ctx = RunContext.create(cfg, root=OUT / name)
    t0 = time.time()
    train_and_evaluate(config=ctx.config, run_context=ctx, epochs=2, force=True, calibrate=True,
                       fit_calibration=False)
    meta = json.loads((ctx.run_dir / "monitor.json").read_text(encoding="utf-8"))
    status = json.loads((ctx.run_dir / "status.json").read_text(encoding="utf-8"))
    alarms = (ctx.run_dir / "alarms.jsonl").read_text(encoding="utf-8").splitlines() if (
        ctx.run_dir / "alarms.jsonl").exists() else []
    fired = [json.loads(a)["detector"] + ":" + json.loads(a)["severity"] for a in alarms]
    print(f"[{name}] run {ctx.run_dir.name} in {time.time() - t0:.0f} s; Config.MONITOR_THRESHOLDS="
          f"{ctx.config.MONITOR_THRESHOLDS!r}; status monitor_mode={status.get('monitor_mode')!r}")
    print(f"[{name}] monitor.json: " + json.dumps({k: meta.get(k) for k in (
        "thresholds", "thresholds_file", "thresholds_sha256", "mode", "every_steps", "probe_samples")}))
    print(f"[{name}] alarms.jsonl: {fired}")
    return meta


# 1. a default run: v2
default = Config(**TINY)
assert default.MONITOR_THRESHOLDS == "v2"
meta = train(default, "default")
assert meta["thresholds"] == "v2" and meta["thresholds_sha256"] == FROZEN_SHA256["v2"], meta

# 2. a stored config without the key (an existing run's config.yaml written before NT-333): v1
stored_file = WT / "runs" / "scenarios" / "monitor_v2_noprobe" / \
    "20261203T153645Z-31e4106a-f4bc6c8b-noprobe__f-10__s0-97af37" / "config.yaml"
recorded = stored_file.read_text(encoding="utf-8")
assert "MONITOR_THRESHOLDS" not in recorded
stored = Config.from_stored_yaml(stored_file)
print(f"[stored] {stored_file.relative_to(WT).as_posix()}: no MONITOR_THRESHOLDS key; Config.from_stored_yaml -> "
      f"{stored.MONITOR_THRESHOLDS!r}; build_monitor -> version {build_monitor(stored).thresholds.version!r}, sha256 "
      f"{build_monitor(stored).thresholds.sha256}")
assert stored.MONITOR_THRESHOLDS == "v1" and build_monitor(stored).thresholds.sha256 == FROZEN_SHA256["v1"]
# and a training from a stored-style config (the tiny layout, the key dropped, read back as a stored config): v1
d = Config(**TINY).to_dict()
d.pop("MONITOR_THRESHOLDS")
meta = train(Config.from_stored_dict(d), "stored_without_key")
assert meta["thresholds"] == "v1" and meta["thresholds_sha256"] == FROZEN_SHA256["v1"], meta
print("CONFIRMED: default run -> v2 (sha256 %s); stored config without the key -> v1 (sha256 %s)"
      % (FROZEN_SHA256["v2"], FROZEN_SHA256["v1"]))
