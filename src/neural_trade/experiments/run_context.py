"""RunContext: one directory per training run, so every reported number links to a run.

    ctx = RunContext.create(config, tags=["ablation", "all_on"])
    result = train_and_evaluate(config=ctx.config, run_context=ctx, ...)

creates ``runs/<UTC-timestamp>-<git sha>[-dirty]-<config hash>[-name]/`` holding

    config.yaml            the exact configuration (flat keys)
    env.json               versions, CUDA build, devices, git state, and the GPU regime ("gpu_regime": the PCIe
                           link under load and a synced-call latency, utils.gpu_regime, NT-416), and whether it
                           trained beside other cells ("parallel": {"cells": N or null}, from NT_PARALLEL_CELLS, NT-425)
    meta.json              seed, tags, run id (engine runs add "engine", "dataset", "setup", "blocks")
    metrics.jsonl          one line per epoch (telemetry.JsonlEpochLogger)
    status.json            progress, seconds per step, telemetry errors
    training_log.csv       Keras CSVLogger
    weights.h5 / scaler.joblib
    artifacts/             the serving bundle (training.artifacts.ArtifactBundle)
    eval_report_*.json/md  evaluation reports (evaluation.report)
    result.json            engine runs only: status, error and scores (experiments.runner)
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from neural_trade.core.config import Config
from neural_trade.utils.env import fingerprint, git_sha
from neural_trade.utils.gpu_regime import gpu_regime


#: NT-425: how many cells train at once in the batch this process belongs to. A sweep's launcher sets it for its trial
#: processes; a study driver that trains cells side by side sets it for each of them (RUNBOOK "GPU rules")
PARALLEL_ENV = "NT_PARALLEL_CELLS"


def parallel_mark() -> Dict[str, Any]:
    """The run record's ``env.json["parallel"]`` (NT-425): ``cells``, the number of cells that train at once beside
    this one, counting it (1: alone), from :data:`PARALLEL_ENV`; None when the variable is unset or unreadable, which
    readers take as unknown (``sweep.lone_sec_per_step`` counts unknown as lone: see there)."""
    raw = os.environ.get(PARALLEL_ENV)
    if raw is None or not raw.strip():
        return {"cells": None, "source": f"{PARALLEL_ENV} unset (unknown)"}
    try:
        n = int(raw.strip())
        if n < 1:
            raise ValueError(n)
    except ValueError:
        return {"cells": None, "source": f"{PARALLEL_ENV}={raw!r} is not a count >= 1 (unknown)"}
    return {"cells": n, "source": PARALLEL_ENV}


def config_hash(config: Config) -> str:
    return hashlib.sha256(config.to_yaml().encode("utf-8")).hexdigest()[:8]


@dataclass
class RunContext:
    run_id: str
    run_dir: Path
    config: Config
    seed: int
    tags: List[str] = field(default_factory=list)

    @classmethod
    def create(cls, config: Config, *, root="runs", seed: Optional[int] = None, tags=(), name: Optional[str] = None,
               write_env: bool = True, meta: Optional[Dict[str, Any]] = None) -> "RunContext":
        """A new run directory (``FileExistsError`` when the name is taken: nothing is written into an
        existing directory). ``meta``: extra top-level meta.json entries (the experiment engine's
        "engine", "dataset", "setup" and "blocks"); they may not replace run_id, seed, tags or created_utc."""
        clash = sorted(set(meta or {}) & {"run_id", "seed", "tags", "created_utc"})
        if clash:
            raise ValueError(f"meta may not set {clash}: RunContext writes them")
        cfg = config.copy()
        seed = int(cfg.SEED if seed is None else seed)
        cfg.override(SEED=seed)
        # NT-041: every run records what data and setup it used (an engine run passes its own, from the layout)
        from neural_trade.experiments.dataset import dataset_fingerprint, setup_of

        meta = {"dataset": dataset_fingerprint(cfg), "setup": setup_of(cfg), **dict(meta or {})}
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{stamp}-{git_sha()}-{config_hash(cfg)}" + (f"-{name}" if name else "")
        run_dir = Path(root) / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        cfg.override(MODEL_PATH=str(run_dir / "weights.h5"), SCALER_PATH=str(run_dir / "scaler.joblib"),
                     ARTIFACTS_DIR=str(run_dir / "artifacts"))
        ctx = cls(run_id, run_dir, cfg, seed, list(tags))
        cfg.to_yaml(run_dir / "config.yaml")
        (run_dir / "meta.json").write_text(json.dumps(
            {"run_id": run_id, "seed": seed, "tags": ctx.tags, "created_utc": stamp, **meta}, indent=2,
            default=str), encoding="utf-8")
        if write_env:
            env = fingerprint()
            # NT-416: which of the machine's speed regimes this run ran in (about 0.5 s on a GPU, nothing on a CPU)
            env["gpu_regime"] = gpu_regime(env.get("gpus") or [])
            env["parallel"] = parallel_mark()       # NT-425: whether it trained beside other cells
            (run_dir / "env.json").write_text(json.dumps(env, indent=2, default=str), encoding="utf-8")
        return ctx

    @classmethod
    def load(cls, run_dir) -> "RunContext":
        run_dir = Path(run_dir)
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        return cls(meta["run_id"], run_dir, Config.from_stored_yaml(run_dir / "config.yaml"), meta["seed"], meta.get("tags", []))

    def path(self, name: str) -> Path:
        return self.run_dir / name

    def write_json(self, name: str, obj) -> Path:
        p = self.path(name)
        p.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
        return p
