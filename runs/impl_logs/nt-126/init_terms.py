"""NT-126 / NT-135 evidence: the maths preflight (NT-326) at initialisation with the two switches off (today) and on.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-126/init_terms.py [tiny|default ...]

For each configuration: ``training.preflight_maths.measure`` (parts terms, units and gradient: the census batch, the
weights the first step trains with, ``train_step``'s forward) and ``judge`` against the frozen thresholds v4. Printed:
every term's value at initialisation beside its expectation (``losses/expected_init.py``), the vac_overflow and HD
terms' gradient norm per group beside the other terms', and every finding. "on" is VAC_OVERFLOW_FORM signal_energy and
HD_LOCAL_VOL step_std together.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import neural_trade  # noqa: E402,F401

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.registries import load_all  # noqa: E402
from neural_trade.training import preflight_maths as pm  # noqa: E402
from tests.pre_d073 import PRE_D073  # noqa: E402

OUT = Path(__file__).resolve().parent
SWITCHES = {"off": {}, "on": {"VAC_OVERFLOW_FORM": "signal_energy", "HD_LOCAL_VOL": "step_std"}}


def tiny() -> Config:
    cfg = Config()
    cfg.EPOCHS, cfg.BATCH_SIZE, cfg.MAX_SEQUENCE_COUNT, cfg.PATIENCE, cfg.EARLY = 1, 16, 600, 1, 1
    cfg.INPUT_SERIES = ["close"]
    for key, value in PRE_D073.items():
        setattr(cfg, key, value)
    cfg.INDICATOR_FAMILIES = {}
    cfg.MA_SPANS = [5]
    cfg.MACD_SETTINGS = [{"fast": 12, "slow": 26, "signal": 9}]
    cfg.RSI_PERIODS = [14]
    cfg.BB_PERIODS = [20]
    cfg.validate()
    return cfg


BASES = {"tiny": tiny, "default": Config}


def main(names):
    thr = pm.load_thresholds()
    lines, record = [], {}
    for name in names:
        for label, sw in SWITCHES.items():
            cfg = BASES[name]().copy(**sw)
            load_all(cfg, strict=False)
            t0 = time.perf_counter()
            meas = pm.measure(cfg, parts=("terms", "units", "gradient"), steps=0)
            findings = pm.judge(meas, thr, cfg)
            secs = time.perf_counter() - t0
            comps = meas["components"]
            g = meas["gradient"]
            lines.append(f"== {name} configuration, switches {label} {sw or '(defaults)'}: {secs:.0f} s, "
                         f"{len(findings)} findings, violations "
                         f"{sorted((f.kind, f.field) for f in findings if f.level == 'violation')}")
            for key in ("vac_overflow_val", "hd_val", "total"):
                row = meas["terms"].get(key, {})
                lines.append(f"   {key:<18} measured {comps.get(key, float('nan')):.6f}   expected "
                             f"{row.get('expected', float('nan')):.6f}   check {row.get('check', {}).get('ok')}")
            unit = {k: (comps[k], meas["units"]["components"].get(k)) for k in ("vac_overflow_val", "hd_val")}
            lines.append("   units x10: " + ", ".join(f"{k} {a:.6f} -> {b:.6f}" for k, (a, b) in unit.items()))
            lines.append(f"   head (vacuum_overflow) max over the batch: {g['parts'].get('vacuum_overflow_max')}")
            lines.append("   gradient norm per group (share of the group), every term:")
            for term, by_group in sorted(g["terms"].items()):
                lines.append(f"      {term:<16} " + "  ".join(
                    f"{grp} {v['norm']:.3e} ({v['share']:.3f})" for grp, v in sorted(by_group.items())))
            for f in findings:
                lines.append(f"   [{f.level}] {f.kind} {f.field}: {f.message[:200]}")
            lines.append("")
            record[f"{name}/{label}"] = {"components": comps, "gradient_terms": g["terms"],
                                         "findings": [(f.level, f.kind, f.field) for f in findings],
                                         "seconds": round(secs, 1)}
    text = "\n".join(lines)
    print(text)
    suffix = "_".join(names)
    (OUT / f"init_terms_{suffix}.txt").write_text(text + "\n", encoding="utf-8")
    (OUT / f"init_terms_{suffix}.json").write_text(json.dumps(record, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or ["tiny", "default"])
