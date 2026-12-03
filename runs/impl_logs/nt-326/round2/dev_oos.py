"""NT-326 repair round 2: the development out-of-sample check of a thresholds candidate, BEFORE it is committed.

Healthy cases the calibration never measured, on development seeds only (k <= 10; the lead's target uses k >= 61, which
this script never touches): the reference default at N = 2, 4 and 5 (the calibration set is all N = 3), the default at
N = 4 under four more seeds and at N = 3 under six seeds outside the calibration's k = 0..4, capacity_v1's three
architectures at N = 4, the tests' tiny close-only configuration at N = 3 and 4 (the census seed the tests use, k = 0,
and two more), and qa-deep's six variants of the default (round 1). Measured like the calibration (spec 3, calibrated
weights, ``scripts/calibrate_preflight.py --one``), judged against the candidate: a ``thresholds_derived.json`` of a
derivation, or a thresholds file. Three more cases are a run that does not calibrate its loss weights
(``train_and_evaluate(calibrate=False)``), measured by the preflight's own maths subprocess with ``--uncalibrated``
under the census seed (k = 0): the calibration set is measured calibrated, so these show what such a run meets.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python dev_oos.py <worktree> <out dir> --measure --workers 2
    ... --judge --thresholds <thresholds_derived.json | preflight_thresholds_vN.yaml>
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

SEED_STEP = 7919
FOUR = [10, 15, 20, 30]

ap = argparse.ArgumentParser()
ap.add_argument("worktree")
ap.add_argument("out")
ap.add_argument("--measure", action="store_true")
ap.add_argument("--judge", action="store_true")
ap.add_argument("--thresholds", default=None)
ap.add_argument("--workers", type=int, default=2)
args = ap.parse_args()
WT, OUT = Path(args.worktree), Path(args.out)
(OUT / "cfg").mkdir(parents=True, exist_ok=True)
(OUT / "measurements").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WT))


def cases():
    """(label, k, Config, calibrated): the healthy development cases."""
    from neural_trade.core.config import Config
    from neural_trade.experiments.scenario import Scenario
    from tests.pre_d073 import PRE_D073

    def scenario(path, name):
        return next(c.config for c in Scenario.from_yaml(WT / "configs" / "scenarios" / path).configurations()
                    if c.name == name)

    def tiny():
        cfg = Config()
        cfg.EPOCHS, cfg.BATCH_SIZE, cfg.MAX_SEQUENCE_COUNT, cfg.PATIENCE, cfg.EARLY = 1, 16, 600, 1, 1
        cfg.INPUT_SERIES = ["close"]
        for key, value in PRE_D073.items():
            setattr(cfg, key, value)
        cfg.INDICATOR_FAMILIES = {}
        cfg.MA_SPANS, cfg.RSI_PERIODS, cfg.BB_PERIODS = [5], [14], [20]
        cfg.MACD_SETTINGS = [{"fast": 12, "slow": 26, "signal": 9}]
        cfg.validate()
        return cfg

    def n_h(cfg, hz):
        return cfg.copy(HORIZON_STEPS=hz, EXTENDED_TREND_PERIODS=hz)

    default = Config.from_yaml(WT / "configs" / "default.yaml")
    out = [("default N2", 0, n_h(default, [10, 20])), ("default N4", 0, n_h(default, FOUR)),
           ("default N5", 0, n_h(default, [10, 15, 20, 30, 40]))]
    out += [("default N4", k, n_h(default, FOUR)) for k in range(5, 9)]
    out += [("default N3", k, default) for k in range(5, 11)]
    out += [(f"capacity_v1:{name} N4", 0, n_h(scenario("capacity_v1.yaml", name), FOUR))
            for name in ("control", "linear_indicators", "gru_small")]
    out += [("tiny close-only N3", k, tiny()) for k in (0, 1, 2)]
    out += [("tiny close-only N4", k, n_h(tiny(), FOUR)) for k in (0, 1, 2)]
    out += [(f"default {key}={value}", 0, default.copy(**{key: value})) for key, value in (
        ("NLL_KIND", "student_t"), ("OPTIMIZER_NAME", "adamw"), ("DIRECTION_LOSS", "focal_dice"), ("LOOKBACK", 120),
        ("WINDOW_NORMALIZER", "per_lag_standard"), ("LR", 3e-4))]
    out = [(label, k, cfg, True) for label, k, cfg in out]
    out += [("default N3 uncalibrated", 0, default, False), ("default N4 uncalibrated", 0, n_h(default, FOUR), False),
            ("tiny close-only N3 uncalibrated", 0, tiny(), False)]
    return out


def stem(label):
    return label.replace(":", "__").replace(" ", "_").replace("=", "-")


if args.measure:
    import neural_trade  # noqa: F401
    from neural_trade.training.preflight import CENSUS_SEED
    sys.path.insert(0, str(WT / "scripts"))
    import calibrate_preflight as cp
    import subprocess
    jobs, uncal = [], []
    for label, k, cfg, calibrated in cases():
        assert k <= 10, "development seeds only"
        cfg_path = OUT / "cfg" / f"{stem(label)}.json"
        cfg_path.write_text(json.dumps(cfg.to_dict(), default=str), encoding="utf-8")
        out = OUT / "measurements" / f"{stem(label)}_k{k}.json"
        if cp.needs_measuring(out):
            (jobs if calibrated else uncal).append((f"{stem(label)}_k{k}", cfg_path, out, CENSUS_SEED + SEED_STEP * k))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8",
               PYTHONPATH=str(WT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    print(f"{len(jobs)} development draws to measure, {args.workers} workers", flush=True)
    print(f"re-runs after an infrastructure failure: {cp.run_measurements(jobs, args.workers, env, OUT / 'reruns.jsonl')}")
    for label, cfg_path, out, seed in uncal:      # the preflight's own subprocess, the census seed (k = 0)
        assert seed == CENSUS_SEED
        rc = subprocess.run([sys.executable, "-m", "neural_trade.training.preflight", "--maths-json", str(cfg_path),
                             str(out), "--parts", "terms", "units", "gradient", "overfit", "--steps", "10",
                             "--uncalibrated"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        print(f"uncalibrated {label}: rc {rc}", flush=True)

if args.judge:
    import neural_trade  # noqa: F401
    from neural_trade.core.config import Config
    from neural_trade.training import preflight_maths as pm
    src = Path(args.thresholds)
    thr = (json.loads(src.read_text(encoding="utf-8"))["thresholds"] if src.suffix == ".json"
           else pm.load_thresholds(src))
    rows = []
    for label, k, _cfg, _calibrated in cases():
        cfg = Config.from_dict(json.loads((OUT / "cfg" / f"{stem(label)}.json").read_text(encoding="utf-8")))
        p = OUT / "measurements" / f"{stem(label)}_k{k}.json"
        meas = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"error": "missing"}
        if "error" in meas:
            rows.append({"case": label, "k": k, "error": meas["error"]})
            continue
        findings = pm.judge(meas, thr, cfg)
        viol = [f for f in findings if f.level == "violation"]
        closest = []
        for term, chk in meas["gradient"]["checks"].items():
            for grp, st in (chk.get("groups") or {}).items():
                b, s = st.get("bounds"), st.get("share", 0.0)
                if b and s > 0:
                    closest.append((min(s / b[0] if b[0] > 0 else math.inf, b[1] / s), f"{term}/{grp}"))
        closest.sort()
        rows.append({"case": label, "k": k, "violations": [f.message for f in viol],
                     "closest_share_margin": closest[:2]})
    judged = [r for r in rows if "violations" in r]
    blocked = [r for r in judged if r["violations"]]
    print(f"thresholds {src}: {len(judged)} development cases judged, {len(blocked)} with a violation; "
          f"{len(rows) - len(judged)} not measured")
    for r in rows:
        tag = "ERROR" if "error" in r else ("BLOCKED" if r["violations"] else "ok")
        detail = r.get("error") or "; ".join(m[:150] for m in r["violations"]) or ", ".join(
            f"x{m:.2f} {n}" for m, n in r["closest_share_margin"])
        print(f"  {tag:8s} {r['case']} k={r['k']}: {detail}")
    (OUT / f"judged_{src.stem}.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
