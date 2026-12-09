"""nt417_overfit_s2: write the per-cell copies of configs/scenarios/nt417_overfit_s2.yaml (SPEC "Data, layout, code",
"Folds"), one per cell the driver may run, so that one launch runs exactly one cell.

Each copy equals the scenario except: `variants` keeps the one variant (its overrides unchanged), `folds: [f]`, and
`base_config` is absolute. The scenario name, every override, the seeds, the strategy, the backtest and the run block
are unchanged, so the cell is the scenario's own cell (same configuration hash, cell key and run-id suffix).

Checked first, on the scenario files:
- the reuse condition of SPEC "The stored control cells are reused": base config, overrides, seeds, strategy, backtest and
  run block equal nt107_nt395_s2's, and `control` is nt107_nt395_s2's control (`{}`);
- the arms are the SPEC's: train90 = TRAIN_MINUTES 129,600 and every FOLD_STARTS entry 86,400 minutes earlier; train60 =
  86,400 and 43,200 minutes earlier; compact = ATTENTION_MODE none and HEAD_POOL mean, nothing else;
- with the block arithmetic of spec_inputs.py (checked there against 201 stored cells): every data-arm copy's training
  block starts at or after the file's first decision bar plus one day, holds exactly TRAIN_MINUTES windows, and its
  validation, calibration and OOS blocks are control's of the same fold. A fold that fails this is refused (never run).

Run: python make_cell_specs.py   (writes cell_specs/<variant>_f<f>.yaml next to this file; CPU, no TensorFlow)
"""
import glob
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
SRC = WT / "configs/scenarios/nt417_overfit_s2.yaml"
S2 = WT / "configs/scenarios/nt107_nt395_s2.yaml"
spec = yaml.safe_load(SRC.read_text(encoding="utf-8"))
s2 = yaml.safe_load(S2.read_text(encoding="utf-8"))

# the cells the driver may run (SPEC "Folds"; the driver's queue takes them in its own order)
CELLS = {"train90": [-8, -7, -6, -5, -4, -3, -2],
         "compact": [-10, -9, -8, -7, -6, -5, -4, -3, -2],
         "control": [-7, -3],
         "train60": [-9, -8, -7, -6, -5, -4, -3, -2]}
SHIFT_MIN = {"train90": 86400, "train60": 43200}
TRAIN_OF = {"control": 43200, "compact": 43200, "train60": 86400, "train90": 129600}

# ---- the reuse condition and the arms, on the scenario files
for key in ("base_config", "overrides", "seeds", "strategy", "backtest", "run"):
    assert spec[key] == s2[key], f"{key} differs from nt107_nt395_s2's"
assert spec["variants"]["control"] == {} == s2["variants"]["control"]
assert list(spec["variants"]) == ["control", "train90", "compact", "train60"], list(spec["variants"])
assert spec["folds"] == [-10, -9, -8, -7, -6, -5, -4, -3, -2] and spec["seeds"] == [0]
OV = spec["overrides"]
assert int(OV["TRAIN_MINUTES"]) == 43200 and int(OV["N_FOLDS"]) == len(OV["FOLD_STARTS"]) == 10


def ts(s):
    return datetime.fromisoformat(str(s)[:19])


for arm, shift in SHIFT_MIN.items():
    p = spec["variants"][arm]
    assert set(p) == {"TRAIN_MINUTES", "FOLD_STARTS"}, (arm, p)
    assert int(p["TRAIN_MINUTES"]) == TRAIN_OF[arm], (arm, p["TRAIN_MINUTES"])
    want = [ts(s) - timedelta(minutes=shift) for s in OV["FOLD_STARTS"]]
    assert [ts(s) for s in p["FOLD_STARTS"]] == want, (arm, p["FOLD_STARTS"])
    assert all(len(s) == 19 for s in p["FOLD_STARTS"])
assert spec["variants"]["compact"] == {"ATTENTION_MODE": "none", "HEAD_POOL": "mean"}, spec["variants"]["compact"]
print("reuse condition and arms on the scenario files: hold")

# ---- the block arithmetic of spec_inputs.py (data/splits.py make_timed_splits on the hole-free one-minute grid)
any_cell = sorted(glob.glob(str(WT / "runs/scenarios/nt107_nt395_s2/*control__f-8__s0*/meta.json")))[0]
DS = json.load(open(any_cell, encoding="utf-8"))["dataset"]
assert DS["gaps"]["n_gaps"] == 0 and str(DS["path"]).replace("\\", "/").endswith("BTCUSDT_1m_2025-10_onward.csv")
FIRST_BAR, N_BARS = ts(DS["first_timestamp"]), int(DS["n_bars"])
LOOKBACK, HMAX, GAP, VC_DAY = 60, 20, 80, 1440
VAL, CAL, TEST = (int(OV[k]) for k in ("VAL_MINUTES", "CAL_MINUTES", "TEST_MINUTES"))
T0 = FIRST_BAR + timedelta(minutes=LOOKBACK - 1)
N_SEQ = (N_BARS - (HMAX - 1)) - LOOKBACK


def blocks(start, train_min):
    out, cursor = {}, start
    for name, minutes in (("train", train_min), ("val", VAL), ("cal", CAL), ("test", TEST)):
        lo = max(0, math.ceil((cursor - T0).total_seconds() / 60.0))
        hi = min(max(0, math.ceil((cursor + timedelta(minutes=minutes) - T0).total_seconds() / 60.0)), N_SEQ)
        out[name] = (lo, hi)
        cursor = T0 + timedelta(minutes=hi - 1) + timedelta(minutes=GAP)
    return out


def starts_of(variant):
    return (spec["variants"][variant].get("FOLD_STARTS") or OV["FOLD_STARTS"])


out_dir = HERE / "cell_specs"
out_dir.mkdir(exist_ok=True)
header = ("# nt417_overfit_s2: one cell of configs/scenarios/nt417_overfit_s2.yaml (written by make_cell_specs.py; SPEC\n"
          "# b776b820). It equals the scenario except: one variant, one fold, an absolute base_config.\n")
written = []
for variant, folds in CELLS.items():
    for f in folds:
        assert f in spec["folds"] and f != -1
        start = ts(starts_of(variant)[len(OV["FOLD_STARTS"]) + f])
        ctrl = blocks(ts(OV["FOLD_STARTS"][len(OV["FOLD_STARTS"]) + f]), 43200)
        mine = blocks(start, TRAIN_OF[variant])
        assert start >= T0 + timedelta(minutes=VC_DAY), (variant, f, start)
        assert mine["train"][1] - mine["train"][0] == TRAIN_OF[variant], (variant, f, mine["train"])
        assert all(mine[k] == ctrl[k] for k in ("val", "cal", "test")), (variant, f, mine, ctrl)
        assert mine["train"][1] == ctrl["train"][1], (variant, f)
        copy = {k: v for k, v in spec.items() if k not in ("variants", "folds", "base_config")}
        copy["base_config"] = (WT / "configs/default.yaml").as_posix()
        copy["variants"] = {variant: spec["variants"][variant]}
        copy["folds"] = [f]
        body = yaml.safe_dump(copy, sort_keys=False, allow_unicode=True, width=120)
        back = yaml.safe_load(body)
        assert {k: v for k, v in back.items() if k not in ("variants", "folds", "base_config")} == \
               {k: v for k, v in spec.items() if k not in ("variants", "folds", "base_config")}
        assert back["variants"] == {variant: spec["variants"][variant]} and back["folds"] == [f]
        path = out_dir / f"{variant}_f{f}.yaml"
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(header + body)
        written.append(path.name)
        print(f"wrote {path.name}: train block starts {start.isoformat()} ({TRAIN_OF[variant]} windows), OOS "
              f"[{mine['test'][0]}, {mine['test'][1]})")
print(f"{len(written)} cell copies written to {out_dir}")
