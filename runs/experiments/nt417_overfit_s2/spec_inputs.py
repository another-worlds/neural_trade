"""nt417_overfit_s2: the SPEC's inputs, from stored light files only (CPU; numpy, pandas, yaml; no TensorFlow).

Sections (SPEC cites them by letter):
  A  the forward file, the timed-layout block arithmetic (checked against every stored set-A cell), set A's folds, and
     the folds on which a 60- or 90-day training block fits
  B  the never-scored blocks kept for a stage 3: which of them can hold a 60- or 90-day training block
  C  the stored control cells this screen pairs with (nt107_nt395_s2, LR 1e-3, seed 0)
  D  how the control cells overfit: the epoch at which each validation term is lowest, and the curves' ratios
  E  the parameter counts of the default network and of the `compact` arm (NT-105's record and the block formulas)
  F  WEIGHT_DECAY under adamw: the per-step decay at today's values
  G  the cost model (NT-408's and nt107_nt395_s2's cells, NT-415's split of an epoch), per arm and in total
  H  the noise inputs and the pass rule simulated (one arm; three arms together, with the shared control)

Run (Git Bash): PYTHONIOENCODING=utf-8 python spec_inputs.py   (writes spec_inputs.txt and spec_inputs.json here)
"""
import csv
import glob
import json
import math
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
OUT_TXT = HERE / "spec_inputs.txt"
OUT_JSON = HERE / "spec_inputs.json"
LINES = []
J = {}


def say(*parts):
    LINES.append(" ".join(str(p) for p in parts))


def section(title):
    LINES.append("")
    LINES.append("## " + title)


def ts(s):
    return datetime.fromisoformat(str(s)[:19])


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M")


# ---------------------------------------------------------------------------------------------------------- A
section("A. The forward file, the block arithmetic, set A's folds, and where a longer training block fits")
S2 = yaml.safe_load((WT / "configs/scenarios/nt107_nt395_s2.yaml").read_text(encoding="utf-8"))
OV = S2["overrides"]
TRAIN, VAL, CAL, TEST = (int(OV[k]) for k in ("TRAIN_MINUTES", "VAL_MINUTES", "CAL_MINUTES", "TEST_MINUTES"))
STARTS = [ts(s) for s in OV["FOLD_STARTS"]]           # fold -10 .. fold -1 (the lockbox)
FOLD_OF = {i - len(STARTS): STARTS[i] for i in range(len(STARTS))}
any_cell = sorted(glob.glob(str(WT / "runs/scenarios/nt107_nt395_s2/*control__f-8__s0*/meta.json")))[0]
DS = json.load(open(any_cell, encoding="utf-8"))["dataset"]
FIRST_BAR, LAST_BAR, N_BARS = ts(DS["first_timestamp"]), ts(DS["last_timestamp"]), int(DS["n_bars"])
LOOKBACK, HMAX, GAP = 60, 20, 80
# the grid of decision bars: anchor bar index 60 .. n_bars - HMAX (data/windowing.py anchor_positions), and each
# sequence's timestamp is its window's last bar (checked below against the stored blocks)
T0 = FIRST_BAR + timedelta(minutes=LOOKBACK - 1)
N_SEQ = (N_BARS - (HMAX - 1)) - LOOKBACK
T_LAST = T0 + timedelta(minutes=N_SEQ - 1)
say(f"file: {DS['path']}")
say(f"  sha256 {DS['sha256'][:16]}..., {N_BARS} one-minute bars {iso(FIRST_BAR)} .. {iso(LAST_BAR)}, holes {DS['gaps']['n_gaps']}")
say(f"  sequences: {N_SEQ}, decision bars {iso(T0)} .. {iso(T_LAST)}")


def blocks(start, train_min):
    """data/splits.py make_timed_splits on a hole-free one-minute grid: indices into the grid, [lo, hi)."""
    out = {}
    cursor = start
    for name, minutes in (("train", train_min), ("val", VAL), ("cal", CAL), ("test", TEST)):
        lo = max(0, math.ceil((cursor - T0).total_seconds() / 60.0))
        hi = max(0, math.ceil((cursor + timedelta(minutes=minutes) - T0).total_seconds() / 60.0))
        hi = min(hi, N_SEQ)
        out[name] = (lo, hi)
        cursor = T0 + timedelta(minutes=hi - 1) + timedelta(minutes=GAP)
    return out


def t_of(i):
    return T0 + timedelta(minutes=int(i))


# check the arithmetic against every stored timed-layout cell of set A on this file (any study, any arm)
checked = bad = 0
for meta_path in glob.glob(str(WT / "runs/scenarios/*/*/meta.json")):
    try:
        m = json.load(open(meta_path, encoding="utf-8"))
    except (OSError, ValueError):
        continue
    if (m.get("dataset") or {}).get("sha256") != DS["sha256"]:
        continue
    b = m.get("blocks") or {}
    if "planned_start" not in b:
        continue
    cfg_path = Path(meta_path).with_name("config.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if int(float(cfg.get("TRAIN_MINUTES", 0) or 0)) != TRAIN or int(float(cfg.get("TEST_MINUTES", 0) or 0)) != TEST:
        continue
    mine = blocks(ts(b["planned_start"]), TRAIN)
    ok = all((b[k]["start"], b[k]["stop"]) == mine[k] for k in ("train", "val", "cal", "test")) and \
        all(ts(b[k]["first_timestamp"]) == t_of(mine[k][0]) and ts(b[k]["last_timestamp"]) == t_of(mine[k][1] - 1)
            for k in ("train", "val", "cal", "test"))
    checked += 1
    bad += 0 if ok else 1
say(f"block arithmetic checked against {checked} stored cells on this file with these block lengths: {bad} mismatches")
J["arithmetic_check"] = {"cells": checked, "mismatches": bad}
assert checked > 0 and bad == 0

ARMS = {"control": TRAIN, "train60": 2 * TRAIN, "train90": 3 * TRAIN, "compact": TRAIN}
SHIFT = {a: m - TRAIN for a, m in ARMS.items()}
VC_DAY = 1440          # VARIANCE_CONTEXT's longest window (bars): a block start needs this much history to read it fully
say("")
say("set A (nt107_nt395_s2's FOLD_STARTS; fold -1 is the lockbox and is never run):")
say("  fold | control train start | OOS anchors | train60 start | train90 start   (fits: start >= first decision bar + 1 day)")
fits = {"train60": [], "train90": []}
folds_tab = {}
for f in range(-10, 0):
    s = FOLD_OF[f]
    b = blocks(s, TRAIN)
    row = {"start": iso(s), "oos": [iso(t_of(b["test"][0])), iso(t_of(b["test"][1] - 1))],
           "train_last": iso(t_of(b["train"][1] - 1))}
    txt = []
    for arm in ("train60", "train90"):
        s2 = s - timedelta(minutes=SHIFT[arm])
        b2 = blocks(s2, ARMS[arm])
        ok = s2 >= T0 + timedelta(minutes=VC_DAY) and b2["test"] == b["test"] and b2["cal"] == b["cal"] and \
            b2["val"] == b["val"] and (b2["train"][1] - b2["train"][0]) == ARMS[arm]
        row[arm] = {"start": iso(s2), "fits": bool(ok), "n_train": int(b2["train"][1] - b2["train"][0])}
        if ok and f != -1:
            fits[arm].append(f)
        txt.append(f"{iso(s2)} {'fits' if ok else 'NO (' + str(b2['train'][1] - b2['train'][0]) + ' windows)'}")
    folds_tab[f] = row
    say(f"  {f:>4} | {iso(s)} | {row['oos'][0]} .. {row['oos'][1]} | {txt[0]} | {txt[1]}")
say(f"  a 60-day block fits on folds {fits['train60']}; a 90-day block on {fits['train90']} (val, cal and OOS blocks "
    f"identical to control's, train block exactly 2x / 3x)")
J["folds"] = {str(k): v for k, v in folds_tab.items()}
J["fits"] = fits
STORED_CONTROL = sorted(int(k) for k in json.load(open(WT / "runs/experiments/nt107_nt395_s2/results.json",
                                                         encoding="utf-8"))["cells"]["control"])
say(f"  stored control cells (nt107_nt395_s2, LR 1e-3, seed 0) on folds {STORED_CONTROL}; none on -7 and -3")
STEPS = {a: math.ceil(m / 1024) for a, m in ARMS.items()}
say(f"  training steps per epoch at batch 1024: {STEPS}")
J["steps_per_epoch"] = STEPS
NEFF = {a: m // 15 for a, m in ARMS.items()}
say(f"  effective h1 targets per training block (windows // 15, D-012): {NEFF}")
J["n_eff_h1"] = NEFF

# ---------------------------------------------------------------------------------------------------------- B
section("B. The 5 never-scored blocks kept for a stage 3: can they hold a 60- or 90-day training block?")
AUD = json.load(open(WT / "runs/experiments/nt107_nt395_s2/fold_audit.json", encoding="utf-8"))
fresh = [s for s in AUD["slots"] if str(s["status"]).startswith("never scored")]
st3 = {}
for s in fresh:
    name = f"{s['grid']}({s['k']})"
    start = ts(s["train_start"])
    row = {"train_start": s["train_start"], "oos": [s["oos_first"], s["oos_last"]]}
    for arm in ("train60", "train90"):
        s2 = start - timedelta(minutes=SHIFT[arm])
        row[arm] = bool(s2 >= T0 + timedelta(minutes=VC_DAY))
    st3[name] = row
    say(f"  {name:7} OOS {s['oos_first']} .. {s['oos_last']}, 30-day train start {s['train_start']}: "
        f"60-day {'fits' if row['train60'] else 'does NOT fit'}, 90-day {'fits' if row['train90'] else 'does NOT fit'}")
n60 = sum(r["train60"] for r in st3.values())
n90 = sum(r["train90"] for r in st3.values())
say(f"  never-scored blocks that can hold a 60-day block: {n60} of {len(st3)}; a 90-day block: {n90} of {len(st3)} "
    f"(D-046 needs at least 5 judgement folds)")
J["stage3_blocks"] = st3
# the arms' training blocks overlap the never-scored blocks as training data only (as set A's control already does)
say("  training-data overlap with the never-scored OOS spans (descriptive; the fold audit counts scoring, not training):")
for arm in ("control", "train60", "train90"):
    hits = []
    for f in range(-10, -1):
        if arm != "control" and f not in fits[arm]:
            continue
        s = FOLD_OF[f] - timedelta(minutes=SHIFT[arm])
        b = blocks(s, ARMS[arm])
        lo, hi = t_of(b["train"][0]), t_of(b["train"][1] - 1)
        for name, r in st3.items():
            a0, a1 = ts(r["oos"][0]), ts(r["oos"][1])
            if lo <= a1 and a0 <= hi:
                hits.append(f"f{f}:{name}")
    say(f"    {arm:8} {', '.join(hits) if hits else 'none'}")

# ---------------------------------------------------------------------------------------------------------- C
section("C. The stored control cells (nt107_nt395_s2 `control`, LR 1e-3, seed 0, fast path)")
R = json.load(open(WT / "runs/experiments/nt107_nt395_s2/results.json", encoding="utf-8"))
ctl = R["cells"]["control"]
say("  fold | served | ran | h1 crpss | dir | sigma_disp h1 | rv_gauss h1 | har h1 | run")
C_ROWS = {}
for f in sorted(ctl, key=int):
    c = ctl[f]
    run_dir = glob.glob(str(WT / "runs/scenarios/nt107_nt395_s2" / c["run"]))
    sd = None
    if run_dir:
        res = json.load(open(Path(run_dir[0]) / "result.json", encoding="utf-8"))
        sd = res["scores"]["h1/variance/sigma_dispersion"]
    C_ROWS[f] = {"crpss": c["crpss"], "dir": c["dir"], "served": c["weights_epoch"], "ran": c["epochs_run"],
                 "rv_gauss": c["ref_rv_gauss_crpss_h1"], "har": c["ref_har_crpss_h1"], "run": c["run"],
                 "sigma_disp": sd}
    say(f"  {int(f):>4} | {int(c['weights_epoch'])} | {int(c['epochs_run'])} | {c['crpss']:.4f} | {c['dir']:.4f} | "
        f"{sd if sd is None else round(sd, 3)} | {c['ref_rv_gauss_crpss_h1']:.4f} | {c['ref_har_crpss_h1']:.4f} | {c['run']}")
cr = np.array([v["crpss"] for v in C_ROWS.values()])
say(f"  mean h1 CRPSS {cr.mean():.4f} (range {cr.min():.4f} .. {cr.max():.4f}); rv_gauss "
    f"{np.mean([v['rv_gauss'] for v in C_ROWS.values()]):.4f}, HAR {np.mean([v['har'] for v in C_ROWS.values()]):.4f}")
J["control"] = C_ROWS

# ---------------------------------------------------------------------------------------------------------- D
section("D. How the control cells overfit (training_log.csv; epochs are 1-based)")
TERMS = ["val_loss", "val_crps_h1", "val_nll_h1", "val_dir_loss", "val_point_loss"]
argmins = {t: [] for t in TERMS}
ratios = []
for f in sorted(ctl, key=int):
    d = glob.glob(str(WT / "runs/scenarios/nt107_nt395_s2" / ctl[f]["run"]))[0]
    tl = pd.read_csv(Path(d) / "training_log.csv")
    ep = tl["epoch"].to_numpy() + 1
    served = int(ctl[f]["weights_epoch"])
    row = {}
    for t in TERMS:
        k = int(ep[int(np.nanargmin(tl[t].to_numpy()))])
        argmins[t].append(k)
        row[t] = k
    i_s, i_e = served - 1, len(tl) - 1
    ratios.append({
        "fold": int(f),
        "val_crps_h1_served_over_e1": float(tl["val_crps_h1"].iloc[i_s] / tl["val_crps_h1"].iloc[0]),
        "val_crps_h1_stop_over_served": float(tl["val_crps_h1"].iloc[i_e] / tl["val_crps_h1"].iloc[i_s]),
        "train_crps_h1_stop_over_e1": float(tl["crps_h1"].iloc[i_e] / tl["crps_h1"].iloc[0]),
        "train_dir_e1": float(tl["dir_loss"].iloc[0]), "train_dir_stop": float(tl["dir_loss"].iloc[i_e]),
        "val_dir_e1": float(tl["val_dir_loss"].iloc[0]), "val_dir_stop": float(tl["val_dir_loss"].iloc[i_e]),
    })
    say(f"  f{int(f):>3} served {served}: lowest epoch " + ", ".join(f"{t} {row[t]}" for t in TERMS))
for t in TERMS:
    say(f"  {t:15} lowest at epoch {sorted(argmins[t])}")
rr = pd.DataFrame(ratios)
say(f"  val_crps_h1 at the served epoch / at epoch 1: {rr.val_crps_h1_served_over_e1.min():.3f} .. "
    f"{rr.val_crps_h1_served_over_e1.max():.3f}; at the stop / at the served epoch: "
    f"{rr.val_crps_h1_stop_over_served.min():.3f} .. {rr.val_crps_h1_stop_over_served.max():.3f}")
say(f"  training crps_h1 at the stop / at epoch 1: {rr.train_crps_h1_stop_over_e1.min():.3f} .. "
    f"{rr.train_crps_h1_stop_over_e1.max():.3f}")
say(f"  direction BCE (sum of 3 horizons; chance 3 ln 2 = {3 * math.log(2):.3f}): training {rr.train_dir_e1.min():.3f}.."
    f"{rr.train_dir_e1.max():.3f} -> {rr.train_dir_stop.min():.3f}..{rr.train_dir_stop.max():.3f}; validation "
    f"{rr.val_dir_e1.min():.3f}..{rr.val_dir_e1.max():.3f} -> {rr.val_dir_stop.min():.3f}..{rr.val_dir_stop.max():.3f}")
J["overfit"] = {"argmin_epochs": argmins, "ratios": ratios}

# ---------------------------------------------------------------------------------------------------------- E
section("E. Parameters (trainable): the default network and the `compact` arm")
L, C_IND = 60, 82          # LOOKBACK; indicator channels of the OHLCV 14-family default (NT-105's record)
default_rec = 316751       # NT-105: gru_attention at L 60 (ATTENTION_MODE time, HEAD_POOL flatten), before D-073
ctx = 7 * 3                # D-073's VARIANCE_CONTEXT: a bias-free Dense(1) on 7 features per horizon
time_block = 513 * L + 384 + 2 * L   # MultiHeadAttention(4 heads, key_dim 32) over 60 features + its LayerNorm(60)
flatten_dense = 512 * L + 32         # Flatten([L, 16]) -> Dense(32)
mean_dense = 16 * 32 + 32            # GlobalAveragePooling1D -> Dense(32)
compact = default_rec - time_block - (flatten_dense - mean_dense)
# NT-105 recorded 255,876 for ATTENTION_MODE channels + HEAD_POOL mean; 'channels' adds _channel_attention_gate:
# Dense(8) on 2 stats (24), MultiHeadAttention(2 heads, key_dim 8) on 8 (3 x 144 + 136 = 568), LayerNorm(8) (16),
# Dense(1) on 8 (9)
gate = 24 + (3 * (8 * 16 + 16) + (16 * 8 + 8)) + 16 + 9
assert compact + gate == 255876, (compact, gate)
say(f"  default (NT-105's count, before D-073): {default_rec}; D-073 adds {ctx} (VARIANCE_CONTEXT) -> {default_rec + ctx}")
say(f"  ATTENTION_MODE none removes the time block: {time_block} (513 L + 384, plus LayerNorm 2 L)")
say(f"  HEAD_POOL mean replaces Flatten -> Dense(32) ({flatten_dense}) by mean -> Dense(32) ({mean_dense}): "
    f"-{flatten_dense - mean_dense}")
say(f"  compact: {compact + ctx} = {100 * (1 - (compact + ctx) / (default_rec + ctx)):.1f}% fewer. Check: these formulas "
    f"plus the channel gate ({gate}) give NT-105's channels/mean record 255,876 exactly")
gru = 2 * 3 * (64 * C_IND + 64 * 64 + 2 * 64)
mha128 = 3 * (128 * 256 + 256) + (256 * 128 + 128)
say(f"  for scale (kept by every arm): the Bi-GRU(64) over {C_IND} channels {gru}; MultiHeadAttention(8 heads, key_dim "
    f"32) across the 60 time steps on the GRU's 128 outputs {mha128}; the three Conv1D(16) on 128 units "
    f"{128 * 16 * (3 + 7 + 15) + 48}")
say("  (the removed 'time' block is the other attention: across the 128 GRU units, with the 60 time positions as "
    "features)")
reg = 30752 + 3 * (48 * 16 + 16)
say(f"  REG_MOMENTUM_L2 reaches the shared Dense(32) and the three Dense(16) towers: {reg} weights")
J["params"] = {"reg_momentum_l2_reach": reg}
say(f"  parameters per effective h1 target: control {(default_rec + ctx) / NEFF['control']:.0f}, train60 "
    f"{(default_rec + ctx) / NEFF['train60']:.0f}, train90 {(default_rec + ctx) / NEFF['train90']:.0f}, compact "
    f"{(compact + ctx) / NEFF['compact']:.0f}")
J["params"].update({"default": default_rec + ctx, "compact": compact + ctx, "time_block": time_block,
                    "flatten_minus_mean": flatten_dense - mean_dense})
# the largest whole multiple of the 30-day block that fold -8 (the oldest of 5 stored control folds that fit) holds
room = (FOLD_OF[-8] - (T0 + timedelta(minutes=VC_DAY))).total_seconds() / 60.0
say(f"  fold -8 can hold a training block of at most {(room + TRAIN) / 1440:.1f} days ({(room + TRAIN) / TRAIN:.2f}x); "
    f"the largest whole multiple is {int((room + TRAIN) // TRAIN)}x")

# ---------------------------------------------------------------------------------------------------------- F
section("F. WEIGHT_DECAY under adamw (keras/optimizers/optimizer_experimental/adamw.py: w -= w * wd * lr each step)")
lr, wd = 1e-3, 0.004
for steps, what in ((2 * STEPS["control"], "control's served steps (epoch 2)"), (14 * STEPS["control"], "14 epochs")):
    say(f"  lr {lr:g} x wd {wd:g} = {lr * wd:.1e} per step; over {steps} steps ({what}) the weights shrink by "
        f"{1 - (1 - lr * wd) ** steps:.2e}")
need = -math.log(0.9) / (2 * STEPS["control"] * lr)
say(f"  a 10% shrink over control's served steps needs wd = {need:.2f}, {need / wd:.0f} x the default")
J["weight_decay"] = {"per_step": lr * wd, "shrink_served": 1 - (1 - lr * wd) ** (2 * STEPS["control"]),
                     "wd_for_10pct": need}

# ---------------------------------------------------------------------------------------------------------- G
section("G. Cost model (slow regime, NT-415; GPU time of one cell = its launch wall)")


def cell_costs(tsv, scen):
    """Per done cell: its launch wall (the driver's), the median of its metrics.jsonl epoch_seconds over epochs >= 1
    (epoch 0 holds the graph build), and its overhead = launch wall - the sum of all its epochs' seconds."""
    rows = list(csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t"))
    out = []
    for r in rows:
        if r.get("status") != "done":
            continue
        d = glob.glob(str(WT / "runs/scenarios" / scen / r["cell_dir"]))
        if not d:
            continue
        ms = [json.loads(x) for x in open(Path(d[0]) / "metrics.jsonl", encoding="utf-8")]
        ep = [float(m["epoch_seconds"]) for m in ms if "epoch_seconds" in m]
        med = float(np.median(ep[1:]))
        # overhead = launch wall - epochs x the cell's median epoch: process start, data, preflight, calibration pass,
        # scoring, and epoch 0's graph build (NT-408's spec_inputs D defines it the same way)
        out.append({"wall": float(r["wall_s"]), "epoch": med, "epochs": len(ep),
                    "overhead": float(r["wall_s"]) - len(ep) * med})
    return out


c408 = cell_costs(WT / "runs/experiments/nt408_arm_lr_s2/cells_wall.tsv", "nt408_arm_lr_s2")
c107 = cell_costs(WT / "runs/experiments/nt107_nt395_s2/cells_wall.tsv", "nt107_nt395_s2")
for name, cc in (("nt408_arm_lr_s2", c408), ("nt107_nt395_s2", c107)):
    e = np.array([c["epoch"] for c in cc])
    o = np.array([c["overhead"] for c in cc])
    w = np.array([c["wall"] for c in cc])
    say(f"  {name} ({len(cc)} cells, slow regime): epoch {np.median(e):.1f} s [{e.min():.1f}, {e.max():.1f}], overhead "
        f"(launch wall - epochs x epoch) {np.median(o):.0f} s [{o.min():.0f}, {o.max():.0f}], launch wall "
        f"{np.median(w):.0f} s [{w.min():.0f}, {w.max():.0f}]")
NT415 = json.load(open(WT / "runs/experiments/nt415_epoch_time/summary.json", encoding="utf-8"))
steady = [r["steady_ms_per_step"]["median"] / 1000 for r in NT415["runs"].values()]
vals = [r["val_s"]["median"] for r in NT415["runs"].values()]
VAL_S = float(np.median(vals))
say(f"  NT-415 (6 runs, quiet CPU): training step {min(steady):.3f}-{max(steady):.3f} s, validation pass "
    f"{min(vals):.2f}-{max(vals):.2f} s per epoch (median {VAL_S:.2f})")
allc = c408 + c107
EPOCH30 = float(np.percentile([c["epoch"] for c in allc], 75))      # planning: the upper quartile of the 41 cells
OVH30 = float(np.percentile([c["overhead"] for c in allc], 75))
STEP_S = (EPOCH30 - VAL_S) / STEPS["control"]
J["cost_inputs"] = {"epoch30_p75": EPOCH30, "overhead30_p75": OVH30, "val_s": VAL_S,
                    "epoch30_median": float(np.median([c["epoch"] for c in allc])),
                    "overhead30_median": float(np.median([c["overhead"] for c in allc]))}


def epoch_s(steps):
    return STEP_S * steps + VAL_S


def overhead_s(steps):
    # the calibration pass reads 15% of an epoch (CALIB_WARMUP_FRACTION + CALIB_SAMPLE_FRACTION), the skip's logistic
    # fit and the windowing scale with the block: a planning margin of 0.5 s per extra step (an estimate, not measured)
    return OVH30 + 0.5 * (steps - STEPS["control"])


say(f"  planning (upper quartiles of the 41 cells): epoch {EPOCH30:.1f} s at 43 steps = {STEP_S:.3f} s per training step "
    f"+ {VAL_S:.2f} s validation; overhead {OVH30:.0f} s at 43 steps + 0.5 s per extra step (estimate)")
SERVED = {"control": (2, 2, 3), "train60": (1, 2, 3), "train90": (1, 2, 3), "compact": (2, 3, 4)}
WALL = {}
say("  arm | steps | epoch s | served epochs low/central/high | cell wall min (low / central / high / 14 epochs)")
for arm in ("control", "train60", "train90", "compact"):
    s = STEPS[arm]
    w = [(overhead_s(s) + min(14, e + 6) * epoch_s(s)) / 60 for e in SERVED[arm]] + \
        [(overhead_s(s) + 14 * epoch_s(s)) / 60]
    WALL[arm] = w
    say(f"  {arm:8} | {s:3} | {epoch_s(s):5.1f} | {SERVED[arm]} | " + " / ".join(f"{x:.1f}" for x in w))
CORE = {"train90": [-8, -4, -2, -6, -5, -7, -3], "compact": [-8, -4, -2, -6, -5, -7, -3, -9, -10],
        "control": [-7, -3]}
TAIL = {"train60": [-8, -4, -2, -6, -5, -9, -7, -3]}
J["cost"] = {"step_s": STEP_S, "val_s": VAL_S, "overhead_30": OVH30, "walls_min": WALL, "core": CORE, "tail": TAIL}
for label, plan in (("core", CORE), ("tail (train60, 8 folds)", TAIL), ("tail, 5 folds", {"train60": [0] * 5})):
    for k, name in ((1, "central"), (3, "14 epochs")):
        tot = sum(len(f) * WALL[a][k] for a, f in plan.items())
        say(f"  {label:24} {name:9}: {tot:6.1f} cell-minutes; occupancy at a 2-slot gain of 1.00 / 1.33: "
            f"{tot:6.1f} / {tot / 1.33:6.1f} min")
tot_c = sum(len(f) * WALL[a][1] for a, f in CORE.items())
tot_t = sum(len(f) * WALL[a][1] for a, f in TAIL.items())
say(f"  core + tail, central: {tot_c + tot_t:.1f} cell-minutes; occupancy {tot_c + tot_t:.1f} (gain 1.00) / "
    f"{(tot_c + tot_t) / 1.33:.1f} (gain 1.33) min, against the 180-minute cap")
say("  NT-035 (2026-09-29, the pre-D-047 network, batch 256): two processes gave 1.33x the steps per second of one;")
say("  never measured for today's network on this layout")

# ---------------------------------------------------------------------------------------------------------- H
section("H. Noise, and the pass rule simulated")
P = json.load(open(WT / "runs/experiments/nt107_nt395_s2/power_inputs.json", encoding="utf-8"))
say("  inputs (crpss = h1 CRPSS, dir = mean AUC h0-h2):")
say("    within-fold seed sd, today's network (funnel set B, 3 seeds x 5 folds; nt107_nt395_s2 power_inputs): "
    "crpss 0.0054, dir 0.0041")
say("    window_sigma - control, 7 fold differences (nt107_nt395_s2): sd crpss 0.0082, dir 0.0089")
say("    nt408 LR cells - 1e-3, 5 fold differences: sd crpss 0.0050 / 0.0092 (control 5e-4 / 2.5e-4), "
    "0.0031 / 0.0012 (window_sigma)")
say("    fast path, 3 runs of one cell at served epoch 2 (nt312_determinism): crpss sd 0.0008")
floor_c, floor_d = math.sqrt(2) * 0.0054, math.sqrt(2) * 0.0041
say(f"  an arm whose trajectory shares nothing with control's (other data or other weights): sd of a fold difference "
    f">= sqrt(2) x seed sd = {floor_c:.4f} (crpss), {floor_d:.4f} (dir)")
SDS_C = (round(floor_c, 4), 0.0090, 0.0115)
SDS_D = (round(floor_d, 4), 0.0089)
EFFECT, GUARD = 0.010, -0.005
rng = np.random.default_rng(417)
NDRAW = 40000
TQ = {n: None for n in range(2, 20)}


def tq(n):
    # 97.5% quantile of Student's t with n - 1 degrees of freedom (scipy-free: a table for the n used here)
    table = {4: 3.1824, 5: 2.7764, 6: 2.5706, 7: 2.4469, 8: 2.3646, 9: 2.3060}
    return table[n]


def one_arm(delta, sd_c, sd_d, n, draws=NDRAW):
    d = delta + sd_c * rng.standard_normal((draws, n))
    g = sd_d * rng.standard_normal((draws, n))
    m, s = d.mean(1), d.std(1, ddof=1)
    lo, hi = m - tq(n) * s / math.sqrt(n), m + tq(n) * s / math.sqrt(n)
    gm, gs = g.mean(1), g.std(1, ddof=1)
    g_hi = gm + tq(n) * gs / math.sqrt(n)
    guard_ok = g_hi >= GUARD
    passed = (m >= EFFECT) & (lo > 0) & guard_ok
    reversed_ = hi < 0
    return float(passed.mean()), float(reversed_.mean()), float(1 - guard_ok.mean())


say(f"  the rule: pass = mean >= +{EFFECT} and 95% t lower bound > 0, and the dir guard holds (its upper bound not "
    f"below {GUARD}); reversed = upper bound < 0")
H = {}
for sd_c in SDS_C:
    for n in (5, 7, 9):
        row = []
        for delta in (-0.010, 0.0, 0.005, 0.010, 0.015, 0.020, 0.025):
            p, r, gf = one_arm(delta, sd_c, SDS_D[0], n)
            row.append((delta, p, r))
            H[f"sd{sd_c}_n{n}_d{delta:+.3f}"] = {"pass": p, "reversed": r}
        say(f"  sd {sd_c:.4f}, {n} folds: " + "; ".join(f"true {dl:+.3f}: pass {p:.2f}" + (f", rev {r:.2f}" if dl <= 0 else "")
                                                       for dl, p, r in row))
for sd_d in SDS_D:
    for n in (5, 7, 9):
        _, _, gf = one_arm(0.02, 0.0076, sd_d, n)
        H[f"guard_sd{sd_d}_n{n}"] = gf
        hits = []
        for harm in (-0.005, -0.010, -0.015):
            g = harm + sd_d * rng.standard_normal((NDRAW, n))
            g_hi = g.mean(1) + tq(n) * g.std(1, ddof=1) / math.sqrt(n)
            hits.append(float((g_hi < GUARD).mean()))
            H[f"guard_sd{sd_d}_n{n}_harm{harm:+.3f}"] = hits[-1]
        say(f"  dir guard, dir sd {sd_d:.4f}, {n} folds: fails falsely (true dir effect 0) {gf:.3f}; fails at a true "
            f"dir effect of -0.005 / -0.010 / -0.015: {hits[0]:.2f} / {hits[1]:.2f} / {hits[2]:.2f}")

# three arms together: crpss(arm, f) = mu_f + delta_arm + e(arm, f); control's e shared on a fold. Each fold
# difference has sd sd_c; two arms' differences on one fold correlate 0.5.
FOLDS9 = [-10, -9, -8, -7, -6, -5, -4, -3, -2]
ARMF = {"train90": CORE["train90"], "compact": CORE["compact"], "train60": TAIL["train60"]}


def family(sd_c, deltas, tail_folds, draws=NDRAW):
    cell = sd_c / math.sqrt(2)
    e_ctl = cell * rng.standard_normal((draws, len(FOLDS9)))
    idx = {f: i for i, f in enumerate(FOLDS9)}
    any_pass = np.zeros(draws, bool)
    per = {}
    for arm, flist in ARMF.items():
        fl = flist if arm != "train60" else flist[:tail_folds]
        cols = [idx[f] for f in fl]
        e_arm = cell * rng.standard_normal((draws, len(fl)))
        d = deltas[arm] + e_arm - e_ctl[:, cols]
        n = len(fl)
        m, s = d.mean(1), d.std(1, ddof=1)
        lo = m - tq(n) * s / math.sqrt(n)
        g = SDS_D[0] * rng.standard_normal((draws, n))
        g_hi = g.mean(1) + tq(n) * g.std(1, ddof=1) / math.sqrt(n)
        p = (m >= EFFECT) & (lo > 0) & (g_hi >= GUARD)
        per[arm] = float(p.mean())
        any_pass |= p
    return float(any_pass.mean()), per


for sd_c in SDS_C:
    for tail in (8, 5):
        fw, per = family(sd_c, {"train90": 0.0, "compact": 0.0, "train60": 0.0}, tail)
        say(f"  all three arms null, sd {sd_c:.4f}, train60 on {tail} folds: P(at least one false pass) {fw:.3f} "
            f"(per arm {', '.join(f'{k} {v:.3f}' for k, v in per.items())})")
        H[f"family_null_sd{sd_c}_tail{tail}"] = fw
J["sim"] = H

# ---------------------------------------------------------------------------------------------------------- I
section("I. The CRPSS yardstick: const_var is fitted on the TRAINING block (evaluation/baselines.py), so a longer "
        "block moves the denominator")
from scipy.special import erf  # noqa: E402  (scipy only; no TensorFlow)

csv_path = Path(DS["path"])
df = pd.read_csv(csv_path)
tcol = next(c for c in df.columns if c.lower() in ("timestamp", "datetime", "date", "time"))
close = df[next(c for c in df.columns if c.lower() == "close")].to_numpy(dtype=np.float32).astype(np.float64)
assert len(close) == N_BARS
H1 = 15
# y_h1 at decision bar d (= anchor - 1): close[d + 15] - close[d] (data/windowing.py, float32 targets)
D_FIRST = LOOKBACK - 1


def y_h1(lo, hi):
    d = np.arange(lo, hi) + D_FIRST
    return (close[d + H1].astype(np.float32) - close[d].astype(np.float32)).astype(np.float64)


def gauss_crps(y, mu, sigma):
    z = (y - mu) / sigma
    cdf = 0.5 * (1 + erf(z / math.sqrt(2)))
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    return sigma * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))


say("  fold | stored const_var CRPS h1 (control) | recomputed 30-day | 60-day | 90-day | control's crpss against the "
    "30 / 60 / 90-day yardstick")
I_ROWS = {}
for f in (-10, -9, -8, -7, -6, -5, -4, -3, -2):
    b = blocks(FOLD_OF[f], TRAIN)
    yo = y_h1(*b["test"])
    row = {}
    for arm in ("control", "train60", "train90"):
        s2 = FOLD_OF[f] - timedelta(minutes=SHIFT[arm])
        bt = blocks(s2, ARMS[arm])
        if arm != "control" and f not in fits[arm]:
            row[arm] = None
            continue
        yt = y_h1(*bt["train"])
        row[arm] = float(np.mean(gauss_crps(yo, yt.mean(), yt.std())))
    stored = None
    mc = None
    if str(f) in ctl:
        d = glob.glob(str(WT / "runs/scenarios/nt107_nt395_s2" / ctl[str(f)]["run"]))[0]
        ev = json.load(open(Path(d) / "eval_report_dev.json", encoding="utf-8"))
        stored = ev["baselines"]["const_var"]["horizons"]["h1"]["variance"]["crps"]
        mc = ev["model"]["horizons"]["h1"]["variance"]["crps"]
    I_ROWS[f] = {"stored_30": stored, "model_crps_ctl": mc, **{f"cv_{a}": v for a, v in row.items()}}
    cs = ("" if mc is None else " / ".join("n/a" if row[a] is None else f"{1 - mc / row[a]:+.4f}"
                                          for a in ("control", "train60", "train90")))
    say(f"  {f:>4} | {stored if stored is None else round(stored, 4)} | {row['control']:.4f} | "
        f"{'n/a' if row['train60'] is None else round(row['train60'], 4)} | "
        f"{'n/a' if row['train90'] is None else round(row['train90'], 4)} | {cs}")
chk = [abs(r["stored_30"] - r["cv_control"]) / r["stored_30"] for r in I_ROWS.values() if r["stored_30"] is not None]
say(f"  recomputed 30-day const_var CRPS against the stored one: largest relative difference {max(chk):.1e}")
shift90 = [1 - r["model_crps_ctl"] / r["cv_train90"] - (1 - r["model_crps_ctl"] / r["cv_control"])
           for r in I_ROWS.values() if r["model_crps_ctl"] is not None and r["cv_train90"] is not None]
shift60 = [1 - r["model_crps_ctl"] / r["cv_train60"] - (1 - r["model_crps_ctl"] / r["cv_control"])
           for r in I_ROWS.values() if r["model_crps_ctl"] is not None and r["cv_train60"] is not None]
worse60 = [f for f, r in I_ROWS.items() if r["cv_train60"] is not None and r["cv_train60"] > r["cv_control"]]
worse90 = [f for f, r in I_ROWS.items() if r["cv_train90"] is not None and r["cv_train90"] > r["cv_control"]]
n60f = sum(r["cv_train60"] is not None for r in I_ROWS.values())
n90f = sum(r["cv_train90"] is not None for r in I_ROWS.values())
say(f"  the longer block's const_var scores worse on the OOS block than the 30-day one: 60-day on {len(worse60)} of "
    f"{n60f} folds {worse60}, 90-day on {len(worse90)} of {n90f} {worse90}")
J["yardstick_worse"] = {"train60": worse60, "train90": worse90}
say(f"  the same model's h1 CRPSS moves, by the yardstick alone, by {min(shift60):+.4f} .. {max(shift60):+.4f} (60-day) "
    f"and {min(shift90):+.4f} .. {max(shift90):+.4f} (90-day); mean {np.mean(shift60):+.4f} / {np.mean(shift90):+.4f}")
say("  so every arm is scored against control's 30-day const_var of the same fold (crpss_c below); for control and "
    "compact it equals the stored h1/variance/crpss")
J["yardstick"] = {str(k): v for k, v in I_ROWS.items()}
J["yardstick_shift"] = {"train60": shift60, "train90": shift90}

OUT_TXT.write_text("# nt417_overfit_s2 SPEC inputs (stored light files; CPU, no TensorFlow)\n" + "\n".join(LINES) + "\n",
                   encoding="utf-8")
OUT_JSON.write_text(json.dumps(J, indent=1, default=str), encoding="utf-8")
print("\n".join(LINES))
