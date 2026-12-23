"""NT-481 point 1 (and the count for point 6): masked validation epochs in the stored runs.

Read-only over a run store (default: the main checkout's ``runs/``); no TensorFlow. For every run directory with
``metrics.jsonl`` (else ``training_log.csv``) it finds the epochs whose validation pass masked anything: a
``val_masked_*`` counter above 0 or non-finite (``null`` in the jsonl, ``nan`` in the csv), or a ``val_*nonfinite*``
key that fired. It reads the served epoch from ``status.json`` (``weights_epoch``, 1-based) and asks:

* how many runs have such an epoch, and in how many the served epoch is one;
* which epoch the NT-481 rule would serve: early stopping on ``val_loss`` where a masked epoch counts as "no
  improvement" and cannot become the best, falling back to the plain minimum when no epoch is eligible. It is
  simulated on the stored history, with the stored rule replayed first as a check against ``weights_epoch``. A
  run that stopped early and would have trained on under the new rule is reported as undetermined.

For point 6 it counts the runs whose configured ``LAMBDA_DIR`` (and the other calibrated weights) is 0 while the
weight the run trained with (``lambda_<name>`` in the epoch rows) is not: the runs that depended on the
calibration pass lifting a configured 0 to ``CALIB_LAMBDA_MIN``.

Usage: python measure_masked_epochs.py [--runs DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
from pathlib import Path

import yaml

MAIN_RUNS = Path("D:/Разобрать/nt/neural_trade/runs")
#: the calibrated loss weights (training/lambda_calibration.py, preflight._CALIBRATED) and their epoch-row key
CALIBRATED = {"LAMBDA_SHORT": "lambda_short", "LAMBDA_POINT": "lambda_point", "LAMBDA_LONG": "lambda_long",
              "LAMBDA_EXTENDED_TREND": "lambda_extended_trend", "LAMBDA_DIR": "lambda_dir",
              "LAMBDA_VAR": "lambda_var", "LAMBDA_VOL": "lambda_vol", "LAMBDA_CRPS": "lambda_crps",
              "LAMBDA_SOFT_ECE": "lambda_soft_ece"}


def _num(v):
    """A float, NaN for a non-finite or null value, None for a value that is not a number (absent, 'NA')."""
    if v is None:
        return float("nan")
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s in ("", "NA"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _is_mask_key(k: str) -> bool:
    return k.startswith("val_masked_") or (k.startswith("val_") and "nonfinite" in k)


def read_epochs(run_dir: Path):
    """The epoch rows, one per epoch index (the last row wins), and the file they came from."""
    src, rows = None, []
    jl = run_dir / "metrics.jsonl"
    if jl.exists():
        src = "metrics.jsonl"
        for line in jl.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict) and "epoch" in r:
                rows.append(r)
    if not rows and (run_dir / "training_log.csv").exists():
        src = "training_log.csv"
        with open(run_dir / "training_log.csv", newline="", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                if r.get("epoch") not in (None, ""):
                    rows.append(r)
    by_epoch, irregular = {}, False
    for r in rows:
        try:
            e = int(float(r["epoch"]))
        except (TypeError, ValueError):
            continue
        if e in by_epoch:
            irregular = True
        by_epoch[e] = r
    epochs = sorted(by_epoch)
    if epochs != list(range(len(epochs))):
        irregular = True
    return src, [by_epoch[e] for e in epochs], irregular


def fired_keys(row) -> dict:
    """The validation mask keys that fired in one epoch row: key -> value ('null' for a non-finite value)."""
    out = {}
    for k, v in row.items():
        if not _is_mask_key(k):
            continue
        x = _num(v)
        if x is None:
            continue
        if not math.isfinite(x):
            out[k] = "null"
        elif x > 0:
            out[k] = x
    return out


def simulate(val, eligible, patience, *, has_stopper):
    """Keras 2.10 EarlyStopping(restore_best_weights=True, mode min, min_delta 0) on ``val`` where only the
    ``eligible`` epochs may improve; returns (served epoch 0-based or None, stop epoch 0-based or None, fallback).

    Without a stopper the last epoch is served. With one: the best eligible epoch; when none is eligible, the
    plain minimum of the finite values (the NT-481 fallback), flagged."""
    n = len(val)
    if n == 0:
        return None, None, False
    if not has_stopper:
        return n - 1, None, False
    best, best_epoch, wait, stop = math.inf, None, 0, None
    for e in range(n):
        cur = val[e] if (eligible[e] and val[e] is not None and math.isfinite(val[e])) else float("nan")
        wait += 1
        if cur < best:   # NaN never improves
            best, best_epoch, wait = cur, e, 0
        if wait >= patience and e > 0:
            stop = e
            break
    if best_epoch is None:
        finite = [(v, i) for i, v in enumerate(val[:(stop + 1) if stop is not None else n])
                  if v is not None and math.isfinite(v)]
        return (min(finite)[1] if finite else 0), stop, True
    return best_epoch, stop, False


def load_yaml(path: Path):
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8", errors="replace")) or {}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(MAIN_RUNS))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()
    root = Path(args.runs)
    out = Path(args.out)

    run_dirs = sorted({p.parent for name in ("metrics.jsonl", "training_log.csv") for p in root.rglob(name)})
    tally = collections.Counter()
    key_runs, key_epochs = collections.Counter(), collections.Counter()
    masked_runs, all_masked, lift_rows = [], [], []
    check = collections.Counter()
    zero_seen, zero_cfg = collections.Counter(), collections.Counter()

    for d in run_dirs:
        rel = d.relative_to(root).as_posix()
        src, rows, irregular = read_epochs(d)
        tally["run directories with an epoch log"] += 1
        if not rows:
            tally["  with no epoch row"] += 1
            continue
        cfg = load_yaml(d / "config.yaml") if (d / "config.yaml").exists() else {}
        status = json.loads((d / "status.json").read_text(encoding="utf-8")) if (d / "status.json").exists() else {}
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
        engine_run = ((meta.get("engine") or {}).get("run") or {}) if isinstance(meta, dict) else {}

        # ---- point 6: a configured 0 that trained as non-zero
        first = rows[0]
        for name, key in CALIBRATED.items():
            if name not in cfg or key not in first:
                continue
            want, got = _num(cfg.get(name)), _num(first.get(key))
            zero_seen[name] += 1
            if want == 0.0:
                zero_cfg[name] += 1
            if want == 0.0 and got is not None and math.isfinite(got) and got != 0.0:
                lift_rows.append((name, rel, got, engine_run.get("calibrate")))

        has_mask_keys = any(_is_mask_key(k) for k in first)
        if not has_mask_keys:
            tally["  with no validation mask counter logged (older runs)"] += 1
            continue
        tally["  with validation mask counters logged"] += 1
        fired = [fired_keys(r) for r in rows]
        val = [_num(r.get("val_loss")) for r in rows]
        if any(fired):
            for f in fired:
                for k in f:
                    key_epochs[k] += 1
            for k in {k for f in fired for k in f}:
                key_runs[k] += 1
        callbacks = cfg.get("CALLBACKS")
        has_stopper = bool(callbacks) and "early_stopping" in callbacks
        select = cfg.get("EPOCH_SELECT_METRIC") or "val_loss"
        patience = int(cfg.get("EARLY") or 0) or None
        served = status.get("weights_epoch")
        served0 = int(served) - 1 if isinstance(served, (int, float)) else None

        # replay the stored rule (every epoch eligible) against the recorded served epoch
        if served0 is not None and select == "val_loss" and patience and callbacks is not None:
            old, _, _ = simulate(val, [True] * len(val), patience, has_stopper=has_stopper)
            check["replay agrees with weights_epoch" if old == served0 else "replay differs from weights_epoch"] += 1

        if not any(fired):
            continue
        tally["  with a masked validation epoch"] += 1
        masked_epochs = [i for i, f in enumerate(fired) if f]
        if len(masked_epochs) == len(rows):
            all_masked.append(rel)
        entry = {"run": rel, "source": src, "epochs": len(rows), "masked_epochs_1based": [i + 1 for i in masked_epochs],
                 "fired": {str(i + 1): fired[i] for i in masked_epochs},
                 "val_loss": val, "served_epoch_1based": served, "weights_source": status.get("weights_source"),
                 "callbacks_has_early_stopping": has_stopper if callbacks is not None else None,
                 "epoch_select_metric": select, "patience": patience, "irregular_epochs": irregular,
                 "done": status.get("done"), "epochs_cap": cfg.get("EPOCHS")}
        if served0 is not None:
            entry["served_is_masked"] = bool(0 <= served0 < len(fired) and fired[served0])
            tally["    served epoch recorded"] += 1
            if entry["served_is_masked"]:
                tally["    served epoch is a masked one"] += 1
        else:
            tally["    served epoch not recorded"] += 1
        if select == "val_loss" and patience and callbacks is not None:
            new, stop, fallback = simulate(val, [not f for f in fired], patience, has_stopper=has_stopper)
            old, old_stop, _ = simulate(val, [True] * len(val), patience, has_stopper=has_stopper)
            ran_to_cap = len(rows) >= int(cfg.get("EPOCHS") or 0)
            stopped_early = old_stop is not None
            determined = (stop is not None) or (not stopped_early) or ran_to_cap
            entry.update(new_rule_served_1based=None if new is None else new + 1,
                         new_rule_stop_1based=None if stop is None else stop + 1,
                         new_rule_fallback_to_minimum=fallback, new_rule_determined=determined,
                         old_rule_replay_1based=None if old is None else old + 1)
        masked_runs.append(entry)

    out.mkdir(parents=True, exist_ok=True)
    (out / "masked_epochs.json").write_text(json.dumps({"runs": masked_runs, "all_masked": all_masked,
                                                        "lift": lift_rows}, indent=1), encoding="utf-8")
    lines = [f"NT-481 measurement over {root} (read only; no TensorFlow)", ""]
    for k, v in tally.items():
        lines.append(f"{k}: {v}")
    lines.append("")
    lines.append("Replay of the stored rule (val_loss, the run's EARLY and CALLBACKS) against status.json weights_epoch:")
    for k, v in sorted(check.items()):
        lines.append(f"  {k}: {v}")
    lines.append("")
    lines.append("Validation mask keys that fired: runs / epochs")
    for k, v in key_runs.most_common():
        lines.append(f"  {k}: {v} runs / {key_epochs[k]} epochs")
    lines.append("")
    lines.append(f"Runs whose every epoch is masked: {len(all_masked)}")
    for r in all_masked:
        lines.append(f"  {r}")
    lines.append("")
    lines.append("Runs with a masked validation epoch (served = status.json weights_epoch; new = the NT-481 rule):")
    for e in masked_runs:
        lines.append(f"- {e['run']}")
        lines.append(f"    epochs {e['epochs']} (cap {e['epochs_cap']}), masked {e['masked_epochs_1based']}, "
                     f"select {e['epoch_select_metric']}, early_stopping {e['callbacks_has_early_stopping']}, "
                     f"patience {e['patience']}, done {e['done']}")
        lines.append(f"    served {e['served_epoch_1based']} ({e['weights_source']}); served masked: "
                     f"{e.get('served_is_masked')}; replayed old {e.get('old_rule_replay_1based')}; "
                     f"new {e.get('new_rule_served_1based')} (stop {e.get('new_rule_stop_1based')}, fallback "
                     f"{e.get('new_rule_fallback_to_minimum')}, determined {e.get('new_rule_determined')})")
        vl = ", ".join("null" if (v is None or not math.isfinite(v)) else f"{v:.5g}" for v in e["val_loss"])
        lines.append(f"    val_loss [{vl}]")
        for ep, f in e["fired"].items():
            shown = ", ".join(f"{k[len('val_'):]}={v}" for k, v in sorted(f.items()))
            lines.append(f"    epoch {ep}: {shown}")
    lines.append("")
    lines.append("Point 6: runs whose configured weight is 0 but trained non-zero (the calibration lift):")
    per_name = collections.Counter(n for n, *_ in lift_rows)
    lines.append("  weight: runs with the weight in config.yaml and the epoch rows / configured 0 / trained non-zero")
    for n in CALIBRATED:
        lines.append(f"  {n}: {zero_seen[n]} / {zero_cfg[n]} / {per_name[n]}")
    for n, rel, got, cal in lift_rows:
        lines.append(f"  {n}  {rel}  trained {got:.6g}  engine calibrate {cal}")
    (out / "masked_epochs.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
