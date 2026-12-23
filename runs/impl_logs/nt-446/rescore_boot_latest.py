"""NT-446 criterion 4: the newest stored run's ranked-metric cells (the report's "boot z": MCC, AUC, balanced accuracy,
ECE, EV, corr, PIT KS, var / err^2 Spearman) under the old rule and the new one, side by side, and the verdicts that
change.

Run 20261202T223511Z-0d2047cd-dirty-09778eb4 (the newest run with a stored eval_report_test.json, as in NT-127's
criterion 4). Its predictions are not stored; QA of NT-127 rebuilt them on the CPU from the saved weights and
calibration (D:/Разобрать/nt/nt_scratch_1223/qa127/rebuild_preds.py -> preds_latest.npz: y, last_close, the steps and
the deadband, and delta / sigma / P(up) per horizon for the model and the eight baselines). This script is numpy only
(no TensorFlow): it scores every ranked cell of the stored report with the report's own resample code
(``evaluation.report._boot_metric``) on stub frames over those predictions.

Per cell:
* stored z: the run's own report (GPU predictions; the moving-block bootstrap of 80 bars, 500 resamples);
* old rule: the same bootstrap on the rebuilt predictions (``block_bootstrap_counts(n, block=bootstrap_block(steps))``,
  seed 0, as ``evaluate`` drew it before NT-446) and ``_boot_margin``;
* new rule: the delete-a-chunk jackknife over NT-127's chunks (``time_chunks``, ``chunk_jackknife_weights``) and
  ``_jackknife_margin`` (a t on chunks - 1 df, given as the normal z with the same p-value); no z for the metrics the
  report leaves untested (``JACKKNIFE_UNTESTED``: ECE), whose raw jackknife z is kept as ``z_jackknife_raw``.
A verdict is "noise" at |z| < 1.96, else "better" / "worse"; a change between the old and the new rule is listed.

Also checks criterion 3 on the real saved report: rendered with this code, its markdown and its baseline caption still
name the bootstrap rule its z came from, and not the jackknife.

Run (CPU, numpy only, under a minute):
  PYTHONPATH="<worktree>/src;<worktree>/runs/impl_logs/nt-127" python rescore_boot_latest.py <preds.npz> <stored report>
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import no_tf_plugin  # noqa: F401  (blocks TensorFlow: numpy only)
import numpy as np

RANKED = {("direction", "mcc"), ("direction", "auc"), ("direction", "bal_acc"), ("direction", "ece_pos"),
          ("delta", "corr"), ("delta", "ev"), ("variance", "pit_ks"), ("variance", "corr_var_err2_spearman")}


class Stub:
    """The PredictionFrame attributes the report's resample metrics read."""

    def __init__(self, d, name, hs):
        self.horizons = tuple(hs)
        self.y = d["y"]
        self.delta = {h: d[f"{name}|{h}|delta"] for h in hs}
        self._p = {h: d[f"{name}|{h}|prob"] for h in hs}
        self._s = {h: d[f"{name}|{h}|sigma"] for h in hs}

    def prob(self, h, *a):
        return self._p[h]

    def sigma(self, h):
        return self._s[h]


def verdict(z):
    if z is None or not math.isfinite(z):
        return "not resolved"
    return "noise" if abs(z) < 1.959964 else ("better" if z > 0 else "worse")


def main(preds, stored_path):
    t0 = time.time()
    from neural_trade.evaluation.report import (BOOT_N, HIGHER_IS_BETTER, JACKKNIFE_UNTESTED, NOISE_TESTS, EvalReport,
                                                _boot_margin, _boot_metric, _jackknife_margin)
    from neural_trade.metrics.direction_labels import direction_labels_np
    from neural_trade.metrics.statistics import (block_bootstrap_counts, bootstrap_block, chunk_jackknife_weights,
                                                 time_chunks)
    from neural_trade.visualization import analytics_tables as AT

    here = Path(__file__).resolve().parent
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=here).stdout.strip()
    stored_path = Path(stored_path)
    stored = json.loads(stored_path.read_text(encoding="utf-8"))

    # criterion 3 on the real saved report: rendered with this code it keeps its own rule's name
    md = EvalReport.from_json(stored_path).to_markdown()
    cap = AT.baseline_table(stored_path).attrs["caption"]
    rule = (stored["meta"].get("noise_tests") or {}).get("boot_z")
    label_check = {"stored_rule": rule, "stored_boot_block": stored["meta"].get("boot_block"),
                   "markdown_names_stored_rule": bool(rule) and rule in md,
                   "caption_names_stored_rule": bool(rule) and rule in cap,
                   "markdown_cells_say_boot_z": "(boot z " in md, "markdown_cells_say_chunk_z": "(chunk z " in md,
                   "markdown_names_new_rule": NOISE_TESTS["boot_z"] in md,
                   "caption_names_new_rule": NOISE_TESTS["boot_z"] in cap,
                   "caption_blocks": f"({stored['meta'].get('boot_block')}-bar blocks in this report)" in cap}
    print("label check on the saved report:", label_check)

    d = np.load(preds, allow_pickle=True)
    hs = [str(h) for h in d["horizons"]]
    steps = [int(s) for s in d["steps"]]
    n = len(d["y"])
    labels = direction_labels_np(d["y"], d["last_close"], float(d["deadband"]))
    frames = {name: Stub(d, name, hs) for name in ["model"] + list(stored["baseline_margins"])}
    ones = np.ones((1, n))
    W_old = block_bootstrap_counts(n, block=bootstrap_block(steps))          # evaluate() before NT-446: seed 0
    chunk = time_chunks(n, max(steps))
    W_new = chunk_jackknife_weights(n, chunk)
    k = int(chunk.max()) + 1
    cache = {}

    def metric(name, i, group, m, W, tag):
        key = (name, i, group, m, tag)
        if key not in cache:
            cache[key] = _boot_metric(frames[name], i, group, m, labels, W)
        return cache[key]

    rows = []
    for name, per_key in stored["baseline_margins"].items():
        for key, per_h in per_key.items():
            group, m = key.split("/", 1)
            if (group, m) not in RANKED:
                continue
            for i, h in enumerate(hs):
                smg = per_h.get(h) or {}
                fm = metric("model", i, group, m, ones, "full")
                fb = metric(name, i, group, m, ones, "full")
                if fm is None or fb is None:
                    continue
                vm, vb = float(fm[0]), float(fb[0])
                margin = (vm - vb) if m in HIGHER_IS_BETTER else (vb - vm)
                old = _boot_margin(m, metric("model", i, group, m, W_old, "old"), metric(name, i, group, m, W_old, "old"),
                                   margin)
                raw = _jackknife_margin(m, metric("model", i, group, m, W_new, "new"),
                                        metric(name, i, group, m, W_new, "new"), margin)
                new = {"boot_z": None} if m in JACKKNIFE_UNTESTED else raw
                rows.append({"baseline": name, "metric": key, "h": h, "stored_margin": smg.get("margin"),
                             "margin": margin, "z_stored": smg.get("boot_z"), "z_old": old.get("boot_z"),
                             "se_old": old.get("boot_se"), "z_new": new.get("boot_z"), "se_new": raw.get("boot_se"),
                             "df_new": raw.get("boot_df"), "z_jackknife_raw": raw.get("boot_z")})

    def f(v, dd=3):
        return "-" if v is None or not math.isfinite(v) else f"{v:+.{dd}f}"

    flips = [r for r in rows if verdict(r["z_old"]) != verdict(r["z_new"])]
    flips_stored = [r for r in rows if verdict(r["z_stored"]) != verdict(r["z_new"])]
    ratio = [r["se_new"] / r["se_old"] for r in rows if r["se_old"] and r["se_new"] and math.isfinite(r["se_new"])
             and r["metric"].split("/", 1)[1] not in JACKKNIFE_UNTESTED]
    ece = [r for r in rows if r["metric"].split("/", 1)[1] in JACKKNIFE_UNTESTED and r["se_old"]
           and r["se_new"] is not None]
    out = {"git_head": head, "run": stored.get("run_id"), "n": n, "chunks": k, "boot_block_old": bootstrap_block(steps),
           "label_check": label_check, "rows": rows, "n_cells": len(rows),
           "verdict_changes_old_to_new": len(flips), "verdict_changes_stored_to_new": len(flips_stored),
           "median_se_ratio_new_over_old": float(np.median(ratio)) if ratio else None,
           "seconds": round(time.time() - t0, 1)}
    (here / "rescore_boot_latest.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = [f"# NT-446 criterion 4: run `{out['run']}`, the ranked-metric cells re-scored (code {head})", "",
         f"{n} test bars, {k} chunks of about {n // k} bars. z > 0: the network is better. stored: the run's own report "
         f"(moving-block bootstrap, {bootstrap_block(steps)}-bar blocks, {BOOT_N} resamples, GPU predictions); old: the "
         "same bootstrap on the rebuilt predictions (CPU, QA of NT-127); new: the delete-a-chunk jackknife, t on "
         f"{k - 1} df shown as the normal z with the same p-value. Verdict at |z| >= 1.96.", "",
         f"Label check on the saved report rendered with this code: {json.dumps(label_check)}", "",
         "ECE (``JACKKNIFE_UNTESTED``) gets no z under the new rule; its jackknife se / bootstrap se is shown all the "
         "same, and the jackknife z it would have had is in the JSON (z_jackknife_raw).", "",
         "| baseline | metric | h | margin | stored z | old z | new z | new se / old se | old verdict | new verdict |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        se_r = (r["se_new"] / r["se_old"]) if r["se_old"] and r["se_new"] else float("nan")
        L.append(f"| {r['baseline']} | {r['metric']} | {r['h']} | {f(r['margin'], 4)} | {f(r['z_stored'])} | "
                 f"{f(r['z_old'])} | {f(r['z_new'])} | {se_r:.2f} | {verdict(r['z_old'])} | {verdict(r['z_new'])} |")
    L += ["", f"{len(rows)} ranked cells; {len(flips)} change their verdict between the old and the new rule on the same "
          f"predictions ({len(flips_stored)} against the stored z). Median new se / old se: "
          f"{out['median_se_ratio_new_over_old']:.2f} (ECE left out). Wall time {out['seconds']} s.", "",
          "ECE's jackknife se / bootstrap se: " + ", ".join(
              f"{r['baseline']} {r['h']} {r['se_new'] / r['se_old']:.2f} (z {f(r['z_jackknife_raw'])})" for r in ece)
          + ": the jackknife cannot test a sum of absolute values (it collapses where the model and the baseline sit "
          "on the same side of every bin's rate), so the report leaves ECE untested.", ""]
    if flips:
        L += ["Cells whose verdict changes (old rule -> new rule, same predictions):", ""] + [
            f"- {r['baseline']} {r['metric']} {r['h']}: {verdict(r['z_old'])} -> {verdict(r['z_new'])} "
            f"(old z {f(r['z_old'])}, new z {f(r['z_new'])}; stored z {f(r['z_stored'])})" for r in flips]
    (here / "rescore_boot_latest.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
