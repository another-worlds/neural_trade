"""NT-127 criterion 4: re-score the newest notebook run's test block and give the old and the new Diebold-Mariano z of
every DM cell side by side.

The run's predictions are not stored, so they are rebuilt as notebook 04 does (``load_run_blocks``: the saved
weights and calibration, CPU inference), the baselines refit as there, and the report re-scored with this code.
Every DM cell then gets three numbers:

* stored z: the run's own eval_report_test.json (the Bartlett lag-2h rule, GPU predictions of 2026-12-02);
* old rule, recomputed: the same rule (``dm_z(..., lag=2 x steps)``) on the rebuilt predictions, which shows how far
  the rebuild moved the inputs;
* new rule: the re-scored report's z (batch means, this code).

The re-scored report goes to a scratch folder (not committed); the side-by-side table to this folder.
Also checks criterion 3 on the real saved report: rendered with this code, its markdown and baseline caption still
name the rule its z came from.

Run (CPU, TensorFlow, a few minutes):
  PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 python rescore_latest.py <run_dir> <csv> <scratch_dir>
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def main(run_dir, csv, scratch):
    t0 = time.time()
    import neural_trade  # noqa: F401  (CUDA DLLs before TensorFlow; CPU here)
    from neural_trade.evaluation.baselines import BaselineSet, attach_reference_context
    from neural_trade.evaluation.report import (DM_LAG_PER_STEP, NOISE_TESTS, EvalReport, _sample_loss, dm_z,
                                                evaluate)
    from neural_trade.metrics.direction_labels import direction_labels_np
    from neural_trade.notebook import load_run_blocks
    from neural_trade.visualization import analytics_tables as AT

    run_dir, scratch = Path(run_dir), Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parent).stdout.strip()
    stored_path = run_dir / "eval_report_test.json"
    stored = json.loads(stored_path.read_text(encoding="utf-8"))

    # criterion 3 on the real saved report: rendered with this code it keeps its own rule's name
    old_md = EvalReport.from_json(stored_path).to_markdown()
    old_caption = AT.baseline_table(stored_path).attrs["caption"]
    old_rule = stored["meta"]["noise_tests"]["dm_z"]
    label_check = {"stored_rule": old_rule,
                   "markdown_names_stored_rule": old_rule in old_md,
                   "caption_names_stored_rule": old_rule in old_caption,
                   "markdown_names_new_rule": NOISE_TESTS["dm_z"] in old_md,
                   "caption_names_new_rule": NOISE_TESTS["dm_z"] in old_caption}
    print("label check on the saved report:", label_check)

    blocks = load_run_blocks(run_dir, csv_path=csv)
    test, cfg = blocks["test"], blocks["config"]
    pipe = blocks["predictor"].bundle.calibration_pipeline
    betas = pipe.delta_scale if pipe is not None else None
    raw = blocks["test_raw"].delta
    tr = blocks["blocks"]["train"]
    steps = tuple(cfg.HORIZON_STEPS)
    base_set = BaselineSet.fit(tr["X"], tr["y"], tr["last_close"], cfg.DIR_DEADBAND_BPS, horizon_steps=steps)
    base_set.fit_references(blocks["blocks"], steps)
    attach_reference_context(test, blocks["blocks"], "test")
    report = evaluate(test, cfg, baselines=base_set, cal_frame=blocks["cal"], run_id=run_dir.name,
                      raw_delta=raw, delta_scale=betas)
    report.to_json(scratch / "eval_report_test_rescored_nt127.json")
    report.to_markdown(scratch / "eval_report_test_rescored_nt127.md")

    # the old rule on the same rebuilt predictions, cell by cell
    labels = direction_labels_np(test.y, test.last_close, float(cfg.DIR_DEADBAND_BPS))
    frames = base_set.predict(test)
    rows = []
    for name, per_key in report.baseline_margins.items():
        for key, per_h in per_key.items():
            group, metric = key.split("/", 1)
            for i, h in enumerate(test.horizons):
                mg = per_h.get(h) or {}
                if mg.get("dm_z") is None:
                    continue
                lm = _sample_loss(test, i, group, metric, labels)
                lb = _sample_loss(frames[name], i, group, metric, labels)
                st = int(test.horizon_steps[i])
                z_old = dm_z(lm, lb, st, lag=DM_LAG_PER_STEP * st)
                z_new = dm_z(lm, lb, st)
                assert z_new is not None and math.isclose(z_new, mg["dm_z"], rel_tol=1e-12), (name, key, h)
                z_stored = (((stored.get("baseline_margins") or {}).get(name) or {}).get(key) or {}).get(h, {}).get("dm_z")
                rows.append({"baseline": name, "metric": key, "h": h, "margin": mg.get("margin"),
                             "z_stored": z_stored, "z_old_recomputed": z_old, "z_new": z_new})

    def verdict(z):
        if z is None or not math.isfinite(z):
            return "-"
        return "noise" if abs(z) < 1.959964 else ("better" if z > 0 else "worse")

    flips = [r for r in rows if verdict(r["z_old_recomputed"]) != verdict(r["z_new"])]
    out = {"git_head": head, "run": run_dir.name, "rows": rows, "label_check": label_check,
           "n_cells": len(rows), "verdict_changes": len(flips), "seconds": round(time.time() - t0, 1)}
    here = Path(__file__).resolve().parent
    (here / "rescore_latest.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = [f"# NT-127 criterion 4: run `{run_dir.name}` re-scored (code {head})", "",
         "Every Diebold-Mariano cell of the test-block report. z > 0: the network is better. stored: the run's own "
         "report (Bartlett lag 2h, GPU predictions); old rule: the same rule on the rebuilt predictions (CPU); new: "
         "batch means, this code. Verdict at |z| >= 1.96.", "",
         f"Label check on the saved report rendered with this code: {json.dumps(label_check)}", "",
         "| baseline | metric | h | margin | stored z | old rule z | new z | old verdict | new verdict |",
         "|---|---|---|---|---|---|---|---|---|"]

    def f(v, d=3):
        return "-" if v is None or not math.isfinite(v) else f"{v:+.{d}f}"

    for r in rows:
        L.append(f"| {r['baseline']} | {r['metric']} | {r['h']} | {f(r['margin'], 4)} | {f(r['z_stored'])} | "
                 f"{f(r['z_old_recomputed'])} | {f(r['z_new'])} | {verdict(r['z_old_recomputed'])} | "
                 f"{verdict(r['z_new'])} |")
    ratio = [abs(r["z_new"]) / abs(r["z_old_recomputed"]) for r in rows
             if r["z_old_recomputed"] is not None and abs(r["z_old_recomputed"]) > 0.5]
    L += ["", f"{len(rows)} DM cells; {len(flips)} change their verdict. Median |new z| / |old z| (cells with |old z| > "
          f"0.5): {np.median(ratio):.3f}. Wall time {out['seconds']} s.", ""]
    if flips:
        L += ["Cells whose verdict changes:", ""] + [
            f"- {r['baseline']} {r['metric']} {r['h']}: {verdict(r['z_old_recomputed'])} -> {verdict(r['z_new'])} "
            f"(old {f(r['z_old_recomputed'])}, new {f(r['z_new'])})" for r in flips]
    (here / "rescore_latest.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
