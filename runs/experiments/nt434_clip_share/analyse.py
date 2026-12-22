"""NT-434 (exploratory): summarise ``measure_grad_norms.py``'s JSONL files.

Per trial and per group of trials (LR x BATCH_SIZE, calibration, slice, seed): the pre-clip norm per step of the
combined gradient (what the screen's ``clipped_share`` thresholds), of the main group and of the indicator group (what
``train_step`` actually clips, each against ``GRAD_CLIP_NORM``), the share of steps at or above the clip, by epoch
(the screen's rule skips epoch 0: ``clip_skip_epochs`` 1), and the per-term gradient norms of the decompositions.

Usage: python analyse.py <file.jsonl> [...] --out summary.json
"""
from __future__ import annotations

import argparse
import json
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()

recs = []
for f in a.files:
    for line in open(f, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            r["_file"] = f.replace("\\", "/").rsplit("/", 1)[-1]
            recs.append(r)


def q(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = p * (len(xs) - 1)
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def share(xs, clip, strict=False):
    """The share of values at or above ``clip`` (the screen's rule on the combined norm), or strictly above it
    (``strict``: what ``tf.clip_by_global_norm`` acts on and ``train_step``'s ``grad_clip_steps_*`` count)."""
    xs = [x for x in xs if x is not None]
    return (sum(1 for x in xs if (x > clip if strict else x >= clip)) / len(xs)) if xs else None


MAX_SHARE = 0.5   # example_6h's rules.max_clipped_share; the screen fails a row when its share is ABOVE it (screen.py)


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "min": min(xs), "p10": q(xs, 0.1), "median": q(xs, 0.5), "p90": q(xs, 0.9), "max": max(xs),
            "mean": statistics.fmean(xs)}


per_trial = []
for r in recs:
    clip = r["clip_norm"]
    st = r.get("steps") or []
    scored = [s for s in st if s["epoch"] >= 1]          # the steps the screen's rule judges (clip_skip_epochs 1)
    t = {"file": r["_file"], "tag": r.get("tag"), "trial_index": r["trial_index"], "lr": r["lr"], "batch_size": r["batch_size"],
         "data_end": r["data_end"], "seed": r["seed"], "calibrate": r["calibrate"], "device": r.get("device"),
         "overrides": {k: v for k, v in (r.get("overrides") or {}).items()
                       if k not in ("N_FOLDS", "VAL_FRACTION", "CAL_FRACTION", "MAX_SEQUENCE_COUNT",
                                    "DATA_END_PROTECTED_DAYS", "TRAIN_METRICS_EVERY", "FOLD_INDEX")},
         "clip": clip, "n_steps": len(st), "n_scored_steps": len(scored),
         "row_clipped_share": ((r.get("row") or {}).get("health") or {}).get("clipped_share"),
         "row_passed": (r.get("row") or {}).get("passed"), "row_reasons": (r.get("row") or {}).get("reasons"),
         "share_scored": {g: share([s.get(g) for s in scored], clip) for g in ("combined", "main", "indicator")},
         "share_all": {g: share([s.get(g) for s in st], clip) for g in ("combined", "main", "indicator")},
         "norm_scored": {g: stats([s.get(g) for s in scored]) for g in ("combined", "main", "indicator")},
         "norm_epoch0": {g: stats([s.get(g) for s in st if s["epoch"] == 0]) for g in ("combined", "main", "indicator")},
         "first_step": {g: st[0].get(g) for g in ("combined", "main", "indicator", "loss")} if st else None,
         "loss_scored": stats([s.get("loss") for s in scored]),
         "lr_main": st[0].get("lr_main") if st else None, "lr_indicator": st[0].get("lr_indicator") if st else None,
         "lambdas": r.get("lambdas"), "decomps": [],
         "build_s": (((r.get("row") or {}).get("timings")) or {}).get("build_s")}
    # the rule as the screen applies it (combined >= clip) against the clip that train_step applies (each group > clip)
    strict = {g: share([s.get(g) for s in scored], clip, strict=True) for g in ("main", "indicator")}
    any_g = share([max(s.get("main") or 0.0, s.get("indicator") or 0.0) for s in scored], clip, strict=True)
    t["share_scored_clipped"] = {"main": strict["main"], "indicator": strict["indicator"], "either": any_g}
    t["rule"] = {"combined_fails": (t["share_scored"]["combined"] or 0.0) > MAX_SHARE,
                 "per_group_fails": max(strict["main"] or 0.0, strict["indicator"] or 0.0) > MAX_SHARE,
                 "either_group_fails": (any_g or 0.0) > MAX_SHARE}
    # what a ONE-epoch screen would judge (NT-423's smoke ran `--epochs 1`): with rules.clip_skip_epochs unset, the
    # screen clamps the skip to EPOCHS - 1 = 0 (ScreenSpec.effective_clip_skip_epochs), so the rule judges epoch 0
    e0 = [s for s in st if s["epoch"] == 0]
    oe = {"n": len(e0),
          "combined_at_or_above": sum(1 for s in e0 if (s.get("combined") or 0.0) >= clip),
          "main_above": sum(1 for s in e0 if (s.get("main") or 0.0) > clip),
          "indicator_above": sum(1 for s in e0 if (s.get("indicator") or 0.0) > clip),
          "either_group_above": sum(1 for s in e0 if max(s.get("main") or 0.0, s.get("indicator") or 0.0) > clip)}
    oe["combined_fails"] = bool(oe["n"]) and oe["combined_at_or_above"] / oe["n"] > MAX_SHARE
    oe["per_group_fails"] = bool(oe["n"]) and max(oe["main_above"], oe["indicator_above"]) / oe["n"] > MAX_SHARE
    oe["combined_share_is_1"] = bool(oe["n"]) and oe["combined_at_or_above"] == oe["n"]
    t["one_epoch"] = oe
    t["n_scored_combined_at_or_above"] = sum(1 for s in scored if (s.get("combined") or 0.0) >= clip)
    t["n_scored_either_group_above"] = sum(1 for s in scored
                                           if max(s.get("main") or 0.0, s.get("indicator") or 0.0) > clip)
    # instrumentation check: the sampled combined norm is the norm of both groups, sqrt(main^2 + indicator^2)
    dev = [abs(s["combined"] - (s["main"] ** 2 + s["indicator"] ** 2) ** 0.5) / s["combined"] for s in st
           if s.get("combined") and s.get("main") is not None and s.get("indicator") is not None]
    t["combined_identity_max_rel_dev"] = max(dev) if dev else None
    t["step_norms"] = [[s["epoch"], s.get("combined"), s.get("main"), s.get("indicator")] for s in st]
    # cross-check against the model's own per-epoch counters (records that carry them): train_step counts norm > clip
    checks = []
    for ec in r.get("epoch_counters") or []:
        ep = ec["epoch"]
        mine_main = sum(1 for s in st if s["epoch"] == ep and s.get("main") is not None and s["main"] > clip)
        mine_ind = sum(1 for s in st if s["epoch"] == ep and s.get("indicator") is not None and s["indicator"] > clip)
        mx_main = max((s["main"] for s in st if s["epoch"] == ep and s.get("main") is not None), default=None)
        mx_ind = max((s["indicator"] for s in st if s["epoch"] == ep and s.get("indicator") is not None), default=None)
        checks.append({"epoch": ep, "model_clip_steps_main": ec.get("grad_clip_steps_main"), "mine_main": mine_main,
                       "model_clip_steps_indicator": ec.get("grad_clip_steps_indicator"), "mine_indicator": mine_ind,
                       "model_norm_max_main": ec.get("grad_norm_max_main"), "mine_max_main": mx_main,
                       "model_norm_max_indicator": ec.get("grad_norm_max_indicator"), "mine_max_indicator": mx_ind})
    t["counter_check"] = checks
    t["counter_check_agrees"] = (all(c["model_clip_steps_main"] == c["mine_main"]
                                     and c["model_clip_steps_indicator"] == c["mine_indicator"] for c in checks)
                                 if checks else None)
    for d in r.get("decomps") or []:
        gn = d.get("grad_norms") or {}
        tot = gn.get("total") or {}
        terms = {k: v for k, v in gn.items() if k != "total"}
        top_main = sorted(terms.items(), key=lambda kv: -(kv[1].get("main") or 0))[:5]
        top_ind = sorted(terms.items(), key=lambda kv: -(kv[1].get("indicator") or 0))[:5]
        t["decomps"].append({"when": d["when"], "total_norm": tot, "loss_value": d["values"].get("total"),
                             "top_main": [(k, v.get("main"), d["values"].get(k)) for k, v in top_main],
                             "top_indicator": [(k, v.get("indicator"), d["values"].get(k)) for k, v in top_ind],
                             "term_norms": terms, "term_values": d["values"]})
    per_trial.append(t)


def group(keyf, name):
    out = {}
    for t in per_trial:
        out.setdefault(keyf(t), []).append(t)
    res = []
    for k, ts in sorted(out.items(), key=lambda kv: str(kv[0])):
        res.append({"by": name, "key": k, "trials": len(ts),
                    "row_clipped_share_mean": statistics.fmean([t["row_clipped_share"] for t in ts
                                                               if t["row_clipped_share"] is not None]) if ts else None,
                    "share_scored_combined_mean": statistics.fmean([t["share_scored"]["combined"] for t in ts
                                                                   if t["share_scored"]["combined"] is not None]),
                    "share_scored_main_mean": statistics.fmean([t["share_scored_clipped"]["main"] for t in ts
                                                               if t["share_scored_clipped"]["main"] is not None]),
                    "share_scored_indicator_mean": statistics.fmean([t["share_scored_clipped"]["indicator"] for t in ts
                                                                    if t["share_scored_clipped"]["indicator"] is not None]),
                    "median_of_scored_median_combined": q([t["norm_scored"]["combined"]["median"] for t in ts
                                                           if t["norm_scored"]["combined"]], 0.5),
                    "median_of_scored_median_main": q([t["norm_scored"]["main"]["median"] for t in ts
                                                       if t["norm_scored"]["main"]], 0.5),
                    "median_of_scored_median_indicator": q([t["norm_scored"]["indicator"]["median"] for t in ts
                                                            if t["norm_scored"]["indicator"]], 0.5),
                    "passed": sum(1 for t in ts if t["row_passed"])})
    return res


groups = (group(lambda t: (t["file"], t["calibrate"], json.dumps(t["overrides"], sort_keys=True)), "file/calibrate/overrides")
          + group(lambda t: (t["file"], t["lr"], t["batch_size"]), "file/lr/batch")
          + group(lambda t: (t["file"], t["data_end"]), "file/slice")
          + group(lambda t: (t["file"], t["seed"]), "file/seed"))
rule_summary = []   # pooled per (device, calibration, overrides): the GPU and the CPU ran the same trials separately
for k in sorted({(t["device"], t["calibrate"], json.dumps(t["overrides"], sort_keys=True), t["lr"]) for t in per_trial},
               key=str):
    ts = [t for t in per_trial if (t["device"], t["calibrate"], json.dumps(t["overrides"], sort_keys=True), t["lr"]) == k]
    rule_summary.append({
        "device": k[0], "calibrate": k[1], "overrides": json.loads(k[2]), "trials": len(ts),
        "files": sorted({t["file"] for t in ts}), "trial_indices": sorted(t["trial_index"] for t in ts),
        "lr_values": sorted({t["lr"] for t in ts}), "batch_values": sorted({t["batch_size"] for t in ts}),
        "rows_failed_clip_rule": sum(1 for t in ts if t["row_reasons"] and any("clipped_share" in str(x)
                                                                               for x in t["row_reasons"])),
        "fail_combined": sum(1 for t in ts if t["rule"]["combined_fails"]),
        "fail_per_group": sum(1 for t in ts if t["rule"]["per_group_fails"]),
        "fail_either_group": sum(1 for t in ts if t["rule"]["either_group_fails"]),
        "scored_steps": sum(t["n_scored_steps"] for t in ts),
        "scored_combined_at_or_above": sum(t["n_scored_combined_at_or_above"] for t in ts),
        "scored_either_group_above": sum(t["n_scored_either_group_above"] for t in ts),
        "combined_identity_max_rel_dev": max((t["combined_identity_max_rel_dev"] or 0.0) for t in ts),
        "one_epoch_steps": sum(t["one_epoch"]["n"] for t in ts),
        "one_epoch_combined_at_or_above": sum(t["one_epoch"]["combined_at_or_above"] for t in ts),
        "one_epoch_either_group_above": sum(t["one_epoch"]["either_group_above"] for t in ts),
        "one_epoch_rows_share_1": sum(1 for t in ts if t["one_epoch"]["combined_share_is_1"]),
        "one_epoch_fail_combined": sum(1 for t in ts if t["one_epoch"]["combined_fails"]),
        "one_epoch_fail_per_group": sum(1 for t in ts if t["one_epoch"]["per_group_fails"])})
# calibration's build cost: build_s calibrated minus uncalibrated, same trial and device, no overrides (an indication:
# the CPU was shared with other jobs)
build_cost = []
for t in per_trial:
    if t["calibrate"] and not t["overrides"] and t["build_s"] is not None:
        twins = [u for u in per_trial if not u["calibrate"] and not u["overrides"] and u["device"] == t["device"]
                 and u["trial_index"] == t["trial_index"] and u["build_s"] is not None]
        if twins:
            build_cost.append({"device": t["device"], "trial_index": t["trial_index"],
                               "build_s_calibrated": t["build_s"], "build_s_uncalibrated": twins[0]["build_s"],
                               "delta_s": t["build_s"] - twins[0]["build_s"]})
# by training step: the median over trials of each norm at the k-th update (device, calibration, overrides, LR, batch)
by_step = []
for k in sorted({(t["device"], t["calibrate"], json.dumps(t["overrides"], sort_keys=True), t["lr"], t["batch_size"])
                 for t in per_trial}, key=str):
    ts = [t for t in per_trial
          if (t["device"], t["calibrate"], json.dumps(t["overrides"], sort_keys=True), t["lr"], t["batch_size"]) == k]
    n_steps = max(len(t["step_norms"]) for t in ts)
    rows = []
    for i in range(n_steps):
        at = [t["step_norms"][i] for t in ts if i < len(t["step_norms"])]
        rows.append({"step": i + 1, "epoch": at[0][0], "trials": len(at),
                     "combined_median": q([x[1] for x in at], 0.5), "main_median": q([x[2] for x in at], 0.5),
                     "indicator_median": q([x[3] for x in at], 0.5), "main_max": max(x[2] for x in at),
                     "indicator_max": max(x[3] for x in at)})
    by_step.append({"device": k[0], "calibrate": k[1], "overrides": json.loads(k[2]), "lr": k[3], "batch_size": k[4],
                    "trials": len(ts), "steps": rows})
json.dump({"files": a.files, "max_clipped_share": MAX_SHARE, "per_trial": per_trial, "groups": groups,
           "rule_summary": rule_summary, "by_step": by_step, "calibration_build_cost": build_cost},
          open(a.out, "w", encoding="utf-8"), indent=1)

f3 = lambda x: "-" if x is None else f"{x:.3g}"   # noqa: E731
print("per trial: file | idx lr bs slice seed cal | row clipped_share | share>=clip on scored steps: combined/main/ind |"
      " scored-step norm median combined/main/ind [p10-p90 combined] | first step combined/main/ind")
for t in per_trial:
    ns = t["norm_scored"]
    print(f"{t['file'][:22]:<22} | {t['trial_index']:>2} {t['lr']:g} {t['batch_size']:>3} {str(t['data_end'])[:10]} s{t['seed']}"
          f" cal {str(t['calibrate'])[0]} {t['overrides'] or ''} | row {f3(t['row_clipped_share'])} |"
          f" {f3(t['share_scored']['combined'])}/{f3(t['share_scored']['main'])}/{f3(t['share_scored']['indicator'])} |"
          f" {f3(ns['combined'] and ns['combined']['median'])}/{f3(ns['main'] and ns['main']['median'])}/"
          f"{f3(ns['indicator'] and ns['indicator']['median'])} [{f3(ns['combined'] and ns['combined']['p10'])}-"
          f"{f3(ns['combined'] and ns['combined']['p90'])}] | first {f3(t['first_step'] and t['first_step']['combined'])}/"
          f"{f3(t['first_step'] and t['first_step']['main'])}/{f3(t['first_step'] and t['first_step']['indicator'])}")
print()
for g in groups:
    print(f"{g['by']:<26} {str(g['key'])[:70]:<70} n {g['trials']:>2} row {f3(g['row_clipped_share_mean'])} share"
          f" comb {f3(g['share_scored_combined_mean'])} main {f3(g['share_scored_main_mean'])} ind"
          f" {f3(g['share_scored_indicator_mean'])} | med comb {f3(g['median_of_scored_median_combined'])} main"
          f" {f3(g['median_of_scored_median_main'])} ind {f3(g['median_of_scored_median_indicator'])} passed {g['passed']}")
print()
for t in per_trial[:64]:
    for d in t["decomps"]:
        print(f"{t['file'][:22]} idx {t['trial_index']} cal {str(t['calibrate'])[0]} {d['when']:<14} total norm main"
              f" {f3(d['total_norm'].get('main'))} ind {f3(d['total_norm'].get('indicator'))} loss {f3(d['loss_value'])}"
              f" | top main {[(k, f3(n), f3(v)) for k, n, v in d['top_main'][:4]]}"
              f" | top ind {[(k, f3(n)) for k, n, v in d['top_indicator'][:3]]}")
print()
for s in rule_summary:
    print(f"{s['device']} cal {str(s['calibrate'])[0]} {s['overrides'] or ''} LR {s['lr_values']} trials {s['trials']:>2} |"
          f" rows failed on the"
          f" clip rule {s['rows_failed_clip_rule']} | would fail: combined {s['fail_combined']}, per group"
          f" {s['fail_per_group']}, either group {s['fail_either_group']} | judged steps {s['scored_steps']}: combined >= clip"
          f" {s['scored_combined_at_or_above']}, a group > clip {s['scored_either_group_above']} | identity dev"
          f" {s['combined_identity_max_rel_dev']:.2e}")
print("written", a.out)
