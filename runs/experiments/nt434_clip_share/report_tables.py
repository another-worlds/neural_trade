"""NT-434: the REPORT's tables, generated from ``summary.json`` (analyse.py) and ``data/stored_clip_stats.json``, so no
number in them is typed by hand. Writes ``tables.md``.

Usage: python report_tables.py --summary summary.json --stored data/stored_clip_stats.json --out tables.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--summary", required=True)
ap.add_argument("--stored", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--smoke", default="data/nt423_smoke", help="the copy of NT-423's CPU smoke store (its rows and specs)")
a = ap.parse_args()

S = json.load(open(a.summary, encoding="utf-8"))
D = json.load(open(a.stored, encoding="utf-8"))


def f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def pct(x, nd=0):
    return "-" if x is None else f"{100 * x:.{nd}f}%"


def frac(t, g, key="share_scored"):
    n = t["n_scored_steps"]
    s = (t.get(key) or {}).get(g)
    return "-" if s is None else f"{round(s * n)}/{n}"


lines = []
w = lines.append

w("### T0. The rule as the screen applies it against the clip that training applies (judged steps = epoch 2)\n")
w(f"A row fails when its share is above {S.get('max_clipped_share')}. \"Combined\" is the screen's rule (the norm of both"
  " groups at or above 20); \"per group\" judges each group's own share of steps above 20 (the steps"
  " `tf.clip_by_global_norm` rescales); \"either group\" the share of steps on which at least one group was rescaled.\n")
w("| device | calibrate | overrides | trials | LR values | batch values | rows that failed the clip rule | would fail:"
  " combined / per group / either group | judged steps | combined >= 20 | a group > 20 |"
  " max relative gap, combined vs sqrt(main^2 + indicator^2) |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in S.get("rule_summary", []):
    w(f"| {s['device']} | {s['calibrate']} | {s['overrides'] or '-'} | {s['trials']} |"
      f" {', '.join(f'{x:g}' for x in s['lr_values'])} | {', '.join(str(x) for x in s['batch_values'])} |"
      f" {s['rows_failed_clip_rule']} | {s['fail_combined']} / {s['fail_per_group']} / {s['fail_either_group']} |"
      f" {s['scored_steps']} | {s['scored_combined_at_or_above']} | {s['scored_either_group_above']} |"
      f" {s['combined_identity_max_rel_dev']:.1e} |")

w("\n### T1. Per trial: the screen's share against the per-group shares (judged steps = epoch 2)\n")
w("| source | trial | LR | batch | slice | seed | calibrate | row `clipped_share` | combined >= 20 | main > 20 |"
  " indicator > 20 | median norm combined / main / indicator | first step combined / main / indicator | row passed |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
order = {"gpu_cal_false.jsonl": 0, "cpu_cal_false.jsonl": 1, "cpu_cal_false_rest_a.jsonl": 1,
         "cpu_cal_false_rest_b.jsonl": 1, "cpu_cal_false_lambda_var031.jsonl": 2, "cpu_cal_true.jsonl": 3,
         "cpu_cal_true_rest_a.jsonl": 3, "cpu_cal_true_rest_b.jsonl": 3}
for t in sorted(S["per_trial"], key=lambda t: (order.get(t["file"], 9), t["trial_index"])):
    ns, fs = t["norm_scored"], t["first_step"] or {}
    w(f"| {t['file'].replace('.jsonl', '')} | {t['trial_index']} | {t['lr']:g} | {t['batch_size']} | {str(t['data_end'])[:10]}"
      f" | {t['seed']} | {t['calibrate']} | {f(t['row_clipped_share'])} | {frac(t, 'combined')} | {frac(t, 'main', 'share_scored_clipped')} |"
      f" {frac(t, 'indicator', 'share_scored_clipped')} | {f(ns['combined'] and ns['combined']['median'], 1)} / {f(ns['main'] and ns['main']['median'], 1)}"
      f" / {f(ns['indicator'] and ns['indicator']['median'], 1)} | {f(fs.get('combined'), 1)} / {f(fs.get('main'), 1)} /"
      f" {f(fs.get('indicator'), 1)} | {t['row_passed']} |")

cc = [t for t in S["per_trial"] if t.get("counter_check")]
if cc:
    agree = sum(1 for t in cc if t.get("counter_check_agrees"))
    w(f"\nCross-check: {len(cc)} trials carry the model's own per-epoch counters (`grad_clip_steps_*`, norm > clip on"
      f" every step); in {agree} of them the counts equal this script's per-step counts for both groups in every epoch.")
else:
    w("\nCross-check: no trial carries the model's own per-epoch counters.")

w("\n### T1c. A one-epoch screen, as NT-423's smoke ran (`--epochs 1`): with `rules.clip_skip_epochs` unset the screen"
  " clamps the skip to 0, so the rule judges epoch 1\n")
w("| device | calibrate | overrides | LR | trials | judged steps (epoch 1) | combined >= 20 | a group > 20 |"
  " rows whose share would be 1.0 | would fail: combined / per group |")
w("|---|---|---|---|---|---|---|---|---|---|")
for s in S.get("rule_summary", []):
    w(f"| {s['device']} | {s['calibrate']} | {s['overrides'] or '-'} | {', '.join(f'{x:g}' for x in s['lr_values'])} |"
      f" {s['trials']} | {s['one_epoch_steps']} | {s['one_epoch_combined_at_or_above']} |"
      f" {s['one_epoch_either_group_above']} | {s['one_epoch_rows_share_1']} |"
      f" {s['one_epoch_fail_combined']} / {s['one_epoch_fail_per_group']} |")
smoke_rows, smoke_runs = [], set()
for sd in sorted(glob.glob(os.path.join(a.smoke, "*", "results.jsonl"))):
    arm = os.path.basename(os.path.dirname(sd))
    spec = json.load(open(glob.glob(os.path.join(os.path.dirname(sd), "spec-*.json"))[0], encoding="utf-8"))
    smoke_runs.add(json.dumps(spec.get("run"), sort_keys=True))
    for line in open(sd, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            smoke_rows.append((arm, r.get("trial_index"), (r.get("health") or {}).get("clipped_share"), r.get("passed")))
if smoke_rows:
    w(f"\nNT-423's CPU smoke (`{a.smoke}/`, copied from its scratch store; its specs' `run`: {', '.join(sorted(smoke_runs))}):"
      f" {len(smoke_rows)} rows over {len({x[0] for x in smoke_rows})} arms, trials"
      f" {sorted({x[1] for x in smoke_rows})}; `clipped_share` {sorted({x[2] for x in smoke_rows})};"
      f" rows passed {sum(1 for x in smoke_rows if x[3])}.")

w("\n### T1b. By training step: the median over trials of the pre-clip norm at each update (combined / main /"
  " indicator; epoch 1 = steps the rule skips)\n")
w("| device | calibrate | overrides | LR | batch | trials | " + " | ".join(f"step {i}" for i in range(1, 13)) + " |")
w("|---|---|---|---|---|---|" + "---|" * 12)
for b in S.get("by_step", []):
    cells = []
    for i in range(12):
        if i < len(b["steps"]):
            r = b["steps"][i]
            cells.append(f"{'e1 ' if r['epoch'] == 0 else ''}{f(r['combined_median'], 1)} / {f(r['main_median'], 1)} /"
                         f" {f(r['indicator_median'], 1)}")
        else:
            cells.append("")
    w(f"| {b['device']} | {b['calibrate']} | {b['overrides'] or '-'} | {b['lr']:g} | {b['batch_size']} | {b['trials']} | "
      + " | ".join(cells) + " |")

w("\n### T2. Pooled over trials: the mean share of judged steps over the clip, by grouping (combined: at or above 20; main, indicator: above 20)\n")
w("| grouping | key | trials | row `clipped_share` mean | combined | main | indicator | median of the trials' median"
  " norm: combined / main / indicator | rows passed |")
w("|---|---|---|---|---|---|---|---|---|")
for g in S["groups"]:
    if g["by"] == "file/calibrate/overrides":
        key = f"{g['key'][0].replace('.jsonl', '')}, calibrate {g['key'][1]}"
    else:
        key = f"{g['key'][0].replace('.jsonl', '')}, {', '.join(str(k) for k in g['key'][1:])}"
    w(f"| {g['by']} | {key} | {g['trials']} | {f(g['row_clipped_share_mean'])} | {f(g['share_scored_combined_mean'])} |"
      f" {f(g['share_scored_main_mean'])} | {f(g['share_scored_indicator_mean'])} |"
      f" {f(g['median_of_scored_median_combined'], 1)} / {f(g['median_of_scored_median_main'], 1)} /"
      f" {f(g['median_of_scored_median_indicator'], 1)} | {g['passed']} |")

w("\n### T3. Which loss term carries the main group's gradient (fixed batch, training=False)\n")
w("| source | trial | LR | batch | calibrate | when | loss | main-group norm of the total | NLL | point | CRPS |"
  " NLL norm / total norm | NLL's share of the term norms | indicator-group norm of the total |"
  " main-group norm / the first training step's (begin only; same initial weights) |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for t in sorted(S["per_trial"], key=lambda t: (order.get(t["file"], 9), t["trial_index"])):
    for d in t["decomps"]:
        tn = d["term_norms"]
        total_terms = sum((v.get("main") or 0.0) for v in tn.values())
        nll = (tn.get("nll") or {}).get("main")
        fsm = (t.get("first_step") or {}).get("main")
        ratio = (d["total_norm"]["main"] / fsm) if (d["when"] == "begin" and fsm and d["total_norm"].get("main")) else None
        w(f"| {t['file'].replace('.jsonl', '')} | {t['trial_index']} | {t['lr']:g} | {t['batch_size']} | {t['calibrate']} |"
          f" {d['when']} | {f(d['loss_value'])} | {f(d['total_norm'].get('main'), 1)} | {f(nll, 1)} |"
          f" {f((tn.get('point') or {}).get('main'), 1)} | {f((tn.get('crps') or {}).get('main'), 1)} |"
          f" {pct(nll / d['total_norm']['main']) if (nll is not None and d['total_norm'].get('main')) else '-'} |"
          f" {pct(nll / total_terms) if (nll is not None and total_terms) else '-'} | {f(d['total_norm'].get('indicator'), 1)} |"
          f" {f(ratio)} |")

w("\n### T4. Applied loss weights (calibrate true against false)\n")
seen = set()
w("| source | trial | lambda_point | lambda_dir | lambda_var (NLL) | lambda_crps | lambda_vol |")
w("|---|---|---|---|---|---|---|")
for t in sorted(S["per_trial"], key=lambda t: (order.get(t["file"], 9), t["trial_index"])):
    lam = t.get("lambdas") or {}
    key = (t["file"], t["trial_index"])
    if key in seen or not lam:
        continue
    seen.add(key)
    w(f"| {t['file'].replace('.jsonl', '')} | {t['trial_index']} | {f(lam.get('lambda_point'), 3)} | {f(lam.get('lambda_dir'), 3)}"
      f" | {f(lam.get('lambda_var'), 3)} | {f(lam.get('lambda_crps'), 3)} | {f(lam.get('lambda_vol'), 3)} |")

bc = S.get("calibration_build_cost") or []
if bc:
    ds = sorted(x["delta_s"] for x in bc)
    w(f"\nCalibration's build cost, `build_s` calibrated minus uncalibrated for the same trial and device"
      f" ({len(bc)} pairs; the CPU was shared, so an indication): {ds[0]:+.1f} to {ds[-1]:+.1f} s; by trial "
      + ", ".join(f"{x['trial_index']}: {x['delta_s']:+.1f}" for x in sorted(bc, key=lambda x: x["trial_index"])) + ".")

w("\n### T5. Stored real trainings (calibrated): the exact per-group clip counters, as a share of each epoch's steps\n")
w(f"{D['n_runs']} runs read; {D['n_with_counters']} have the per-group counters (NT-037); "
  f"{D.get('n_injected_excluded', 0)} of those inject a defect on purpose ({', '.join(D.get('injected_scenarios', []))})"
  f" and are left out. \"Hygiene bundle\" true = VARIANCE_CONTEXT, TRUNK_INPUT_NORM standardize and DIRECTION_SKIP_INIT"
  f" logistic (D-073: today's default and the study arms built on it); false = the earlier default and partial-bundle"
  f" arms. Each epoch's share = the counter / the epoch's steps (ceil(n_train / batch); notebook 01's from its"
  f" steps.jsonl). The combined norm's epoch mean is over the logged steps only (every TRAIN_METRICS_EVERY-th).\n")
w("| layout | hygiene bundle | calibrate | batch | LR | cells | cell-epochs | main clipped (mean share) | first epoch |"
  " later epochs |"
  " indicator clipped | epoch-max main norm: median (max) | epoch-max indicator norm: median (max) |"
  " combined epoch mean, logged steps: p10 / median / p90 | epochs with >= 1 clip: main / indicator |"
  " p90 of the epoch clip share: main / indicator | p90 of the epoch-max norm: main / indicator |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for s in D["summary"]:
    w(f"| {s['layout']} | {s['hygiene_bundle']} | {s['calibrate']} | {s['batch_size']} | {s['lr']} | {s['cells']} |"
      f" {s['cell_epochs']} |"
      f" {pct(s['clip_share_main_mean'], 1)} | {pct(s['clip_share_main_epoch0_mean'], 1)} |"
      f" {pct(s['clip_share_main_later_mean'], 1)} | {pct(s['clip_share_indicator_mean'], 1)} | {f(s['norm_max_main_median'], 1)} ({f(s['norm_max_main_max'], 0)}) |"
      f" {f(s['norm_max_indicator_median'], 1)} ({f(s['norm_max_indicator_max'], 0)}) |"
      f" {f(s['combined_epoch_mean_p10'], 1)} / {f(s['combined_epoch_mean_median'], 1)} / {f(s['combined_epoch_mean_p90'], 1)} |"
      f" {pct(s['epochs_with_main_clip'])} / {pct(s['epochs_with_indicator_clip'])} |"
      f" {pct(s['clip_share_main_p90'], 1)} / {pct(s['clip_share_indicator_p90'], 1)} |"
      f" {f(s['norm_max_main_p90'], 1)} / {f(s['norm_max_indicator_p90'], 1)} |")
nb = [r for r in D["runs"] if r["kind"] == "notebook01"]
if nb:
    r = nb[0]
    w(f"\nNotebook 01's newest run (`{r['dir']}`, batch {r['config']['BATCH_SIZE']}, LR {r['config']['LR']},"
      f" {r['steps_per_epoch']} steps per epoch from {r['steps_per_epoch_source']}): main group clipped on"
      f" {[int(e['clip_steps_main']) for e in r['epochs']]} steps of each epoch, indicator group on"
      f" {[int(e['clip_steps_indicator']) for e in r['epochs']]}; epoch-max main norm"
      f" {[round(e['norm_max_main'], 1) for e in r['epochs']]}, indicator"
      f" {[round(e['norm_max_indicator'], 1) for e in r['epochs']]}.")

open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
