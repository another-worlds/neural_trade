"""monitor_v6 (NT-421): the REPORT's text, built from the committed run files (D-074 point 4: no number is typed by hand).

Every number below comes from analysis/results.json and analysis/tables.txt (analyze_v6.py), calibration/thresholds.json
and calibration/regression_v5.json (calibrate_v6.py), cells_wall.tsv and driver_log.txt (driver.py), power.txt
(power.py), or git. The words are the experimenter's, written after the results were read (a REPORT always is); they
change no number and no rule. Where a sentence depends on a result, the script states the result it read.

Run (Git Bash): PYTHONIOENCODING=utf-8 python report_text.py > REPORT.md     (or the lead writes REPORT.md from it)
"""
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
R = json.loads((HERE / "analysis" / "results.json").read_text(encoding="utf-8"))
CAL = json.loads((HERE / "calibration" / "thresholds.json").read_text(encoding="utf-8"))
REG = json.loads((HERE / "calibration" / "regression_v5.json").read_text(encoding="utf-8"))
with open(HERE / "cells_wall.tsv", encoding="utf-8", newline="") as _fh:
    ROWS = list(csv.DictReader(_fh, delimiter="\t"))
LOG = (HERE / "driver_log.txt").read_text(encoding="utf-8").splitlines()
ORDER = json.loads((HERE / "order.json").read_text(encoding="utf-8"))
GRAD = ("grad_share_low", "grad_share_high")
CAP_S, LAUNCH_CAP_S = 10800, 10260


def git(*a):
    return subprocess.run(["git", *a], cwd=WT, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def blob_sha(rev, path):
    b = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=WT, capture_output=True).stdout
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def f(x, k=4):
    return "n/a" if x is None else f"{x:.{k}g}"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def cp(iv):
    lo, hi = iv
    return "n/a" if lo is None else f"[{pct(lo)}, {pct(hi)}]"


def worst_txt(w):
    if not w:
        return "not evaluated"
    return f"{f(w['value'])} ({w['term']}, index {w['index']}, clock {w['clock_start']:.4f})"


def pair_txt(v):
    return "n/a" if not isinstance(v, list) else f"{f(v[0])} ({v[1]})"


def yn(b):
    return "yes" if b else "no"


def secs(x):
    return f"{x:,.0f} s"


def alarms_txt(lst):
    """Live alarm triples [epoch, step, value] as words."""
    return "; ".join(f"epoch {a[0]}, step {a[1]}, {f(a[2])}" for a in lst) or "none"


def fires_txt(fires):
    """Replayed fires (dicts with index, clock_start, value) as words."""
    return "; ".join(f"index {x['index']} (clock {x['clock_start']:.4f}, {f(x['value'])})" for x in fires) or "none"


def names_txt(names):
    return ", ".join(f"`{n}`" for n in names) or "neither"


def honest():
    """The honest design's m (power.txt), the fresh windows (heldout_order.txt) and its GPU time at the measured walls."""
    m = next(int(x.rsplit("m = ", 1)[1]) for x in (HERE / "power.txt").read_text(encoding="utf-8").splitlines()
             if x.strip().startswith("CP one-sided 95% upper end at most 5% with 0 fire(s)"))
    fresh = next(int(x.rsplit(":", 1)[1]) for x in (HERE / "heldout_order.txt").read_text(encoding="utf-8").splitlines()
                 if x.startswith("Fresh windows"))
    walls = [float(r["wall_s"]) for r in ROWS if r["kind"] == "heldout" and r["status"] == "done"]
    med = statistics.median(walls) if walls else None
    return m, fresh, med, (m * med / 3600 if med else None)


def power_at(m, rates=(0.10, 0.15, 0.20, 0.30), alpha=0.05):
    """SPEC analysis 6's test at the realised m: the fewest fires that are 'over budget', and its power at true rates."""
    from scipy.stats import binom
    y_star = next(y for y in range(m + 2) if y > m or binom.sf(y - 1, m, 0.05) < alpha)
    return y_star, {r: (float(binom.sf(y_star - 1, m, r)) if y_star <= m else 0.0) for r in rates}


def held_what(p, held, ho_ok, rules):
    """The words on analysis 6, with every number read from results.json (written after the results were read)."""
    p("### What the held-out cells show")
    p("")
    for n in GRAD:
        h = held["v6"][n]
        if not h["m"]:
            continue
        y_star, pw = power_at(h["m"])
        thr = rules[n]["threshold"]
        vals = [(c["v6"][n]["worst"]["value"], c["id"]) for c in ho_ok if c["v6"][n]["worst"]]
        ext = min(vals) if n == "grad_share_low" else max(vals)
        margin = (f"{ext[0] / thr:.1f} times the threshold" if n == "grad_share_low"
                  else f"{thr - ext[0]:.3f} below the threshold")
        p(f"- **`{n}`: {h['y']} of {h['m']} fire, {h['verdict']}.** "
          + ("Not shown to exceed the 5% budget: " if h["verdict"] == "within budget" else "Over the 5% budget: ")
          + f"at this m the test calls \"over budget\" from {y_star} fires, with power "
          + ", ".join(f"{v:.2f} at a true {int(100 * r)}%" for r, v in pw.items())
          + f". The Clopper-Pearson upper end, {pct(h['cp95'][1])}, is the rate the data exclude at 95%. The most "
          f"extreme cell is {ext[1]} at {f(ext[0])}, {margin}.")
    wv = CAL["window_values"]
    w_cal = len(wv["grad_share_low"])
    beyond = {n: [c["id"] for c in ho_ok if c["v6"][n]["worst"] and (
        c["v6"][n]["worst"]["value"] < min(wv[n].values()) if n == "grad_share_low"
        else c["v6"][n]["worst"]["value"] > max(wv[n].values()))] for n in GRAD}
    p(f"- **Beyond the calibration windows.** A new window's statistic is more extreme than all {w_cal} calibration "
      f"windows with probability 1/{w_cal + 1} if the windows are exchangeable, so about "
      f"{len(ho_ok) / (w_cal + 1):.1f} of {len(ho_ok)} held-out cells are expected there. Observed: `grad_share_low` "
      f"{len(beyond['grad_share_low'])} ({', '.join(beyond['grad_share_low']) or 'none'}), `grad_share_high` "
      f"{len(beyond['grad_share_high'])} ({', '.join(beyond['grad_share_high']) or 'none'}). Such a cell does not fire "
      "while the structural bound, not the most extreme calibration window, sets the threshold.")
    lows = [c for c in ho_ok if c["v6"]["grad_share_low"]["worst"]]
    at_first = [c for c in lows if c["v6"]["grad_share_low"]["worst"]["index"]
                == c["v6"]["grad_share_low"]["evaluated_indices"][0]]
    at_first_dir = [c for c in at_first if c["v6"]["grad_share_low"]["worst"]["term"] == "dir"]
    dir_n = "all of them" if len(at_first_dir) == len(at_first) else f"{len(at_first_dir)} of them"
    p(f"- **Where the smallest share sits.** In {len(at_first)} of {len(lows)} healthy held-out cells the smallest "
      f"judged core share is at the first judged epoch, and in {dir_n} it is dir's: the end of the "
      "transient that the gate cuts, as on the calibration cells. So the gate value, more than the bound, sets the low "
      "side's margin on healthy runs.")
    v5 = held["v5"]["grad_share_low"]
    v5_cells = [(c["id"], fires_txt(c["v5"]["grad_share_low"]["fires"])) for c in ho_ok
                if c["v5"]["grad_share_low"]["fired"]]
    p(f"- **v5 on the same cells** fires `grad_share_low` on {v5['y']} of {v5['m']} (pooled with NT-356's held-out "
      f"cells: {v5['pooled_y']} of {v5['pooled_m']})"
      + (". At `PROBE_EVERY` 50 and LR 1e-3 its ungated floor does not misfire on these windows; on the stress cells "
         "it fired only at LR 5e-4 (analysis 5)." if not v5_cells else
         ": " + "; ".join(f"{i} at {x}" for i, x in v5_cells) + "."))
    p("")


def stress_what(p, stress, cells):
    """The words on analysis 5, with every number read from results.json (written after the results were read)."""
    by = {k: next(x for x in cells.values() if x["label"] == k) for k in stress}
    pe = [k for k, v in stress.items() if v["kind"] == "pe10"]
    lr = [k for k, v in stress.items() if v["kind"] == "lr"]
    lows = {k: by[k]["v6"]["grad_share_low"]["worst"] for k in stress}
    highs = {k: by[k]["v6"]["grad_share_high"]["worst"] for k in stress}
    p("### What the stress cells show")
    p("")
    lo_min = min((w["value"], k) for k, w in lows.items() if w)
    hi_max = max((w["value"], k) for k, w in highs.items() if w)
    ok = all(not any(v["v6_fired"].values()) and not any(v["v6_fired_replay"].values()) for v in stress.values())
    firsts = []
    for k in stress:
        ev = by[k]["v6"]["grad_share_low"]["evaluated_indices"]
        if ev:
            c0 = next(u["clock_start"] for u in by[k]["ungated"] if u["index"] == ev[0])
            firsts.append(f"{k} index {ev[0]} (clock {c0:.4f})")
    tau = CAL["rules"]["grad_share_low"]["threshold"]
    theta = CAL["rules"]["grad_share_high"]["threshold"]
    p(f"- **v6 holds at both conditions on both windows: {'PASS' if ok else 'not shown'}.** The smallest judged core "
      f"share on a stress cell is {f(lo_min[0])} ({lo_min[1]}), {lo_min[0] / tau:.1f} times v6's {tau:g}; the "
      f"largest judged share is {f(hi_max[0])} ({hi_max[1]}), against {theta:g}. The gate opened where its arithmetic "
      f"says (SPEC \"The gate value\"): the first judged epoch is " + "; ".join(firsts) + ".")
    fired_lr = [k for k in lr if by[k]["v5"]["grad_share_low"]["fired"]]
    fired_pe = [k for k in pe if by[k]["v5"]["grad_share_low"]["fired"]]
    p(f"- **v5's transient (replayed), `grad_share_low`.** At main LR 5e-4 it fires on {len(fired_lr)} of {len(lr)} "
      f"windows: " + "; ".join(f"{k} at index {x['index']} (clock {x['clock_start']:.4f}, {f(x['value'])})"
                                for k in fired_lr for x in by[k]["v5"]["grad_share_low"]["fires"])
      + f", as the SPEC predicted. At `PROBE_EVERY` 10 it fires on {len(fired_pe)} of {len(pe)}, against the SPEC's "
      "prediction (\"fires on most stress cells at their first probed epoch\"). The detector reads an epoch's mean "
      "share over its probes, and epoch 0 at `PROBE_EVERY` 10 holds four probes at clocks "
      + "; ".join(f"{k}: {[round(x, 3) for x in by[k]['ungated'][0]['probe_clocks']]}, mean share "
                  f"{f(by[k]['ungated'][0]['min_core'][0])}" for k in pe if by[k].get("ungated"))
      + f", above v5's {by[pe[0]]['v5']['grad_share_low']['threshold']:g}. The SPEC reasoned per probe; the mean is "
      "weighted toward the epoch's last probes, where the share has grown. A window whose epoch-0 mean falls below "
      "v5's threshold would still fire v5; two windows do not measure how often that happens.")
    v5h = [k for k in stress if by[k]["v5"]["grad_share_high"]["fired"]]
    early_hi = {k: max((u for u in by[k]["ungated"] if u["index"] <= 2 and isinstance(u["max_any"], list)),
                       key=lambda u: u["max_any"][0]) for k in pe if by[k].get("ungated")}
    p(f"- **The high side.** v5's `grad_share_high` (threshold "
      f"{by[next(iter(stress))]['v5']['grad_share_high']['threshold']:g}) fires on {len(v5h)} of {len(stress)} stress "
      f"cells. The SPEC left open whether it fires at `PROBE_EVERY` 10 in epochs 0-2: it does not. The largest share "
      f"there is " + "; ".join(f"{k} {pair_txt(u['max_any'])} at index {u['index']}" for k, u in early_hi.items())
      + ". Each is an epoch mean over 4-5 probes; per-probe shares are not logged, so a single early probe above the "
      "threshold is not excluded. The detector, which reads the mean, does not fire.")
    rows = [(k, m) for k in lr for m in by[k].get("matched_clocks") or []
            if m.get("ratio") is not None and m.get("steps_model_ratio") is not None]
    if rows:
        closer = sum(abs(math.log(m["ratio"] / m["c2_model_ratio"])) < abs(math.log(m["ratio"] / m["steps_model_ratio"]))
                     for _, m in rows)
        obs = [m["ratio"] for _, m in rows]
        sms = [m["steps_model_ratio"] for _, m in rows]
        p(f"- **The clock against the step count (LR 5e-4, descriptive).** In {closer} of {len(rows)} rows where both "
          f"models give a ratio, the observed ratio ({f(min(obs), 3)}-{f(max(obs), 3)}) is closer on a log scale to "
          f"the clock model's 1 than to the step-count model's {f(min(sms), 3)}-{f(max(sms), 3)}. So the summed LR, "
          f"not the step count, carries most of the transient, as the gate assumes. At the lower LR the share at a "
          f"matched clock tends to be larger (ratios up to {f(max(m['ratio'] for k in lr for m in by[k].get('matched_clocks') or [] if m.get('ratio') is not None), 3)}), "
          f"so there the gate opens later than the transient needs: conservative, not lenient.")
    pe_rows = [(k, m) for k in pe for m in by[k].get("matched_clocks") or [] if m.get("ratio") is not None]
    if pe_rows:
        first = [(k, m) for k, m in pe_rows if m["step"] == 50]
        later = [m["ratio"] / m["c2_model_ratio"] for k, m in pe_rows if m["step"] != 50 and m.get("c2_model_ratio")]
        p("- **The clock model at `PROBE_EVERY` 10 (descriptive).** At step 50 the observed ratios are "
          + ", ".join(f"{k} {f(m['ratio'], 3)}" for k, m in first)
          + f" against the c^2 model's {f(first[0][1]['c2_model_ratio'], 3) if first else 'n/a'}; at steps 100-200 the "
          f"observed ratio is {f(min(later), 3)}-{f(max(later), 3)} times the model's. One probe's run-to-run noise is "
          "not measured, and the twins ran on older code, so this is a description, not a test of the model.")
    p("")


def main():
    out = []
    p = out.append
    spec_sha = blob_sha("b9e799e8", "runs/experiments/monitor_v6/SPEC.md")
    add_sha = blob_sha("8b2315f7", "runs/experiments/monitor_v6/SPEC_addendum_1.md")
    pins = sorted({r["pin"] for r in ROWS})
    cells = R["cells"]
    pcs = [c for c in cells.values() if c["kind"] == "pc"]
    stress = R["stress"]
    held = R["held_out"]
    ws = R["weight_scaling"]
    gpu = R["gpu"]
    rules = CAL["rules"]
    ho = [c for c in cells.values() if c["kind"] == "heldout"]
    ho_ok = [c for c in ho if c["healthy"]]
    unverified = [c["id"] for c in cells.values() if not c["live_check"]["verified"]]

    p("# monitor_v6 (NT-421): REPORT")
    p("")
    p(f"- **Pre-registration:** `SPEC.md` (b9e799e8, sha256 {spec_sha[:16]}...) and `SPEC_addendum_1.md` (8b2315f7, "
      f"sha256 {add_sha[:16]}...), both committed alone: the SPEC before any GPU time and before the gate's code, the "
      f"addendum before the calibration.")
    p(f"- **v6:** `configs/monitor_thresholds_v6.yaml`, frozen alone in {R['v6_commit']}, sha256 (LF) `{R['v6_sha256']}`. "
      f"It is loaded by path (not registered by name). The GPU cells ran from the pinned commit "
      f"{', '.join(x[:8] for x in pins) or 'n/a'} (every run id carries it), with the live monitor on v6 in soft mode.")
    p("- **Code:** NT-426's gate (`min_lr_sum` in `grad_share_low` and `grad_share_high`), merged into `nt-421` in "
      "fa598ce9; nothing under `src/` or `tests/` changed on this branch.")
    p("- **Role:** experimenter-maths (D-077). QA: qa-deep. Not a verdict study: D-082 and D-070 do not apply (SPEC "
      "\"Readings\").")
    p("")

    # ------------------------------------------------------------------------------------------- answers in short
    p("## The answers in short")
    p("")
    m_h, fresh_h, med_h, hours_h = honest()
    p(f"- **Criterion 1 (the SPEC).** `grad_share_low` and `grad_share_high` are judged only at epochs that start after "
      f"the main optimizer has trained a summed LR of at least {CAL['min_lr_sum']:g} (the clock). The honest held-out "
      f"size for a 5% budget is m >= {m_h} healthy cells on new windows (about {hours_h:.1f} GPU-hours at this run's "
      f"median held-out wall of {secs(med_h)} in the slow regime, over the 3-hour cap, and over the stored year's "
      f"{fresh_h} fresh windows); this study runs what fits (SPEC \"The honest design\").")
    p(f"- **Calibration (analyses 1-2).** On the judged epochs of NT-356's 15 healthy probe-on cells, R_W (W = "
      f"{rules['grad_share_low']['W']}, k = {rules['grad_share_low']['k']}) gives the window statistics "
      f"{f(rules['grad_share_low']['order_statistic'])} (`grad_share_low`, "
      f"{', '.join(rules['grad_share_low']['most_extreme_window'])}) and "
      f"{f(rules['grad_share_high']['order_statistic'])} (`grad_share_high`, "
      f"{', '.join(rules['grad_share_high']['most_extreme_window'])}). The structural bounds bind on both, so v6's "
      f"`binance_timed` thresholds are {rules['grad_share_low']['threshold']:g} and "
      f"{rules['grad_share_high']['threshold']:g}, as the SPEC expected. In sample, neither detector fires on the 15 "
      f"cells (pass). v5 replayed with the merged code equals NT-356's record "
      f"({sum(c['compared'] for c in REG['cells'])} values, largest relative difference "
      f"{max(c['max_rel'] for c in REG['cells']):g}); the gated statistics equal the SPEC's JSON code "
      f"({CAL['cross_check_values']} values, largest relative difference {CAL['cross_check_max_rel']:g}).")
    for c in pcs:
        ev = c["v6"]["grad_share_low"]["evaluated_indices"]
        closed = [u for u in c.get("ungated") or [] if ev and u["index"] < ev[0]]
        opened = next((u for u in c.get("ungated") or [] if ev and u["index"] == ev[0]), None)
        p(f"- **Positive control (analysis 4): {'PASS' if c.get('pc_pass') else 'FAIL'}.** On the GPU, live, every v6 "
          f"`grad_share_low` alarm: {alarms_txt(c['v6']['grad_share_low']['live_fires'])}. The SPEC asks for alarm "
          "epoch 4 at step 172 and none before. The gate was closed at the probed epoch indices "
          + (", ".join(f"{u['index']} (clock {u['clock_start']:.4f})" for u in closed) or "none")
          + (f" and open from index {opened['index']} (clock {opened['clock_start']:.4f})" if opened else "")
          + ". v5 replayed on the same cell fires at indices "
          + (", ".join(str(x["index"]) for x in c["v5"]["grad_share_low"]["fires"]) or "none")
          + " (the SPEC expected 1-3).")
    if stress:
        fired = [k for k, v in stress.items() if any(v["v6_fired"].values()) or any(v["v6_fired_replay"].values())]
        p(f"- **Stress (analysis 5): {'PASS' if R['stress_pass'] else 'v6 is not shown to hold at ' + ', '.join(fired)}.**"
          f" " + "; ".join(f"{k} {v['window']} ({'PROBE_EVERY 10' if v['kind'] == 'pe10' else 'LR 5e-4'}): v6 fires "
                          f"{names_txt([n for n in GRAD if v['v6_fired'][n] or v['v6_fired_replay'][n]])}, v5 "
                          f"replayed fires {names_txt([n for n in GRAD if v['v5'][n]['fired']])}"
                          for k, v in stress.items()) + ".")
    else:
        p("- **Stress (analysis 5):** no stress cell finished.")
    for n in GRAD:
        h = held["v6"][n]
        p(f"- **Held out, v6 `{n}` (analysis 6):** {h['y']} of {h['m']} healthy held-out cells fire; p = "
          f"{f(h['p'], 3)}, so **{h['verdict'] or 'no cell'}**; Clopper-Pearson 95% {cp(h['cp95'])}.")
    p(f"- **Weight scaling (analysis 7): {'PASS' if ws['pass'] else 'FAIL'}** on {ws['cells']} healthy cells: every "
      f"cell fires `grad_share_low` at a core weight x0.001 and `grad_share_high` at x1000, for each core term"
      f"{'' if ws['pass'] else ' except ' + str(ws['fails'])}.")
    for n in GRAD:
        h5 = held["v5"][n]
        p(f"- **v5 on the new held-out cells (analysis 8), `{n}`:** {h5['y']}/{h5['m']} (p = {f(h5['p'], 3)}, CP 95% "
          f"{cp(h5['cp95'])}); pooled with NT-356's 3 held-out cells {h5['pooled_y']}/{h5['pooled_m']} "
          f"(p = {f(h5['pooled_p'], 3)}, CP 95% {cp(h5['pooled_cp95'])}).")
    p(f"- **GPU (analysis 9):** occupancy {secs(gpu['occupancy_s'])} of the {secs(CAP_S)} cap "
      f"({gpu['occupancy_s'] / 3600:.2f} h; {gpu['launches']} launches: "
      f"{', '.join(f'{v} {k}' for k, v in gpu['statuses'].items())}). "
      f"Not launched: {', '.join(gpu['not_launched']) or 'none'}.")
    p(f"- **Live check (analysis 3):** {sum(c['live_check']['verified'] for c in cells.values())} of {len(cells)} cells "
      f"verified line for line{'' if not unverified else '; unverified: ' + ', '.join(unverified)}.")
    p("")

    # ------------------------------------------------------------------------------------------- 1-2 calibration
    p("## Analyses 1-2: calibration and in sample (CPU, before any GPU cell)")
    p("")
    p("| detector | W | k | window statistic (window) | structural bound | binds | v6 threshold | stated budget | "
      "Beta 5%-95% |")
    p("|---|---|---|---|---|---|---|---|---|")
    for n in GRAD:
        r = rules[n]
        p(f"| `{n}` | {r['W']} | {r['k']} | {f(r['order_statistic'], 6)} ({', '.join(r['most_extreme_window'])}) | "
          f"{r['structural_bound']:g} | {r['binds']} | {r['threshold']:g} | {pct(r['stated_budget'])} | "
          f"{pct(r['beta_5_95'][0])}-{pct(r['beta_5_95'][1])} |")
    p("")
    wv = CAL["window_values"]
    p("Window statistics on the judged epochs (sorted, most extreme first):")
    p("")
    for n in GRAD:
        items = sorted(wv[n].items(), key=lambda kv: kv[1], reverse=(n == "grad_share_high"))
        p(f"- `{n}`: " + ", ".join(f"{k} {f(v)}" for k, v in items))
    p("")
    ins = CAL["in_sample_v6"]
    p("In sample (v6 replayed in soft mode on the 15 calibration cells), fired / evaluated: "
      + ", ".join(f"`{k}` {v['fired']}/{v['evaluated']}" for k, v in ins.items())
      + ". The pass rule is on the two `grad_share` detectors only; the others are v2's values, counted as information.")
    p("")
    p("v6 differs from v5 in these non-comment lines only: "
      + "; ".join(f"`{x.strip()}`" for x in CAL["non_comment_lines_not_in_v5"]) + ".")
    p("")

    # ------------------------------------------------------------------------------------------- 3 live check
    p("## Analysis 3: live check")
    p("")
    p("| cell | window | alarm lines (live / replay) | equal | largest relative value difference | judged epochs "
      "(replay = JSON code) | verified |")
    p("|---|---|---|---|---|---|---|")
    for c in cells.values():
        lc = c["live_check"]
        aud = "; ".join(f"{n.replace('grad_share_', '')} {v['replay']}" for n, v in lc["judged_audit"].items())
        p(f"| {c['id']} | {c['window']} | {lc['live_lines']} / {lc['replay_lines']} | {yn(lc['equal'])} | "
          f"{lc['max_rel_value']:g} | {aud} ({'equal' if lc['audit_equal'] else 'DIFFER'}) | "
          f"{'yes' if lc['verified'] else 'UNVERIFIED'} |")
    p("")

    # ------------------------------------------------------------------------------------------- 4 PC
    p("## Analysis 4: the positive control")
    p("")
    for c in pcs:
        p(f"- Cell `{c['cell']}` ({c['window']}, `LAMBDA_DIR_OUTER` 0.001, 4 epochs, preflight warn): "
          f"**{'PASS' if c.get('pc_pass') else 'FAIL'}**.")
        p(f"- Live v6 alarms: `grad_share_low` {alarms_txt(c['v6']['grad_share_low']['live_fires'])}; other detectors "
          f"that fired live: {', '.join(c['v6_other_fired']) or 'none'}.")
        p(f"- Judged epochs under v6: `grad_share_low` {c['v6']['grad_share_low']['evaluated_indices']}, "
          f"`grad_share_high` {c['v6']['grad_share_high']['evaluated_indices']}.")
        p(f"- v5 replayed on the PC: `grad_share_low` fires at {fires_txt(c['v5']['grad_share_low']['fires'])} (the "
          f"clock at the epoch's start); NT-356's 3-epoch twin under v5 at indices "
          f"{', '.join(str(x['index']) for x in c.get('twin_v5_grad_share_low_fires') or []) or 'none'}.")
        p("- Ungated per probed epoch (index, clock at start, probe steps, smallest core share (term), largest share "
          "(term)):")
        for u in c.get("ungated") or []:
            p(f"  - {u['index']}, {u['clock_start']:.4f}, {u['probe_steps']}, {pair_txt(u['min_core'])}, "
              f"{pair_txt(u['max_any'])}")
    p("")

    # ------------------------------------------------------------------------------------------- 5 stress
    p("## Analysis 5: stress cells")
    p("")
    for k, v in stress.items():
        c = next(x for x in cells.values() if x["label"] == k)
        cond = "PROBE_EVERY 10" if v["kind"] == "pe10" else "main LR 5e-4"
        p(f"### {k}: {v['window']}, {cond}")
        p("")
        p(f"- Healthy: {yn(v['healthy'])}{'' if v['healthy'] else ' (' + '; '.join(v['why_not']) + ')'}; live check "
          f"{'verified' if v['verified'] else 'UNVERIFIED'}; {c['epochs']} epochs, served weights: "
          f"{c['weights_source']}.")
        for n in GRAD:
            p(f"- v6 `{n}`: live fires {alarms_txt(c['v6'][n]['live_fires'])}, replay fires "
              f"{'yes' if v['v6_fired_replay'][n] else 'none'}; judged indices {c['v6'][n]['evaluated_indices']}; "
              f"worst judged {worst_txt(c['v6'][n]['worst'])}.")
        for n in GRAD:
            fl = c["v5"][n]["fires"]
            p(f"- v5 `{n}` (threshold {c['v5'][n]['threshold']:g}, replayed): "
              + ("fires at " + ", ".join(f"index {x['index']} (clock {x['clock_start']:.4f}, {f(x['value'])}, "
                                          f"{x['term']})" for x in fl) if fl else "does not fire")
              + f"; worst {worst_txt(c['v5'][n]['worst'])}.")
        p("- Ungated, every probed epoch (index, clock at start, probe steps, smallest core share (term), largest "
          "share (term)):")
        for u in c.get("ungated") or []:
            p(f"  - {u['index']}, {u['clock_start']:.4f}, {u['probe_steps']}, {pair_txt(u['min_core'])}, "
              f"{pair_txt(u['max_any'])}")
        p("- dir's trunk share at matched clocks against the twin (descriptive; the share of an epoch is its mean over "
          "its probes):")
        p("")
        p("  | step (twin step) | share (epoch, probes, mean probe clock) | twin share (mean probe clock) | ratio | "
          "clock (c^2) model's ratio | step-count model's ratio | LR halved |")
        p("  |---|---|---|---|---|---|---|")
        for m in c.get("matched_clocks") or []:
            na = "n/a (LR halved)" if m["lr_halved"] else "n/a"
            sm = ("same as the clock model (same LR)" if v["kind"] == "pe10"
                  else na if m.get("steps_model_ratio") is None else f(m["steps_model_ratio"], 3))
            mine = (f"{f(m['share'])} ({m['epoch']}, {m['probes_in_epoch']}, {f(m['clock_mean'], 3)})"
                    if m.get("epoch") is not None else f"not reached (the cell trained {c['epochs']} epochs)")
            p(f"  | {m['step']} ({m['twin_step']}) | {mine} | {f(m['twin_share'])} ({f(m['twin_clock_mean'], 3)}) | "
              f"{na if m['ratio'] is None else f(m['ratio'], 3)} | "
              f"{na if m.get('c2_model_ratio') is None else f(m['c2_model_ratio'], 3)} | {sm} | {yn(m['lr_halved'])} |")
        p("")
        if v["kind"] == "pe10":
            p(f"- Median epoch time from index 1: {f(c['epoch_seconds_median_from_1'])} s against the twin's "
              f"{f(c['twin_epoch_seconds_median_from_1'])} s (indicative: one cell each, different code and days).")
            p("")
    if stress:
        stress_what(p, stress, cells)

    # ------------------------------------------------------------------------------------------- 6 held out
    p("## Analysis 6: held out")
    p("")
    p(f"Healthy held-out cells: {len(ho_ok)} of {len(ho)} finished"
      + ("" if not held["unhealthy"] else "; unhealthy: " + "; ".join(f"{i} ({', '.join(w)})" for i, w in
                                                                         held["unhealthy"]))
      + ("" if not held["unverified"] else "; unverified: " + ", ".join(held["unverified"])) + ".")
    p("")
    p("| cell | window | epochs | served | judged indices | worst `grad_share_low` | worst `grad_share_high` | "
      "v6 fires (live) | other v6 detectors fired |")
    p("|---|---|---|---|---|---|---|---|---|")
    for c in ho:
        fires = [n for n in GRAD if c["v6"][n]["fired"]]
        p(f"| {c['id']} | {c['window']} | {c['epochs']} | {c['weights_source']} | "
          f"{c['v6']['grad_share_low']['evaluated_indices']} | {worst_txt(c['v6']['grad_share_low']['worst'])} | "
          f"{worst_txt(c['v6']['grad_share_high']['worst'])} | {', '.join(fires) or 'none'} | "
          f"{', '.join(c['v6_other_fired']) or 'none'} |")
    p("")
    p("| detector | m | y | p = P(Bin(m, 0.05) >= y) | verdict | Clopper-Pearson 95% | P(>= y) under BetaBin(m, 1, 15) |")
    p("|---|---|---|---|---|---|---|")
    for n in GRAD:
        h = held["v6"][n]
        p(f"| `{n}` | {h['m']} | {h['y']} | {f(h['p'], 3)} | {h['verdict'] or 'n/a'} | {cp(h['cp95'])} | "
          f"{f(h['betabin_tail_1_15'], 3)} |")
    p("")
    lows = [c["v6"]["grad_share_low"]["worst"]["value"] for c in ho_ok if c["v6"]["grad_share_low"]["worst"]]
    highs = [c["v6"]["grad_share_high"]["worst"]["value"] for c in ho_ok if c["v6"]["grad_share_high"]["worst"]]
    if lows and highs:
        p(f"The healthy held-out cells' worst judged values: `grad_share_low` from {f(min(lows))} to {f(max(lows))} "
          f"(median {f(statistics.median(lows))}) against the threshold {rules['grad_share_low']['threshold']:g}; "
          f"`grad_share_high` from {f(min(highs))} to {f(max(highs))} (median {f(statistics.median(highs))}) against "
          f"{rules['grad_share_high']['threshold']:g}. The calibration cells' ranges: `grad_share_low` "
          f"{f(min(wv['grad_share_low'].values()))}-{f(max(wv['grad_share_low'].values()))}, `grad_share_high` "
          f"{f(min(wv['grad_share_high'].values()))}-{f(max(wv['grad_share_high'].values()))}.")
        p("")
    p("Every other v6 detector on the healthy held-out cells (fired / evaluated; v2's values): "
      + ", ".join(f"`{n}` {v['fired']}/{v['evaluated']}" for n, v in held["v6_other"].items()) + ".")
    p("")
    if ho_ok:
        held_what(p, held, ho_ok, rules)

    # ------------------------------------------------------------------------------------------- 7 weight scaling
    p("## Analysis 7: CPU weight scaling at the judged epochs")
    p("")
    p(f"{ws['cells']} healthy cells (the 15 calibration cells and the healthy held-out cells). The factor is the most "
      "lenient one over a cell's judged epochs (v6) or its probed epochs (v5): `grad_share_low` fires for a weight "
      "factor below it, `grad_share_high` above it. Median [min, max]:")
    p("")
    p("| term | v6 low | v5 low | v6 high | v5 high |")
    p("|---|---|---|---|---|")

    def mm(s):
        return "n/a" if not s.get("n") else f"{f(s['median'], 3)} [{f(s['min'], 3)}, {f(s['max'], 3)}]"
    for t, v in ws["table"].items():
        p(f"| {t} | {mm(v['v6_low'])} | {mm(v['v5_low'])} | {mm(v['v6_high'])} | {mm(v['v5_high'])} |")
    p("")
    p(f"Pass rule (x0.001 fires low and x1000 fires high, every cell and core term): "
      f"**{'PASS' if ws['pass'] else 'FAIL'}**{'' if ws['pass'] else ': ' + str(ws['fails'])}.")
    p("")

    # ------------------------------------------------------------------------------------------- 8 v5
    p("## Analysis 8: v5 on the new held-out cells (information for the registration decision)")
    p("")
    p("| detector | y/m (new) | p | CP 95% | pooled with NT-356's 3 | pooled p | pooled CP 95% |")
    p("|---|---|---|---|---|---|---|")
    for n in GRAD:
        h5 = held["v5"][n]
        p(f"| `{n}` | {h5['y']}/{h5['m']} | {f(h5['p'], 3)} | {cp(h5['cp95'])} | {h5['pooled_y']}/{h5['pooled_m']} | "
          f"{f(h5['pooled_p'], 3)} | {cp(h5['pooled_cp95'])} |")
    p("")
    v5_low_cells = [(c["id"], [(x["index"], round(x["clock_start"], 4)) for x in c["v5"]["grad_share_low"]["fires"]])
                    for c in ho_ok if c["v5"]["grad_share_low"]["fired"]]
    p("v5's `grad_share_low` fires on the healthy held-out cells (cell: (index, clock)): "
      + ("; ".join(f"{i}: {x}" for i, x in v5_low_cells) or "none") + ".")
    p("")

    # ------------------------------------------------------------------------------------------- 9 GPU
    p("## Analysis 9: GPU time and the machine")
    p("")
    p(f"- Occupancy {secs(gpu['occupancy_s'])} ({gpu['occupancy_s'] / 3600:.2f} h) of the {secs(CAP_S)} cap (launch "
      f"cap {secs(LAUNCH_CAP_S)}); sum of process walls {secs(gpu['sum_of_walls_s'])}; {gpu['launches']} launches.")
    by_kind = {}
    for r in ROWS:
        by_kind.setdefault(r["kind"], []).append(float(r["wall_s"]))
    p("- Process walls by kind (min-max, n): " + "; ".join(
        f"{k} {min(v):.0f}-{max(v):.0f} s (n {len(v)})" for k, v in by_kind.items()) + ".")
    regimes = {}
    for c in cells.values():
        g = c["gpu_regime"] or "n/a"
        util = re.search(r"(\d+)% util", g)
        call = re.search(r"synced call ([\d.]+) us", g)
        regimes.setdefault(g.split(",")[0], []).append(
            (c["id"], int(util.group(1)) if util else None, float(call.group(1)) if call else None))
    p("- `gpu_regime` (env.json, NT-416), read once at each cell's start, by link state:")
    for k, v in regimes.items():
        us = [x[1] for x in v if x[1] is not None]
        cs = [x[2] for x in v if x[2] is not None]
        p(f"  - {k}: {len(v)} of {len(cells)} cells"
          + (f"; GPU utilisation at the reading {min(us)}-{max(us)}%" if us else "")
          + (f"; synced call {min(cs):.0f}-{max(cs):.0f} us" if cs else "")
          + ("" if len(v) == len(cells) else f" ({', '.join(x[0] for x in v)})") + ".")
    pcie = sorted({r["pcie_min"] for r in ROWS if r.get("pcie_min")})
    mem = [float(r["gpu_mem_peak_mib"]) for r in ROWS if r.get("gpu_mem_peak_mib")]
    p(f"- The driver's nvidia-smi log during the cells: the lowest PCIe link seen {', '.join(pcie) or 'n/a'}; the "
      f"peak GPU memory used {min(mem):,.0f}-{max(mem):,.0f} MiB." if mem else "- No nvidia-smi log.")
    p("")

    # ------------------------------------------------------------------------------------------- deviations
    p("## Deviations and notes")
    p("")
    p("- **Matched clocks at `PROBE_EVERY` 10 (analysis 5) use epoch means.** `metrics.jsonl` logs each share as the "
      "mean over the epoch's probes; no per-probe share is stored. So the SPEC's \"S1 and S3 at the same steps 50, 100, "
      "150 and 200\" is read as the epochs that hold those steps (indices 1-4): 4-5 probes each, against the twin's one "
      "probe. The table prints both sides' mean probe clocks and the ratio that the SPEC's c^2 model expects from those "
      "clocks alone, so the step-50 row (clocks 0.05-0.08 against 0.05) is read against that model ratio, not against 1. "
      "Descriptive only, as the SPEC says; no pass rule uses it.")
    p("- **A launch gate beyond the SPEC.** The lead's brief added \"no full `pytest -n` suite running\" to the SPEC's "
      "gates. Its first version (e8495902) also blocked a targeted `pytest <files> -n 4` of another agent; 433c60eb "
      "narrowed it to a full suite (no test file or node argument), as the lead's brief reads it (NT-428), before the "
      "first launch. Every cell ran under 433c60eb's gates; no SPEC rule changed.")
    an_added = git("log", "--diff-filter=A", "--format=%h %ad", "--date=format:%Y-%m-%dT%H:%M:%S", "--",
                   "runs/experiments/monitor_v6/analyze_v6.py").splitlines()
    an_commit, an_time = an_added[-1].split(" ", 1) if an_added else ("n/a", "n/a")
    ends = [r["end_local"] for r in ROWS if r.get("end_local")]
    p(f"- **`analyze_v6.py` was committed after its first use,** against SPEC \"Order\" 3 (\"each committed before its "
      f"first use\"). The driver's pin ({', '.join(x[:8] for x in pins) or 'n/a'}) forbade any commit while the cells "
      f"ran, from the first launch at {min(r['start_local'] for r in ROWS)} to the last cell's end at "
      f"{max(ends) if ends else 'n/a'}. So the script ran uncommitted on the partial cells, as a check during the run, "
      f"and was committed in {an_commit} at {an_time}, after the driver stopped and before its final run, which wrote "
      "`analysis/`. After the first stress cell it gained descriptive columns only: the mean probe clock, the c^2 and "
      "step-count models' ratios, and the live alarm lines. The stress pass also reads the replayed fires, as SPEC "
      "analysis 5 says (\"live and replayed\"). No pass rule, threshold or statistic of the SPEC changed; the commit "
      "message says so. So QA can check the script only against the SPEC, not against a version committed before any "
      "result was seen.")
    reruns = [r for r in ROWS if r.get("retry_of")]
    manual = [r for r in ROWS if r.get("manual_stop")]
    findings = [r for r in ROWS if r["status"] not in ("done", "manual_stop") and r.get("infra") == "0"]
    p(f"- **Machine re-runs:** {len(reruns)}"
      + ("" if not reruns else " (" + ", ".join(f"{r['item']} after launch {r['retry_of']}" for r in reruns) + ")")
      + f". **Manual stops:** {len(manual)}"
      + ("" if not manual else " (" + "; ".join(f"{r['item']}: {r['manual_stop']}" for r in manual) + ")")
      + f". **Findings (failures not caused by the machine):** {len(findings)}"
      + ("" if not findings else " (" + "; ".join(f"{r['item']}: {r['status']} {r.get('error', '')}" for r in findings)
         + ")") + ".")
    stops = [x for x in LOG if any(k in x for k in ("budget rule", "window:", "every item closed", "STOP"))]
    p(f"- **How the driver ended:** {stops[-1] if stops else 'see the log below'}. A cut of the held-out list by the "
      f"budget or the window is not a deviation (SPEC \"Deviations\"); the items not launched are listed above.")
    p("- **The twins ran on NT-356's code** (e316be94), so a stress cell's difference from its twin mixes code drift, "
      "the fast path's run-to-run noise and the changed knob (SPEC \"The cells\").")
    p("- **The machine's slow regime** (NT-415, question N): every cell's `gpu_regime` is listed in analysis 9; the walls "
      "and epoch times here are slow-regime numbers and are not D-018 measurements.")
    p("")

    # ------------------------------------------------------------------------------------------- limits
    m_low = held["v6"]["grad_share_low"]["m"]
    p("## What this cannot show")
    p("")
    p(f"- **The held-out rate at 5%.** With m = {m_low} healthy held-out cells, the test catches gross misses only "
      f"(SPEC power table); the Clopper-Pearson upper ends above are the rates it excludes at 95%. Stating \"at most "
      f"5%\" needs m >= {m_h} cells on new windows: about {hours_h:.1f} GPU-hours at this run's median held-out wall "
      f"in the slow regime, more than the 3-hour cap, and more fresh windows than the stored year's {fresh_h} (STATUS "
      f"question B).")
    p("- **Exchangeable windows of one year** (2025-10 to 2026-10): each fresh window shares about 25 of its 30 training "
      "days with a neighbouring grid's window, some of them calibration windows, so the held-out cells are not "
      "independent draws of a new year.")
    p("- **Other settings.** `PROBE_EVERY` 10 and main LR 5e-4 are two windows each: evidence, not a rate. Main LRs of "
      "2.5e-4 and below are in effect never judged within 14 epochs. On other layouts the gate applies but the "
      "thresholds stay v2's placeholders. Other networks and the deterministic path are not covered.")
    pc_vs = sorted({int(a[2]) for c in pcs for a in c.get("live_alarms", []) if a[0] == "value_share_low"
                    and a[1] in ("soft", "hard")})
    gate_idx = sorted({c["v6"]["grad_share_low"]["evaluated_indices"][0] for c in ho_ok
                       if c["v6"]["grad_share_low"]["evaluated_indices"]})
    p(f"- **A delay.** `grad_share_*` see nothing before the clock reaches {CAL['min_lr_sum']:g}: the start of epoch "
      f"index {', '.join(map(str, gate_idx)) or 'n/a'} at the default LR (the held-out cells' first judged epoch). The "
      "preflight census and the value-share detectors still see the weights at the start"
      + (f" (on the PC, `value_share_low` fired live at alarm epochs {pc_vs})." if pc_vs else "."))
    p("- **Sensitivity** to defects other than a loss weight (analysis 7, CPU) or the PC's dead-direction weight (GPU, "
      "one window).")
    p("- **The clock model** (the share as a function of the summed LR) is tested descriptively on four windows; the "
      "run-to-run noise of one epoch's share is not measured.")
    p("")

    # ------------------------------------------------------------------------------------------- for the lead
    p("## For the lead")
    p("")
    p("- **Registration.** v6 is frozen and loaded by path; registering it by name, or as the trainer's default, is the "
      "lead's decision (criterion 3). v2 stays the default (D-081, D-083).")
    p("- **NT-431** (from NT-426's QA): `scripts/calibrate_monitor.py` does not write `min_lr_sum`, and a negative, NaN, "
      "infinite, boolean or non-numeric `min_lr_sum` is refused at the first probed epoch rather than when the file "
      "loads. v6's value (0.125) is a valid float, so neither touches this study.")
    if gpu["not_launched"]:
        left = LAUNCH_CAP_S - gpu["occupancy_s"]
        ho_walls = [float(r["wall_s"]) for r in ROWS if r["kind"] == "heldout" and r["status"] == "done"]
        need = len(gpu["not_launched"]) * statistics.median(ho_walls) if ho_walls else None
        p(f"- **Items not launched:** {', '.join(gpu['not_launched'])}. The stated cap is spent: the launch cap leaves "
          f"{secs(left)}, less than the driver's projection for a held-out cell (the longest held-out wall, "
          f"{secs(max(ho_walls))}; the walls ran {secs(min(ho_walls))}-{secs(max(ho_walls))}), so the committed driver "
          f"stops at once by its budget rule. The {len(gpu['not_launched'])} items need about "
          + (f"{need / 3600:.1f} GPU-hours more at the median held-out wall, {(gpu['occupancy_s'] + need) / 3600:.1f} "
             f"hours in all" if need else "n/a")
          + ": past the 3-hour cap, so the owner's decision (OPERATING_MODEL \"Escalate to the owner\"). With a grant, "
          "an addendum states the new cap and the driver's cap constant changes to it, both committed alone before the "
          "next launch; the driver then resumes at the first open item (`driver.py --not-after <end of the window>` in "
          f"this worktree). The resumed cells run the same code, apart from the driver's cap, only if `git diff --quiet "
          f"{pins[0][:8] if pins else '433c60eb'} HEAD -- src configs scripts runs/experiments/monitor_v6/machine.py "
          "runs/experiments/monitor_v6/order.json runs/experiments/monitor_v6/cell_specs` is empty; their run ids "
          "carry the new HEAD, which the driver records as its pin.")
    p("")

    # ------------------------------------------------------------------------------------------- launches and log
    p("## The launches")
    p("")
    p("| launch | item | window | start (local) | status | wall s | cell |")
    p("|---|---|---|---|---|---|---|")
    for r in ROWS:
        p(f"| {r['launch']} | {r['item']} | {r['window']} | {r['start_local']} | {r['status']} | "
          f"{float(r['wall_s']):.0f} | `{r['cell_dir']}` |")
    p("")
    p("## The driver's log (start, control, stops and findings)")
    p("")
    p("```")
    for line in LOG:
        if any(k in line for k in ("STOP", "FINDING", "PC ", "budget rule", "window:", "every item closed",
                                   "driver start", "pin changed", "refusing", "re-run", "manual")):
            p(line)
    p("```")
    p("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
