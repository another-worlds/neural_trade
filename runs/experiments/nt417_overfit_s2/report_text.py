"""nt417_overfit_s2: the REPORT's text, built from the run files (D-074 point 4: no number in a report is typed by hand).

Every number below comes from results.json (analyze.py), cells_wall.tsv and driver_log.txt (driver.py),
identity_check.json, preflight_check.json, or git; the tables are report_tables.py's. The words are the experimenter's.
Written after the results were read (the REPORT always is); it changes no number and no rule.

Run (Git Bash): PYTHONIOENCODING=utf-8 python report_text.py > <path>     (the lead writes REPORT.md from it)
"""
import contextlib
import csv
import io
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

import report_tables

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
R = json.load(open(HERE / "results.json", encoding="utf-8"))
IDC = json.load(open(HERE / "identity_check.json", encoding="utf-8"))
P = json.load(open(HERE / "preflight_check.json", encoding="utf-8"))
ROWS = list(csv.DictReader(open(HERE / "cells_wall.tsv", encoding="utf-8"), delimiter="\t"))
LOG = (HERE / "driver_log.txt").read_text(encoding="utf-8").splitlines()


def git(*a):
    return subprocess.run(["git", *a], cwd=WT, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def ci(x, k=4):
    return f"{x['mean']:+.{k}f} [{x['lo']:+.{k}f}, {x['hi']:+.{k}f}]"


def sh(x):
    return f"{x['point']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]"


def pct(x):
    return f"{100 * x['mean']:+.2f} [{100 * x['lo']:+.2f}, {100 * x['hi']:+.2f}]"


def t(line):
    return datetime.fromisoformat(line.split(" ", 1)[0])


rules, sec, lev, mat, cost = R["rules"], R["secondary"], R["levels"], R["material"], R["cost"]
t90, cmp_ = rules["train90"], rules["compact"]
s90, c90 = sec["train90@train90_folds"], sec["control@train90_folds"]
scm, ccm = sec["compact@compact_folds"], sec["control@compact_folds"]
g90_pos = sum(1 for v in [R["cells"]["train90"][str(f)]["dir"] - R["cells"]["control"][str(f)]["dir"] for f in t90["folds"]]
              if v > 0)
gcm_pos = sum(1 for v in [R["cells"]["compact"][str(f)]["dir"] - R["cells"]["control"][str(f)]["dir"]
                          for f in cmp_["folds"]] if v > 0)
tail_line = next(ln.split(" ", 1)[1] for ln in LOG if ln.split(" ", 1)[-1].startswith("tail:"))
end_line = next(ln.split(" ", 1)[1] for ln in LOG if "driver end" in ln)
span = (t(LOG[-1]) - t(LOG[0])).total_seconds()
walls = sum(float(r["wall_s"]) for r in ROWS)
waits = sum(float(r["wait_s"]) for r in ROWS)
busy = [ln for ln in LOG if "machine busy" in ln]
busy_commit = sum(1 for ln in busy if (m := re.search(r"'commit_gb': ([0-9.]+)", ln)) and float(m.group(1)) >= 55)
busy_pytest = sum(1 for ln in busy if re.search(r"'pytest_n': \[\d", ln))
first_launch = min(r["start_local"] for r in ROWS)
cell_sha = sorted({r["cell_dir"].split("-")[1] for r in ROWS})
src_same = all(git("diff", "--stat", "4f2e646a", s, "--", "src") == "" for s in cell_sha)
scripts_commit = git("log", "--diff-filter=A", "--format=%h %cI", "--", str(HERE / "driver.py")).splitlines()[-1]
att = IDC["arms"]["control"]["attempts"][-1]
n_arrays = re.search(r"compared (\d+) arrays", json.dumps(att["verify"].get("summary", ""))
                     + (HERE / att["verify"]["log"].replace("\\", "/")).read_text(encoding="utf-8", errors="replace"))
pcfg = P["configurations"]
paired = [(a, k, v["paired_vs_control"]) for a in ("train90", "compact") for k, v in sec[f"{a}@{a}_folds"].items()
          if isinstance(v, dict) and v.get("paired_vs_control")]
excl0 = [(a, k) for a, k, p in paired if p["lo"] > 0 or p["hi"] < 0]
ds10 = {a: R["cells"][a]["-10"].get("direction_signal") for a in ("control", "compact")}
pa = cost["per_arm"]
ratio90 = pa["train90"]["wall_s_median"] / pa["control"]["wall_s_median"]
ratiocm = pa["compact"]["wall_s_median"] / pa["control"]["wall_s_median"]
y90 = sec["yardstick_train90"]


def fit(s, k):
    return s[k]["mean"]


out = []
w = out.append
w("# nt417_overfit_s2: REPORT (funnel stage 2 for NT-417: more training data or less capacity, against the "
  "overfitting from the first steps)")
w("")
w(f"- **SPEC:** `SPEC.md`, committed alone in b776b820 before any GPU time. The scripts (driver, analysis, figure, card, "
  f"tables) were committed in {scripts_commit.split()[0]} at {scripts_commit.split()[1][11:19]}, before the first "
  f"launch at {first_launch[11:]}.")
w(f"- **Code:** every new cell ran on commit {', '.join(cell_sha)}, whose `src/` "
  f"{'equals' if src_same else 'DIFFERS FROM'} 4f2e646a's. The 7 reused control cells ran on "
  f"{IDC['stored_src']['src_equals']}'s `src/`; the "
  f"identity check below shows the two train the golden record identically.")
w("- **Stage 2 of the funnel** (D-072): 1 seed, the fast path. A pass would be a lead, not a win (D-084).")
w("")
w("## The answer")
w("")
w(f"- **train90** (a 90-day training block, 3x control's): **{t90['label']}**. The mean d is "
  f"{ci(t90['d'])} on {t90['n']} folds, {t90['d']['pos']} of {t90['d']['n']} above 0. The mean is below the +0.010 "
  f"minimum effect, and the interval holds both 0 and +0.010, so the screen makes no claim (SPEC \"What the screen "
  f"can claim\").")
w(f"- **compact** (no attention, mean pooling: no weights tied to a window position): **{cmp_['label']}**. The mean d "
  f"is {ci(cmp_['d'])} on {cmp_['n']} folds, {cmp_['d']['pos']} of {cmp_['d']['n']} above 0. A gain of +0.010 in h1 "
  f"CRPSS is excluded at 95% on this layout.")
w(f"- **train60** (a 60-day block) **did not run.** The driver's tail rule: \"{tail_line}\".")
w(f"- **No arm passes.** No default changes and no stage 3 follows. The hub card shows "
  f"{R['card_arm']} -> {R['card_verdict']} (SPEC \"The pass rule\": the passing arm with the largest d, else train90).")
w(f"- **Every new cell trained** ({cost['launches']} launches, failed {len(cost['failed_launches'])}, no re-run). Every "
  f"cell ran under `PREFLIGHT: block` and passed; no collapse ({json.dumps(R['collapse'])}).")
w(f"- **GPU time:** {cost['gpu_time_min']:.1f} of {cost['cap_min']} summed cell-minutes, one cell at a time.")
w("")
w("## What the arms did (exploratory; the served points and the secondaries decide nothing)")
w("")
w(f"- **train90 trains to a later point in steps, not in epochs.** Its served epoch is "
  f"{s90['served']['per_fold']} on folds {t90['folds']} ({s90['served_e1_count']} at epoch 1), control's "
  f"{c90['served']['per_fold']}. In training steps that is a median {s90['served_steps']['median']:g} against "
  f"{c90['served_steps']['median']:g}. On the folds served at epoch 1, no better point inside the first epoch is "
  f"tested: the early stopping looks once per epoch.")
w(f"- **train90's direction rose on {g90_pos} of {len(t90['folds'])} folds:** g = {ci(t90['g'])} in the mean AUC of "
  f"h0-h2 (the SPEC's guard), with h1 AUC {ci(s90['auc_h1']['paired_vs_control'])} and h2 AUC "
  f"{ci(s90['auc_h2']['paired_vs_control'])}. Its h1 sigma is more dispersed: sigma_dispersion "
  f"{ci(s90['sigma_dispersion_h1']['paired_vs_control'])}. These are a guard and secondaries, 1 seed, on set A's "
  f"folds, which earlier screens used.")
w(f"- **compact memorises less, and its forecast barely moves.** From the served epoch to the stop, its validation "
  f"CRPS rises by a factor of {fit(scm, 'fit_val_stop_over_served'):.3f} against control's "
  f"{fit(ccm, 'fit_val_stop_over_served'):.3f}. At the stop its training direction loss is "
  f"{fit(scm, 'train_dir_stop'):.3f} against {fit(ccm, 'train_dir_stop'):.3f}, and its validation direction loss "
  f"{fit(scm, 'val_dir_stop'):.3f} against {fit(ccm, 'val_dir_stop'):.3f} (means). It is served later: a median "
  f"{scm['served_steps']['median']:g} steps against {ccm['served_steps']['median']:g}. Yet h1 CRPSS moves by "
  f"{cmp_['d']['mean']:+.4f}, and its direction g is {ci(cmp_['g'])} ({gcm_pos} of {len(cmp_['folds'])} folds above "
  f"0).")
w(f"- **Multiplicity:** of the {len(paired)} paired secondary intervals in the tables below, {len(excl0)} exclude 0: "
  f"{', '.join(f'{a} {k}' for a, k in excl0)}. About {0.05 * len(paired):.1f} would by chance alone at 95%, and the "
  f"three AUCs of one arm share most of their information.")
sv = {a: sec[f"{a}@{a}_folds"]["served"]["per_fold"] for a in ("train90", "compact")}
svc = sorted(set(c90["served"]["per_fold"]) | set(ccm["served"]["per_fold"]))
w(f"- **Served epochs against the SPEC's expectation** (train90 and train60 about 1-2, control 2, compact 2-4): "
  f"train90 {min(sv['train90'])}-{max(sv['train90'])}, control {min(svc)}-{max(svc)}, compact "
  f"{min(sv['compact'])}-{max(sv['compact'])}.")
w(f"- **The levels:** on its folds train90 closes {lev['train90']['share_of_gap_closed']:.2f} of control's gap to "
  f"HAR in crpss_c, compact {lev['compact']['share_of_gap_closed']:.2f}. Both arms still trail rv_gauss and HAR there.")
w(f"- **The yardstick shift of train90:** its stored h1 CRPSS minus crpss_c is {ci(y90['shift_stored_minus_c'])}, and "
  f"its const_var CRPS ratio per fold is {min(y90['const_var_ratio_h1']):.4f} to {max(y90['const_var_ratio_h1']):.4f}. "
  f"The stored CRPSS of a data arm is not comparable with control's; the primary uses crpss_c.")
w(f"- **Fold -10:** the temperature fit found no direction signal at h1 and h2 for control "
  f"({json.dumps(ds10['control'])}) and compact ({json.dumps(ds10['compact'])}) alike: a property of the fold (D-066).")
w("")
w("## Tables (report_tables.py, from results.json)")
w("")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    report_tables.main()
w(buf.getvalue().rstrip())
w("")
w("## The material line, read")
w("")
m90, mc90, b90 = mat["train90"], mat["control@train90"], mat["BH_train90"]
w(f"- At cost 0, train90's default strategy makes a net Sharpe of {sh(m90['sharpe_c0'])}, control on the same folds "
  f"{sh(mc90['sharpe_c0'])}, and buy-and-hold {sh(b90['sharpe_c0'])}. The paired difference to control, "
  f"{ci(mat['train90_minus_control_sharpe_c0'], 2)}, is descriptive and decides nothing.")
w(f"- At 10 bps per side every network row loses: train90 {pct(m90['pnl_block_c10'])}% per block at "
  f"{m90['trades_block_c10']:.0f} trades per block, with a gross edge of {m90['gross_edge_bps_c10']['mean']:+.2f} bps "
  f"per trade against 20 bps of round-trip cost. compact: {pct(mat['compact']['pnl_block_c10'])}%. Buy-and-hold keeps "
  f"{pct(b90['pnl_block_c10'])}% (question L).")
w("")
w("## Cost")
w("")
w(f"- **GPU time:** {cost['gpu_time_s']:.0f} s = {cost['gpu_time_min']:.1f} summed cell-minutes of "
  f"{cost['cap_min']}, in {cost['launches']} launches, one at a time. The 2-slot gain g is not measured "
  f"(results.json records g = {cost['two_slot_gain']:g} for {cost['slots']} slot).")
w(f"- **Walls:** a train90 cell takes a median {pa['train90']['wall_s_median']:.0f} s, {ratio90:.2f}x a control "
  f"cell's {pa['control']['wall_s_median']:.0f} s; compact {pa['compact']['wall_s_median']:.0f} s "
  f"({ratiocm:.2f}x). Steps per epoch, measured from each cell's steps.jsonl, equal the SPEC's: "
  f"{json.dumps(R['checks']['steps_per_epoch_measured'])}.")
w(f"- **Memory:** the commit charge rose during a cell by a median {pa['train90']['commit_rise_gb_median']:.1f} GB for "
  f"train90, {pa['control']['commit_rise_gb_median']:.1f} GB for control and "
  f"{pa['compact']['commit_rise_gb_median']:.1f} GB for compact; the SPEC estimated 1-2 GB more for a 90-day cell, not "
  f"measured then. These readings include other processes on the machine (the implementer's tests ran between and "
  f"beside the cells). The peak was {max(p['commit_gb_peak_max'] for p in pa.values()):.1f} GB; C: never fell below "
  f"{cost['machine']['c_free_gb_min']} GB free; the GPU memory peaked at {cost['machine']['fb_mb_max']:.0f} MB.")
w(f"- **Waits:** the driver ran from {t(LOG[0]):%H:%M:%S} to {t(LOG[-1]):%H:%M:%S} ({span / 60:.1f} min). The cells "
  f"ran {walls / 60:.1f} min of it ({walls / span:.1%}); {waits / 60:.1f} min went to the launch gate. The gate waited "
  f"{len(busy)} times, {busy_pytest} of them for a pytest run with -n and {busy_commit} for the commit charge (the "
  f"SPEC's gate, after RUNBOOK: a GPU cell launches only while no full suite runs).")
w(f"- **PCIe link:** {', '.join(cost['machine']['pcie'])} at every launch and every minute: the machine's slow regime "
  f"(NT-415, question N). Every wall here is a slow-regime wall.")
rec, ver = att["record"], att["verify"]
pf_walls = ", ".join(f"{n} {pcfg[n]['runs'][-1]['wall_s']} s{' (from the cache)' if pcfg[n]['runs'][-1]['cached'] else ''}"
                     for n in ("train60", "train90", "compact"))
w(f"- **CPU work, not GPU time:** the identity check's record {rec['wall_s']:.1f} s and verify {ver['wall_s']:.1f} s "
  f"(peak commit {rec['commit_gb_peak']} and {ver['commit_gb_peak']} GB), the preflight censuses "
  f"{pf_walls}, the rescore and "
  f"the analysis.")
w("")
w("## Checks")
w("")
w(f"- **Identity** ({IDC['verdict']}): the golden record of the stored cells' code (`{Path(IDC['stored_src']['repo']).name}`"
  f" at {IDC['stored_src']['head'][:8]}, `src/` = {IDC['stored_src']['src_equals']}) and of this worktree's "
  f"({IDC['own_src']['head'][:8]}) are equal in {n_arrays.group(1) if n_arrays else 'all'} arrays at atol 0, rtol 0.")
w(f"- **Preflight** ({P['verdict']}): " + "; ".join(
    f"{n}: {pcfg[n]['decision']}, {pcfg[n]['runs'][-1]['n_violations']} violations, "
    f"{pcfg[n]['runs'][-1]['n_warnings']} warnings, census key {pcfg[n]['runs'][-1]['key'][:12]}"
    f"{' (cached)' if pcfg[n]['runs'][-1]['cached'] else ''}" for n in ('train60', 'train90', 'compact'))
  + ". The LR-band check (advisory): " + ", ".join(
    f"{n} {pcfg[n]['lr_band']['record']['status']}" for n in ('train60', 'train90', 'compact')) + ".")
w(f"- **The analysis** ({json.dumps({k: v for k, v in R['checks'].items() if k != 'steps_per_epoch_measured'})}): every "
  f"new cell's config and blocks equal control's of its fold outside the arm's keys; the references agree; control's "
  f"and compact's stored h1 CRPSS are recomputed from crpss_c to 1e-12; at cost 0 the rescore reproduces the stored "
  f"backtests to {mat['check_c0_reproduces_stored_backtest_max_abs_diff']:.3g}.")
w("")
w("## Deviations from the SPEC")
w("")
w("1. **One cell at a time** (the lead, 2026-12-09, before the first launch): NT-356 measured that two cells in "
  "parallel over-fill the GPU memory on this layout (branch nt-356, `runs/experiments/monitor_v5/REPORT.md`, "
  "\"Deviations\" 1). So the second slot, its F1 memory check and the 2-slot gain g were not used; GPU time is the sum "
  "of the walls, which with one slot equals the union of the launch intervals.")
w("2. **The cap's reading.** The lead read the cap as 180 summed cell-minutes, train60 only if the core left room. The "
  "SPEC said that under a summed reading \"the tail does not run\"; the driver applied the tail rule instead. With one "
  "slot the two readings coincide, and train60 did not run under either.")
w("3. **The new control cells' config check** compares them with the stored fold -8 control cell and frees "
  "`FOLD_INDEX` (it must equal the cell's fold), besides the paths. The SPEC said \"differ in the paths only\", which "
  "no cell of another fold can meet.")
w("4. **After the results were read:** `analyze.py`'s check `steps_per_epoch_equals_spec` was fixed to skip an arm "
  "without cells (it read false only because train60 has none); `figure.py` draws one line per distinct pair of served "
  "steps with its fold count, and puts train60's note in paper coordinates with the driver log's tail line. No number "
  "and no rule changed.")
w("5. **The figure's PNG** comes from `figure.py`'s `render_png`, not `leaderboard_fig.write_png`: on this machine "
  "Edge's launcher returns before the headless browser has written the PNG, so `write_png` finds no file, deletes the "
  "page under the browser and returns False every time (a finding for the lead; `src/` is not this study's to edit). "
  "`render_png` passes the same arguments and waits for the file.")
w("")
w("## What it means (SPEC \"What a pass would mean\": no arm passes)")
w("")
w("- **compact:** removing the time-tied weights is not a lever of +0.010 in h1 CRPSS on this layout, though it cuts "
  "the memorisation the stop-over-served ratios show. This is the screen result for NT-105 point (3) (off-plan, "
  "D-077) at that effect on this layout.")
w("- **train90:** undecided. Three times the data moved the served point later in steps and did not reach the "
  "minimum effect in mean. A stage 3 of a long block cannot run on this file (SPEC: only 4 of the 5 never-scored "
  "blocks hold a 90-day training block); it needs question B's data.")
w("- **train60:** no outcome.")
w("- **Next candidates** (SPEC): the objective (the direction term memorises most), dropout (no Config field), a "
  "smaller trunk (`gru_small` lacks `VARIANCE_CONTEXT`). train90's direction and sigma-dispersion secondaries are "
  "exploratory leads for the lead to weigh, not results.")
w("")
w("## Not claimed, not verified")
w("")
w("- No verdict; 1 seed; the shared LR (1e-3) is untested per arm; the fast cuDNN path, not the deterministic one.")
w("- For compact, which of its two switches carries what effect.")
w("- Anything on other layouts, the reference setup, the long file, or knobs outside the arms.")
w("- The commit rise of a 90-day cell alone: the readings include other processes.")
w("- The hub card's check ran against this text (`make_card.py <text>`), not against REPORT.md itself.")
w("")
w("## Tries")
w("")
w("- This screen: 2 arms ran (train90, compact), each with 1 decided hypothesis on 1 primary, 1 direction guard and 1 "
  "collapse check; train60 did not run. Set A's blocks carried earlier tries (SPEC \"Tries\").")
w("")
w("## Files")
w("")
w("- `SPEC.md`, `spec_inputs.*`, `make_cell_specs.py`, `cell_specs/`, `nt417_machine.py`, `identity_check.*`, "
  "`preflight_check.*`, `driver.py`, `cells_wall.tsv`, `driver_log.txt`, `machine_log.tsv`, `analyze.py`, "
  "`results.json`, `tables.txt`, `report_tables.py`, `report_text.py`, `figure.py`, `nt417_overfit_s2.png`, "
  "`make_card.py`, `card.json`.")
w(f"- The cells: `runs/scenarios/nt417_overfit_s2/` ({len(ROWS)} cells; the rescore "
  f"`{R['material_source']}`). The 7 reused control cells: `runs/scenarios/nt107_nt395_s2/`.")
w(f"- {end_line}")
print("\n".join(out))
