"""Compose RUNBOOK "Part 2" (NT-326 repair round 2) from the v4 file and the logs of this round, so that every number
in it comes from a file. Prints the markdown; the caller splices it into docs/RUNBOOK.md between "**Part 2: the
mathematics at initialisation" and "### Frozen sweep scripts".

    python runbook_part2_v4.py <worktree> <the commit that added the v4 file alone>
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

WT, V4_COMMIT = Path(sys.argv[1]), sys.argv[2]
LOGS = WT / "runs/impl_logs/nt-326"
R2 = LOGS / "round2"
CAL = LOGS / "calibration_v4"
raw = (WT / "configs/preflight_thresholds_v4.yaml").read_bytes().replace(b"\r\n", b"\n")
sha = hashlib.sha256(raw).hexdigest()
thr = yaml.safe_load(raw)
st = json.loads((CAL / "thresholds_derived.json").read_text(encoding="utf-8"))["stats"]
c, li, un, g, of = thr["calibration"], thr["loss_at_init"], thr["units"], thr["gradient"], thr["overfit"]
ms = st["margin_selection"]
hinge = st["hinges_after_overfit"]


def fmt(x, n=3):
    return f"{x:.{n}g}"


# the pilot (12, 64 and 128 windows on the default's development draws) and the share statistics on v3's draws
pilot = (R2 / "pilot_and_statistics.log").read_text(encoding="utf-8")
nll = {int(b): [float(x) for x in t] for b, *t in re.findall(
    r"batch (\d+): \d+ draws.*?\n.*?\n  NLL norm spread \(decades\): trunk ([\d.]+), head ([\d.]+), indicator ([\d.]+)",
    pilot)}
pdraws = {int(b): int(n) for b, n in re.findall(r"^batch (\d+): (\d+) draws;", pilot, re.M)}
width = {int(b): float(w) for b, w in re.findall(r"^batch (\d+) \(\d+ draws\):.*?median ([\d.]+), max", pilot, re.M)}
stats_rows = {name: (float(a), float(b)) for name, a, b in re.findall(
    r"^(share|share_xnll|rel_med|rel_gmean|odds|abs)\s+([\d.]+)\s+([\d.]+)", pilot, re.M)}

# the fresh draws (the target) and the defects
fresh = json.loads((R2 / "fresh" / "fresh.json").read_text(encoding="utf-8"))
f_meas = [r for r in fresh if "violations" in r]
f_block = [r for r in f_meas if r["violations"]]
f_rerun_log = R2 / "fresh" / "reruns.jsonl"
f_reruns = len(f_rerun_log.read_text(encoding="utf-8").splitlines()) if f_rerun_log.exists() else 0
f_configs = sorted({r["config"] for r in fresh})
f_ks = sorted({r["k"] for r in fresh})
defects = []
for p in sorted((R2 / "defects").glob("defects_N*_k*.json")):
    defects += json.loads(p.read_text(encoding="utf-8"))
required = [r for r in defects if r.get("required", True)]
info = [r for r in defects if not r.get("required", True)]
d_names = sorted({r["mutation"] for r in required})
d_missed = sorted({f"{r['mutation']} (N = {r['N']}, k = {r['k']})" for r in required if not r["caught"]})
d_cells = sorted({(r["N"], r["k"]) for r in defects})
info_line = "; ".join(
    f"{name.split(':', 1)[1].replace(':', ' x')} caught in {sum(r['caught'] for r in info if r['mutation'] == name)} of "
    f"{sum(1 for r in info if r['mutation'] == name)}" for name in sorted({r["mutation"] for r in info}))
f_kinds = sorted({v["kind"] for r in f_block for v in r["violations"]})
f_detail = "; ".join(f"{r['config']} at N = {r['N']}, k = {r['k']}: " + ", ".join(
    f"{v['kind']} {v['field']}" for v in r["violations"]) for r in f_block)
v4_rows = {name: (float(a), float(b)) for name, a, b in re.findall(
    r"^(share|share_xnll|rel_med|rel_gmean|odds|abs)\s+([\d.]+)\s+([\d.]+)",
    (R2 / "stat_candidates_v4draws.log").read_text(encoding="utf-8"), re.M)}
_others = [v[0] for k, v in v4_rows.items() if k != "share"]
v4_stats = {"draws": int(re.search(r"(\d+) draws", (R2 / "stat_candidates_v4draws.log").read_text(encoding="utf-8")).group(1)),
            "share": v4_rows["share"], "others": (min(_others), max(_others))}

# the cost (round2/cost.log: the JSON lines of round1/cost.py)
cost = [json.loads(line) for line in (R2 / "cost.log").read_text(encoding="utf-8").splitlines()
        if line.startswith("{")]
load_before = re.search(r"load before: (\d+) %", (R2 / "cost.log").read_text(encoding="utf-8"))

# the default under the preflight's own seed (k = 0) in the calibration
index = json.loads((CAL / "configs.json").read_text(encoding="utf-8"))
dkey = next(k for k, v in index.items() if "configs/default.yaml" in v)
d0 = json.loads((CAL / "measurements" / f"{dkey}_d0.json").read_text(encoding="utf-8"))
d0g = d0["gradient"]
w_tr, w_cf = d0["weights"]["trained"], d0["weights"]["configured"]

hinge_names = ", ".join(sorted(g["hinges"]))
upper_margins = ", ".join(f"{t} {m:g}" for t, m in sorted(ms["share_upper"]["chosen"].items()))
_open = {}
for _t, _by in sorted(g["share"].items()):
    for _grp, (_lo, _hi) in sorted(_by.items()):
        if _hi >= 1.0:
            _open.setdefault(_t, []).append(_grp)
no_upper = "; ".join(f"{t} ({', '.join(grps)})" for t, grps in _open.items())
found_line = ""
declared_hinges = {"casimir", "vac_overflow", "ife", "vac"}
found_hinges = sorted(set(g["hinges"]) - declared_hinges)
n_pairs = sum(len(v) for v in g["share"].values())
if found_hinges:
    found_line = (" A term is a hinge here also when the calibration finds it exactly 0 in some draws and not in others "
                  "of one configuration: " + ", ".join(found_hinges) + ".")
fresh_line = (f"{len(f_meas)} fresh healthy draws (census seeds k = {f_ks[0]}..{f_ks[-1]}, never used before this "
              f"round; {', '.join(f_configs)}, each at N = 3 and 4) give {len(f_block)} blocked "
              + (f"({f_detail}; no share bound blocked any of them)" if f_block else "")
              + f" (`runs/impl_logs/nt-326/round2/fresh/table.md`; {f_reruns} draws re-measured after an infrastructure "
              f"failure, never counted). The target, fixed by the lead before the calibration, was at most 1 in at "
              f"least 100")
share_only = sorted({r["mutation"] for r in required if r["caught"] and set(r["violations"]) == {"gradient_share"}})
defect_line = (f"{len(d_names)} injected defects on the default, at N = 3 and 4 under the census draws k = "
               f"{', '.join(str(k) for k in sorted({k for _, k in d_cells}))} "
               f"(`runs/impl_logs/nt-326/round2/defects/table.md`): {len(required)} cases, "
               + (f"{len(d_missed)} missed: {'; '.join(d_missed)}" if d_missed else "all caught (0 missed)")
               + (f". For information, not required: {info_line} (under v3, qa-deep's Casimir x10 and x100 and "
                  f"vac_overflow x100 gave 0 violations)" if info else "")
               + (f". Since the share check became advisory, {len(share_only)} of them are caught by a share bound "
                  f"alone and so only warn ({', '.join(s.split(':', 1)[1].replace(':', ' x') for s in share_only)}); "
                  f"the other {len(d_names) - len(share_only)} still block" if share_only else ""))
cost_line = "; ".join(
    f"{r['cold_s']} s (CPU load {r['mean_cpu_load_pct_during_cold']}% during it; maths {r['maths_seconds']} s: "
    + ", ".join(f"{k} {v}" for k, v in (r["maths_timings_s"] or {}).items()) + ")" for r in cost)

text = f"""**Part 2: the mathematics at initialisation (NT-326, D-074).** The same call (`run_census`) also starts two more CPU
subprocesses next to the knob shards (`training/preflight_maths.py`; nothing is built in the training process, so
the golden run is unchanged) and judges what they measure against `configs/preflight_thresholds_v4.yaml`. The table
is `census.maths` in `preflight.json` (`terms`, `units`, `gradient` with `gradient.checks`, `overfit`, `weights`,
`spec`, `thresholds_sha256`); a violation blocks under `PREFLIGHT: block` exactly like the knob census, and
`NT_PREFLIGHT_CENSUS=skip` skips it too. **The share bounds are advisory** (below): a term's or a group's share
outside its bounds is a `warning` finding, recorded with its value and bounds, counted in `status.json` as
`preflight_warnings` and logged, and it never blocks. A subprocess that fails is named in its finding: `(maths: terms units
gradient)`, `(maths: overfit)`, or `(census)` with its knob shard.

**One forward.** Every part uses `train_step`'s forward: `training=True`, with the census's seeded stochastic layers
reset to the census seed before each forward, so the terms, their gradients, the indicator outputs and every overfit
step see one noise draw of what `train_step` optimises. NT-037's in-training probe forwards with `training=False` so
that it never touches the training RNG stream: its shares use the same decomposition
(`CustomTrainModel._probe_term_values`) but are not these numbers. In the `training=False` forward the vacuum overflow
is 0 on every window (its `tanh^2` energy stays below `VACUUM_E_MAX`), so vac_overflow is a constant there with no
gradient; in `train_step`'s forward the vacuum noise lifts the energy over `VACUUM_E_MAX` on some windows, and its
gradient reaches the trunk and the indicators (never the heads: the residual it is compared with is under
`stop_gradient`).

**The census windows** (measurement spec {thr['spec']}). The maths parts read the first `max(12, min({c['batch']}, {c['window_bars']} // LOOKBACK))`
of the census's synthetic windows (`preflight_maths.maths_batch`: {c['batch']} at the reference 60 bars, 64 at 120, 32 at
240; the learnable indicators build batch x T x T matrices, so the budget is in window-bars); the knob census keeps
its 12, and the one-batch overfit trains on the first 12. Specs 1 and 2 (v1-v3) read 12 windows. There a few windows whose
variance head starts small dominated the NLL's gradient, the NLL's norm dominates every share's denominator, and so
every share moved with the initialisation draw. On the default's development draws (seeds k < 61;
`runs/impl_logs/nt-326/round2/pilot_and_statistics.log`) the NLL's norm spread over {nll[12][0]:.1f} / {nll[12][1]:.1f} /
{nll[12][2]:.1f} decades (trunk / head / indicator) in {pdraws[12]} draws at 12 windows and {nll[128][0]:.1f} / {nll[128][1]:.1f} /
{nll[128][2]:.1f} in {pdraws[128]} draws at 128, and with one margin for all terms the share bounds were {width[12]:.1f} and
{width[128]:.1f} decades wide (median over the non-hinge pairs).

**The weights that train.** `train_and_evaluate` builds the model with the configured weights, runs the calibration
pass (`calibrate=True`, its default), then `ABLATE_LAMBDAS`, then the preflight, then `fit` (`training/trainer.py`).
The census makes the same two calls on its own batch before it measures (`preflight_maths._set_training_weights`),
and `census.maths.weights` records both weightings (`configured`, `trained`). The weights the pass does not rescale
come out exactly as in training: damping 0 (the trend prior and the physics terms at the `CALIB_DAMPING_*` defaults),
vac and vac_overflow (never rescaled), and vol, whose configured 0 is lifted to `CALIB_LAMBDA_MIN` = 0.1 while
`CALIB_VOL_ZERO_TO_FLOOR` is on, so vol is checked like any other term (the reference default under the census seed:
`lambda_vol` {fmt(w_cf['lambda_vol'])} configured, {fmt(w_tr['lambda_vol'])} trained). The rescaled weights (short, point, long,
dir, var, crps) differ from the run's only through the batch the pass samples. A run with `calibrate=False` is judged
on its configured weights: the maths subprocesses get `--uncalibrated`, and the cache keys the two apart.
`tests/test_preflight_maths.py::test_the_first_training_step_uses_the_weights_the_census_judges` reads the weights at
the first training batch of a real run.

| check | what it does | finding kind |
|---|---|---|
| **1. Loss at initialisation** | every active term of `custom_loss` (weight not 0) against its expectation recomputed in NumPy from the census batch (`losses/expected_init.py`; the derivation of each is in `DERIVATIONS` and in each row's `derivation`), and the `total` against the weighted sum of them. Tolerance `rel {fmt(li['rel_tol'])} + abs {fmt(li['abs_tol'])}` (the worst error over {c['n_measurements']} draws is {fmt(st['worst_rel_loss_err'], 2)} relative). | `loss_at_init` |
| **2. Units** | the census rebuilt with every quote-currency quantity x10 (last close, target delta, the target scale and mean, the past deltas; the trunk normaliser and the direction skip refitted on it; the window inputs are window-relative), with the same loss weights: no component may change by more than `rel {fmt(un['rel_tol'])} + abs {fmt(un['abs_tol'])}` (the worst change over {c['n_measurements']} draws is {fmt(st['worst_units_rel'], 2)}). A term in price units changes by the factor. | `units` |
| **3. Gradient census** | one Jacobian (NT-340's machinery) of the total and the weighted terms over all trainable variables, split into trunk / head / indicator. Per checked term and group: the norm against a floor (a thousandth of the smallest healthy norm: a dead-gradient detector) and the share inside the group against bounds (below); per group, its share of the whole gradient; the variable families a term must reach (the direction skip for `dir`, the variance context for `nll`); the learnable indicators' output channels (none with a standard deviation below `{fmt(g['indicator_output']['constant_std'])}`). | `gradient_floor`, `gradient_family`, `indicator_output`; warnings (advisory) `gradient_share`, `gradient_group`; notes `gradient_exemption`, `gradient_unchecked` |
| **4. One-batch overfit** | K = {of['steps']} `train_step`s of the model's own optimizers and learning rates on the first 12 census windows, with the weights that train, the stochastic layers and the metrics reset before each step (one noise draw, so the objective is fixed; the logged loss is the step's own, not Keras's running mean), then the loss after the last update with the same draw: `1 - mean(loss after the last {of['tail']} updates) / abs(loss before the first)` must be at least {of['min_reduction']:g} (the smallest of {c['n_measurements']} draws is {fmt(st['min_overfit_reduction'], 3)}). | `overfit` |

**What is checked, what is exempt, and why** (all of it in the thresholds file; `gradient.checks` in `preflight.json` lists
every term with its status and reason):

- A term is exempt from its floor and its share bounds only when its differentiable part is exactly 0 on the batch
  (`gradient.exempt_when_zero`): its own value (a weight of 0; a hinge that is off: Casimir when no window has both a
  sign disagreement between neighbouring price heads and a mean variance below 1, IFE below `RHO_MAX`, the vacuum
  bandwidth while `LAMBDA_VAC` is 0); for coherence, its magnitude-ordering hinge (the sign-agreement and
  target-smoothness parts carry no gradient: `tf.sign`, `tf.equal`); for vac_overflow, the overflow head (0 on every
  window: the term is a constant). An exempt term whose gradient is live anyway is a note (`gradient_exemption`): the
  rule no longer describes the code.
- Declared zero (`gradient.declared_zero`, a (term, group) pair zero by construction in a configuration): `dir`,
  `dir_align` and `soft_ece` in trunk and indicator under `DIRECTION_DEEP_ZERO_INIT`; `vac_overflow` in head, always;
  `inter_reg` in trunk while `REG_MOMENTUM_L2` is 0, in indicator while `INDICATOR_L2` is 0 or the periods are
  frozen, in head without a direction skip or with `DIRECTION_SKIP_L2` 0.
- Everything else with a non-zero part is checked: a floor in every group, and share bounds. At the reference default
  Casimir (weight 0.1), coherence and vol (0.1 after the calibration pass) are checked in all three groups like any
  term: a dead Casimir, a detached coherence or a detached vol fails its floor (`tests/test_preflight_maths.py`). A pair
  with no calibrated floor (fewer than 5 healthy draws check it) is recorded as `no_floor`, and a term with no checked
  group at all is a note (`gradient_unchecked`).
- **Share bounds.** Every (term, group) pair checked in at least 5 calibration draws has bounds `[smallest healthy
  share / M_lo, min(1, largest healthy share x M_hi[term])]`, rounded outward to 3 significant digits ({n_pairs} pairs). The hinges
  (`gradient.hinges`: {hinge_names}) have no lower bound (it is 0): their argument sits at its threshold at
  initialisation (the variance head starts near softplus(1) = 1.3 against Casimir's 1; the vacuum noise fills the
  saturated energy to `VACUUM_E_MAX` by design), so a draw puts anywhere from one window to many just inside them,
  and their share has no healthy minimum. Their upper bound applies: Casimir and vac_overflow weighted x1000 lie
  above it (a warning, since the share check is advisory). (v3 had dropped the hinges' upper bounds as well, on the false rationale that a dominating hinge would fail
  the other terms' lower bounds; qa-deep showed Casimir x1000 holding 56-70% of a group with 0 violations.){found_line}
- **The margins** are chosen by held-out replay over the grid {', '.join(str(x) for x in ms['grid'])}: each calibration draw is
  judged against the bounds of the other draws, once leaving its seed out (what a fresh seed meets) and once leaving
  its configuration out (what another configuration meets; configurations whose shares agree to 6 digits at every
  draw measure the same model and are held out together: {st['distinct_models']} distinct models among the {c['n_configurations']} configurations). The
  margin is one grid step above the smallest at which no draw is blocked (the largest when none is). The lower margin
  is one for every term but the hinges, M_lo = {ms['share_lower']['chosen']:g} (blocked draws at each grid margin
  {json.dumps(ms['share_lower']['blocked'])}): a share's lower tail is heavy (a term whose gradient can vanish at
  initialisation: t_perp's squared log ratio, the kink of vol's absolute value, coherence's ordering hinge, the layer
  regulariser), and the floors catch a dead gradient. The upper margin is chosen per term, over its groups:
  {upper_margins}. One upper margin for all terms would have been {ms['share_upper_one_for_all_terms']['chosen']:g}
  (blocked {json.dumps(ms['share_upper_one_for_all_terms']['blocked'])}), set by vol alone: one stored model's vol share
  was x48 the other models' largest, its weight lifted by the calibration pass to its clamp of 20
  (`runs/impl_logs/nt-326/round2/margin_diag_v4.log`). That left the upper bound of every term but the hinges at 1 and
  let t_perp x100 pass with 0 violations (`check_first_margin.log`), so the rule became one margin per term after that
  first derivation and before the file was committed (the file's rule `gradient_share` says so). An upper bound of 1
  is no bound: {no_upper}. The group shares use one margin per side over the three groups (M_lo
  {ms['group_lower']['chosen']:g}, M_hi {ms['group_upper']['chosen']:g}).
- **Why the share of the group's gradient norm.** On v3's 210 draws (`runs/impl_logs/nt-326/round2/stat_candidates.py`;
  the spread of a (term, group) is its largest over its smallest healthy value, in decades; median over the pairs,
  then the widest pair): the share {stats_rows['share'][0]:.2f} ({stats_rows['share'][1]:.2f}); without the NLL in the denominator
  {stats_rows['share_xnll'][0]:.2f} ({stats_rows['share_xnll'][1]:.2f}); relative to the group's median term {stats_rows['rel_med'][0]:.2f} ({stats_rows['rel_med'][1]:.2f}); relative to its geometric mean
  {stats_rows['rel_gmean'][0]:.2f} ({stats_rows['rel_gmean'][1]:.2f}); the odds share / (1 - share) {stats_rows['odds'][0]:.2f} ({stats_rows['odds'][1]:.2f}); the absolute norm {stats_rows['abs'][0]:.2f} ({stats_rows['abs'][1]:.2f}). The best
  alternatives were 5-12% narrower in the median (the geometric-mean one also in the widest pair): the spread is not
  only the NLL's. The larger batch removed more of it (above), and the share is bounded (0 to 1) and reads directly as
  the part of a group's gradient a term carries. So v4 keeps the share and measures 128 windows. On v4's own
  {v4_stats['draws']} draws the share has the smallest median spread of the six, {v4_stats['share'][0]:.2f} decades against
  {v4_stats['others'][0]:.2f}-{v4_stats['others'][1]:.2f} (`runs/impl_logs/nt-326/round2/stat_candidates_v4draws.log`).

**The share check is advisory until the owner decides its design** (NT-326's fallback, fixed by the lead before
repair round 2 and applied after qa-deep's round 2; `preflight_maths.SHARE_FINDING_LEVEL`). On 78 fresh healthy draws
of its own (seeds k >= 70, configurations chosen before measuring; `D:/Разобрать/nt/nt_qa/nt326_r2/fresh_judge.log`),
qa-deep found 3 blocked by share bounds alone: the trend prior's share to the trunk and the indicators (0.129 and
0.145 against 0.106 and 0.114; funnel_night_v1_attrib hyg_noLET at N = 4, k = 72) and the layer regulariser's to the
head (1.02e-4 and 7.8e-5 against 5.27e-5; micro_pnl_e1 db26 at k = 71 and 72). Against the target of at most 1 false
block, 3 of 78 is a fail. And NLL's and vol's upper bound is 1 in every group, so vol at any weight up to 100 and NLL x10
to x100 pass with 0 violations (`upper_analysis.log` there). So a share outside its bounds is recorded and logged and
does not block; every other check blocks (the floors, the loss at initialisation, the units, the overfit, the
families, the indicator outputs, the census errors). `configs/preflight_thresholds_v4.yaml` keeps its bounds unchanged
(v1-v3 stay frozen). The statistic, its margins and the overfit statistic are the owner's question; qa-deep noted that
the median of the last 3 losses instead of their mean would have avoided the one overfit block of the target (k = 67).
qa-deep's three draws are tests (`tests/fixtures/nt326_qa_r2/`, `test_qa_deeps_false_blocks_of_round_2_now_pass_with_warnings`).

A fixed-prior note (`direction_prior`, level `note`, never blocks): `dir_hX` more than 0.25 from ln 2 = 0.693, the head
starting away from 0.5 (an untrained skip, NT-307); {len(st['direction_band_exceeded_by'])} of the {c['n_configurations']} calibration configurations do in at least one draw,
all from before D-073.

**The thresholds file** `configs/preflight_thresholds_v4.yaml` (D-064): derived by `scripts/calibrate_preflight.py` from
the {c['n_configurations']} distinct configurations of the healthy stored runs (`scripts/calibrate_monitor.py`'s filter) and of every
shipped configuration (default, ci, every scenario variant), plus the reference default at N = 2, 4 and 5, each under
{c['draws_per_configuration']} census seeds ({c['n_measurements']} draws): a seed
fixes the initial weights, the batch and the noise, and a new architecture (another horizon count, window or layer) is
in effect a new draw. The measurements, the table, the derivation and the replay are in
`runs/impl_logs/nt-326/calibration_v4/` ({c['n_failed_to_run']} draws failed to run). Its rules were fixed before any v4
measurement, with two later changes, both made before the file was committed and both written into its rules: the
horizon variants (`horizons`, before any derivation) and the per-term upper margin (`gradient_share`, after the first
derivation). It was committed alone ({V4_COMMIT}) before any code read it. **sha256 of the file with LF line endings
(what git stores): `{sha}`**; `tests/test_preflight_maths.py` pins it, and the code hashes the LF form, so a Windows
and a Linux checkout agree. Replaying the {c['n_measurements']} draws against it: {len(st['replay_violations'])} violations. Out of sample: {fresh_line}.
{defect_line}. Never edited: a change is a new file (v5) named by the item that needs it.

Three earlier files stay frozen and are no longer judged; a file applies only to the measurement it was calibrated on
(its `spec`, else its `version`, equals `preflight_maths.SPEC`), otherwise the preflight blocks with a `census_error`.
- `configs/preflight_thresholds_v1.yaml` (550a8d54, sha256
  `e49412bb5feac8fe0cec4ae55bb0a2547661e6e9b662f517862e0cdef93ef27c`, spec 1). qa-deep failed it: it exempted six terms
  from the floor by name (a dead Casimir passed), its exemptions lived in code, and its share bounds came from one draw
  per configuration, so the healthy default fell outside them at N = 4 and, under one of seven new seeds, at N = 3
  (`runs/impl_logs/nt-326/round1/v1_draws.log`).
- `configs/preflight_thresholds_v2.yaml` (5d50d376, sha256
  `5fa8a1962f63107d92ac80bf1c6d0bf93a55b358861f6e5ae37355ebecd3a617`, spec 2), never wired: share bounds on Casimir
  and vac_overflow, which blocked 2 of 24 healthy out-of-sample cases (`runs/impl_logs/nt-326/round1/oos_v2.log`).
- `configs/preflight_thresholds_v3.yaml` (293d00fb, sha256
  `3c0677ca2208dcaef072177bbdd3189fe3a9d9c5a7fc7d0d11c046317245e6c2`, spec 2): v2 without share bounds on the four
  hinges. qa-deep failed it (`D:/Разобрать/nt/nt_qa/nt326_r1/`): Casimir x1000 passed; about 2% of 98 fresh healthy
  draws were blocked, because at 12 windows the NLL's norm varied up to about 300x between draws; and it judged the
  configured weights, so vol trained at 0.1 unchecked.

**Expectations at initialisation, one line each** (`{{h}}` a horizon; `w_*` the weights that train):

| term | expectation at initialisation |
|---|---|
| `point_{{h}}` | `w_role * mean(log cosh(y - p))`; for `y ~ N(0, 1)` about `w (0.375 + 0.303 p^2)` for `abs(p) <= 1` (`E[log cosh Z]` = 0.375, `E[sech^2 Z] / 2` = 0.303), about `w (abs(p) - ln 2)` for `abs(p) >= 3` |
| `extended_{{h}}` | `w_ext * mean(log cosh(p - past_delta / pred_scale))`; 0 when `LAMBDA_EXTENDED_TREND` is 0 |
| `dir_{{h}}` | masked mean BCE; exactly `ln 2` at a zero logit (`q = 0.5`) |
| `nll_{{h}}` | `mean(0.5 (ln 2 pi + ln v) + 0.5 (y - p)^2 / v)`; 1.419 at `v = 1`, `p = 0` (Student-t: its own density) |
| `crps_{{h}}` | closed-form Gaussian CRPS; about `0.56 sigma` for `y ~ N(p, sigma^2)` |
| `soft_ece_{{h}}` | kernel-binned `abs(acc - conf)`; weight 0 by default |
| `vol_loss` | `w_vol * min(abs(std(p_primary) - std(y_primary)), 10)`; `w_vol` = 0.1 after the calibration pass lifts a configured 0, 0 in a run that does not calibrate |
| `t_perp_total` | `w_tp * sum_h (ln mean (y - p)^2 - ln mean v)^2` |
| `casimir_val` | `w_c * s_N * mean(sum_pairs relu(-s_a s_b) relu(-ln mean(v_a, v_b)))`; 0 when the heads agree in sign or `v >= 1` (hinge) |
| `vac_val` | `mean(relu(std(p) - LAMBDA_VAC))`; exactly 0 while `LAMBDA_VAC` is 0 (hinge off by construction) |
| `hd_val` | `w_hd * (1 - Pearson(z(ln local_vol), z(ln mean v)))` |
| `ife_val` | `w_ife * s_N * sum_pairs relu(abs(corr) - RHO_MAX)`; 0 below `RHO_MAX` (hinge) |
| `vac_overflow_val` | `w_vo * (mean overflow - mean abs(y - p))^2 / (mean abs(y - p)^2 + 1e-8)`; `w_vo` (about 0.1) when the overflow is 0 on every window |
| `coherence_penalty_val` | `(sign disagreement + s_N * magnitude hinge + target smoothness) / 3`; only the magnitude hinge has a gradient |
| `total` | the weighted sum of the above as `custom_loss` adds it |
| `reg_loss`, `inter_reg`, `dir_align_val`, `dir_{{h}}` under `focal_dice` | no independent formula: finite, and they enter the total with their measured value |

**What the calibration and the one-batch overfit showed** ({c['n_measurements']} draws, `train_step`'s forward;
`runs/impl_logs/nt-326/calibration_v4/table.md`):
- `casimir_val` is 0 at initialisation in {hinge['casimir_val']['zero_at_init']} of {hinge['casimir_val']['active_draws']} draws (exempt there) and non-zero after the overfit in
  {hinge['casimir_val']['nonzero_after_overfit']}.
- `ife_val` is 0 at initialisation in {hinge['ife_val']['zero_at_init']} of {hinge['ife_val']['active_draws']} draws and non-zero after the overfit in {hinge['ife_val']['nonzero_after_overfit']}: the
  correlation hinge is {'never' if hinge['ife_val']['nonzero_after_overfit'] == 0 else 'rarely'} reached on the census batch, so no check here shows that IFE's code is read (NT-338 point 2).
- `coherence_penalty_val` is never 0 (its sign-agreement and smoothness parts), and its magnitude hinge, the part with a
  gradient, is on wherever coherence was checked (the reference default under the census seed, gradient norms to the
  trunk: coherence {fmt(d0g['terms']['coherence']['trunk']['norm'])}; Casimir (value {fmt(d0g['values']['casimir'])}) {fmt(d0g['terms']['casimir']['trunk']['norm'])}; vol {fmt(d0g['terms']['vol']['trunk']['norm'])}).
- `vac_overflow_val` is live in `train_step`'s forward: its gradient reaches the trunk and the indicators wherever the
  overflow head is not 0 on every window ({st['exempt_draws'].get('vac_overflow', 0)} of {c['n_measurements']} draws exempt).

**Cost** (cold, empty `NT_PREFLIGHT_CACHE`, `configs/default.yaml`, 32 logical CPUs;
`runs/impl_logs/nt-326/round2/cost.log`; the load {load_before.group(1) if load_before else '?'}% just before): {cost_line}. Cached:
{', '.join(str(r['warm_s']) for r in cost)} s. The cache key includes the thresholds file's hash and whether the run calibrates.
"""
print(text)
