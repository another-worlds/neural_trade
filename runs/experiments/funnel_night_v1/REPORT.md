# funnel_night_v1: REPORT (GPU branch, 2026-12-01 21:15 to 2026-12-02 04:59)

- **Who wrote it:** the lead, from the experimenter's final report. The experimenter's Write tool refused the file.
- **Correction:** the lead corrected one point, the stage-3 verdict rule (see "Correction by the lead").
- **CPU branch:** [cpu/REPORT_cpu.md](cpu/REPORT_cpu.md).
- **Setup:** Binance BTC/USDT 1-minute (`nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`), the timed layout of
  acc_recheck_binance, and the default gru_attention network.
- **Code:** pinned worktree `D:/Разобрать/nt/nt_exp_funnel_night` at 006d0d20. The SPEC is unchanged.

## Answer

The `hygiene` bundle combines:
- `skipfix` (NT-307);
- `VARIANCE_CONTEXT: true` (NT-306);
- `TRUNK_INPUT_NORM: standardize` (NT-305);
- `LAMBDA_EXTENDED_TREND: 0` (NT-311).

It was confirmed on size only. The check used 5 Binance folds nobody had scored, with 3 seeds per fold.

| hypothesis (hygiene − control) | mean | interval | folds > 0 | min effect | verdict (NT-032 rule, Holm) |
|---|---|---|---|---|---|
| size: h1 Spearman of sigma with \|move\| | +0.0554 | 97.5% [+0.0252, +0.0857] | 5/5 | +0.020 | **confirmed** |
| direction: mean AUC h0-h2 | +0.0197 | 95% [+0.0078, +0.0317] | 5/5 | +0.010 | **inconclusive** |
| guard-rail: CRPSS h1 | +0.0177 | 95% [+0.0094, +0.0260] | 5/5 | fails below −0.005 | not failed (improved) |

- **Size.** The variance head ranks the size of the coming move better. Spearman is 0.335 against 0.280 for control,
  on set B.
- **Direction.** It is better on every fold, and the gain is significant against 0 (raw p 0.010). The interval still
  reaches below the pre-registered +0.010, so the gain is not confirmed at that size. AUC is 0.541 against 0.521.
- **Against simple models (exploratory, same bars).** The fixes bring the network level with the simple models, not
  above them:
  - direction: hygiene +0.000 against a 13-feature logistic; control was −0.020;
  - size: hygiene −0.012 against HAR; control was −0.068.
- **What carries it (exploratory, one seed, set A; no verdict).** See "Attribution screen" below.
  - `VARIANCE_CONTEXT` carries about half of the size gain; it is the only component the reading rule calls needed.
  - `TRUNK_INPUT_NORM` may carry a smaller share (+0.008, interval includes 0).
  - `LAMBDA_EXTENDED_TREND: 0` changes no metric. It does change what the price heads learn: without the prior they
    lean contrarian (Spearman with the past move −0.23 against −0.08).
  - The direction gain (about +0.02) comes with the skip fixes; it appears in every arm.
- **Speed (D-018).** On a quiet machine both arms train at 0.428 s/step. The ratio of the medians of the 9 fastest of
  24 cells per arm is 1.0009 ("Speed" below).
- **Default.** The lead adopts the bundle as confirmed (D-073). The default edit is NT-323.

## Against the price-only baselines (exploratory, set B, no verdict)

The lead ran [baselines_setB.py](baselines_setB.py) ([output](baselines_setB.txt), [json](baselines_setB.json)).
- **Bars:** the same set-B OOS bars as the network cells.
- **Fitting:** each baseline is fitted on its fold's training block only, as in acc_recheck_v1 part B.
- **Network values:** 3-seed means.

| comparison over 5 folds | mean | 95% t | folds > 0 |
|---|---|---|---|
| size: control − HAR | −0.0679 | [−0.0969, −0.0388] | 0/5 |
| size: hygiene − HAR | −0.0124 | [−0.0277, +0.0028] | 1/5 |
| size: hygiene − HAR with Parkinson terms | −0.0159 | [−0.0340, +0.0022] | 1/5 |
| direction: control − 13-feature logistic | −0.0195 | [−0.0406, +0.0016] | 1/5 |
| direction: hygiene − 13-feature logistic | +0.0002 | [−0.0132, +0.0137] | 2/5 |
| direction: hygiene − stored logreg_lags baseline | +0.0023 | [−0.0097, +0.0142] | 3/5 |

Means:

| metric | control | hygiene | baseline |
|---|---|---|---|
| direction AUC | 0.521 | 0.541 | 0.541 (13-feature logistic) |
| size Spearman | 0.280 | 0.335 | 0.347 (HAR) |

**Reading:** the hygiene fixes remove the network's deficit against simple models. It is now level with them, not
above them. Control's size gap to HAR (−0.068) matches acc_recheck_v1's measurement on other folds. Hygiene closes
about 80% of that gap.

## Correction by the lead: the stage-3 verdict rule

- **What the rule is.** The SPEC judges stage 3 "under the NT-032 rule". In `comparator.py` `_verdict_from_ci`, A
  beats B only if the interval's lower bound is at least the minimum effect.
- **What the experimenter applied:** "Holm p < 0.05, mean ≥ minimum effect, lower bound > 0". That is stage 2's pass
  rule plus Holm, and under it direction came out CONFIRMED.
- **Re-judged** under the NT-032 rule, by [rejudge_nt032.py](rejudge_nt032.py) ([output](rejudge_nt032.txt)). Holm
  step-down orders the hypotheses by the p of the minimum-effect null:
  - size first, at a two-sided level of 0.975: [+0.0252, +0.0857] ≥ 0.020, so it beats control;
  - direction then at 0.95: [+0.0078, +0.0317] does not clear 0.010, so it is inconclusive.
- **The same script re-judges the CPU confirmation.** Its H2 (end_k1, +0.0121 [+0.0079, +0.0163]) is inconclusive
  under the NT-032 rule. It was reported confirmed under the CPU SPEC's weaker rule; erratum in REPORT_cpu.md.

## Stage 2: screen (set A, folds −10..−2, seed 0, 27 cells)

Paired differences against `control` over 9 folds ([result_stage2.json](result_stage2.json),
[tables_stage2.txt](tables_stage2.txt)):

| arm | metric | mean | 95% t | folds > 0 | rule |
|---|---|---|---|---|---|
| skipfix | direction | +0.0163 | [+0.0007, +0.0319] | 8/9 | pass |
| skipfix | size | −0.0063 | [−0.0218, +0.0091] | 4/9 | fail |
| skipfix | CRPSS h1 | +0.0019 | [−0.0043, +0.0080] | 6/9 | not failed |
| hygiene | direction | +0.0193 | [+0.0049, +0.0337] | 8/9 | pass |
| hygiene | size | +0.0464 | [+0.0249, +0.0679] | 9/9 | pass |
| hygiene | CRPSS h1 | +0.0087 | [−0.0000, +0.0175] | 8/9 | not failed |

Arm means, direction / size / CRPSS h1:

| arm | direction | size | CRPSS h1 |
|---|---|---|---|
| control | 0.5057 | 0.3039 | 0.0645 |
| skipfix | 0.5220 | 0.2976 | 0.0664 |
| hygiene | 0.5249 | 0.3503 | 0.0732 |

Both arms pass. The finalist is `hygiene`: 2 passed primaries against 1.

## Stage 3: confirmation (set B, folds −10..−6, seeds 0-2, 30 cells)

Per-fold seed means, control then hygiene ([result_stage3.json](result_stage3.json), [tables_stage3.txt](tables_stage3.txt)):

| fold | dir ctl | dir hyg | size ctl | size hyg | CRPSS ctl | CRPSS hyg |
|---|---|---|---|---|---|---|
| −10 | .5349 | .5394 | .3813 | .4613 | .1122 | .1336 |
| −9 | .5181 | .5389 | .3034 | .3352 | .0177 | .0300 |
| −8 | .5268 | .5578 | .2376 | .3068 | .0853 | .0988 |
| −7 | .5156 | .5387 | .2329 | .2852 | .0646 | .0923 |
| −6 | .5118 | .5310 | .2425 | .2863 | .0838 | .0975 |

## Attribution screen (exploratory, set A, folds −10..−2, seed 0, 27 cells; no verdict)

[SPEC_attribution.md](SPEC_attribution.md) was committed (4d64918c, 02:49:18) before the first cell (02:49:46). Each
arm leaves one component out of `hygiene` and pairs with stage 2's `hygiene` and `control` cells on the same fold
([analyze_attrib.py](analyze_attrib.py), [result_attrib.json](result_attrib.json),
[tables_attrib.txt](tables_attrib.txt), per-cell values and run ids in [cells_attrib.json](cells_attrib.json)).

**Drop effect** = `hygiene` − the arm without the component, 9 folds, 95% t:

| component | size | direction | CRPSS h1 | reading (SPEC rule) |
|---|---|---|---|---|
| `VARIANCE_CONTEXT` (NT-306) | +0.0233 [+0.0061, +0.0404], 9/9 | −0.0005 [−0.0021, +0.0012] | +0.0015 [−0.0034, +0.0063] | **needed for size** |
| `TRUNK_INPUT_NORM` (NT-305) | +0.0078 [−0.0022, +0.0177], 7/9 | +0.0016 [−0.0035, +0.0067] | −0.0023 [−0.0100, +0.0054] | not shown needed |
| `LAMBDA_EXTENDED_TREND: 0` (NT-311) | +0.0008 [−0.0035, +0.0050], 4/9 | −0.0012 [−0.0039, +0.0014] | −0.0033 [−0.0083, +0.0018] | not shown needed |

**Each arm − `control`:**

| arm | direction | size | CRPSS h1 |
|---|---|---|---|
| `hyg_noVC` | +0.0197 [+0.0054, +0.0341], 8/9 | +0.0231 [+0.0121, +0.0342], 8/9 | +0.0073 [+0.0016, +0.0130] |
| `hyg_noTIN` | +0.0176 [+0.0004, +0.0348], 8/9 | +0.0386 [+0.0168, +0.0605], 9/9 | +0.0111 [+0.0022, +0.0200] |
| `hyg_noLET` | +0.0205 [+0.0043, +0.0367], 8/9 | +0.0456 [+0.0234, +0.0679], 9/9 | +0.0120 [+0.0035, +0.0205] |
| `hygiene` (stage 2) | +0.0193 | +0.0464 | +0.0087 |

**Reading:**
- Without `VARIANCE_CONTEXT` the size gain over control halves, from +0.046 to +0.023.
- The direction gain is about +0.02 in every arm, so it comes with the skip fixes. None of the three components is
  needed for it.
- "Not shown needed" is not evidence that a component does nothing: one seed on 9 folds has low power.
- A smaller bundle chosen from this screen would be a choice made on set A. It would need its own confirmation on
  folds no stage has used. The adopted default is therefore the bundle that stage 3 confirmed (D-073).

**Deviation (order).** The engine orders cells variant-major and has no cell filter. To keep a cut-short run paired,
the experimenter wrote nine per-fold copies of the scenario ([attrib_fold_specs/](attrib_fold_specs/), identical to
`configs/scenarios/funnel_night_v1_attrib.yaml` except `folds: [f]` and an absolute `base_config`). It ran them in
turn into one store with [run_attrib.sh](run_attrib.sh), one cell per launch. The scenario name and per-cell configs
are unchanged, so the cell ids are the normal ones. The lead checked that `scenario plan` on the full YAML shows
27 of 27 cells done. The lead also spot-checked the three arms' `config.yaml` on fold −5: each lacks exactly its
component.

### NT-311 on the stored predictions (exploratory, CPU)

[let_delta_raw.py](let_delta_raw.py) ([output](let_delta_raw.txt)) compares `hygiene` (prior off) with `hyg_noLET`
(prior at 0.1). The two arms differ only in the prior.

| measure (mean h0-h2) | prior off | prior on | off − on, 9 folds |
|---|---|---|---|
| `delta_raw` direction AUC (5 bps mask) | 0.5097 | 0.5085 | +0.0012 [−0.0061, +0.0085], 5/9 |
| Spearman of `delta_raw` with the past move over h bars | −0.229 | −0.076 | −0.152 [−0.211, −0.094], 0/9 |

The prior does what NT-311 said: it pulls the price heads toward momentum. Removing it lets them lean contrarian, as
the data does. Their direction AUC does not move. The deep part's own direction AUC is not stored, so it was not
measured.

## Speed (D-018)

[speed_cells.py](speed_cells.py) ([output](speed_cells.txt)) takes per cell the median `sec_per_step` over epochs 2
and later; epoch 1 carries graph tracing. The cells were not interleaved (NT-324), and the machine was loaded by
other work at times. So the comparison uses the floor each arm reaches on a quiet machine:

| arm | cells | minimum | median of the 9 fastest | median of all |
|---|---|---|---|---|
| control | 24 | 0.4272 | 0.4277 | 0.4364 |
| hygiene | 24 | 0.4275 | 0.4281 | 0.4422 |
| attribution arms | 27 | 0.4268 | 0.4280-0.4283 | 0.4280-0.4283 |

- **Ratio hygiene / control:** 1.0009 on the 9-fastest medians, 1.0006 on the minima.
- **Floor:** the night's floor is 0.4268 s/step. Cells within 1% of it: control 10 of 24, hygiene 9 of 24, and
  22 of 27 attribution cells.
- **Where the slow cells are:** 37 cells sit more than 2% above the floor. All of them fall in two stretches of outside
  load, 21:22-22:33 and 00:32-03:11 local. The first hit control and skipfix, the second control, hygiene and the
  first attribution cells. The bundle adds no per-step work that would make it
  more sensitive to load: its statistics are computed once, before training.
- **Not interleaved.** NT-323 re-measures on notebook 01's run against the previous one, as the definition of done
  asks.

## Tries

- **Stage 2:** 4 screened hypotheses (2 arms × 2 primaries), as registered.
- **Stage 3:** 2 hypotheses, Holm over both.
- No other network arm ran on these folds.
- **Price-only models did score the same OOS blocks:**
  - the CPU confirmation (`cpu/night_cpu_confirm.py`, 21:23, before stage 3) scored HAR and logistic models on all of
    sets A and B;
  - `baselines_setB.py` did the same on set B after stage 3.
  These are judgements, not choices for the GPU arms, so the verdict is unaffected (qa-deep check 2).
- **Attribution screen:** 6 exploratory tries on set A (SPEC_attribution.md).
- **NT-311 check:** 2 more exploratory measures on the same set-A cells: `delta_raw` AUC and its momentum loading.
- Neither feeds a verdict.

## GPU time and the stop rule

- **Smoke test:** the experimenter reports that the hygiene combination ran end to end on a tiny layout (EPOCHS 2,
  scratch store). QA could not check this, because the scratch store is not kept. The 24 real hygiene cells do show
  `lambda_extended_trend` at 0.0 in `metrics.jsonl`; control shows 0.1.
- **SPEC timing:** SPEC.md's header says "fixed ~21:30", but its only commit, 006d0d20, is at 21:12:52. That is 3
  minutes before the first launch, and the commit is the evidence.
- **Stage 2:** 21:15:57 to 23:39:32, about 2.4 h ([driver_stage2.log](driver_stage2.log), 27 launches).
- **Stage 3:** 23:40:22 to 02:44:29, about 3.1 h ([driver_stage3.log](driver_stage3.log), 30 launches).
- **Total for stages 2-3:** about 5.5 GPU-h, against the SPEC's estimate of 6.9.
- **Attribution:** 02:49:46 to 04:59:23, 2.16 h ([driver_attrib.log](driver_attrib.log), 27 launches, no GPU-busy
  wait), against SPEC_attribution's estimate of 2.4-2.8 h.
- **Night total:** about 7.6 GPU-h, inside the owner's window (D-072). The GPU was idle from 04:59.
- **Stop rule:** no cell started after 06:15; the last launch was at 04:55. nvidia-smi showed the GPU free before each
  launch.

## Deviations from the SPEC

1. **Direction AUC** is the scorer's stored `h*/direction/auc`, not recomputed. Size is recomputed from
   `predictions_oos.npz`, as in acc_recheck_v1 part B.
2. **The engine comparator was not used.** It needs a committed compare spec and has no stored key for these two
   metrics. The test is the SPEC's fallback, a paired t over the 5 fold means.
3. **The verdict rule** was corrected by the lead, as above.
4. **The stage-3 YAML's header comment** was edited once, as text only, before any cell ran.

## Files and run ids

- **Analysis:** [analyze.py](analyze.py); **cell runner:** [run_cells.sh](run_cells.sh).
- **Superseded verdict lines.** The verdict lines in `result_stage3.json` (`verdict_dir: "CONFIRMED"`) and
  `tables_stage3.txt` ("VERDICT dir: CONFIRMED") are superseded by [rejudge_nt032.txt](rejudge_nt032.txt). Their
  numbers stand. Those lines came from `analyze.py:127`, which encodes the stage-2 pass rule, not NT-032.
- **Per-cell values with their run ids:** [cells_stage2.json](cells_stage2.json) and [cells_stage3.json](cells_stage3.json).
- **Run stores:** `runs/scenarios/funnel_night_v1_screen/` (27 cells) and `runs/scenarios/funnel_night_v1_confirm/`
  (30 cells). Light files are committed; weights and predictions stay local (NT-010).
- **Stage-3 scenario:** `configs/scenarios/funnel_night_v1_confirm.yaml`.
- **Attribution:** scenario `configs/scenarios/funnel_night_v1_attrib.yaml`, its per-fold copies
  [attrib_fold_specs/](attrib_fold_specs/), driver [run_attrib.sh](run_attrib.sh), run store
  `runs/scenarios/funnel_night_v1_attrib/` (27 cells, light files committed).
- **Lead's checks after the night:** [speed_cells.py](speed_cells.py), [let_delta_raw.py](let_delta_raw.py).

## QA (qa-deep, Opus high; 2026-12-02 ~03:30; read-only against aaf4a0ac)

**PASS on all checks.** Report and scripts: `D:/Разобрать/nt/nt_qa/funnel_night_v1/`.
- **Setup.** SPEC first; 57/57 cells carry their arm's overrides, the Binance file (sha256 b2b28099…), the set A or
  set B starts and commit 006d0d20. No test-fold cell exists.
- **Fold sets.** Sets A, B and acc_recheck_binance do not overlap.
- **Recomputation.** Every cell was recomputed from `predictions_oos.npz`. Largest differences: direction AUC 0, size
  6e-17, CRPSS 3e-8 (the const_var baseline was rebuilt from the CSV).
- **Duplicates:** none.
- **Stages.** Stage 2's numbers and finalist hold. Stage 3 under NT-032 with Holm: size confirmed, direction
  inconclusive.
  - No reading that keeps the fold as the unit and the comparator's two-sided convention confirms direction.
  - A one-sided α = 0.05 would confirm it, at α ≥ 0.0434, but that is not the comparator's convention.
- **CPU re-judge:** checked; H2 is inconclusive.
- **Stop rule:** 2.39 h + 3.07 h; last launch 02:39.

**Speed (D-018), for information:**
- Measured on the quiet machine: hygiene's minimum sec_per_step is 0.4283 / 0.4304 against control's 0.4276 / 0.4297,
  a ratio of about 1.00.
- The paired ratios are confounded with machine load: stage 2 gives 0.91 [0.83, 1.01] and stage 3 gives 1.11
  [0.91, 1.36]. The engine ran all control cells first, then all hygiene cells.
- A default change needs a clean measurement.

**Fixed after QA:**
- the "nothing else ran" line;
- the superseded verdict lines in result_stage3.json and tables_stage3.txt;
- the smoke-test and SPEC-time notes.
The CPU erratum QA found missing at aaf4a0ac was committed in e29841bc.

## Follow-ups

- **Attribution:** done (above, exploratory).
- **Baselines:** done (above). The network with hygiene is level with HAR and the logistic, not above them.
- **Speed:** done on the quiet floor (above). A clean interleaved measurement waits for NT-324.
- **Default:** D-073 adopts the confirmed bundle. NT-323 edits the defaults, re-records the golden run, executes the
  notebooks and re-measures the speed.
- **Backlog:** NT-307 is done: its study (4) is this one. NT-311 is answered: the prior moves the price heads but no
  metric. NT-305 and NT-306 get the attribution as notes.
