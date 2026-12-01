# funnel_night_v1: REPORT (GPU branch, 2026-12-01 21:15 to 2026-12-02 02:44)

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
- **Not decomposed.** In stage 2, `skipfix` alone gave direction +0.016 and no size gain. The size gain therefore
  comes from `VARIANCE_CONTEXT`, `TRUNK_INPUT_NORM`, `LAMBDA_EXTENDED_TREND: 0`, or their mix. The attribution screen
  ([SPEC_attribution.md](SPEC_attribution.md)) runs in the rest of the window.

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

## Tries

- **Stage 2:** 4 screened hypotheses (2 arms × 2 primaries), as registered.
- **Stage 3:** 2 hypotheses, Holm over both.
- Nothing else ran on these folds.
- The attribution screen adds 6 exploratory tries on set A (SPEC_attribution.md).

## GPU time and the stop rule

- **Smoke test:** the hygiene combination ran end to end on a tiny layout (EPOCHS 2, scratch store). Its
  `metrics.jsonl` shows `lambda_extended_trend` at 0.0 after calibration.
- **Stage 2:** 21:15:57 to 23:39:32, about 2.4 h ([driver_stage2.log](driver_stage2.log), 27 launches).
- **Stage 3:** 23:40:22 to 02:44:29, about 3.1 h ([driver_stage3.log](driver_stage3.log), 30 launches).
- **Total:** about 5.5 GPU-h, against the SPEC's estimate of 6.9.
- **Stop rule:** no cell started after 06:15. nvidia-smi showed the GPU free before each launch.

## Deviations from the SPEC

1. **Direction AUC** is the scorer's stored `h*/direction/auc`, not recomputed. Size is recomputed from
   `predictions_oos.npz`, as in acc_recheck_v1 part B.
2. **The engine comparator was not used.** It needs a committed compare spec and has no stored key for these two
   metrics. The test is the SPEC's fallback, a paired t over the 5 fold means.
3. **The verdict rule** was corrected by the lead, as above.
4. **The stage-3 YAML's header comment** was edited once, as text only, before any cell ran.

## Files and run ids

- **Analysis:** [analyze.py](analyze.py); **cell runner:** [run_cells.sh](run_cells.sh).
- **Per-cell values with their run ids:** [cells_stage2.json](cells_stage2.json) and [cells_stage3.json](cells_stage3.json).
- **Run stores:** `runs/scenarios/funnel_night_v1_screen/` (27 cells) and `runs/scenarios/funnel_night_v1_confirm/`
  (30 cells). Light files are committed; weights and predictions stay local (NT-010).
- **Stage-3 scenario:** `configs/scenarios/funnel_night_v1_confirm.yaml`.

## Follow-ups

- **Attribution:** the SPEC_attribution.md screen, tonight.
- **Baselines:** done (above). The network with hygiene is level with HAR and the logistic, not above them.
- **Speed:** `sec_per_step` of hygiene against control (D-018), before any default changes.
- **Default:** whether to adopt the bundle (or its needed parts) is a decision after QA, the attribution and the
  speed check.
