# nt107_nt395_s2: SPEC (funnel stage 2 for NT-107 point (3) and NT-395; fixed before any GPU time)

A 1-seed GPU screen (D-072 stage 2) of two switches on today's default network, the D-073 hygiene bundle. It serves
NT-107 point (3) and NT-395 at once. A pass is at most a lead (D-084 reading 3); verdicts belong to a stage 3.

## Arms

All arms use `configs/default.yaml` at 4d604034. They differ only in the switch below.

| arm | override | item | question |
|---|---|---|---|
| `control` | none | | |
| `window_sigma` | `WINDOW_NORMALIZER: window_sigma` (`WINDOW_SIGMA_FLOOR` stays 0.05) | NT-107 (3) | does dividing each window by its own scale improve the variance forecast? |
| `ratio_floor` | `INDICATOR_RATIO_FLOOR: 1.0e-4` | NT-395 | does the robustness floor (NT-369) cost forecast quality? |

There is no combined arm (at most three variants).

## Data, layout, code

- **Data:** Binance BTC/USDT 1-minute, `D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv` (sha256 b2b28099...,
  2025-10-01..2026-10-12, no gaps); 60-bar window, horizons 10/15/20 minutes.
- **Layout:** the timed layout of funnel_night_v1: TRAIN 43,200, VAL 30,000, CAL 30,000, TEST 14,851 minutes; gap 80;
  BATCH_SIZE 1024; EPOCHS 14 (early stopping as configured); SHUFFLE_BUFFER 0. Scenario
  `configs/scenarios/nt107_nt395_s2.yaml`; strategy `calibrated_quantile` (D-009); costs 0 (D-044).
- **Seed:** 0 in every arm. **Fast path:** no `DETERMINISTIC_GRU` (D-082: screens stay fast). So the cuDNN run-to-run
  noise is inside every paired difference. `control` and `ratio_floor` have the same architecture and seed;
  `window_sigma` adds one input channel, so its first layer starts differently.
- **Code:** pinned worktree `D:/Разобрать/nt/nt_exp_s2`, branch `nt395-s2` from 4d604034. `src/` is never edited.
  The training preflight (NT-325/326, `PREFLIGHT: block`) and the v2 monitor (`MONITOR_MODE: on`) run as configured.
  A preflight block or a hard alarm is a finding and is never bypassed. All three arms passed the preflight's census
  and maths on the CPU before this SPEC was written (`preflight_check.py`), with no finding.
- **Store:** `D:/Разобрать/nt/nt_exp_s2/runs` (`runs/scenarios/nt107_nt395_s2/`); light files are committed, heavy
  files stay in the worktree (NT-010).

## Folds

Set A of funnel_night_v1: acc_recheck_binance's starts shifted by 14,851 minutes. Its OOS blocks were already used for
exploration (the funnel's stage 2 and attribution screens; the D-084 stage-1 trading screens). Using them keeps the
blocks no choice has used free for a stage 3. Fold -1 (start 2026-07-22T20:12, the lockbox) is never run.

| fold | train start | OOS anchors |
|---|---|---|
| -10 | 2025-10-27T16:46 | 2026-01-07 12:43 .. 01-17 20:13 |
| -9 | 2025-11-27T15:19 | 2026-02-07 11:16 .. 02-17 18:46 |
| -8 | 2025-12-28T13:52 | 2026-03-10 09:49 .. 03-20 17:19 |
| -7 | 2026-01-28T12:25 | 2026-04-10 08:22 .. 04-20 15:52 |
| -6 | 2026-02-28T10:58 | 2026-05-11 06:55 .. 05-21 14:25 |
| -5 | 2026-03-31T09:31 | 2026-06-11 05:28 .. 06-21 12:58 |
| -4 | 2026-05-01T08:04 | 2026-07-12 04:01 .. 07-22 11:31 |
| -3 | 2026-06-01T06:37 | 2026-08-12 02:34 .. 08-22 10:04 |
| -2 | 2026-07-02T05:10 | 2026-09-12 01:07 .. 09-22 08:37 |

- **Order:** -10, -6, -2, -8, -4, -9, -5, -3, -7, so that a stop by the budget rule still spans the year. The driver
  runs one fold at a time, all three arms (control, window_sigma, ratio_floor), each launch one cell, from per-fold
  copies of the scenario. The copies equal the scenario except `folds: [f]` and an absolute `base_config`, as in the
  funnel's attribution screen.
- **Number of folds:** at least 5 and at most 9, set by the budget rule below and never by results. The analysis uses
  every complete fold (all three cells done); an arm's comparison uses the folds where it and `control` are done.

### The fold audit (`fold_audit.py`, before any GPU time)

On this file the OOS blocks of acc_recheck's grid B, set A and set B tile the year without gaps, from 2025-12-28 to the
lockbox (2026-10-02..10-12). 94 stored cells agree with the block arithmetic. Who scored what:

- grid B, folds -10..-2: acc_recheck_v1 (part B, and the H1/H2 verdicts that fed D-073), monitor_v2, nt312,
  nt321_bank_screen, the funnel's CPU screens;
- set A, folds -10..-2: the funnel's stage 2 and attribution, vol_sizing_s1, nt388, nt398, the funnel's CPU
  confirmation;
- set B, folds -10..-6: the funnel's stage 3 (D-073's verdict), vol_sizing_s1, nt388, nt398, the CPU confirmation;
- grids H1 and H2 of monitor_oos_v1 (NT-370): monitor use only; each straddles two tiles.

**Never scored for a forecast choice: 5 blocks, exactly the minimum one stage 3 needs (D-046).**

| slot | train start | OOS anchors | touched by |
|---|---|---|---|
| B'(-1) | 2025-10-07T01:44 | 2025-12-17 21:41 .. 12-28 05:11 | nothing |
| B'(5), set B fold -5 | 2026-04-10T17:02 | 2026-06-21 12:59 .. 07-01 20:29 | CPU confirmation; H2 on its first half |
| B'(6), set B fold -4 | 2026-05-11T15:35 | 2026-07-22 11:32 .. 08-01 19:02 | CPU confirmation; H2 on its first half |
| B'(7), set B fold -3 | 2026-06-11T14:08 | 2026-08-22 10:05 .. 09-01 17:35 | CPU confirmation |
| B'(8), set B fold -2 | 2026-07-12T12:41 | 2026-09-22 08:38 .. 10-02 16:08 | CPU confirmation; H2 on its first half |

- The CPU confirmation scored price-only logistic models in a judgement. No network choice used these blocks; the
  funnel treated such scoring as not affecting a GPU verdict (its qa-deep check 2).
- After one stage 3 on these 5 blocks, no fresh block is left on this file except the lockbox. A second confirmation
  of anything would need new data. This is evidence for owner question B (Binance 2022-2025).

## Metrics

Per cell, on its OOS block. **Primaries, three in all:**

1. `crpss`: h1 CRPSS against `const_var`, the scorer's stored `h1/variance/crpss`.
2. `size`: the h1 Spearman of the predicted sigma (`sqrt(variance_scaled_h1) x pred_scale`) with |y_h1|, from
   `predictions_oos.npz` (acc_recheck_v1 part B; funnel_night_v1).
3. `dir`: the mean over h0-h2 of the stored direction AUC (5 bps mask).

**Registered secondaries.** They are reported for every arm, with paired intervals where they pair, and never decide:

- `ldisp` = ln(E[(y_h1 - delta_raw_h1)^2] / E[sigma_h1^2]) over the block, and `adisp` = |ldisp|. This is
  acc_recheck_v1 C1's E[r^2]/E[v] in logs, window_sigma's mechanism.
- CRPSS and size at h0 and h2.
- The variance references' h1 CRPSS (`rv_gauss`, `har`) when the scorer stores them.
- `coverage90` at h1.
- **The HD term.** `hd_loss` and `val_hd_loss` at the served epoch, and its share `val_contrib_hd / val_loss`. NT-107's
  qa-deep found that under `window_sigma` the u^2 output factor mostly satisfies this term (Pearson 0.83 pooled). A
  lower HD loss in that arm is therefore not read as an improvement.
- Epochs run, the served epoch, `sec_per_step` (descriptive only: not a timing study), and window_sigma's `n_floored`
  per block (`artifacts/meta.json`).

## Noise, minimum effects, margins, power (`power_inputs.py`, before any GPU time)

The funnel's `hygiene` arm is today's default network, so its stored cells give the noise.

| noise input (stored funnel cells) | dir | size | crpss | adisp |
|---|---|---|---|---|
| within-fold seed sd, set B (3 seeds x 5 folds) | 0.0041 | 0.0054 | 0.0054 | 0.040 |
| sd of fold differences, same seed, near-null pair (hyg_noLET - hygiene, set A, 9 folds) | 0.0035 | 0.0056 | 0.0066 | 0.069 |
| the same, a structural change (hyg_noTIN - hygiene) | 0.0066 | 0.0129 | 0.0100 | 0.158 |
| the same, a real size effect (hyg_noVC - hygiene; size -0.023) | 0.0022 | 0.0223 | 0.0063 | 0.068 |

**Planning sds.**

- `window_sigma` is a structural change with a different first layer: 0.0115 for crpss and 0.022 for size, the largest
  structural values on the D-073 base.
- `ratio_floor` keeps the same initial weights: 0.0066 for crpss and 0.0035 for dir, the near-null pair, with a
  sensitivity check at 0.009 and 0.006.

**Known about the levels.** On set A the D-073 network's h1 E[r^2]/E[v] is already 1.08 on average (0.71-1.80 by
fold); on set B it is 0.97. So on this layout, whose training block sits right before the OOS block, the scale shift
that acc_recheck_v1 C1 measured on capacity_v1's long-file folds (E[r^2]/E[v] 2.2-4.2) is mostly absent. What is left
for `window_sigma` here is the per-fold error (|ln| 0.02-0.59) and its other effects: the per-window scale and the
level-free sigma feature. A negative screen here does not refute C1 on long-block layouts.

| hypothesis | rule | effect or margin | P(pass) at n = 6 / 7 / 9 (planning sd) |
|---|---|---|---|
| WS-crpss | superiority | +0.010 | true 0: 0.01 / 0.01 / 0.00; +0.010: 0.34 / 0.40 / 0.47; +0.020: 0.92 / 0.96 / 0.99 |
| WS-size | superiority | +0.020 | true 0: 0.01 / 0.01 / 0.00; +0.020: 0.36 / 0.41 / 0.48; +0.040: 0.94 / 0.97 / 1.00 |
| RF-crpss | non-inferiority | 0.010 | true 0: 0.84 / 0.91 / 0.98 (0.59 / 0.69 / 0.83 at sd 0.009); true -0.010: at most 0.03 |
| RF-dir | non-inferiority | 0.005 | true 0: 0.80 / 0.88 / 0.96 (0.38 / 0.46 / 0.60 at sd 0.006); true -0.005: at most 0.03 |

**Why these values.**

- +0.010 CRPSS is about 14% of the network's h1 CRPSS on set A (0.073). The bundle gained +0.009 in stage 2 and +0.018
  in stage 3.
- +0.020 size is the funnel's minimum effect, about the network's gap to HAR plus a margin (set B: -0.012).
- The non-inferiority margins are about 14% of the CRPSS level and 20% of the direction edge over 0.5. A 1-seed
  screen cannot certify less. Stage 3 states its own, tighter margins.

## Pass rule (paired differences arm minus control over the complete folds, 95% two-sided t-intervals)

- **`window_sigma`** (the funnel's stage-2 rule):
  - a primary passes if its mean is at least the effect and its lower bound is above 0;
  - a guard-rail fails if its upper bound is below -0.005. The guard-rails are `dir`, and `crpss` when it is not the
    passing primary;
  - the arm passes if at least one of WS-crpss and WS-size passes and no guard-rail fails.
- **`ratio_floor`** (non-inferiority, as loss_prune_v1):
  - a metric passes if its lower bound is above minus the margin, and shows harm if its upper bound is below minus the
    margin; otherwise it is undecided;
  - the arm passes if RF-crpss and RF-dir both pass. It stops on harm in either. Otherwise it is undecided, which also
    means no pass.
- **Card verdict** (D-084 reading 3): `lead` if an arm passes; `reversed` if `window_sigma` passes nothing and a primary
  of it has its upper bound below 0, or `ratio_floor` shows harm; else `stopped`.
- **Tries** (recorded): 2 arms; 4 decided hypotheses (WS-crpss, WS-size, RF-crpss, RF-dir) and 2 guard-rail checks;
  3 primary metrics.
  - Set A has carried earlier network tries: the funnel's 4 screened hypotheses, 6 attribution tries and 2 NT-311
    measures.
  - Set A has also carried the D-084 stage-1 trading screens on stored predictions.

## Learning rates

All arms share today's LRs: LR 1e-3, and the indicator LR 5e-3 (`INDICATOR_LR_MULT` 5). D-086 withheld the measured
band; NT-404 writes lr_range_v3. The shared LR is untested per arm, and this screen's limitation.

`window_sigma` changes the input scale, so its best LR may differ. A negative screen for it can be an LR mismatch. A
stage 3 states each arm's LR, chosen by `neural-trade lr-range` or a 3-value sweep per arm on the screen layout
(OPERATING_MODEL "Each arm's learning rate").

## The material line (D-084 reading 2)

- **How it is scored.** From the stored predictions through the rescore path (`neural-trade scenario rescore`, NT-076,
  which loads each block with NT-367's checks). The study is `configs/strategy_studies/nt107_nt395_s2_cost.yaml`, with
  `calibrated_quantile` at fee 0 and at 10 bps per side.
- **What it shows per arm:**
  - the default strategy's net Sharpe and P&L per block (total return);
  - buy-and-hold on the same blocks;
  - the scorer's random entry at the same frequency (its mean over 100 seeds).
- **Statistic:** the mean over the complete folds with a 95% t-interval over folds.
- **One figure** (`nt107_nt395_s2.png`): the pass table (paired differences with their intervals against the effects
  and margins), and the material line at both costs.
- **One hub card** (`card.json`) for `window_sigma` against buy-and-hold. Every number on it is read from
  `results.json` by key path, and every number it shows appears in REPORT.md.
- The material line never decides a pass.

## GPU budget and stop rule

- **Cap: 2.5 GPU-hours** for the whole screen. GPU time is the sum of the launches' wall times, failed launches
  included.
- **Estimate.** Today's default-network cells on this layout took 344-621 s, median 442 s under 62-87% CPU load (NT-370,
  `cells_wall.tsv`); the funnel's stage 2 averaged about 5.3 min. So 9 folds (27 cells) would take 2.4-3.3 h.
- **Budget rule.** Before each fold, with m the median wall of the done cells so far (8 minutes before the first): the
  fold starts only if the GPU time used plus 3 m is at most 150 minutes. The first cell's wall is checked: if 15 m
  exceeds 150 minutes, fewer than 5 folds fit, so the screen stops and is reported incomplete. Expected: 6-9 folds.
- **Before every launch:**
  - the GPU is free (`nvidia-smi dmon -s um -c 10`: median sm at most 30%, fb at most 2000 MB);
  - the Windows commit charge is under 60 GB, and C: has at least 10 GB free;
  - otherwise the driver waits and checks again. A failed check counts as busy.
- **Failures.** A cell that fails in the machine (MemoryError, the commit limit) is re-run once, and both launches
  count. A preflight block or a hard alarm is a finding: it is reported, not re-run, and the arm loses that fold.
- One GPU job at a time, and no test suite runs from this worktree.

## What a pass leads to

- **`window_sigma` passes:** a stage 3 for NT-107 (3):
  - the finalist and `control` on the 5 never-scored blocks above, 3 seeds each (D-046, D-070), `DETERMINISTIC_GRU` in
    both arms (D-082), each arm's LR measured first;
  - the paired comparator with Holm over the hypotheses passed here, at the same minimum effects;
  - about 30 cells, or about 4-5 GPU-hours with the deterministic mode (an estimate): over the 3-hour cap, so the
    owner is asked first.
- **`ratio_floor` passes:** NT-395's acceptance (1)-(2) as a stage 3, with its own SPEC and tighter margins. It can
  share that stage 3's `control` cells.
- **No pass:** the switch stays off, and the item records the screen. No retry with new margins or folds.

## Known before this SPEC was written

- The stored funnel cells on sets A and B, read for the noise and the levels above, are of other code (006d0d20).
- NT-107's CPU scale check on capacity_v1, and NT-369's floor measurements.
- No cell of `window_sigma` or `ratio_floor` exists on this file; none was run or looked at.

## Deliverables

REPORT.md (or its text, if the harness refuses the write), results.json, the figure, card.json, the analysis scripts,
and every cell's light files. Nothing in this SPEC changes after the first GPU cell; a deviation goes in the REPORT with
its reason.
