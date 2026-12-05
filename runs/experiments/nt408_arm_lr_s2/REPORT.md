# nt408_arm_lr_s2: REPORT (funnel stage 2 for NT-408; against SPEC.md of 2c6e8b62)

_Written by the lead from the text `experimenter-maths` returned; the harness refused the subagent's write of this file._

> **Errata (the lead, 2026-12-06, from qa-deep's PASS on 3e32e262; none changes an outcome).**
> 1. **The stage-3 power for E_cv** used the 7-fold sd of E_naive (0.00818). The SPEC asks for this screen's own sd
>    over its 5 folds (0.00927). With it the interaction sd is 0.0053, and the powers are 0.0285 (E_naive) and 0.0355
>    (E_cv), against the 0.029 and 0.039 below. A stage 3 stays about a 3-4% bet.
> 2. **"The 1e-3 cells ran about 5 hours earlier"** (Limitations): they ran 05:27-07:55Z and the new cells
>    15:40-17:56Z, about 8-10 hours apart.
> 3. **`sec_per_step` 0.65-0.78** below is each cell's median of the per-epoch `sec_per_step` from epoch 2 on. The
>    `status.json` field, the last epoch's value, reads 0.60-0.81 for the same cells. These cells ran in the machine's
>    slow regime (NT-415): about 1.5 times a fast-regime epoch, so the step time is no D-018 evidence.

- **Setup:** Binance BTC/USDT 1-minute (`nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`, sha256 b2b28099...).
  - nt107_nt395_s2's timed layout: train 30 days, validation and calibration 30,000 bars, OOS 14,851 bars; batch 1024;
    at most 14 epochs (`EARLY` 6, `PATIENCE` 3).
  - The D-073 default network, a 60-bar window, horizons 10/15/20 minutes.
  - Seed 0, fast path (D-082): run-to-run noise is inside every difference.
- **Code:** the worktree `D:/Разобрать/nt/nt_exp_408`, branch `nt-408` from 7e0b4030; `src/` never edited.
  - The SPEC was committed alone (2c6e8b62), then its CPU inputs (3c72d194).
  - The scenario, study, driver and check scripts followed (104ceed9), then the checks' outputs and `analyze.py`
    (ff120b48), then `figure.py` (2e05c216), all before any result. The results are in cfdaf6c8.
- **SPEC:** unchanged. The rules below are the SPEC's, applied as written by `analyze.py`, run once.

## Answer

**Both arms keep LR 1e-3 (indicator LR 5e-3). The outcome is "undecided" for both:** no lower LR qualifies, and for
each arm a gain of +0.005 is not excluded for at least one candidate.

| arm | LR | h1 CRPSS: LR minus 1e-3, 5 folds | sd | folds > 0 | dir: LR minus 1e-3 | qualifies |
|---|---|---|---|---|---|---|
| control | 5e-4 | +0.0004 [-0.0058, +0.0065] | 0.0050 | 3/5 | -0.0004 [-0.0051, +0.0043] | no: the gain fails |
| control | 2.5e-4 | -0.0029 [-0.0143, +0.0085] | 0.0092 | 3/5 | -0.0001 [-0.0054, +0.0052] | no: the gain fails |
| window_sigma | 5e-4 | +0.0016 [-0.0023, +0.0054] | 0.0031 | 2/5 | +0.0001 [-0.0010, +0.0013] | no: the gain fails |
| window_sigma | 2.5e-4 | +0.0001 [-0.0014, +0.0016] | 0.0012 | 3/5 | +0.0004 [-0.0012, +0.0020] | no: the gain fails |

- **The rule's outcome per arm** (SPEC "What the screen can claim"):
  - control: 1e-3 kept, undecided. Both upper bounds (+0.0065, +0.0085) are above +0.005.
  - window_sigma: 1e-3 kept, undecided. 2.5e-4 excludes a gain of +0.005 (upper bound +0.0016); 5e-4 misses that by
    0.0004 (upper bound +0.0054).
  - No candidate's upper bound is below 0, so no "lower LR hurts".
- **The guards hold in every case.** The direction guard needs an upper bound of at least -0.005; the lowest is
  +0.0013. No cell collapsed: no failure, and h1 `sigma_dispersion` stays at least 0.05 everywhere. No preflight block,
  no hard alarm.
- **The folds:** -10, -6, -2, -8, -4, all 5 complete for both arms. The budget rule stopped the driver before fold -9.
- **The tries:** 2 arms; 4 qualify decisions, 4 direction guards, 4 collapse checks; 1 primary metric.

## What the LR does on this layout

**The LR moves the served epoch, as expected. It does not move the forecast.**

| arm | served epoch at 1e-3 / 5e-4 / 2.5e-4 (folds -10, -6, -2, -8, -4) | median | epochs run |
|---|---|---|---|
| control | 2,2,2,2,2 / 4,3,3,3,3 / 5,5,5,4,5 | 2 / 3 / 5 | 8 / 9-10 / 10-11 |
| window_sigma | 2,1,1,1,1 / 2,2,2,2,2 / 4,3,3,2,3 | 1 / 2 / 3 | 7-8 / 8 / 8-10 |

- **The served epoch.** Halving the LR moves it about 1.5 times later, close to the SPEC's square-root planning scaling,
  slower than its linear one. No cell reached `EPOCHS` before its patience ran out (none served after epoch 8).
- **The best validation objective does not improve at the lower LRs; it gets slightly worse.**
  - control: +0.046 [-0.079, +0.171] at 5e-4, and +0.095 [+0.008, +0.182] at 2.5e-4.
  - window_sigma: +0.004 [-0.019, +0.026] and +0.017 [-0.010, +0.045].
- **The forecasts barely move.** Mean h1 CRPSS over the 5 folds:

  | arm | 1e-3 | 5e-4 | 2.5e-4 |
  |---|---|---|---|
  | control | 0.0614 | 0.0618 | 0.0585 |
  | window_sigma | 0.0720 | 0.0736 | 0.0722 |

  Neither arm reaches the references on these blocks: rv_gauss 0.0758, HAR 0.0815.
- **The reading this suggests** (NT-408's "why"; descriptive, not a claim the rule makes): a lower LR reaches a similar
  point later, with no better forecast. That leans toward "the network overfits from its first steps" rather than "the
  shared LR overshoots". The rule cannot say "not a lever", because gains of +0.005 are not excluded. One example: on
  control's 2.5e-4, fold -10 alone moves by -0.0183, while the other four folds read -0.0041 to +0.0039.

## What it means for NT-107's stage 3

- **The chosen LRs:** control LR 1e-3, window_sigma LR 1e-3; `INDICATOR_LR_MULT` 5 (indicator LR 5e-3) in both. The
  stage-3 SPEC can state them as tested against 5e-4 and 2.5e-4 on this layout (this screen), with the outcome
  undecided.
- **The window_sigma - control effect at the chosen LRs:**

  | estimate | h1 CRPSS | folds | a 5-fold x 3-seed stage 3 confirms (lower bound >= +0.010) |
  |---|---|---|---|
  | E_naive | +0.0102 [+0.0027, +0.0178] | 7 (every fold with both 1e-3 cells) | P = 0.029 |
  | E_cv (leave one fold out) | +0.0106 [-0.0009, +0.0221] | 5 (this screen's) | P = 0.039 |

  - Every leave-one-out choice also kept 1e-3 in both arms. So E_cv is the 1e-3 difference on this screen's 5 folds.
  - The power uses nt107_nt395_s2's model with the 1-seed sd at the chosen LRs (0.0082), the interaction sd (0.0030) and
    the seed sd (0.0054).
- **So per-arm LRs do not lift window_sigma's effect toward +0.020**, where a stage 3 would have power (0.875). A stage 3
  as specified stays about a 3-4% bet.
- **The arm difference at a common lower LR** (descriptive, 5 folds): +0.0118 [+0.0043, +0.0193] at 5e-4, and +0.0136
  [-0.0058, +0.0330] at 2.5e-4. At 1e-3 on the same folds it is +0.0106, so the change is +0.001 to +0.003, inside the
  noise. The per-arm rule does not choose these.
- **NT-395** (ratio_floor), if it rides in a stage 3, takes control's LR, 1e-3 (SPEC "Arms and learning rates").

## Secondaries (registered; mean over the 5 folds, and the paired difference against 1e-3)

| measure | control 1e-3 | control 5e-4 | control 2.5e-4 | window_sigma 1e-3 | window_sigma 5e-4 | window_sigma 2.5e-4 |
|---|---|---|---|---|---|---|
| h1 CRPSS | 0.0614 | 0.0618 | 0.0585 | 0.0720 | 0.0736 | 0.0722 |
| h0 CRPSS (vs 1e-3) | 0.0654 | -0.0027 [-0.0074, +0.0020] | -0.0053 [-0.0212, +0.0106] | 0.0766 | +0.0016 [-0.0023, +0.0055] | +0.0003 [-0.0019, +0.0025] |
| h2 CRPSS (vs 1e-3) | 0.0600 | -0.0032 [-0.0092, +0.0029] | -0.0073 [-0.0191, +0.0045] | 0.0724 | +0.0003 [-0.0012, +0.0018] | -0.0000 [-0.0012, +0.0011] |
| size, h1 Spearman (vs 1e-3) | 0.3466 | -0.0051 [-0.0215, +0.0113] | -0.0065 [-0.0164, +0.0034] | 0.3473 | -0.0001 [-0.0011, +0.0010] | +0.0010 [-0.0001, +0.0020] |
| \|ln E[r^2]/E[v]\| at h1 | 0.2510 | 0.2499 | 0.2908 | 0.1036 | 0.0686 | 0.1068 |
| coverage90 at h1 | 0.8959 | 0.8964 | 0.8964 | 0.8966 | 0.8965 | 0.8967 |
| h1 sigma_dispersion | 0.2753 | 0.2698 | 0.2645 | 0.4823 | 0.4876 | 0.4933 |
| best validation objective (vs 1e-3) | 7.2425 | +0.0456 [-0.0793, +0.1706] | +0.0952 [+0.0081, +0.1823] | 6.3439 | +0.0035 [-0.0194, +0.0264] | +0.0173 [-0.0104, +0.0451] |
| val_crps_h1 at the served epoch | 0.5664 | 0.5670 | 0.5683 | 0.5523 | 0.5525 | 0.5534 |

- **The direction-signal states (D-066) are the same at every LR:** fold -10 reads no usable signal on h1 and h2 in
  every arm and LR, and the other folds read ok on all horizons.
- `sec_per_step` and the wall times: see "GPU time and the machine".

## Material line (D-084 reading 2; the default strategy, mean over the 5 folds, 95% t)

From the rescore `runs/scenarios/nt408_arm_lr_s2/rescore/nt408_arm_lr_s2_cost-20261205T180037Z/`; the 1e-3 rows come
from nt107_nt395_s2's rescore `nt107_nt395_s2_cost-20261205T080047Z`. At fee 0 both reproduce every cell's stored
backtest exactly (max |diff| 0.0 over net Sharpe, total return and trade count).

| who | net Sharpe, cost 0 | P&L per block, cost 0 | net Sharpe, 10 bps per side | P&L per block, 10 bps per side | trades per block | gross edge per trade, bps |
|---|---|---|---|---|---|---|
| control 1e-3 | +0.57 [-5.41, +6.54] | +0.11% [-4.17%, +4.38%] | -111.90 [-169.16, -54.64] | -62.29% [-82.72%, -41.86%] | 537 | 0.18 [-0.71, 1.08] |
| control 5e-4 | +2.60 [-3.81, +9.01] | +1.83% [-3.02%, +6.68%] | -108.90 [-162.29, -55.50] | -61.53% [-81.06%, -42.01%] | 528 | 0.45 [-0.52, 1.41] |
| control 2.5e-4 | +1.22 [-2.58, +5.02] | +0.79% [-2.14%, +3.72%] | -111.39 [-169.92, -52.86] | -61.75% [-82.41%, -41.08%] | 535 | 0.32 [-0.31, 0.94] |
| window_sigma 1e-3 | +3.89 [+0.47, +7.31] | +2.86% [+0.17%, +5.54%] | -123.92 [-189.94, -57.89] | -65.28% [-83.97%, -46.59%] | 594 | 0.59 [-0.06, 1.24] |
| window_sigma 5e-4 | +4.87 [+0.66, +9.08] | +3.68% [+0.22%, +7.14%] | -124.82 [-191.93, -57.71] | -65.78% [-84.80%, -46.76%] | 609 | 0.72 [-0.07, 1.51] |
| window_sigma 2.5e-4 | +4.58 [+0.85, +8.30] | +3.27% [+0.81%, +5.74%] | -124.70 [-192.93, -56.47] | -65.59% [-84.72%, -46.46%] | 605 | 0.66 [0.01, 1.30] |
| buy-and-hold | +2.19 [-5.08, +9.46] | +2.19% [-5.23%, +9.62%] | +1.99 [-5.27, +9.26] | +1.99% [-5.43%, +9.41%] | 1 | |
| random entry at control 1e-3's frequency | -0.31 [-0.68, +0.06] | -0.18% [-0.40%, +0.04%] | -129.44 [-187.16, -71.71] | -62.35% [-81.45%, -43.24%] | | |
| random entry at window_sigma 1e-3's frequency | -0.35 [-0.70, -0.01] | -0.24% [-0.46%, -0.03%] | -136.17 [-199.38, -72.96] | -66.06% [-83.84%, -48.29%] | | |
| random entry at window_sigma 5e-4's frequency | -0.40 [-0.74, -0.05] | -0.27% [-0.49%, -0.05%] | -138.40 [-201.75, -75.05] | -66.81% [-84.55%, -49.08%] | | |

- **At cost 0** window_sigma's intervals exclude 0 at every LR (net Sharpe +3.89 to +4.87), while control's include it.
  Every arm's interval spans buy-and-hold (+2.19 [-5.08, +9.46]).
- **The gross edge per trade** is 0.2-0.7 bps, the same order as the 0.4-0.5 bps that vol_sizing_s1 and nt107_nt395_s2
  found.
- **At 10 bps per side** every arm and LR loses 61.5-65.8% of its equity per 10-day block.
- The LR does not change what the strategy earns. The material line never decided anything.

## Per-cell values (h1 CRPSS / dir / served epoch)

| fold | control 1e-3 | control 5e-4 | control 2.5e-4 | window_sigma 1e-3 | window_sigma 5e-4 | window_sigma 2.5e-4 |
|---|---|---|---|---|---|---|
| -10 | 0.1354 / 0.5343 / 2 | 0.1414 / 0.5279 / 4 | 0.1171 / 0.5267 / 5 | 0.1579 / 0.5566 / 2 | 0.1567 / 0.5583 / 2 | 0.1573 / 0.5593 / 4 |
| -6 | 0.0851 / 0.5153 / 2 | 0.0884 / 0.5173 / 3 | 0.0890 / 0.5176 / 5 | 0.1025 / 0.5214 / 1 | 0.1084 / 0.5217 / 2 | 0.1043 / 0.5215 / 3 |
| -2 | 0.0315 / 0.5115 / 2 | 0.0270 / 0.5118 / 3 | 0.0274 / 0.5137 / 5 | 0.0312 / 0.5203 / 1 | 0.0311 / 0.5199 / 2 | 0.0313 / 0.5198 / 3 |
| -8 | 0.0085 / 0.5255 / 2 | 0.0107 / 0.5288 / 3 | 0.0117 / 0.5276 / 4 | 0.0171 / 0.5393 / 1 | 0.0208 / 0.5392 / 2 | 0.0178 / 0.5392 / 2 |
| -4 | 0.0466 / 0.5300 / 2 | 0.0415 / 0.5289 / 3 | 0.0475 / 0.5305 / 5 | 0.0515 / 0.5329 / 1 | 0.0510 / 0.5322 / 2 | 0.0502 / 0.5327 / 3 |

The 1e-3 cells are nt107_nt395_s2's (their run ids are in its `results.json`). The 20 new cells, by `cells_wall.tsv`
slot:

| fold | control_lr5e4 | control_lr2p5e4 | window_sigma_lr5e4 | window_sigma_lr2p5e4 |
|---|---|---|---|---|
| -10 | 20261205T154005Z-ff120b48-7c924bad-control_lr5e4__f-10__s0-b57d1c | 20261205T154730Z-2e05c216-f7239ee3-control_lr2p5e4__f-10__s0-b57d1c | 20261205T155742Z-2e05c216-f400e76b-window_sigma_lr5e4__f-10__s0-b57d1c | 20261205T160339Z-2e05c216-2d7f9e63-window_sigma_lr2p5e4__f-10__s0-b57d1c |
| -6 | 20261205T161056Z-2e05c216-179a5228-control_lr5e4__f-6__s0-b57d1c | 20261205T161724Z-2e05c216-2cb7bd2f-control_lr2p5e4__f-6__s0-b57d1c | 20261205T162526Z-2e05c216-54f590b7-window_sigma_lr5e4__f-6__s0-b57d1c | 20261205T163122Z-2e05c216-21153219-window_sigma_lr2p5e4__f-6__s0-b57d1c |
| -2 | 20261205T163800Z-2e05c216-bb0e303a-control_lr5e4__f-2__s0-b57d1c | 20261205T164435Z-2e05c216-3d0e5568-control_lr2p5e4__f-2__s0-b57d1c | 20261205T165219Z-2e05c216-785b6690-window_sigma_lr5e4__f-2__s0-b57d1c | 20261205T165827Z-2e05c216-d7993d46-window_sigma_lr2p5e4__f-2__s0-b57d1c |
| -8 | 20261205T170456Z-2e05c216-b1abf64e-control_lr5e4__f-8__s0-b57d1c | 20261205T171127Z-2e05c216-7c7d8302-control_lr2p5e4__f-8__s0-b57d1c | 20261205T171835Z-2e05c216-49c96461-window_sigma_lr5e4__f-8__s0-b57d1c | 20261205T172437Z-2e05c216-9a613eb9-window_sigma_lr2p5e4__f-8__s0-b57d1c |
| -4 | 20261205T173041Z-2e05c216-d659d78e-control_lr5e4__f-4__s0-b57d1c | 20261205T173655Z-2e05c216-44207bea-control_lr2p5e4__f-4__s0-b57d1c | 20261205T174430Z-2e05c216-eacd68eb-window_sigma_lr5e4__f-4__s0-b57d1c | 20261205T175029Z-2e05c216-5b38f86b-window_sigma_lr2p5e4__f-4__s0-b57d1c |

## The checks before any GPU time

- **Code identity** (`identity_check.json`):
  - The wide golden run, recorded with `nt_exp_s2`'s src (4d604034's, the stored cells' code) and verified with this
    worktree's src at `--atol 0 --rtol 0`, is equal for both arms: 466 of 466 arrays, on the first attempt.
  - window_sigma ran with `--set WINDOW_NORMALIZER=window_sigma`. Its records differ from control's in 284 arrays, and
    its log prints the scale-free input line, so the check really covered window_sigma.
- **The analysis's own config check:** each of the 20 new cells' `config.yaml` equals the stored 1e-3 cell's of its arm
  and fold in every key except `LR`, `MODEL_PATH`, `SCALER_PATH` and `ARTIFACTS_DIR`.
- **Preflight** (`preflight_check.json`):
  - The census and maths of the four new configurations pass with no violation and no warning.
  - The one-batch overfit reductions are 0.303 and 0.302 (control, 5e-4 and 2.5e-4) and 0.217 and 0.235 (window_sigma),
    against 0.11. The SPEC's overfit exception did not apply. Every cell then passed the preflight under `block`.
- **`scenario plan`:** 28 pending dev cells, 7 per variant.

## GPU time and the machine

- **7,799 s = 130.0 GPU-minutes of the 150-minute cap.** That is 20 launches and 20 done cells, with no failure, retry
  or finding (`cells_wall.tsv`, `driver_log.txt`).
  - Per fold: 27.6, 26.2, 26.0, 24.9 and 25.3 minutes.
  - The budget rule stopped the driver before fold -9: 7,799 s + 1,562 s > 9,000 s.
- **Waits, not GPU time:** the gate waited once, 20:55-20:57, for a pytest run with `-n` (pid 43996).
- **Wall clock:** 20:39:46 to 22:56:35.
- **Machine before the launches:** GPU sm 0-2%, fb 547-597 MB; commit 27.5-30.5 GB; C: 13.4-14.2 GB free. The CPU read
  0.4-5.2% before 19 launches and 29.4% before one. C: never came near 5 GB.
- **Cost against the SPEC's model:**
  - The epochs ran as the square-root planning expected: the four new cells of a fold ran 35-39 epochs.
  - The epoch took about 31 s. `sec_per_step` was 0.65-0.78 per cell, near the model's "loaded" value although the CPU
    was quiet before the launches (below).
- **CPU work before and after:**
  - the identity check: four golden runs of 119-185 s each, plus 12 minutes of waiting at the memory gate;
  - the preflight check: 33-43 s per configuration;
  - the rescore and the analysis: a few minutes.

## Deviations from the SPEC

None in the rules, the arms, the folds, the order or the budget. Notes:

1. **The run ids carry two commits.** The first cell's id carries ff120b48 and the other 19 carry 2e05c216, because the
   experimenter committed `figure.py` while the driver ran. 2e05c216 changed only
   `runs/experiments/nt408_arm_lr_s2/figure.py`. `src/`, `configs/default.yaml` and the scenario are identical at both
   commits and at 7e0b4030.
2. **E_naive's folds.** Both arms chose 1e-3, and the stored 1e-3 cells exist on 7 folds, so `analyze.py` (as committed
   before the runs) computed E_naive on all 7. That gives nt107_nt395_s2's +0.0102. On this screen's 5 folds the same
   difference is +0.0106, which is E_cv.
3. **One operational addition** from the lead's brief, not in the SPEC: the driver kills a launch and stops if C: falls
   below 5 GB free. It never fired.
4. **Outcome margins.** window_sigma's 5e-4 upper bound (+0.0054) sits 0.0004 above the +0.005 line that separates
   "undecided" from "not a lever".

## Limitations

- **One seed, fast path, 5 folds.** The choice is a selection on set A's dev blocks, not a verdict.
- **The 1e-3 cells ran about 5 hours earlier** (nt107_nt395_s2). The CPU check shows that the code is identical bit for
  bit. The run-to-run noise between the two sessions is assumed to be what nt312_determinism measured at served epoch
  2 (an h1 CRPSS range of 0.0015); it was not re-measured here.
- **The selection inherited from nt107_nt395_s2.** E_naive and E_cv are measured on folds where window_sigma's lead
  was found, so both inherit that selection.
- **Untested LRs.** No LR above 1e-3, and no indicator LR apart from the main one, was tested.

## Not verified

- **The deterministic stage 3.** That a stage 3 on the deterministic path keeps 1e-3 as the better LR is assumed, not
  tested (the SPEC says so).
- **The step time** (unexplained here, not a timing study). This screen's cells ran at 0.65-0.78 s per step with the CPU
  quiet before the launches. funnel_night_v1's 84 cells ran at 0.430 on 2026-12-01/02, and nt312_determinism's fast runs
  at 0.44-0.52 on 2026-12-03.
  - The load during the cells was not measured: the qa-deep agent ran tests at the time.
  - This may be machine load or a slower step (D-018). The lead may want a quiet timing check.
- **The overfitting reading.** "The network overfits from its first steps" is a reading of the served epochs and the
  validation objective, not a claim of the rule (undecided).
- **QA.** No QA has checked this analysis yet (qa-deep, NT-408's QA line).

## Files

- `SPEC.md` (2c6e8b62, alone); `spec_inputs.py`, `.json`, `.txt` (3c72d194).
- 104ceed9: `configs/scenarios/nt408_arm_lr_s2.yaml`, `configs/strategy_studies/nt408_arm_lr_s2_cost.yaml`,
  `make_fold_specs.py`, `fold_specs/`, `driver.py`, `identity_check.py`, `preflight_check.py` and `nt408_machine.py`.
- ff120b48: `identity_check.json` and `.txt`, `preflight_check.json` and `.txt`, `analyze.py`. 2e05c216: `figure.py`.
- cfdaf6c8:
  - `results.json` and `tables.txt`; `nt408_arm_lr_s2.png`; `cells_wall.tsv` and `driver_log.txt`;
  - the 20 cells' light files, the engine's spec snapshots and the rescore under `runs/scenarios/nt408_arm_lr_s2/`.
- Weights, predictions and the logs stay in the worktree (NT-010).
