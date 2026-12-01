# NT-321 (1): CPU screen of a precomputed EMA bank (2026-12-01)

**Answer: negative. Warm long-period EMAs computed once over the whole history add no information beyond the HAR
baseline, for the size of the move or for direction, on Binance BTC/USDT at a 15-minute horizon.** Warm and cold
(today's 60-bar window) long-period EMAs score the same. Only short-period EMA distances (periods of 60 bars or less)
add to direction: +0.0092 [+0.0001, +0.0182] AUC. That passes the fixed rule, but not after the Holm correction over
20 comparisons. Those features are ones the window model already computes nearly warm. The bank's remaining value
is engineering (no EMA work inside a training step, no cold start), not information.

## The question and the fixed rule

The owner's idea of 2026-12-01 ([qa record](../../../docs/qa/2026-12-01-strategy.md)): compute the EMAs the indicators
are built from once, before training, and use them for checks and for training. Precision was measured first
([ema_bank_check.log](../../../docs/presentation/architecture_paths/data/ema_bank_check.log)): on a ×1.2 log grid,
the error is 0.18% of the feature's RMS. This screen asks whether the warm bank carries information.

The design was fixed in [bank_screen.py](bank_screen.py) before it ran, following the NT-321 acceptance (1):

- **Data.** The 9 dev folds -10..-2 of acc_recheck_v1 part B: runs/scenarios/acc_recheck_binance meta.json blocks on
  `nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`. Each model is fitted on the fold's training block (43,200 anchors) and
  scored on its OOS block (14,851). Fold -1 was not computed.
- **Targets.** Horizon 15 bars: direction (5 bps mask), end_k1, path_k1 and big20, as defined in acc_recheck_v1 6.3.
- **Base model.** Logistic regression (C = 1, standardised) on the HAR features. For direction, the base also has
  the scale-free contrarian -r15.
- **Bank.** EMAs of the close on a ×1.2 log grid from 2 to 4,000 bars: 42 periods, 19 of them 60 bars or less.
  Feature = (log close - log EMA_p) / (sigma_t sqrt p).
- **Groups added to the base.**

  | group | features |
  |---|---|
  | SW | short periods, warm |
  | LW | long periods (60 < p <= 4,000), warm |
  | LC | the same long periods computed inside the 60-bar window, as today's network does |
  | VW | log EMA of r² at the long periods, relative to sigma_t² |
  | NOISE | random columns, a control |

- **Pass rule.** The mean paired AUC difference over the 9 folds is at least +0.005, and the 95% t-interval is above 0.

## Results (logistic; result.txt, summary.json)

| target (base AUC) | +SW | +LW | +LC | +VW | +NOISE |
|---|---|---|---|---|---|
| direction (0.5231) | **+0.0092 [+0.0001, +0.0182]** pass, Holm p 0.77 | +0.0075 [-0.0073, +0.0222] | +0.0059 [-0.0028, +0.0145] | -0.0051 [-0.0155, +0.0053] | -0.0014 [-0.0031, +0.0003] |
| end_k1 (0.5741) | +0.0017 [-0.0054, +0.0089] | -0.0045 [-0.0120, +0.0031] | +0.0013 [-0.0053, +0.0078] | -0.0001 [-0.0038, +0.0036] | -0.0009 [-0.0017, -0.0001] |
| path_k1 (0.6000) | +0.0010 [-0.0072, +0.0092] | -0.0051 [-0.0141, +0.0039] | +0.0002 [-0.0080, +0.0084] | +0.0008 [-0.0054, +0.0071] | -0.0012 [-0.0018, -0.0005] |
| big20 (0.7153) | -0.0005 [-0.0020, +0.0011] | -0.0028 [-0.0049, -0.0007] | -0.0004 [-0.0020, +0.0011] | -0.0005 [-0.0021, +0.0011] | -0.0006 [-0.0009, -0.0002] |

Warm minus cold at the long periods: direction +0.0016 [-0.0085, +0.0118]; end_k1 -0.0057 [-0.0101, -0.0014];
path_k1 -0.0053 [-0.0098, -0.0007]; big20 -0.0024 [-0.0032, -0.0016]. Warmth does not help here; for the unsigned
targets the warm long levels are slightly worse.

## Controls

- The base AUCs reproduce acc_recheck_v1's HAR logistic (cpu-unsigned, `har_lr`, h1 dev means) to four decimals:
  0.5741, 0.6000 and 0.7153.
- The NOISE group is never positive. Its small negative values are the cost of fitting 23 useless columns. The
  pipeline shows no false gains.

## Exploratory addendum (not pre-registered; result_gbm.txt)

[bank_screen_gbm.py](bank_screen_gbm.py) (sklearn HistGradientBoosting, 12 more comparisons) asks whether a
non-linear learner finds what the logistic model did not. Its own base is weaker than the logistic base on every
target: direction 0.5175, end_k1 0.5554, path_k1 0.5819, big20 0.6849. The bank's features lift it by +0.004 to
+0.017, but never above the logistic HAR base. The best GBM scores are direction 0.5269 (+LW), path_k1 0.5988 (+SW)
and big20 0.6916 (+LW), against logistic bases of 0.5231 / 0.6000 / 0.7153 and logistic +SW of 0.5323 for direction.
No non-linear information was found.

## Consequences

- NT-321 stops at step 1 (its acceptance makes steps 3-4 conditional on step 1). The negative answer is the record.
- Warm long indicators are not a reason to bring the series engine (NT-064 to NT-068) forward. On this evidence, the
  "new core" step of the architecture-paths page (page 6, step 4 of 4.8) would be for speed only.
- Short EMA distances add about +0.009 to the linear direction base. This matches the known linear ceiling for
  direction (lr13 0.525-0.527 on these folds), not new information.
- Tries in this screen: 20 pre-registered plus 12 exploratory. The single nominal pass does not survive the Holm
  correction.

Files: bank_screen.py, bank_screen_gbm.py, result.txt, result_gbm.txt, summary.json, summary_gbm.json, run.log,
run_gbm.log. CPU: about 40 s for the logistic screen and about 3 min for the addendum.
