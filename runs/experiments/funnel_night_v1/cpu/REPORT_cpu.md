# funnel_night_v1, CPU branch: REPORT (2026-12-01, 21:10-21:25)

**Answer:**
- **A range-aware anchor beats the close-only HAR on barrier targets.** The anchor is HAR plus Parkinson high-low
  variance, the 15/60-bar range, ATR and Bollinger bandwidth. Confirmed on 18 untouched Binance folds: path_k1 +0.024
  AUC (18/18 folds), end_k1 +0.012 (16/18).
- **On top of that anchor, textbook indicators and regime keys add +0.011 AUC to path_k1** (17/18 folds, confirmed).
  This is the first confirmed evidence in the project that indicators carry information beyond a strong volatility
  anchor. It holds for the touch of ±1σ within 15 minutes, which is the event that decides a stop or a take-profit.
- **Direction gains nothing.**

## Stage 1: screens (9 acc_recheck_v1 dev folds, h = 15, against the HAR base)

**night_cpu_screens.py** (24 comparisons; result_cpu.txt). Groups: regime keys (S1a), 14 textbook indicator families
(S1b), both (S1ab).

| target | S1a, regime keys | S1b, indicators | S1ab, both |
|---|---|---|---|
| path_k1 (logistic) | +0.0235 (8/9) | +0.0255 (9/9) | +0.0358 (9/9), Holm p 0.002 |
| end_k1 | +0.013 | +0.013 | +0.018 |
| big20 | 0 | +0.006 | +0.004 |
| direction | −0.018 | +0.005, not significant | −0.013 |

Boosting (GBM) gives the same pattern from a weaker base.

**night_cpu_attribution.py** (20 exploratory comparisons; result_attribution.txt). For path_k1:
- Parkinson HAR alone: +0.018;
- the range block R: +0.026;
- indicators and keys without range-size features (noR): +0.025;
- R and noR together: +0.034;
- noR over R: +0.008 (8/9).

For end_k1 and big20, nothing remains beyond R.

## Stage 3: confirmation (SPEC_cpu_confirm.md, fixed before running; night_cpu_confirm.py; result_confirm.txt)

- **Folds:** the 18 OOS blocks of the night's sets A and B, which no CPU choice used.
- **Model and test:** logistic; Holm over 4 hypotheses.

| hypothesis | target | comparison | mean [95%] | folds > 0 | min effect | verdict |
|---|---|---|---|---|---|---|
| H1 | path_k1 | R − base | +0.0238 [+0.0195, +0.0282] | 18/18 | +0.010 | **confirmed** |
| H2 | end_k1 | R − base | +0.0121 [+0.0079, +0.0163] | 16/18 | +0.010 | **confirmed** |
| H3 | big20 | R − base | +0.0049 [+0.0030, +0.0068] | 16/18 | +0.005 | inconclusive (significant, below the minimum) |
| H4 | path_k1 | (R + noR) − R | +0.0111 [+0.0072, +0.0150] | 17/18 | +0.005 | **confirmed** |

Absolute path_k1 AUC: HAR 0.6076, R 0.6314, R + noR 0.6424.

## What this means

1. **The anchor.** The architecture-paths page's anchor (page 6, 4.3 and 4.5) should be range-aware, not close-only
   HAR. The tactical session's HAR + time of day was also close-only for volatility.
2. **The target.** Barrier touches along the path (NT-320) are where the indicators add information. Direction and
   end-of-horizon size get nothing from them beyond the range.
3. **The network's job.** It should be Δ over a range-aware anchor on path targets. A linear model sets the bar it must
   beat: +0.011 AUC from textbook indicators at textbook periods. Learned periods (the VISION product) must beat that.
4. **Tries:** 44 in stage 1 and 4 in stage 3. The confirmation used untouched folds and a Holm correction.

## Not done

- No per-family attribution of H4 yet: which of RSI, Stochastic, Williams, Donchian, ADX, the keys... carry it.
- k = 2 barriers and other horizons are untested.
- This is linear and CPU-only; no network is involved.
