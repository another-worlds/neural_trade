# funnel_night_v1, CPU branch: REPORT (2026-12-01, 21:10-21:25)

**Erratum (2026-12-02, lead).** H2 was reported confirmed under this branch's own SPEC rule: Holm rejects 0 and
the mean is at least the minimum effect. That rule is weaker than the project's NT-032 rule, which the funnel's stage
3 names. Under NT-032, the interval's lower bound must be at least the minimum effect (`comparator.py`
`_verdict_from_ci`). Re-judged under NT-032 with Holm ([../rejudge_nt032.txt](../rejudge_nt032.txt)):
- **H1:** still confirmed.
- **H4:** still confirmed.
- **H2** (end_k1, +0.0121 [+0.0079, +0.0163] against +0.010): **inconclusive**.
- **H3:** inconclusive, as before.
The NT-032 verdicts are the ones that count.

**Pre-registration (qa-deep, 2026-12-02).** `SPEC_cpu_confirm.md` was committed together with its results (7e378989,
21:23:22), so git cannot show that it came first. The lead wrote the SPEC before running `night_cpu_confirm.py`, in the
same session, but the only record of that order is the session transcript. From now on, a stage-3 SPEC is committed
alone before its runs (OPERATING_MODEL "The funnel", step 3).

**Answer:**
- **A range-aware anchor beats the close-only HAR on the barrier-touch target.** The anchor is HAR plus Parkinson
  high-low variance, the 15/60-bar range, ATR and Bollinger bandwidth. Confirmed on 18 untouched Binance folds:
  path_k1 +0.024 AUC (18/18 folds).
- On end_k1 the gain is +0.012 (16/18). That is significant but **inconclusive** against its +0.010 minimum effect
  under NT-032.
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
| H2 | end_k1 | R − base | +0.0121 [+0.0079, +0.0163] | 16/18 | +0.010 | confirmed under the CPU SPEC's rule; **inconclusive under NT-032** (erratum) |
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

- The per-family attribution and the reach to other k and horizons below are exploratory, on dev folds only. They
  are not confirmed.
- This is linear and CPU-only; no network is involved.

## Exploratory attribution after the confirmation (night_cpu_families.py, result_families.txt; 9 dev folds only)

What carries H4's +0.011 on path_k1 beyond [HAR, R]? Each group added alone, and each dropped from the full block:

| group | alone | dropped from the full block |
|---|---|---|
| \|stretch\| (\|log close − log EMA_p\| / σ√p, p = 60 / 240 / 1440) | +0.0031 (8/9) | **+0.0057 (9/9)** |
| hour × weekend | +0.0025 (6/9) | **+0.0054 (8/9)** |
| ADX/DI | small | +0.0016 (9/9) |
| RSI, Stochastic, Williams %R, MACD, CCI, Bollinger %b, Keltner, Donchian, MFI, OBV, VWAP, signed EMA distances | about 0 each | about 0 each |

- **The gain is unsigned stretch and seasonality, not the classic oscillators.** This also explains why NT-321 was
  negative: it used signed EMA distances in a linear model, which cannot express a symmetric barrier event. The
  absolute value can.
- **Reach of the block over [HAR, R]:**

  | target | h10 | h15 | h20 |
  |---|---|---|---|
  | path_k1 | +0.0089 | +0.0084 | +0.0076 |
  | path_k2 | +0.0114 | +0.0062 | +0.0007 |

- **For the architecture:**
  - Put the time-of-day and weekend seasonality into the anchor.
  - Give the learnable indicators unsigned (absolute) deviation outputs with learnable periods. Learning a period
    by gradient descent, the VISION product, has a target where it could matter here: |stretch| at a period chosen
    for barrier touches.
