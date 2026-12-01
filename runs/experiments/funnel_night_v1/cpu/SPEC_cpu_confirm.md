# funnel_night_v1, CPU branch, stage 3: confirmation SPEC (fixed 2026-12-01 ~22:00, before running it)

Stage 1 ran on the 9 acc_recheck_v1 dev folds: night_cpu_screens.py (24 comparisons) and night_cpu_attribution.py
(20 exploratory comparisons). It produced two finalists. This confirmation runs them on 18 folds that no CPU choice
used: the OOS blocks of the night's set A and set B (SPEC.md). That is acc_recheck_binance's row blocks shifted by
14,851 and 29,702 minutes; the Binance file is a gap-free minute series, so a row shift is a time shift, and the
script checks the timestamps. These folds hold no CPU choice. The GPU funnel judges on them too, which is a judgement,
not a choice.

- **Model:** logistic (C = 1, standardised), fitted on each fold's training block and scored on its OOS block; h = 15.
- **Base:** HAR. **R** = Parkinson HAR (log mean of ln(H/L)² / 4 ln 2 over 15 / 60 / 240 / 1440 bars) + the 15- and
  60-bar range relative to sigma + ATR14 / sigma + the Bollinger bandwidth. **noR** = the indicators and regime keys
  without the range-size features (night_cpu_attribution.py).

| hypothesis | target | comparison | minimum effect |
|---|---|---|---|
| H1 | path_k1 | R - base | +0.010 |
| H2 | end_k1 | R - base | +0.010 |
| H3 | big20 | R - base | +0.005 |
| H4 | path_k1 | (R + noR) - R | +0.005 |

- **Verdict per hypothesis**, on the paired differences over the 18 folds with a 95% t-interval and Holm over H1-H4:
  - **confirmed:** the Holm-adjusted test rejects 0, and the mean is at least the minimum effect;
  - **refuted:** the interval's upper bound is below the minimum effect;
  - **inconclusive:** otherwise.
- **Tries so far:** 44 in stage 1, plus these 4.
