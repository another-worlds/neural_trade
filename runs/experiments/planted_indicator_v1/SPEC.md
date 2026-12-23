# planted_indicator_v1: does the default network find an indicator that is really there?

Pre-registered before any network ran on these markets (hyp_night_v1, owner request of 2026-12-23, D-089). Exploratory
stage 2 of the funnel (D-072): one seed per fold, a pass is a lead, not a verdict between arms.

## Question

On the real market the network is level with a 13-feature logistic (NT-309). Two readings fit that: the market holds
nothing more at 10 to 20 minutes, or the network cannot find it. No study has separated them. Here the answer is planted:
real Binance bars keep their size, range and volume, only each bar's sign is redrawn, with a known rule
(`planted_market.py`). The rule's own score (the oracle) is the ceiling.

## Markets (seeds of the draws 2001 to 2004)

| market | rule | P(up) | what it tests |
|---|---|---|---|
| X20 | RSI 15 x RSI 45, both squashed, centred | 0.5 + 0.20 w | the main test: a combination that no single indicator shows |
| X35 | the same | 0.5 + 0.35 w | the same, easy |
| R10 | RSI 45 | 0.5 + 0.10 w | one plain indicator |
| N0 | none | 0.5 | does the network invent a signal |

`checks` in `planted_market.py` and a second reading of the files: |return| of every bar is unchanged, highs and lows hold
the body, the realised slope is 0.198 / 0.352 / 0.097 / -0.001.

## Arm, folds, seeds

The shipped default network (hygiene bundle, `configs/default.yaml`), nothing tuned, on the Binance timed layout of
nt417_overfit_s2 (train 43,200, val and cal 30,000, OOS 14,851 bars, batch 1024, 14 epochs), fast path (D-082).

| market | folds (seed) |
|---|---|
| X20 | -9 (1), -7 (2), -5 (3), -3 (4) |
| X35 | -8 (5), -4 (6) |
| R10 | -10 (7), -6 (8), -2 (9) |
| N0 | -8 (10), -4 (11) |

What the folds share (D-090): each fold has its own seed; the training blocks do not overlap (starts 44,553 minutes
apart, blocks of 43,200); signs are drawn independently per bar. No fold here is a never-scored block's first look: only
the direction is read, and its signs are synthetic.

## References on the same OOS bars (CPU, `references.py`, run before this SPEC; no network)

Mean AUC over h0 to h2 (moves beyond 5 bps), nine folds:

| market | oracle | linear, textbook indicators | plus the right product | plus textbook products | boosting |
|---|---|---|---|---|---|
| X20 | 0.5830 | 0.5175 | 0.5777 | 0.5767 | 0.5696 |
| X35 | 0.6650 | 0.5684 | 0.6620 | 0.6627 | 0.6621 |
| R10 | 0.5522 | 0.5458 | 0.5457 | 0.5430 | 0.5384 |
| N0 | 0.4911 | 0.4969 | 0.4967 | 0.4996 | 0.4992 |

## Measure and rule (fixed here)

AUC of the served P(up) on the OOS block (moves beyond 5 bps), averaged over h0 to h2, then over the market's folds.
**Retention** R = (AUC_net - 0.5) / (AUC_oracle - 0.5) on the same bars. What the references keep, nine folds: X20 linear
0.21, boosting 0.84; X35 0.41 and 0.98 (a strong rule bends the path, so single indicators see a part);
R10 0.88 and 0.74. So the data hold the answer, for a learner that is not told the rule.

"Above linear" means: the mean AUC difference net - linear over the same bars has a 95% interval above zero (paired block
bootstrap, blocks of 240 bars, folds resampled with their blocks).

1. X20 and X35, each: **finds the combination** = R >= 0.70 and above linear; **does not find it** = not above linear;
   **partly** = above linear with R < 0.70.
2. R10: **keeps a plain indicator** = R >= 0.70.
3. N0: **invents nothing** = |AUC - 0.5| <= 0.02.

Noise: one fold's AUC has a standard error of about 0.012 (three correlated horizons, about 990 independent moves at h1),
so four folds place R on X20 within about +-0.10 (one standard error 0.07).

Exploratory, no rule: validation AUC by epoch (cannot represent it, or stopped too early), where the periods went (15, 45),
the epoch served.

## What each outcome means

- Finds it: the null results on real bars speak about the market.
- Does not: the network is the bottleneck for combinations. Then a network built for combinations is judged on the same
  markets, folds and seeds with the same rules, under an amendment committed before its first cell.

## Budget

11 cells of about 6.5 minutes: about 72 minutes; cap 100. One cell at a time (`../hyp_night_v1/gpu_queue.py`). A cell that
fails for the machine is re-run once; a failure of the training itself is a finding.

## Amendment 1 (2026-12-23, 02:41, before any cell finished an epoch)

- What happened. Three starts were stopped by the queue's memory guard (commit charge over the limit, C: under 5 GB free):
  `default_X20_f-9` twice (at 02:02 and 02:14) and `default_X35_f-8` once (at 02:35). None had finished an epoch, so there
  is no number of any default-network cell yet.
- Rule. A start that the memory guard stops before the first epoch ends is not an attempt: it does not use up the one
  re-run of "Budget". A cell stopped after its first epoch, or failed by the machine later, is re-run once, as before.
- Cause and remedy. Every start also ran the preflight's knob census, a heavy CPU subprocess beside the GPU process. All 11
  cells share one census key; it was computed once, off the GPU, at 02:38 (no findings) and is read from the cache now. The
  configuration of the cells is unchanged.
- The exploratory line "validation AUC by epoch" uses the validation direction loss and balanced accuracy instead: the
  training log has no validation AUC. The tests and thresholds above are unchanged.

## Amendment 2 (2026-12-23, 11:11, before any score of a default-network cell was read)

- State: one of eleven cells has finished (`default_R10_f-10`, 18.1 minutes, while other studies trained on the CPU); its score has not been
  looked at. The memory guard stopped four starts before the first epoch ended (X20 fold -9 and X35 fold -8, twice each; 8.1 minutes lost).
- The cap of 100 minutes was set for 6.5 minutes a cell. Finished cells now count against a cap of **150 minutes**, inside the limit of
  3 GPU-hours per study; the lost minutes are reported beside it. If the cap is reached, the cells last in the queue (X20 fold -9 and X35
  fold -8) are left out, and the REPORT says that X20 then rests on three folds and X35 on one.
- Tests, thresholds, markets, folds and seeds: unchanged.
