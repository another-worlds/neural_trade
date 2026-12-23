# SPEC: seriesnet_s1, a small network with separate parts for direction and size (funnel stage 2)

Written 2026-12-23 at about 02:22, before any SeriesNet number on set B or on a planted market was computed. Exploratory: a pass is a
lead for a stage 3, not a win (D-072).

## What was seen before this SPEC

Set A (folds -10..-2 of funnel_night_v1_screen, one seed of the default network) was used to design SeriesNet and to pick
the two arms below (`logs/a1.log`, `logs/a_ladder.log`):

- **size:** every variant reaches 0.089-0.091 of h1 CRPSS, the level of HAR (0.0904), against 0.0735 for the default network;
  memory beyond 120 minutes adds nothing;
- **direction:** 19 fixed indicators in one linear layer give a mean AUC of 0.538, against 0.525 for the default network and
  0.527 for a logistic on trailing returns. Learnable periods and learned products add nothing that nine folds can resolve.

Of set B (5 folds, 3 seeds of the default network, funnel_night_v1_confirm) only this is known to the author: the default
network's own scores (AUC 0.5412, h1 CRPSS 0.0901) and that HAR is 0.0136 above it (`har_anchor_s1/encompass.json`). So H1
below is close to foreseeable: it checks that SeriesNet keeps HAR's level, not that HAR's level is new.

## Arms (fixed)

- **V120:** ln variance linear in ln EMA(r^2) at five memories on a log ladder 4..120 bars, ln EMA(Parkinson) at four, ln
  EMA(volume) at two, hour harmonics and weekend; QLIKE against the realised variance of the next h bars.
- **L60:** a linear layer on 19 indicators (RSI, distance to an EMA, Bollinger, signed volume flow, stochastic, two volatility
  ratios) at fixed periods on a log ladder 4..60 bars; masked cross-entropy.
- Both: weights from the fold's training block, the epoch from its validation block, one sigma scale per horizon from its
  calibration block, seed 0, as `run_s1.py` stood at this commit.

## Hypotheses on set B, judged by the paired t interval over the 5 folds (the default network averaged over its 3 seeds)

| | difference | passes ("beats") | a lead | fails |
|---|---|---|---|---|
| H1 size | V120 - default network, h1 CRPSS | lower bound >= +0.010 | lower bound > 0 | otherwise |
| H2 direction | L60 - default network, mean AUC of h0..h2 (5 bps deadband) | lower bound >= +0.010 | lower bound > 0 | otherwise |
| H3 direction | L60 - logistic on trailing returns, the same AUC | lower bound >= +0.010 | lower bound > 0 | otherwise |

Expected power: on set A the fold sd of the H2 difference was about 0.013, so 5 folds resolve about +0.016: H2 will probably
be undecided on set B alone even if the gain is real. The pooled 14 folds are reported beside it and labelled as
containing the design folds.

What the folds share (D-090): set B's training blocks do not overlap each other; each lies inside the span of set A's
folds, so set B is another sample of the same nine months, not of another regime. L60 and V120 have one seed, the same in
every fold; both are convex up to the early stop, so the seed only orders the batches.

## The planted markets (amendment to planted_indicator_v1, its cells and rules unchanged)

SeriesNet arm `prod` (19 indicators at learnable periods + 6 learned products), seeds 0, 1, 2, and `lin_frozen`, on the same
market x fold cells as the default network: X20 -9 -7 -5 -3, X35 -8 -4, R10 -10 -6 -2, N0 -8 -4. The same rules on the mean over
seeds: X20 / X35 "finds the combination" at retention >= 0.70 and above the linear reference; R10 "keeps a plain indicator" at
>= 0.70; N0 "invents nothing" at |AUC - 0.5| <= 0.02. No reference is refitted.

Cost: CPU only (numpy), minutes.
