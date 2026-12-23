# SPEC: freshness_s1, what does it cost that the training block is old? (stage 1, CPU)

Written 2026-12-23, 04:44, before any score of this study.

## Question

In the project's timed layout a network trains on 30 days, then come 20.8 days of validation and 20.8 of calibration, and only then the
10.3 days it is scored on. So everything it learned is 42 to 52 days old when it is used. Does that cost skill, and would a refit on
all three blocks, after they have done their job, win it back?

**Why now.** `long_linear_s1`: a logistic on 14 price indicators, refitted every month on its last 90 days, had an AUC of 0.584, 0.547, 0.550, 0.549, 0.531
and 0.523 in 2020 to 2025. `deep_history_s1`: a deep network trained once a year on all minutes since 2017 had 0.591, 0.537, 0.546, 0.546, 0.530
and 0.507. The simple fresh model was better in five of six years. That comparison mixes age, length, inputs and method; here only the
training window changes.

## Data and models

Bitstamp BTC/USD minutes to 2025-07-20 (the protected part is cut off), UTC. Scored blocks of 14,851 minutes, the project's length, one after the
other from 2018-03-01: about 262. Every minute of a block is scored. Every 2nd minute of a window trains (neighbouring minutes share 9 to 19 of
the 10 to 20 minutes they predict, so little is lost). One trial block of 3,000 minutes in February 2018, before the first scored one, was run to time
the code.

- Direction: a logistic regression on the 19 indicators at textbook periods (the inputs of `ind_skip_s2`), and one on 8 trailing returns
  (today's direction skip), both solved to the optimum, L2 0.001. AUC of moves beyond 5 bps, mean of 10, 15 and 20 minutes.
- Size: log variance from 11 past log variances and volumes, hour and weekend, by QLIKE, solved to the optimum; one scale per horizon fitted on the
  calibration block. CRPSS at 15 minutes against a Gaussian with the scored block's own standard deviation, the same for every window.

## Windows

| arm | trains on |
|---|---|
| `layout` | 30 days that end 41.8 days before the block: today's layout |
| `refit` | the same start, but up to 80 minutes before the block: 71.8 days |
| `fresh` | the last 30 days before the block (same length as `layout`, no age) |
| `gap_g` | 30 days that end g days before: 10, 21, 90, 180, 365 |
| `long_90`, `long_365` | the last 90 and 365 days, every 6th and 24th minute |

## Tests

Paired by block. Neighbouring blocks share two thirds of their training minutes, so the 95% interval resamples runs of 6 neighbouring blocks (two
months), 10,000 times.

| | difference | passes when |
|---|---|---|
| F1 | `refit` - `layout`, AUC on the 19 indicators | mean at least +0.003, lower bound above 0 |
| F2 | `refit` - `layout`, CRPSS at 15 minutes | mean at least +0.003, lower bound above 0 |

A pass is a lead: the network's own refit would need a stage 2 on the GPU, because a network could forget more slowly or overfit the
extra days without a validation block.

**Shown beside:** `fresh` - `layout` (age alone), the curve over the gap, the long windows, the 8 returns, every year, and the same arms on the 14
Binance blocks that funnel_night_v1 already scored.
