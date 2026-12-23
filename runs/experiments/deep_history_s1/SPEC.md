# SPEC: deep_history_s1, a deep network on years of minutes (funnel stage 2)

Written 2026-12-23, 03:00, before any model of this study was scored on 2020-2025 or on Binance bars. A pass is a lead for a
stage 3, not a win (D-072).

## Question

The project trains on 7 to 90 days, and its network does not beat linear models (NT-309, seriesnet_s1). Is that the market, or
the amount of data? Here a network sees every minute since 2017, on three scales at once (an hour, five hours, thirty hours).

## Data

Bitstamp BTC/USD minutes to 2025-07-20 (the protected part is cut off), clock converted to UTC. The Binance file
2025-10 to 2026-09 for the transfer, on the 14 OOS blocks that funnel_night_v1 already scored (sets A and B). The five never-scored
blocks are not scored here either. As in the project's own cells, parts of them lie inside other folds' training, validation and
calibration blocks (wording corrected 03:54; the first version said "are not read").

## Network (`deep.py`)

Two towers, each with its own loss and its own early stop: direction (cross-entropy outside 5 bps) and size (QLIKE against
realised variance). Inputs per anchor, scaled by the anchor's own day of volatility and volume: 3 scales x 60 steps x 6
channels, plus the static features. A mixer (37 tokens, 64 channels, 2 blocks, 88,724 weights) is added to a linear layer and
starts at zero.

| arm | what it is |
|---|---|
| `lin` | the linear layer alone: 19 indicators (direction); 11 log variances and the clock (size, a HAR) |
| `wide` | `lin` + a linear layer on the same sequences: the same inputs, no depth |
| `sym` | the mixer made odd, f(x) - f(mirror x): it cannot learn a drift. The arm of the direction tests |
| `mix` | the mixer. The arm of the size tests |

**What was seen.** The development year: training 2017-01 to 2018-10, validation to 2018-12, scored on 2019 (11 jobs, dev2; and
an earlier convolutional version, dev). The settings come from it: 800 steps of 2,048 anchors, rate 1e-3, dropout 0.3,
decay 0.1 (variant e, the lowest validation loss among the `mix` runs); `sym` for direction by validation loss. On 2019: AUC
`lin` 0.5733, `mix` 0.581 to 0.585, `sym` 0.5853; CRPSS at 15 minutes `lin` 0.0549, `mix` 0.0649. 2019 is not used again.

## Walk-forward

Test years 2020, 2021, 2022, 2023, 2024 and 2025 to July 20, every 5th minute. The 60 days before a year (one day apart)
choose the epoch and fit one sigma scale per horizon; everything earlier trains. Seeds 0, 1, 2 for the test arms.

## Tests (paired by month: the metric's mean over seeds, minus `lin`; 95% bootstrap over blocks of 3 months)

| | difference | months | minimum effect |
|---|---|---|---|
| W1 | `sym` - `lin`, mean AUC at 10, 15, 20 minutes | 67, 2020 to 2025-07 | +0.005 |
| W2 | the same | 31, 2023 to 2025-07 | +0.005 |
| W3 | `mix` - `lin`, CRPSS at 15 minutes | 67 | +0.005 |
| W4 | the same | 31 | +0.005 |

A pass: the mean reaches the effect and the lower bound is above 0. W2 and W4 decide whether it matters today: the old market
was thinner and its last price bounced between bid and ask.

## Transfer to Binance (14 blocks, paired t over blocks)

Pretrained on Bitstamp to 2025-05-19 (validation to 2025-07-20), then tuned for 200 steps on the block's own 30 training days
(3 seeds), against (a) the project's default network on the same blocks and (b) the same network from scratch on those 30 days.

| | difference | minimum effect |
|---|---|---|
| T1 | tuned direction - default network, mean AUC | +0.010 |
| T2 | tuned size - default network, h1 CRPSS | +0.010 |
| T3 | tuned - from scratch, mean AUC | +0.005 |
| T4 | tuned - from scratch, h1 CRPSS | +0.005 |

## Beside the tests (exploratory)

`wide` (depth or inputs?), training on the last 365 and 90 days only, `mix` for direction, 60 minutes and 4 hours, the
untuned network on Binance, SeriesNet and HAR on the same blocks; what the most confident 1% and 5% of bars earn before costs,
with thresholds from the validation block.

## What the folds share (D-090)

The training blocks are nested (each year contains the ones before it) and the seeds are the same in every year, so the years are
not independent; the report gives every year's difference and the number of years above zero. The 14 Binance blocks lie in the
same nine months; every tuned network starts from the same three pretrained ones.

## Budget

About 60 minutes for the walk (84 + 6 jobs), 40 for the transfer (120 jobs); 26 used so far. Cap 180 minutes, one GPU job at a
time (`../hyp_night_v1/gpu_queue.py`).

## Clarification (03:01, before the first walk-forward score)

AUC counts moves beyond 5 bps, as in the project's other tables (the development numbers above count every non-zero move). CRPSS of
a month is against a Gaussian with that month's own standard deviation, so both arms share the denominator.

## Transfer, the sigma scale (03:21, before the first transfer job)

The plan as committed kept predictions on the OOS blocks only. T2 and T4 fit one sigma scale per horizon on each block's own calibration
days, as the default network and seriesnet_s1 do, so every transfer job now also predicts those days (every 5th minute). Nothing
else changed. The tests are computed by `transfer_report.py`, written before any transfer job ran.

## Transfer, the same scale for the network (added 03:54, before the first transfer job)

The default network's stored CRPSS is "as served", without the one sigma scale per horizon that every other size model here gets.
`seriesnet_s1/net_scale.py` found that this scale alone is worth +0.008 to it. So T2 is judged against the network WITH the scale (`net_k`);
the difference to the network as served is shown beside it. This makes T2 harder, not easier.

# Follow-up, written 04:39 after the walk's results and before its own run: did the stop rule cause the null result?

**Why.** In 2022, 2024 and 2025 the direction networks kept the weights of the first check (24 or 32 steps of 800), and in 2025 the
linear reference and two of the three `sym` seeds kept their start (step 0, AUC 0.5000 for `lin`). The stop looks at the cross-entropy
of the 60 days before the year. That loss also punishes confidence: a network trained on the livelier market of 2017 to 2020 is too
sure of itself on a later one, so its loss rises while its ranking may still improve. AUC does not see confidence. So the walk may have
judged barely trained networks.

**Run.** The same jobs with one change (`stop: scaled`): the validation loss is taken after one free scale per horizon. `lin` (one seed) and
`sym` (seeds 0 and 1) for the six years, and the pretrained ones scored on the 14 Binance blocks (no tuning). 21 jobs, about 22 minutes, within
the study's 180.

**Rules** (the same months, bootstrap and effect as W1 and W2):

| | difference | passes when |
|---|---|---|
| S1 | `sym` - `lin`, both with the new stop, 67 months | mean at least +0.005, lower bound above 0 |
| S2 | the same since 2023 | the same |
| S3 | `sym` with the new stop - `sym` with the old one, 67 months | lower bound above 0: the stop did cost ranking |

If S1 and S2 fail, the walk's conclusion stands on trained networks. If they pass, the result is a lead, and the walk's conclusion about direction
is withdrawn. Shown beside them: the linear model refitted every month on its last 90 days (`long_linear_s1`), and the untuned network on Binance.

# The transfer, cut (written 04:56, before any score of the transfer was computed)

The transfer's log shows that the old stop rule also left the pretrained direction networks at their start: best step 32, 0 and 32 for the
three seeds, 0 for `lin`. "Tuned from pretraining" is then the same network with a smaller rate, so T1 and T3 cannot say anything about years of
history. The pretrained size networks trained normally (step 704 of 800).

- The direction jobs of the transfer were stopped after 2 of 14 blocks. **T1 and T3 are not judged.** The two finished blocks are not scored.
- The time goes to the follow-up above: its pretrained networks, with the fairer stop, are scored on all 14 Binance blocks as they are, without tuning.
- The size jobs run as registered: **T2 and T4 stand.**
- The study's cap of 180 GPU minutes stays. About 136 are used. The follow-up may take 28 (its jobs are ordered so that one full seed comes first), the
  size jobs the rest.

### Note of 05:20: one side job left out

At 05:18 the queue stopped the follow-up job, because disk C: had 4.4 GB free (other programs had taken the memory; commit charge 84 GB). 17 of its
21 trainings were finished and stored. The study had then used 158 of its 180 GPU minutes. So the last side training, the second seed of the
network pretrained on the whole history (`pre_dirS_net_s1`), is left out; the first seed is there. The tests S1 to S3 do not use it. No score had
been looked at.

### Note of 05:40: one seed instead of three for the size transfer

The machine is slow tonight (starting TensorFlow took 4.5 minutes at 05:27), so 48 more size trainings do not fit into the 180 minutes. Decided before any
size score of the transfer was computed: the 12 open blocks are trained with seed 0 only, tuned and from scratch, and T2 and T4 use seed 0 in all 14
blocks. If the study has used more than 172 minutes when the follow-up ends, these jobs do not run, and T2 and T4 are not judged.
