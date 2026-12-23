# deep_history_s1: REPORT (stage 2, GPU, 2026-12-23)

**Answer.** Eight years of minutes and a deep network do not give the project what thirty days and a linear model miss. The network is a little better
than a linear layer on the same data, and the difference is too small for every test that was written down:

- **Most of the network's lead in direction was the jump of the last price to the next trade** ([bounce_audit_s1](../bounce_audit_s1/REPORT.md), written later the same day). Counted from one minute
  later, network minus linear layer is +0.0017 [-0.0003, +0.0037] instead of +0.0047: not shown. The gain from longer training stands, +0.0036 [+0.0021, +0.0053]. The numbers below are today's metric.
- **Direction, 2020 to 2025-07:** AUC 0.5502 against 0.5455, **+0.0047 [+0.0022, +0.0074]** with the fairer stop rule. The test asked for +0.005. The
  linear reference also stopped at step 24 in 2022; against a logistic fitted to convergence the difference is +0.0042 [+0.0017, +0.0065] (independent
  check). Since 2023 it is +0.0011 [-0.0007, +0.0030]: nothing shown.
- **Size of the move:** CRPSS +0.0012 [+0.0008, +0.0017], better in all six years, a quarter of what was asked.
- **What did matter was how long the direction networks trained.** The usual early stop left them untrained in 2022, 2024 and 2025. With the new stop rule
  they trained to step 480 to 800 in 10 of 12 runs, 5 of them to the cap of 800. That is worth **+0.0043 [+0.0027, +0.0061]**, in 87% of the months and
  all six years (S3 passes); more than four fifths of it come from those three years. Whether the loss that ignores confidence or the longer training
  does it is not separated.
- **On Binance, untuned,** the network trained on Bitstamp reaches 0.5453 on 14 blocks against 0.5307 for the project's default network. The same 19 indicators
  fitted on the block's own thirty days reach 0.5433. On these 14 blocks the years and the depth add nothing
  detectable over that logistic (+0.0002 and +0.0020, intervals of about ±0.008); what separates it from the default network (inputs, model or training) is
  not isolated. On days not seen this night the lead shrinks to +0.005 and is not confirmed ([unseen_days_s2](../unseen_days_s2/REPORT.md)); the size
  network's lead is.

| test | difference | result | months up | years up | passes |
|---|---|---|---|---|---|
| W1 | `sym` - `lin`, AUC, 2020 to 2025-07, at least +0.005 | +0.0026 [+0.0004, +0.0051] | 58% | 2 of 6 | **no** |
| W2 | the same since 2023 | +0.0009 [-0.0010, +0.0031] | 52% | 1 of 3 | **no** |
| W3 | `mix` - `lin`, CRPSS at 15 minutes, at least +0.005 | +0.0012 [+0.0008, +0.0017] | 81% | 6 of 6 | **no** |
| W4 | the same since 2023 | +0.0012 [+0.0007, +0.0017] | 84% | 3 of 3 | **no** |
| S1 | W1 with the new stop rule, at least +0.005 | +0.0047 [+0.0022, +0.0074] | 73% | 4 of 6 | **no** |
| S2 | W2 with the new stop rule | +0.0011 [-0.0007, +0.0030] | 61% | 2 of 3 | **no** |
| S3 | `sym`, new stop - old stop, above 0 | **+0.0043 [+0.0027, +0.0061]** | 87% | 6 of 6 | **yes** |
| T1 to T4 | tuning on Binance | not judged: no GPU time was left | | | |

**Order of events.** SPEC 5e9e2e98 (03:00); its clarifications 1a079f80, eeaa74ba and bd4b1216 came before the scores they concern; the walk's first scores 58093d03
(04:34); the follow-up's SPEC 1fcd0f70 (04:39) before its run; the cut of the transfer cf308b8a (04:55); `stop_report.py` 3c2079da (05:36) before
the follow-up's scores, which are in the commit of this report. Tables: `out/walk_report.txt` (W), `out/stop_report.txt` (S), `out/extra_report.txt`.

## The walk (Bitstamp, one training a year on everything since 2017)

| AUC, moves beyond 5 bps | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | all months |
|---|---|---|---|---|---|---|---|
| linear, old stop | 0.5778 | 0.5381 | 0.5465 | 0.5456 | 0.5310 | **0.5000** | 0.5428 |
| `sym`, old stop (2 seeds) | 0.5913 | 0.5371 | 0.5472 | 0.5450 | 0.5300 | 0.5097 | 0.5459 |
| linear, new stop | 0.5776 | 0.5391 | 0.5465 | 0.5459 | 0.5329 | 0.5212 | 0.5455 |
| `sym`, new stop (2 seeds) | 0.5923 | 0.5389 | 0.5551 | 0.5462 | 0.5362 | 0.5199 | **0.5502** |

- **The untrained year.** With the old stop the linear model of 2025 kept its start (AUC 0.5000), and so did two of the three `sym` seeds. That flattered the
  network in W1 and W2. Without 2025, S1 is +0.0054 [+0.0028, +0.0082] over five years.
- **Direction is harder after 2020:** from 0.58 to 0.59 in 2020 to 0.52 in 2025, for every model; 2022 and 2023 sit above 2021.
- **Beside the tests, exploratory** (`out/walk_report.txt`, `out/stop_report.txt`):
  - depth shows more at longer horizons: with the new stop +0.0101 [+0.0062, +0.0141] at one hour and +0.0096 [+0.0016, +0.0178] at four hours, though at four
    hours not since 2023 (+0.0076 [-0.0051, +0.0192]);
  - a linear layer on the raw sequences adds nothing to the 19 indicators (-0.0001 [-0.0027, +0.0028]), and for size it hurts;
  - for size, all years beat the last 90 days by +0.0063 [+0.0039, +0.0093]; for direction the length does not matter (old stop).

## On Binance without tuning (14 blocks, sets A and B)

| direction, AUC | | size, CRPSS at 15 minutes | |
|---|---|---|---|
| the project's default network | 0.5307 | default network as served | 0.0794 |
| 19 indicators inside the 60-minute window | 0.5394 | the same with one scale per horizon | 0.0873 |
| 19 indicators with their full memory, the block's own 30 days | 0.5433 | HAR | 0.0952 |
| linear, trained on the years | 0.5435 | linear, trained on the years | 0.0953 |
| `sym`, trained on the years | 0.5453 | `mix`, trained on the years | 0.0954 |
| `sym` and 19 indicators refitted on 72 days, the mean of both | 0.5486 | | |

- **Direction.** The network of the years beats the default network by +0.0145 [+0.0086, +0.0205], but the linear model of the years does nearly as well (+0.0018
  [-0.0017, +0.0052] between them), and so does the linear model of thirty days (+0.0020 [-0.0058, +0.0098]).
- **Size.** The network beats the default network with its scale by +0.0081 [+0.0050, +0.0113], 14 of 14, and is level with a HAR (+0.0002 [-0.0011,
  +0.0016]).
- These comparisons were made after the results of the walk and are exploratory. They were repeated on other days in `unseen_days_s2`.

## Money

No level of confidence pays 20 bps a round trip since 2023. The best is `sym` at four hours: its most confident 0.2% of bars earned +20.4 ± 6.9 bps a trade before
costs in 2020 to 2022 and +10.1 ± 4.7 in 2023 to 2025-07 (249 trades). At 10 to 20 minutes the most confident 1% earned 0.3 to 0.7 bps since 2023.

## What the folds share (D-090)

The training blocks are nested and the seeds are the same every year, so the years are not independent. The intervals resample blocks of three months. One
model is trained per year, so they leave out the noise of training. With the years as the unit: W1 [-0.0033, +0.0091], S1 [-0.0023, +0.0108], S3 [+0.0006,
+0.0088]; S3 still passes.
The Binance networks are the same in all 14 blocks.

## Deviations

- The transfer's direction half was stopped after two blocks, unscored, because its pretrained networks were untrained (written before any score). The size
  half never ran: 174 of the 180 GPU minutes were used and the queue's cap refused it. **T1 to T4 are not judged.**
- The second seed of the network trained on the whole history was left out of the follow-up (disk space, note of 05:20). `unseen_days_s2` trained it later.
- The follow-up has two seeds where the walk had three. W1 on the same two seeds is +0.0031 [+0.0007, +0.0057].

## What follows for the project

- **Look at the stop rule first.** The project also stops its direction head on a loss that punishes confidence. A check on stored cells: does the epoch with the
  best scale-free loss rank better? (candidate item)
- **Neither more history nor depth shows a gain for direction at 10 to 20 minutes.** Inputs with memory beyond 60 minutes and fresh data are cheaper to try
  ([freshness_s1](../freshness_s1/REPORT.md)).
- **If depth is tried again, try it at one to four hours,** where it showed most and where a move is large enough to carry costs.

## Corrections (after an independent check, 07:45)

The check reproduced every number and found no protected block scored. It limited the stop rule's gain to longer training as a whole, added the converged
reference for S1 and the intervals by year, and withdrew "the inputs make the difference" and "harder every year".
