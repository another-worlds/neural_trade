# SPEC: later_move_s2, the deep direction networks trained without the bounce (stage 2, GPU)

Written 2026-12-23, 12:25, before any network of this study was trained. A pass is a lead, not a win (D-072).

## Why

`delay_s1` (stage 1, a quarter of an hour ago): more than a third of what a model "knows" about direction on Bitstamp in 2018 to 2020 is the jump of the last price between bid and ask. From the
next open only 62% [54%, 68%] of the skill is left there; on Binance all of it. A linear model of 19 indicators, trained on eight Bitstamp years, scores +0.0023 AUC [+0.0011, +0.0035] better on
23 Binance blocks when its training move starts one minute later (K4).

The deep direction networks of `deep_history_s1` learned on the same years with today's move, and they read the raw minutes, the last one included, so they see the bounce better than indicators
do. On the nine blocks of `unseen_days_s2` they are level with the linear model. **Do they become better when they never see the bounce, and then better than the linear model?**

## Arms (the odd mixer `sym` of `deep_history_s1`, its fixed settings, stopped by the scaled validation loss)

| arm | the move it learns, in training and in the validation loss | seeds |
|---|---|---|
| `later` | close[t+1] to close[t+1+h] | 0 to 4, trained here |
| `today` | close[t] to close[t+h] | 0 to 2 stored (`unseen_days_s2`, only their forecasts are computed here), 3 and 4 trained here |
| `linear, later` and `linear, today` | the two linear models of `delay_s1` | |
| `network` | the default network, stored cells | |

Training: Bitstamp 2017-01-02 to 2025-05-19; validation 2025-05-20 to 2025-07-20. Everything else, the order of the random rows included, is the same in both arms of a seed.
**Scored:** the 23 Binance blocks of `delay_s1` with today's metric (AUC of moves beyond 5 bps, mean of 10, 15, 20 minutes; the mean of the seeds' AUC). No closed block is read.

## Tests (paired by block, t interval over 23 blocks)

| | difference | passes when |
|---|---|---|
| L1 | `later` - `today` | mean at least +0.003, lower bound above 0 |
| L2 | `later` - `linear, later` | mean at least +0.002, lower bound above 0: depth adds something to a linear model |

**The luck of the seeds.** All blocks share the same ten networks, so the interval over blocks says nothing about other seeds. The report shows the difference of every seed and a t interval over the
five; when that one contains zero, a pass of L1 is reported as fragile. Break-even correlations as in D-090.

**Shown beside, no rule:** every start of `delay_s1`; the 14 blocks that earlier studies chose on and the 9 newer ones apart; both arms against the default network; the mean of the five logits of an
arm; the sum of `later` and `linear, later`, each over its spread on the Bitstamp validation block; where the edge sits minute by minute.

## What follows

- L1 passes: whatever this project trains on old Bitstamp minutes learns the move from one minute later, and `NT-308`'s long file gets that note.
- L2 fails: for direction the linear model is enough. The candidate to carry on is then the linear model of eight years, as the start of the default network's direction skip (NT-450).
- **Not claimed either way:** a profit. The most confident 5% of the linear model's calls earn about 3 bps in half an hour, a round trip costs 20.

These blocks have been scored many times tonight; the ideas for this study come from them. Only new days can confirm it (question B).

**Budget:** seven trainings of about two minutes and three inferences, 16 GPU minutes; cap 30.
