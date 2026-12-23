# later_move_s2: the deep direction networks trained without the jump to the next trade (2026-12-23)

Stage 2, GPU, 11.6 minutes of the 30 allowed (12:27 to 12:39). SPEC, plan (f44c5407) and report script (8fa6d0cb) were committed before the first training. `python report.py` prints everything
below (`out/report.txt`, `out/report.json`).

## Answer

**Neither test passes. The deep networks gain a little when they never see the jump of the last price, less than the SPEC asked for, and they stay level with a linear model of 19 indicators.**

| | difference | result on 23 Binance blocks | asked for | |
|---|---|---|---|---|
| L1 | deep, trained on the later move, minus deep, trained on today's | +0.0018 [+0.0008, +0.0028], 17 of 23 | +0.003 | **fails** |
| L2 | deep, trained on the later move, minus the linear model trained the same way | -0.0002 [-0.0023, +0.0019], 9 of 23 | +0.002 | **fails** |

- **The gain is small but not luck of the start:** all five seeds have it, +0.0006 to +0.0031, mean +0.0018 [+0.0007, +0.0029]. It is as large as the linear model's own (+0.0023, `delay_s1` K4).
  Over the blocks it holds up to a common correlation of 0.08 only.
- **Depth adds nothing one could show.** By the SPEC: for direction the linear model is enough.

## Levels (AUC of moves beyond 5 bps, mean of 10, 15 and 20 minutes)

| | today's metric | one minute later | five minutes later | most confident 5%, bps in 30 minutes |
|---|---|---|---|---|
| default network, stored cells | 0.5304 | 0.5290 | 0.5234 | +1.0 |
| deep, today's move | 0.5396 | 0.5389 | 0.5322 | +1.6 |
| deep, later move | 0.5415 | 0.5400 | 0.5344 | +2.9 |
| linear, today's move | 0.5394 | 0.5382 | 0.5318 | +3.0 |
| linear, later move | 0.5417 | 0.5402 | 0.5343 | +3.2 |
| *mean of the five deep networks' logits, later move* | *0.5433* | *0.5418* | *0.5360* | *+3.5* |
| *that mean and the linear model, each over its spread* | *0.5438* | *0.5423* | *0.5362* | *+3.4* |

A round trip costs 20 bps. The two rows in italics average several models; the rows above them are single networks, whose AUCs are averaged.

## Shown beside, without a rule

| | all 23 blocks | the 14 older | the 9 newer |
|---|---|---|---|
| deep, later - default network | +0.0111 [+0.0045, +0.0177] | +0.0148 [+0.0086, +0.0210] | +0.0054 [-0.0098, +0.0205] |
| linear, later - default network | +0.0113 [+0.0055, +0.0172] | +0.0151 [+0.0090, +0.0211] | +0.0055 [-0.0069, +0.0179] |
| mean of five, later - linear, later | +0.0017 [-0.0007, +0.0040] | +0.0019 [-0.0010, +0.0048] | +0.0013 [-0.0035, +0.0062] |
| mean of five and linear - linear alone | +0.0021 [+0.0007, +0.0035] | +0.0024 [+0.0006, +0.0041] | +0.0018 [-0.0010, +0.0046] |

- The older blocks chose the inputs of both models, so the first column flatters them. On the newer nine nothing is shown against the default network, as in `unseen_days_s2` and `delay_s1`.
- Adding five deep networks to the linear model brings two thousandths. The sum is as good as the best blend of `unseen_days_s2` (+0.0135 and +0.0132 over the default network on these 23 blocks)
  and needs no training on the last 72 days. No rule asked for it, and the blocks have been scored many times.

## What follows, as the SPEC said

- **The linear model of eight years is the candidate for direction,** as the start of the default network's direction skip (NT-450). It costs nothing at training time: 19 weights per horizon.
- **Training on old Bitstamp minutes with the later move** is a free correction, not a lever: +0.002 for a linear model and for a deep one. The first years of that file need it most (`delay_s1`).
- Only days that chose nothing can decide between any of these and the default network (question B).

## Limits

- Ten networks, one design (`sym`), one training file. All blocks share the ten networks and the two linear models.
- The networks were stopped on Bitstamp's last two months, each arm on its own move, so the arms differ in the stop as well. Of the later arm, seed 1 kept its weights of step 64, seed 4 those of
  step 128, the other three the last ones (step 800).
- The networks of today's move with seeds 0 to 2 are those of `unseen_days_s2`, loaded from their weights and not trained again; seeds 3 and 4 were trained in this run. The trainer has not changed
  in between (`deep_history_s1/deep.py`, last commit 1fcd0f70), and for one seed both arms draw the same rows in the same order.
- An AUC of 0.54 is a small edge: nothing here pays for a trade.

## Independent check

`qa-deep`, sixth round of the night, 12:41 to 12:46. Recomputed from the stored forecasts with its own AUC: L1 +0.0018 [+0.0008, +0.0029], 17 of 23; the five seeds and their mean as above; the
common correlation of 0.08; 14,851 minutes in every block, none in the protected days. L2 was not recomputed. It asked for the note on the reused networks, which is in the limits now.
