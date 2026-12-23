# REPORT: mirror_net_s1, networks found nothing beyond the direction formula, and this design could hardly have seen it

Funnel stage 1, CPU. Registered 2026-12-23 at 17:44 (63fc3747), before any number on real answers (the one older file holds coin answers). The three runs on real prices took 6 minutes each, the artificial markets 15. `python run.py wide odd | wide free | trained | planted`, `python run.py report` -> `out/report.{json,txt}`.
**Checked independently (`qa-deep`, 19:12):** the four verdicts and both controls recomputed. Three things are corrected here: the time above, what the made-up answers can show, and what S20 says.

## Answer

**Neither a wide network of random units nor a small trained one adds anything to the formula that can be shown. But the control in the same run says that the wide one finds about 6% of a made-up rule. So this is "not found", not "nothing is left".**

| rule (98.75%, both moves) | today's move | the later move | |
|---|---|---|---|
| **M1**: formula and mirrored units - formula, 160 blocks since 2021 | +0.0011 [-0.0001, +0.0021], up on 104 | +0.0014 [+0.0001, +0.0024], up on 105 | **does not hold** (today's move misses it by 0.0001) |
| **M2**: the same on 23 Binance blocks | -0.0006 [-0.0032, +0.0020], up on 10 | -0.0007 [-0.0032, +0.0018], up on 9 | **does not hold** |
| **M3**: mirrored units - free units, both with the formula, since 2021 | +0.0002 [-0.0005, +0.0009], up on 91 | +0.0003 [-0.0004, +0.0009], up on 89 | **does not hold** |
| **M4**: formula and trained network - formula, since 2021 | -0.0012 [-0.0039, +0.0010], up on 69 | -0.0010 [-0.0037, +0.0014], up on 71 | **does not hold** |

The formula inside this run has the AUC of `length_s1` on every block, difference 0.

## What it could have seen

Answers were drawn from the formula and one rule outside its reach (RSI 30 counts only in lively, busy minutes) and went through the same fits.

| the rule is worth, if known exactly | mirrored units find (two draws, 98.75%) | free units find |
|---|---|---|
| +0.0022 | +0.0001 [-0.0001, +0.0004] and -0.0000 [-0.0003, +0.0003] | -0.0003 and -0.0004 |
| +0.0055 | +0.0003 [+0.0001, +0.0005] and +0.0004 [+0.0001, +0.0007] | -0.0003 and -0.0003 |

So a rule worth even +0.005 AUC, the smallest effect the project calls worth having, would have come out as a few ten-thousandths, and on real answers it could not have been told from zero: **the made-up answers are kinder than real ones.** They are drawn minute by minute, real moves of neighbouring minutes overlap.
The gain of this rule, if known exactly, varies 2.2 times as much from block to block on real answers (`state_search_s1/luck.py`), and with intervals that much wider none of the four lies clear of zero (+0.0004 becomes [-0.0003, +0.0011]). A random layer spreads its attention over everything at once. `state_search_s1` was added for this reason: an explicit search in one narrow family.

## Beside, no rule

- **Trained on what the formula leaves over, the small network does harm on Binance:** -0.0061 [-0.0091, -0.0031] (95%), better on 6 of 23 blocks. The setting came from 2019 and 2020 (+0.0024 there).
- **Without the formula the mirror helps a little:** 1,024 mirrored units alone against 1,024 free ones +0.0013 [+0.0007, +0.0020] since 2021 (95%), +0.0006 [-0.0012, +0.0024] on Binance. Beside the formula nothing of it is left (M3).
- **Levels since 2021 / Binance:** formula 0.5522 / 0.5484, with mirrored units 0.5534 / 0.5478, with the trained network 0.5510 / 0.5423, RSI 30 0.5449 / 0.5403.
- **The choice stands at the edge of its grid:** the weakest penalty (1) for both kinds of units, the most steps (40) for the trained network. Weaker penalties and longer training were not tried.

## The control on artificial markets (thirty days of training, share of the edge of the planted score)

| | formula | mirrored | free | trained |
|---|---|---|---|---|
| S20, an indicator read together with the state (4 folds) | 0.76 | **0.77** (0.70 was asked) | 0.65 | 0.74 |
| X20, a product of two RSIs (4) | 0.17 | 0.14 | **0.51** | 0.14 |
| R10, one plain RSI (3) | 0.31 | 0.32 | 0.26 | 0.35 |
| N0, nothing (2), AUC | 0.4984 | 0.4986 | 0.5038 | 0.5014 |

**S20 says nothing about the units,** although the SPEC made it the control: the network has the formula's columns too, and the formula alone gets as far (0.76). X20 does say something: as designed, the mirrored network cannot see a product of two signed inputs, the free one sees half of it. On these markets the penalty was chosen on the validation days of each fold.

## Deviation

The first run of the control stopped after nine cells, because it looked for folds of R10 and N0 that do not exist. Repaired at 18:17 (6dad5bff) and run again as a whole; the nine cells came out the same to the last digit.

## What follows

- **No graphics-card hours for a bigger network on these 43 inputs** on the strength of this study: nothing here says that there is something to find. Nothing here proves the opposite either.
- **A null result needs its control in the same run.** Without the made-up answers this report would have said "nothing is left", and it would have been wrong to.

## Limits

One hidden layer. One made-up rule, two draws of each strength. The 160 and the 23 blocks have been scored many times tonight. Nothing here is about money.
