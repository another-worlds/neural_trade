# REPORT: formula_net_s1, the direction formula against today's network in other years, and does the network know anything that the formula does not?

Funnel stage 1 (CPU; the networks are the 15 cells of `other_years_s3`). Registered 2026-12-23 at 17:07 (af75ec39), before any score of those cells was read. The rules were applied once, at 17:55.

**Checked independently** at 18:25 (`qa-deep`, the thirteenth check): the formula walked again with own code over all blocks, every interval of N1 to N4 equal. Two sentences said more than the numbers and are corrected here.

## Answer

**The formula calls the direction better than today's network in 2021 to 2025 too, by as much as on Binance, and adding the network to the formula gains nothing that a sum of the two can use.** An independent part of the network worth about +0.005 AUC by itself would have been seen.

| rule | 15 Bitstamp blocks, 2021 to 2025 | up | 23 Binance blocks, known before | verdict |
|---|---|---|---|---|
| **N1**: AUC, formula - network | +0.0187 [+0.0104, +0.0270] | 13 of 15 | +0.0180 [+0.0102, +0.0257] | **holds** |
| **N2**: AUC, RSI 30 that nobody trained - network | +0.0119 [+0.0052, +0.0185] | 12 of 15 | +0.0099 [+0.0040, +0.0159] | **holds** |
| **N3**: cross-entropy, network - formula, thousandths of a nat | +2.99 [+0.99, +4.98] | 12 of 15 | +2.67 [+1.53, +3.81] | **holds** |
| **N4**: the network added to the formula, cross-entropy | -0.03 [-0.08, +0.02] | 7 of 15 | -0.07 [-0.16, +0.02] | **not shown** |
| the same in AUC | -0.0000 [-0.0002, +0.0001] | 8 of 15 | -0.0002 [-0.0005, +0.0001] | nothing that matters |

- N4's rule counts all 38 blocks: -0.05 [-0.11, +0.00], AUC -0.0001 [-0.0003, +0.0001]. The Binance half of it had been seen at 17:10, after the registration, in a dry run with made-up forecasts for the 15 blocks; the rule was not changed.
- **What N4 could have seen** (the check's estimate, four cases of five): a gain to the formula of +0.0003 AUC or 0.08 thousandths of a nat. In a part of the network that is independent of the formula that is about +0.005 AUC by itself. A smaller one, or anything that a sum of two log-odds with fixed weights cannot use, would be missed.
- The other way round, the formula added to the network is worth +0.0187 AUC [+0.0105, +0.0269] and +2.99 thousandths of a nat [+1.23, +4.75] on the 15 blocks: as much as the formula alone.
- Counted from one minute later, N1 is +0.0179 [+0.0101, +0.0257] and N2 +0.0115 [+0.0047, +0.0182].
- With a fair AUC ([`auc_fair_s1`](../auc_fair_s1/REPORT.md), 97.5% intervals): N1 +0.0185 [+0.0083, +0.0287], N2 +0.0115 [+0.0034, +0.0196]. Both hold.

## Levels

| | AUC on the 15 blocks, today's / later move | AUC on Binance | cross-entropy below a coin, 15 blocks | on Binance |
|---|---|---|---|---|
| the formula | 0.5505 / 0.5481 | 0.5484 / 0.5463 | 3.93 [1.76, 6.10] | 2.88 [2.29, 3.46] |
| RSI 30, untrained | 0.5437 / 0.5417 | 0.5403 / 0.5389 | | |
| today's network | 0.5318 / 0.5302 | 0.5304 / 0.5290 | 0.94 [0.23, 1.65] | 0.21 [-0.97, +1.39] |

- In a logistic of the two log-odds the formula gets a weight of 0.86 to 0.88 and the network 0.04 to 0.18; on Binance 1.58 to 1.75 and 0.02 to 0.06.
- On these 15 blocks the network's served probability is shown to be better than a coin; on Binance it is not (`direction_formula_s1`).
- Two blocks go to the network: June 2022 (b151, where the formula's probability was worse than a coin) and July 2024 (b225).

## How far this goes

- **It compares what the project has with what could take its place, not two kinds of model on equal terms.** The network trains on thirty days of its own inputs, the formula on every past minute with fading weights. On thirty days the formula loses to RSI 30 (`length_s1`). Whether the network would gain from more days was not tested.
- **The formula's form was looked at on Bitstamp since 2021, these blocks among them.** Its variants differed there by a tenth of N1, so N1 confirms the weakness of the network, not the last thousandth of the formula. N2 has no such debt: the RSI was picked on 2018 to 2020.
- N4's weights come from the other blocks of the same exchange, later ones among them. It asks what the network knows; it is no trading rule. "Not shown" is limited to what a sum of the two log-odds can use.
- The intervals count the blocks as independent. The 15 blocks lie 100 to 110 days apart and the networks share no minute; the formula's history is nested. N1 stays above zero up to a common correlation of 0.22, N2 0.13, N3 0.08. The 23 Binance blocks are neighbours, so their intervals are too narrow (`fold_corr_s1`).
- One training per block; on Binance the mean of one to three.
- Not money: the surest calls of the formula earn 1 to 2 bps, a round trip costs 20.

## What follows

- **NT-520:** the direction part of today's network can be replaced. The candidate is one file (`direction_formula_s1/direction_formula.py`), and RSI 30 is the fallback without any training. A default needs its own stage 3 on days that nobody has used (question B); this study is a lead with an unusually even record: 34 of 38 blocks.
- **A network that starts from the formula** instead of the logistic on 8 returns has to show that its training adds something. So far training added nothing measurable to its present start: +0.0001 AUC [-0.0015, +0.0018] over all 38 blocks (counted after the rule, `other_years_s3/out/after.txt`).
- **For the yardstick:** the AUC of RSI 30 beside every AUC of direction. Today's network would fail that comparison on 30 of 38 blocks.
