# REPORT: one_indicator_s1, one textbook indicator that nobody trained calls the direction at least as well as today's network

Stage 1, CPU, 37 seconds, nothing trained. SPEC and `run.py` were committed before any number (48532524, 15:06). **Checked independently (`qa-deep`, 15:12):** RSI, AUC and moves computed again with other code agree to 4e-8. The check found the numbers right and the first
wording too strong; what it asked for stands in "How much this says". `python run.py` -> `out/blocks.json`; `python run.py report` -> `out/report.{json,txt}`.

## Answer

**The network's direction is not worth more than one textbook indicator.** RSI 14, read against its direction (a high RSI calls a fall) and never trained, has an AUC of 0.5370 on the 23 Binance blocks against 0.5304 for today's default network. Both rules asked whether
the trained one is better; both fail, and the intervals lie on the other side of zero.

| rule | today's move | the later move | |
|---|---|---|---|
| O1, network - RSI 14, 23 Binance blocks | -0.0065 [-0.0123, -0.0007], up on 8 | -0.0063 [-0.0123, -0.0004] | **fails** |
| O2, the network's starting formula - RSI 14, 160 Bitstamp blocks since 2021 | -0.0041 [-0.0065, -0.0021], up on 61 | -0.0044 [-0.0069, -0.0021] | **fails** |

[`prior_s1`](../prior_s1/REPORT.md) followed it up with a choice made on the years 2018 to 2020 only: an RSI of 30 minutes, +0.0099 [+0.0040, +0.0159] over the network. It chose the period on other days; that RSI beats the network on these blocks was already known,
so it is not an independent confirmation.

## Levels (AUC of moves beyond 5 bps, mean of 10, 15 and 20 minutes; today's / the later move)

| | trained on | 23 Binance blocks | 160 Bitstamp blocks since 2021 | all 261 |
|---|---|---|---|---|
| today's network | 30 days | 0.5304 / 0.5290 | | |
| its start, a logistic on 8 returns | 30 days | 0.5304 / 0.5291 | 0.5365 / 0.5337 | 0.5538 / 0.5388 |
| **RSI 14** | nothing | **0.5370 / 0.5353** | **0.5406 / 0.5381** | **0.5574 / 0.5460** |
| the best of 13 indicators on the training days | one choice and a sign | 0.5342 / 0.5322 | 0.5369 / 0.5346 | 0.5544 / 0.5424 |

- **Every one of the 13 has to be read against its direction,** in 100% of the blocks on Binance and in 88% (MACD) to 100% since 2021. On this scale the market gives back a little of what it has just done.
- **On Binance 10 of the 13 stand above the network** (RSI, DMI, volume flow, distance to VWAP, distance to EMA 20, MFI, CCI, Bollinger, SMA 9 - 30, Donchian: 0.5308 to 0.5370); stochastic, rate of change and MACD do not.
- **Choosing the best of the 13 on thirty days costs** 0.003 to 0.004 against taking RSI 14 every time: a first sign that thirty days are too few to choose from.
- The network's P(up) and the reversed RSI 14 have a rank correlation of 0.69 (0.40 to 0.89 by block).
- With a fair AUC ([`auc_fair_s1`](../auc_fair_s1/REPORT.md)) the levels on Binance are 0.5367 for RSI 14, 0.5394 for RSI 30 and 0.5297 for the network. Only periods of two hours and more lose 0.002 to 0.009.

## How much this says

- **RSI 14 was not picked innocently.** `luck_line_s1` had shown on these 23 blocks that rules on RSI earn at cost 0 and trade like the network. After the fact RSI 14 is the best of the 13 there. The competitor that was fixed in advance, the best one on the training days,
  is level with the network: -0.0037 [-0.0093, +0.0019]. On Bitstamp since 2021 no such hint existed.
- **Fourteen blocks carry the difference on Binance.** RSI 14 minus the network: +0.0104 [+0.0035, +0.0172] on set A (nine), +0.0078 [-0.0015, +0.0170] on set B (five), +0.0020 [-0.0123, +0.0164] on set G (nine neighbouring blocks). That is the days, not the
  stored networks: against the starting formula, fitted anew on the same days, it is +0.0090, +0.0086 and +0.0029, and the network stays within 0.0014 of its start in every set (`prior_s1/out/check.txt`).
- **It is not the RSI's longer memory:** inside the network's 60-minute window RSI 14 gives the same (0.0064 instead of 0.0065, by the check).
- **Neighbouring blocks drawn together** leave it above zero: [+0.0012, +0.0119] in runs of three.
- "Is better" is the other reading of a failed rule, not a rule of its own; and since 2021 the difference is below the +0.005 that the project calls worth having.

## No money

The calls of RSI 14 in the outer 10% of a block earn 0.6 bps in 15 minutes on Binance ([+0.1, +1.0]) and 0.7 since 2021. A round trip costs 20.

## What follows

- **Every claim that the network knows something about direction needs this line beside it:** AUC of a reversed RSI, untrained. It is VISION's manual search in its smallest form. The logistic on 8 returns, the baseline so far, is a weaker opponent.
- **For NT-520:** see `prior_s1`.

## Limits

One year of Binance, 23 blocks in part next to each other. The network of the timed layout (30 days of training); the reference setup trains on 7 days and was not looked at. Direction only: for the size of a move the opponent is HAR.
