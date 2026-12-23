# REPORT: planted_indicator_v1, the default network does not find a product of two indicators, and a stronger one only in part

Stage 2, one seed per fold, 11 cells of today's default network (its layers and losses; batches of 1,024 and at most 14 epochs instead of 256 and 20). SPEC committed alone before any network ran (fa00c89a, 01:53; amendments at 02:41 and 11:11, before any score was read). **Checked independently (`qa-deep`, 16:42):** the six X cells were scored again with own code (network, planted score, start, linear, the score from the window; all agree to 1e-4), and the verdicts follow the rules.
Five sentences said more than the numbers and are corrected here (points 1, 4, 5 and the two conclusions).
`python analyse.py` -> `results.json` (the rules); `beside.py` -> `out/beside.{txt,json}` and `periods.py` -> `periods.json` were written after the rules had been read and decide nothing.
GPU: 111.5 minutes of finished cells (cap 150), 8.1 more lost to the memory guard. No cell was left out.

## Answer

The market is real in everything but the direction of its minutes, which follows a known rule. R is the share of the edge of the rule's own score. (Until 19:30 this report called that score the ceiling. It is not: it steers the next minute only, the calls are about the next 10 to 20. The small network passes it on X35, 0.6529 against 0.6503, and on S20 a logistic on the rule's parts does, `planted_state_s2`.)

| market | the default network, AUC | the planted score | kept, R | network - linear textbook indicators | rule |
|---|---|---|---|---|---|
| X20, RSI 15 x RSI 45 (4 folds) | 0.5352 [0.5166, 0.5523] | 0.5833 | 0.42 [0.20, 0.61] | +0.0163 [-0.0044, +0.0357] | **does not find it** |
| X35, the same, stronger (2 folds) | 0.5905 [0.5607, 0.6231] | 0.6503 | 0.60 [0.43, 0.79] | +0.0306 [+0.0161, +0.0449] | **partly** |
| R10, RSI 45 alone (3 folds) | 0.5311 [0.5091, 0.5529] | 0.5398 | 0.78 [0.45, 1.67] | -0.0079 [-0.0274, +0.0122] | **keeps a plain indicator** |
| N0, nothing (2 folds) | 0.4953 | | | | **invents nothing** |

1. **On X20 the network ends where its linear start began.** It starts its direction from a logistic on 8 trailing returns, fitted on the same thirty days. That start has 0.5333, training makes it 0.5352: +0.0019, within the noise (by fold -0.004, -0.001, +0.003, +0.009). So about 40% of this signal can be seen by a
   linear formula of returns, and the network adds nothing measurable to it. On X35 training adds +0.017 (0.5733 to 0.5905), about a fifth of what is missing. The calls of the network and of its start have a rank correlation of 0.73 to 0.96 on these markets.
2. **It can be learned from the same thirty days.** The small network of `seriesnet_s1`, with separate parts and learned products, has 0.5765 on X20 and 0.6529 on X35: +0.040 to +0.044 over the default network on every fold of X20, +0.052 and +0.073 on X35. Boosted trees on textbook indicators have 0.5669 and 0.6475,
   and a logistic on textbook indicators **with the pairwise products of four RSIs** 0.5779 and 0.6466.
3. **The window does not hide it.** Computed from the last 59 price changes alone the planted score calls as well (0.5837 on X20, 0.6513 on X35).
4. **The early stop did not stop it short.** The validation loss of the direction is lowest at epoch 3 in all six X cells, which is the served epoch or the one after it, and then it only rises, from 0.68 to between 0.79 and 1.03 on X20. Training this network longer does not find the rule. A direction part trained
   apart, with its own stop, was not tried.
5. **It hardly moves its indicators.** At the served epoch its 54 learned periods have typically changed by 4 to 5% in the X cells (3 to 5% in all eleven; the largest change by a factor of 1.1 to 1.3). Its three RSIs lie between 8.1 and 21.9 in every cell; they start at 9, 14 and 21, and none goes towards 45.
   (These are the learned values. The network may also shift each period from window to window, by a factor of at most about 1.7; that was not measured.)

## By fold (`out/beside.txt`)

| | planted score | default network | its start | small network, products | boosting | linear textbook |
|---|---|---|---|---|---|---|
| X20 -9 | 0.5830 | 0.5362 | 0.5398 | 0.5799 | 0.5755 | 0.5329 |
| X20 -7 | 0.5815 | 0.5237 | 0.5242 | 0.5636 | 0.5599 | 0.4888 |
| X20 -5 | 0.5793 | 0.5447 | 0.5416 | 0.5849 | 0.5572 | 0.5482 |
| X20 -3 | 0.5893 | 0.5363 | 0.5276 | 0.5776 | 0.5750 | 0.5059 |
| X35 -8 | 0.6477 | 0.5764 | 0.5648 | 0.6497 | 0.6382 | 0.5450 |
| X35 -4 | 0.6529 | 0.6046 | 0.5818 | 0.6561 | 0.6568 | 0.5748 |

(small network: mean of three seeds; default network: one.) Rank correlation of the calls with the planted score on X20: default network +0.13 to +0.36, boosting +0.74 to +0.85.

## What it says about the real market

- **The network's null results on direction do not show that the market holds nothing more.** A product as strong as X20's would not have been found beyond what a linear start on returns sees, and a much stronger one only in part. So "the market holds no more" does not follow from its being level with a logistic (NT-309).
- **But there is little on the real market for the learners that do find products.** `seriesnet_s1` did not beat the default network's direction there, trees and the formula with products gain a few thousandths over one RSI (`beyond_rsi_s1`, `length_s1`). The planted rule is far stronger than anything measured on real
  minutes: its own score has 0.583, the best formula of the night 0.548.
- **Added at 17:05, corrected at 17:45: no rule of this kind worth +0.002 AUC is there** (`even_s1`). A product of two RSIs does not change when the market is turned over. The 28 products of seven RSIs add +0.0000 AUC [-0.0005, +0.0004] to a formula of the real direction since 2021, where a made-up one worth +0.0023 comes out as +0.0014 and +0.0019; all 554 columns
  with that property add +0.0002 [-0.0004, +0.0005]. So the default network loses nothing measurable on real prices by missing X20; the two markets test an ability that these prices do not ask for at 10 to 20 minutes.

## What follows

- **For the direction part of the network (NT-520): not the products of two indicators.** The first version of this report advised to give it those; `even_s1` finds nothing of the kind worth +0.002 AUC on real prices, and on short blocks they hurt. What helps there are products of a signed indicator with the state of the market, in the start of the direction part
  (`length_s1` says how to train them). Whether the default network would find that kind of connection by itself is asked by `planted_state_s2`.
- **These markets test what a network is able to represent, not what is good on real prices.** The formula recommended for real prices has 0.509 on X20, by construction (`even_s1`). A formula is judged on them in seconds without a GPU, a cell of the default network costs nine minutes.
- **For VISION's question whether the network discovers indicators:** here its learned periods stay within about 5% of the textbook values it was given, none moved towards the planted 45, and the inputs were combined only in part, on the stronger market. That is one seed, four and two folds, thirty days of training.

## Limits

- One seed per fold, four and two folds. The SPEC's own estimate of the noise of R on X20 is 0.07.
- **The planted rule is a product, and the small network has products built in;** its author knew the rule when it was written. The comparison shows that thirty days suffice to learn it, not that the small network is better in general.
- X20 fails its rule against the linear reference, whose AUC swings from 0.489 to 0.548 between the folds. That the network stays far below the planted score is the firmer half of the sentence: the upper end of R is 0.61, below the 0.70 that "finds it" asks for. On X35 the interval of R reaches 0.79.
- Why training does not find it is open. The runs exclude the window and the early stop. They do not separate the other candidates: the size of the network against thirty days, the other losses that share its trunk, and the zero start of the deep direction layer.
- The timed layout (30 days of training). The reference set-up trains on 7 days and was not tried.

## Files

`SPEC.md`, `planted_market.py`, `references.py`, `references.json`, `make_cells.py`, `analyse.py`, `results.json`, `beside.py`, `out/`, `periods.py`, `periods.json`; the cells: `runs/scenarios/planted_indicator_v1/`. The markets themselves are not in git: `planted_market.py` writes them again from the Binance file (seeds 2001 to 2004).
