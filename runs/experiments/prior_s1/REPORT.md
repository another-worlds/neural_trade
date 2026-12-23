# REPORT: prior_s1, the direction stands almost no training: an RSI of half an hour beats the network

Stage 1, CPU, 5 minutes. SPEC and `run.py` were committed before any number (e4d192ca, 15:10). The RSI numbers were read a second time with other code (`check.py`, agrees to 6e-7). **Checked independently (`qa-deep`, 15:52):** RSI, AUC and least squares written anew agree to 2e-7. The numbers and the
code are right; two sentences said more than the data and are corrected here ("thirty days are too few", "the largest gain that rests on a choice made on other days").
`python run.py` -> `out/blocks.json`; `python run.py report` -> `out/report.{json,txt}`; `python check.py`, `python beside.py` -> `out/check.txt`, `out/beside.{json,txt}` (written after the rules had been read; they decide nothing).

## Answer

1. **Of 68 candidates the years 2018 to 2020 pick an RSI of 30 minutes, read against its direction, that nobody trained.** The four best are all such RSIs (30, 45, 20, 60 minutes); the 60 trained formulas come after them.
2. **It calls the direction better than today's network** on 23 Binance blocks, +0.0099 of AUC, on 18 of them, and better than the formula the network starts from on 160 Bitstamp blocks since 2021, +0.0084. The period was chosen on other days; the comparison with
   the network was not new, because RSI 14 was already known to beat it on these blocks. **New and clean is only this: half an hour is a better period than the textbook's 14 minutes,** +0.0043 since 2021 and +0.0034 [+0.0013, +0.0055] on Binance.
3. **With 30 days a strong penalty is worth 0.004 to 0.007** (at the edge of the grid tried, so possibly more). A strongly penalised formula weights each indicator by its own correlation, which makes it a sum of reversal signals much like a long RSI. With a year of Bitstamp minutes the penalty no longer matters (at most 0.0008),
   which fits the reading that thirty days fit noise. **None of these formulas gets beyond the RSI of 45 to 60 minutes.** (Formulas that also read the state of the market do, given more history: `length_s1`.)
4. **One deep network trained on eight years is not shown to be better than RSI 30** (Binance +0.0011 [-0.0008, +0.0031]; Bitstamp -0.0008 [-0.0030, +0.0017], and on the later move worse, -0.0025 [-0.0049, -0.0001]). The mean of five deep networks and a linear model stands above it, by +0.0035.

| rule | today's move | the later move | |
|---|---|---|---|
| P1, chosen - RSI 14, 160 Bitstamp blocks since 2021 | +0.0043 [+0.0023, +0.0061], up on 118 | +0.0045 [+0.0027, +0.0063] | **holds**, below +0.005 |
| P2, chosen - today's network, 23 Binance blocks | **+0.0099 [+0.0040, +0.0159]**, up on 18 | +0.0099 [+0.0040, +0.0158] | **holds, matters** |
| P3, chosen - the network's starting formula, since 2021 | **+0.0084 [+0.0051, +0.0119]**, up on 122 | +0.0089 [+0.0054, +0.0125] | **holds, matters** |

P1 asked whether *training* adds something to one indicator. What was chosen is not trained, so P1 only says that half an hour is a better period than the textbook's 14 minutes.

## What training costs (AUC, today's move; the weaker the penalty, the more the thirty days decide)

| least squares on 19 indicators and RSI 14, 30 days of training | 1e-4 | 1e-3 | 0.01 | 0.1 | 1 |
|---|---|---|---|---|---|
| inside the 60-minute window, since 2021 | 0.5365 | 0.5362 | 0.5369 | 0.5388 | **0.5408** |
| the same, 23 Binance blocks | 0.5347 | 0.5343 | 0.5353 | 0.5371 | **0.5388** |
| periods up to a day, since 2021 | 0.5402 | 0.5409 | 0.5423 | 0.5442 | **0.5459** |
| the same, 23 Binance blocks | 0.5350 | 0.5361 | 0.5377 | 0.5392 | **0.5415** |
| periods up to a day, 365 days, since 2021 | 0.5452 | 0.5454 | 0.5457 | 0.5459 | **0.5460** |
| the same, 23 Binance blocks | 0.5369 | 0.5372 | 0.5378 | 0.5394 | **0.5420** |

| nothing trained | RSI 7 | 10 | 14 | 20 | **30** | 45 | 60 |
|---|---|---|---|---|---|---|---|
| since 2021 | 0.5340 | 0.5377 | 0.5406 | 0.5430 | **0.5449** | 0.5459 | 0.5459 |
| 23 Binance blocks (today's network 0.5304) | 0.5309 | 0.5344 | 0.5370 | 0.5389 | **0.5403** | 0.5412 | 0.5414 |

- With the strongest penalty the formula hardly corrects one indicator by another: each gets a weight in proportion to its own correlation with the move. With thirty training days that is the best form in all twelve comparisons (three sets of inputs, two pulls, two markets). With a year it still is on Binance, by 0.0015 to 0.0050,
  while on Bitstamp since 2021 the penalty then hardly matters (0.0013 at most). On Binance a "year" is 1.5 to 10 months, because our Binance file begins on 2025-10-01.
- Whether the weights are pulled to zero or to RSI 14 makes no difference (at most 0.0010).
- The mean of 13 textbook indicators is no better than RSI 14 (0.5384 against 0.5406 since 2021).

## Against the night's trained models, on the same minutes (`beside.py`, exploratory)

| difference to RSI 30 | 23 Binance blocks, today's move | later move | 55 months of Bitstamp, 2021 to 2025-07, today's move | later move |
|---|---|---|---|---|
| deep network, years of training (one network) | +0.0011 [-0.0008, +0.0031] | +0.0011 [-0.0009, +0.0031] | -0.0008 [-0.0030, +0.0017] | -0.0025 [-0.0049, -0.0001] |
| linear, years of training | +0.0013 [+0.0001, +0.0026] | +0.0013 [+0.0001, +0.0025] | -0.0032 [-0.0046, -0.0019] | -0.0034 [-0.0050, -0.0019] |
| mean of five deep networks (Bitstamp: two) | +0.0030 [+0.0008, +0.0053] | +0.0029 [+0.0006, +0.0052] | -0.0001 [-0.0024, +0.0024] | -0.0019 [-0.0043, +0.0005] |
| that mean and the linear model | **+0.0035 [+0.0020, +0.0050]** | +0.0033 [+0.0018, +0.0049] | | |
| today's network | **-0.0100 [-0.0159, -0.0040]** | -0.0099 [-0.0159, -0.0040] | | |

On Binance the models trained on the later move are shown, on Bitstamp those of `deep_history_s1` (today's move, one a year). **So most of what the night's models gain over the default network, +0.011 to +0.014, one RSI gives alone.**

## How firm it is

- **The choice was made on other days and another exchange, but by a list whose author knew the result for RSI 14.** The SPEC says so. The choice itself hardly matters: RSI 20, 45 and 60 beat the network too, by +0.0085, +0.0108 and +0.0110; chosen by today's move instead of the later one,
  the winner would be a formula trained on a year with the strongest penalty, 0.5420 on Binance.
- **By set of blocks:** +0.0150 [+0.0067, +0.0234] on the nine of set A, +0.0088 [-0.0031, +0.0208] on the five of B, +0.0054 [-0.0079, +0.0188] on the nine of G. On the last nine alone nothing is shown.
- **Neighbouring blocks drawn together:** [+0.0045, +0.0153] in runs of two, [+0.0040, +0.0153] in runs of three (by the check). By D-090 the lower bound stays above zero up to a common correlation of 0.07 between the blocks.
- **Year by year** RSI 30 beats RSI 14 in every year since 2021, by +0.0011 (2025) to +0.0069 (2022).
- **All of it has faded with the years:** RSI 30 had 0.59 in 2018 and has 0.53 in 2025.

## No money

The outer 10% of the calls of RSI 30 earn 0.8 bps in 15 minutes on Binance ([+0.2, +1.4]), the outer 5% 1.2 ([+0.2, +2.1]). A round trip costs 20.

## What follows

- **For NT-520 (what the direction starts from):** one RSI of 30 minutes in the place of the 8 returns, its slope fitted on the training days, is the simple candidate (the stronger one: `length_s1`). It is fixed now. The network keeps the skill of what it starts from (network - start: -0.0000 [-0.0012, +0.0011] on 23 blocks), so about +0.01
  is expected there. That is an inference: no network was trained with it. If a formula with many inputs is wanted, its penalty belongs near 1 in units of the inputs' variance, not near 1e-4.
- **A stage 3 needs new days.** All 23 Binance blocks are used. With the spread seen between blocks (0.0137) about 15 new ones show that the gain is above zero, about 60 that it is above +0.005 (four cases in five). The five closed blocks are too few; Binance minutes of 2017 to 2025 (question B) hold enough.
- **For the project's aim** (learned indicators against a manual search): on this market and these horizons most of what can be called is in one number, and training on thirty days has not found a better one than a textbook gives. What the network's many indicators learn about direction is below the noise of their training.

## Limits

Linear formulas and one kind of deep network; `beyond_rsi_s1` asks trees and the state of the market. Direction only. The network of the timed layout (30 days); the reference setup trains on 7 days, where the noise of fitting should be larger, which was not measured.

## Files

`SPEC.md`, `run.py`, `check.py`, `beside.py`, `out/`.
