# SPEC: memory_s1, does calling the direction need more than the last hour?

Funnel stage 1 (CPU, linear models). The commit that adds this file and `run.py` is the registration; no number of this
study existed before it. For the window-free track (R6, D-032) and NT-520 (better inputs for the direction).

## Why

The network reads the last 60 minutes. `ind_skip_s2/clip.py` (14:23) compared two ways to build 19 indicators for the same
linear formula: as the network does it, inside the 60-minute window, and as `deep_history_s1` stored them, smoothed over
the whole past. On 160 Bitstamp blocks since 2021 the second way calls the direction better by +0.0029 [+0.0018, +0.0042]
of AUC. The two ways differ in three things at once: how far back the averages look, their periods (7, 14, 28, 55 against
4, 10, 24, 60), and two ratios of volatility that reach back four hours and a day. This study takes them apart and asks
whether still longer periods help.

**Known before:** the sum of the three parts, on the same Bitstamp blocks. So H1 and H2 explain a known difference; they do
not confirm it on new days. The 23 Binance blocks are another market and another year, but nine of them have been seen
with both constructions (stored one +0.0031, the network's -0.0043, both far from clear). H3 has never been computed.

## Inputs (all with the formula the default network starts from: logistic, penalty 1e-4, every minute of 30 training days)

| arm | what it reads |
|---|---|
| R8 | the network's 8 features today: price changes over 1 to 59 minutes and the volatility of the window |
| R12 | R8 and four longer price changes: 120, 240, 480 and 1,440 minutes |
| W | the 19 indicators of `ind_skip_s2`, inside the 60-minute window |
| M | the same 19 with the same periods; the averages run over the whole past |
| D | textbook periods over the whole past, volatility ratios 15/240 and 60/1,440 minutes (the stored construction) |
| T | textbook periods inside the window, volatility ratios as in W |
| L240 | like M, the longest period 240 minutes instead of 60 (ratios 15/60 and 60/240) |
| L1440 | like M, the longest period 1,440 minutes (ratios 60/240 and 240/1,440) |
| W4 | W and the four longer price changes of R12 |

Stochastics of long periods use the highest and lowest price of that many minutes. Averages start at most 8,000 minutes before the first
training minute, with weights that sum to one.

## Measure

AUC of the direction on moves beyond 5 bps, mean of 10, 15 and 20 minutes, per block of 14,851 minutes. Two moves are
scored: today's (from the close of the decision minute) and the later one (one minute later, nobody can buy at the last
traded price). The formula learns today's move, as the network does. Blocks: 261 consecutive Bitstamp blocks, 2018-03 to
2025-07-20, and the 23 Binance blocks that may be scored (`har_plus_s1`; the five never-scored ones stay closed).

## Rules (160 Bitstamp blocks since 2021)

An hypothesis holds when the lower bound of the 98.3% interval (three tries, Bonferroni; runs of twelve blocks drawn with
replacement) is above zero on today's move **and** on the later one.

| | difference | question |
|---|---|---|
| H1 | M - W | do averages that look past the window help, at the same periods? |
| H2 | L240 - M | do periods of up to four hours help beyond that? |
| H3 | R12 - R8 | do four longer price changes help today's inputs? The cheapest change of the network |

**It matters** when the mean is at least +0.005, the project's usual minimum effect. The Binance blocks decide nothing: 23
blocks resolve about 0.005. The report gives their mean, interval and count beside every rule.

Beside the rules, exploratory: all other differences, all 261 blocks, the blocks since June 2023, single horizons.

## What it cannot say

Linear formulas say what is in the inputs for a linear reader. A network with a trunk could use more. The 160 blocks were
used by about ten studies of the night, none of them about memory.
