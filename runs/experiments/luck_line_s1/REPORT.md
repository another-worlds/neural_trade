# REPORT: luck_line_s1, ten days cannot tell a good setting from a lucky one

Stage 1, CPU, no training, about an hour of four processes. SPEC committed before any number (26c82f2d, 14:09). **Checked independently (`qa-deep`, 15:12):** the trades of the rules, the luck of a blind search (1,200 markets of its own),
the likeness of the networks, L4, L5 and L6 were computed again with other code and agree; four sentences said more than the numbers ("Corrections").
`python run.py prep | check | nets | null 2000 | random 2000 | single 20000 | designs 200 | real | boards | cross`, then `python report.py` -> `out/report.{json,txt}`.

## Answer

The sweep planned in NT-050 tries 17 settings per arm on two development blocks, ten days in all, and ranks them by the Sharpe ratio at cost 0. On markets where nobody can earn anything:

1. **The best of 17 looks good by luck alone.** Its Sharpe ratio is 6.5 to 9.6 on average for a classic rule, and one sweep in twenty shows more than 14.7 to 16.8. For the network a formula gives 4 to 5 and 13.5 to 14.3, without the luck that the search itself
   adds. No result of such a sweep below these lines says anything.
2. **RSI is luckier than the network, the other two rules only a little.** The settings of a rule trade less alike than trainings of the network. With equal trials and no luck of the search on either side the best RSI setting is luckier than the best network by
   3.4 to 4.5, moving averages and Bollinger bands by 0.2 to 1.6, depending on how alike the network's settings trade. When nobody can do anything, RSI's winner stands above the network's in 87% of the sweeps and each of the other two in 63% (equal luck: 50%);
   the best of all three in 92% (equal luck: 75%). The order on the development blocks says nothing about skill; the paired test on other blocks (D-025) has to decide.
3. **Three seeds do not cure it.** They halve the network's advantage of having been picked (4.2 to 2.2). The luck of the ten days stays: one sweep in twenty still shows more than 11.5.
4. **On real days ten days choose a little at most.** The winner beats the average setting on other days by +0.17 [+0.06, +0.27] of Sharpe on Bitstamp, most of it in the Bollinger rule, and the interval reaches zero when the judging days are drawn again too;
   on Binance nothing is shown (+0.12 [-0.11, +0.36]). It had shown 7.3 and 6.4.
5. **Direction AUC and CRPS skill tell networks apart where the Sharpe ratio does not,** but only yesterday's network from today's. Five variants of today's network cannot be told apart by any of the four measures.
6. **The top of the project's present board is not beyond luck:** Sharpe 6.2, p = 0.060.
7. **By the way: today's network trades like a textbook RSI rule.** The profits of the default strategy and of RSI 14 with 30 and 70 correlate minute by minute by 0.6 (0.36 to 0.75 by block), on 23 blocks. Both bet against the last move.

| rule of the SPEC | result | |
|---|---|---|
| L1, the check calls a blind sweep's winner better than luck in at most 6.0% | 6.3% [5.4, 7.5] moving averages, **10.2% [8.9, 11.6] RSI**, 5.8% [4.8, 6.9] Bollinger | **fails** |
| L2, the 5% line of every arm is above 6.2 | 14.8, 16.8, 14.7 for the rules, 13.5 for the network | **holds** |
| L3, a rule and the network differ by more than 1.0 in the luck of their best | +2.3 [+1.7, +3.3], +5.4 [+4.8, +6.4], +2.5 [+1.9, +3.6] | **holds** by its letter; without the search's luck, which only the rules' numbers contain, +1.3, +4.5, +1.6: clear for RSI only |
| L4, the re-run of the top five with three seeds leaves the network's winner at least half of its luck | 53% as the engine does it, 37% with three new seeds | **holds, barely** |
| L5, ten real days choose nothing | Binance +0.12 [-0.11, +0.36], Bitstamp +0.17 [+0.06, +0.27] | **fails** (Bitstamp) |
| L6, AUC or CRPS skill ranks networks and the Sharpe ratio does not | F 6.0 [2.2, 29.9] and 5.7 [2.1, 28.6]; Sharpe 0.5 [0.2, 2.3] | **holds**, old against new only |

## How lucky the best of 17 is (2,000 markets without memory)

One setting without skill has a Sharpe ratio of zero with a spread of 6.0 on two blocks of 7,236 minutes; the rules measure 6.0, 5.8 and 6.0.

| arm | two settings are this much alike | the best of 17, on average | one sweep in twenty passes | the same with random settings |
|---|---|---|---|---|
| moving averages | 0.68 | 6.5 | 14.8 | 5.5 and 13.8 |
| RSI (14 of 17 settings trade on average) | 0.37 | 9.6 | 16.8 | 8.7 and 15.9 |
| Bollinger bands | 0.63 | 6.7 | 14.7 | 5.8 and 13.7 |
| the three rules together, 48 settings | | 12.1 | 17.9 | |
| the network, eight trainings of today's setting | 0.85 [0.81, 0.92] | 4.2 [3.1, 4.7] | 13.5 | (computed that way) |
| the network, all fourteen stored ones | 0.76 [0.63, 0.87] | 5.3 [3.9, 6.6] | 14.3 | (computed that way) |

- **The search adds luck of its own.** Optuna's sampler aims its last seven trials at what looked good on these days, noise included: +0.9 to +1.0 on the best one's Sharpe ratio against settings drawn at random. The check told the sampler the scores of another market
  instead: 0.6 to 0.9 of the gain is luck learned from these days, the rest comes from settings whose Sharpe ratio is biased at no skill (up to 0.45, Bollinger). The network's lines leave all of this out, so they are too low by something of that size.
- **Development days needed** before a real Sharpe ratio passes the line of its arm in half of the cases: 5 to 8 years for a true 1, 1.3 to 2.0 years for a true 2, 0.6 to 0.9 years for a true 3, 0.2 to 0.3 years for a true 5. For four cases in five 1.7 to 1.9 times as long.

**Other designs** (200 markets, settings drawn at random; the lowest and the highest of the three rules; blocks of 14,851 minutes):

| development days | 17 settings: average best / one in twenty passes | 50 settings | 100 settings |
|---|---|---|---|
| 5 blocks, 52 days | 2.3 to 4.1 / 6.1 to 6.8 | 2.8 to 5.0 / 6.5 to 8.1 | 3.1 to 5.5 / 6.8 to 8.3 |
| 9 blocks, 93 days | 1.7 to 3.1 / 4.4 to 5.1 | 2.1 to 3.7 / 4.9 to 6.2 | 2.3 to 4.1 / 4.9 to 6.5 |
| 14 blocks, 144 days | 1.4 to 2.7 / 3.4 to 4.6 | 1.8 to 3.1 / 4.0 to 4.9 | 1.9 to 3.5 / 4.0 to 5.4 |
| 23 blocks, 237 days | 1.2 to 2.1 / 2.9 to 3.6 | 1.4 to 2.5 / 3.1 to 4.0 | 1.5 to 2.8 / 3.2 to 4.2 |

Days help much more than fewer settings do. As a formula, good to 0.5: the average best of K settings that are alike by rho, over T years, is sqrt((1 - rho) / T) times the average largest of K normal numbers (1.79, 2.25 and 2.51 for 17, 50 and 100).

## The check (`luck.py`)

`best_by_luck(own, blocks)` takes the returns per minute of all trials and gives every minute a random direction, the same one for all trials. It needs no simulation and works for networks.

- For settings that learn nothing from one another it errs in 4.4% [3.6, 5.4], 6.6% [5.6, 7.8] and 4.0% [3.2, 4.9] of the sweeps, 5% promised.
- For a search that learns from its results it errs more often, up to 10.2%. It sees the 17 settings that were tried, not that they were chosen because the first ones had luck.
- **RSI has a second reason.** A single blind RSI setting has a Sharpe ratio of +0.78 (s.e. 0.05) on such a sweep's blocks, while its profit is zero (+0.013 of its spread, s.e. 0.008). The rule closes a trade when the price has recovered, so in a block that wins its money was at
  risk for less time, and the Sharpe ratio divides by that smaller spread. The check confirmed it: with the same entries and a fixed holding time +0.15 (s.e. 0.04) is left of +0.69, so about four fifths come from the exit. Bollinger bands, which cut losers and keep winners, have -0.26 (s.e. 0.04). So over ten days the Sharpe ratio itself favours rules that take profits early.
- **For a rule there is a better way:** run the whole search again on a few hundred markets without memory and count how often its winner is as good. That takes under a second per sweep, and it is honest by construction. The lines of the table above are such a count for the planned blocks.

## Three seeds

Two trainings of one setting from different seeds trade 0.80 alike (five blocks, three seeds) and 0.87 alike (nine other blocks, two seeds). Two different settings of today's network: 0.85. **As traders, a new seed is as different as a new setting.** For the network before D-073 two seeds were only 0.18 alike.

| | the winner's luck in the search | after the top five have three seeds | one sweep in twenty still passes |
|---|---|---|---|
| eight trainings of today's setting | 4.2 | 2.2 (53%) | 11.5 |
| all fourteen networks | 5.3 | 3.9 (74%) | 12.8 |

The engine counts the search's own run as the first of the three seeds (`sweep.py`, the re-run of the top k). With three new ones 37% and 67% would stay. The rules are not trained again, so their winner keeps all of its luck.

**Who wins when nobody can do anything** (`cross.json`; the profits as alike as they are on five real blocks, 17 random settings per rule, the network after its re-run): the best of the three rules beats the network in 92% of the sweeps (91 to 93% by block; 75% if all had the same luck), RSI alone in 87%,
moving averages and Bollinger bands in 63% each (50% with the same luck). The search's own luck, which would help the rules further, and the board's guard-rails are left out.

## What kind of trader today's network is (found on the way)

| the same rule on the same minutes | nine blocks (A) | nine others (G) | five others (B) | the network before D-073, B |
|---|---|---|---|---|
| RSI 14, 30 and 70 | +0.62 | +0.61 | +0.66 | +0.35 |
| Bollinger bands 20, 2 (follows the breakout) | -0.61 | -0.60 | -0.61 | -0.35 |
| moving averages 9 and 30 (follows the trend) | -0.52 | -0.54 | -0.55 | -0.34 |

Correlation of the profits per minute at cost 0 with the default strategy on today's network, mean over the blocks; single blocks run from 0.36 to 0.75 for RSI. So as a trader the network is mostly a rule that bets against the last move, and about 40% of the variance of its profit is that of a textbook RSI. The check looked at three stored networks: 80 to 91% of their entries go against the last five minutes, and when both hold a
position the network and RSI 14 are on the same side 90 to 100% of the time. It fits what
`ind_skip_s2` found: training hardly moves the direction away from its logistic start on eight past returns. **A comparison of the network with an RSI rule is therefore a comparison of two similar traders.** Exploratory; no rule was set for it.

## Real days

23 Binance blocks and 158 Bitstamp blocks since 2021; each serves once as the two development blocks, its winner is scored on all the others.

| | the winner on its ten days | the winner on other days | winner - average setting | with the judging blocks drawn again too |
|---|---|---|---|---|
| Binance | 6.4 | -0.19 | +0.12 [-0.11, +0.36] | [-0.18, +0.44] |
| Bitstamp since 2021 | 7.3 | +0.34 | +0.17 [+0.06, +0.27] | [+0.00, +0.35] |

On Bitstamp the gain sits in the Bollinger rule (+0.46 [+0.28, +0.67]); the winner of the moving averages is worse than the average setting (-0.14 [-0.24, -0.06]). 46% of the sweeps on Binance and 56% on Bitstamp show a winner above the board's record of 6.2.

## Which measure tells networks apart (nine Binance blocks)

| measure | seven networks: F [95%] | blocks for four fifths | five variants of today's: F [95%] |
|---|---|---|---|
| direction AUC | **5.99 [2.23, 29.87]** | 7 | 0.91 [0.28, 7.69] |
| CRPS skill | **5.74 [2.14, 28.64]** | 8 | 1.81 [0.56, 15.30] |
| Sharpe ratio at cost 0 | 0.46 [0.17, 2.29] | none | 1.15 [0.36, 9.75] |
| Sharpe ratio after 10 bps per side | 0.11 [0.04, 0.56] | none | 0.86 [0.27, 7.28] |

F is the mean square between the networks over that of the rest; a measure ranks when the interval lies above 1. The seven are the network before D-073, the one with the repaired skip, today's, and four variants of today's.

## The boards of `yardstick_s1`

| board | rows | the best | its Sharpe ratio | luck alone, on average / once in twenty | p |
|---|---|---|---|---|---|
| five blocks, three seeds | 16 | `hygiene`, `liberal` | 6.2 | 3.7 / 6.4 | 0.060 |
| nine blocks, one seed | 26 | `hyg_noTIN`, `vol_target` | 3.9 | 3.0 / 5.2 | 0.22 |

## What follows

- **For NT-050.** (1) Do not read the order of the arms on the development blocks as a result, least of all rules against the network. The verdict of D-025 on other blocks is the only one that counts. (2) Search the network's settings by a proper score of the forecast (AUC, CRPS skill) and show the Sharpe ratio beside it.
  (3) More development days: on the planned ten a true Sharpe ratio below about 14 is missed more often than seen. (4) Expect little from a search over training settings: the five variants of today's network do not differ by more than one block's noise.
- **For NT-523 and question L.** The board can show one more number beside its first row: the line of luck, from the stored returns per minute (`luck.py`, seconds). It is information. D-020 keeps the ranking simple for the MVP, and this study does not change that.
- **For every short comparison by Sharpe ratio** (NT-458 included): on blocks of five days a rule that takes profits early gets about +0.8 for nothing.

## Deviations from the SPEC

- **Two of the networks lie on other days.** The SPEC counts ten and sixteen networks on five shared blocks and nine on nine blocks. The two trainings of `noprobe` were scored on nine neighbouring blocks. Found at 14:44, because F of the Sharpe ratio was too far below 1 for chance. The first version of this report's numbers had them
  in (likeness 0.55 instead of 0.85, the network's best 7.2 instead of 4.2, AUC F 2.5 instead of 6.0). Now eight, fourteen and seven networks are compared, and `report.py` stops when two networks score different minutes. No other study of the night pairs these cells with the others.
- **L4 did not say whether the search's own run is one of the three seeds.** The engine does it that way (53%). My script had taken three new ones (37%) before I looked it up. The rule holds by the engine's way only.
- **Added after the results:** the settings drawn at random and the single blind trials (why L1 fails), who wins when nobody can do anything, what kind of trader the network is, and `rows` in `luck.py`, with which a setting scores the mean of its seeds.
- `best_by_luck` takes the returns per minute, not positions and market returns.

## Corrections (15:30, after the independent check)

- **"4.2 for the network against 6.5 to 9.6 for the rules" compared unequal things:** the rules' numbers contain the luck of the search, the network's does not. Like for like only RSI is clearly luckier.
- **"The best rule beats the network in 92%"** is the best of three against one; with equal luck it would be 75%. The rules one by one: 87% and twice 63%, against 50%.
- **The real matrix of the networks** makes the network's 4.2 too high, not too low.
- The gain of ten real days on Bitstamp sits mostly in one rule and reaches zero when the judging days are drawn again; this stood in the table only.

## Limits

- The stored networks stand in for the trials of a sweep. The planned search moves the learning rate over a factor of 100, the batch size over 8 and two loss weights over 30; its settings may trade less alike than the stored ones, and then the network's best is luckier. The row "all fourteen" shows the direction.
- One number for the likeness describes the network arm. Against the real matrix of the eight networks it overstates the best of eight (3.3 instead of 2.9), so 4.2 may be a little too high.
- The likeness is measured on five Binance blocks of 14,851 minutes and the default strategy, not on the two planned blocks.
- L5's intervals treat the sweeps as independent (Bitstamp: in runs of six neighbours). L5 speaks for these three rules only.
- One network made no trade in one block; it is left out of the pairs there.

## Files

`SPEC.md`; `luck.py` (the check); `rules.py` (the three rules in a millisecond per block: the same trades as `run_backtest`, bar by bar, in 144 of 144 settings, `out/check.json`); `run.py`; `report.py`; `out/*.json`; `out/report.txt`. The bars and the networks' returns per minute stay on this
machine (`D:/Разобрать/nt/nt_hyp_data/luck`); `run.py prep` and `run.py nets` rebuild them.
