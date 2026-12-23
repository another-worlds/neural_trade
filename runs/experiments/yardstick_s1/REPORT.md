# yardstick_s1: how would the leaderboard's real rows be ordered under each way of counting costs?

Stage 1, CPU, 2026-12-23. Plan, scripts and rules committed at 10:16 (69038064), first number at 10:18. **Checked independently at 10:36** (`qa-deep`: every number reproduced, seven rows
through the engine with no difference) **and at 11:28** (`qa-deep` again: the guard-rails, the winners and the random ranks); both checks found mistakes, see the last section. For the owner's
question L.

**The owner's answer to question L (21:08 the same day): «Нет».** The costs stay out of the leaderboard, option (a), as today (`docs/qa/2026-12-23-evening.md`). The report below is what the numbers said before.

**Answer.** The costs belong in the order. Which of the two ways, the numbers do not say. With the leaderboard's own guard-rails, today's rule (Sharpe ratio at cost 0) would crown on set B a
strategy that loses about 11% of the account per ten-day block once it pays 10 bps per side. With the costs counted, by option (b) or by option (c), nobody wins there. On set A nobody wins under
any rule, because no strategy beats holding bitcoin, not even at cost 0. The study's own test of option (b) fails: 7.4% of the pairs of losing rows stand in the opposite order to their money,
against 5% allowed in advance.

## Who would win (`rails.py` for set A, `seeds.py` for set B)

The leaderboard names as winner the first row that made a trade in every block, earned more than holding, and has a mean rank of at least 50 among 100 random strategies. It averages the seeds of a
block first, then the blocks.

| rule | set A, nine blocks of 10 days, one seed, 56 rows | set B, five blocks, three seeds each, 20 rows |
|---|---|---|
| (a) Sharpe ratio at cost 0, today | nobody: no row earns more than holding (+4.4% a block) | **`liberal` on `hygiene`**: Sharpe 6.2, +1.1% a block, rank 88; after 10 bps per side **-10.9%** a block |
| (b) Sharpe ratio at 10 bps per side | nobody: no row earns more than holding (+4.2%) | nobody: four rows lose less than holding (-3.4%), but did not trade in every block |
| (c) as (a), rows that lose at 10 bps removed | nobody | nobody: every row loses |

Bitcoin rose on set A and fell on set B. The winner's three seeds differ much: Sharpe 9.3, 5.0 and 4.2, and the third made no trade in two of the five blocks.

## Who stands first in the table, before the guard-rails (`extra.py`)

| rule | set A | Sharpe at 0 | account after 10 bps, per block | set B | account after 10 bps, per block |
|---|---|---|---|---|---|
| (a) | `liberal` on `hyg_noTIN` | 4.36 | **-25.9%** (worst block -63.8%) | `liberal` on `hygiene`, Sharpe 9.30 | **-12.1%** |
| (b) | `vol_target` on `hygiene` | 3.69 | +1.8% | `liberal` on `control`, two trades in 50 days | -0.1% |
| (c) | `vol_target` on `hyg_noTIN` | 3.92 | +1.6% | nobody is left | |
| holding | | 3.79 | +4.0% | | -3.5% |

Here set B has the first seed of each block. With all three `liberal` on `hygiene` is still the first by (a), and (b) puts first `threshold_spike` on `hygiene`, which traded twice in all.

- The first row of (b) on set A is no find: `vol_target` holds bitcoin with a size that falls when the predicted volatility rises. It earned less than holding on set A and lost more on set B.
- The first row of (b) on set B hardly traded.

(These figures are per-block means of the log growth, the ones in the first table are arithmetic means as on the leaderboard, so holding reads 4.0 here and 4.2 there.)

## The rules fixed in advance (set A, 57 rows with holding)

| | rule | value | |
|---|---|---|---|
| Y1 | at least three rows with a forecast earn at 10 bps | 8 of 53 | passes, but thin: six are `vol_target`, long bitcoin while it rose, and two are `threshold_spike`, which hardly traded |
| Y2 | at most 5% of the pairs of losing rows in the opposite order by (b) and by money, the first by (b) among the three that lose least | 7.4%; the first is the second by money | **fails** on the pairs |
| Y3 | the rank correlation between (a) and the money at 10 bps is above zero | +0.23 | passes, weakly: p = 0.09 even if the 57 rows were independent, and they are not |

Set B (19 rows, five blocks, the first seed of each, decides nothing): no row earns; 6.4% of the pairs; -0.05. One row of set A and three of set B made no trade in any block and are left out (`out/report.txt`).

## What any measure says about losing rows (after the verdicts, exploratory)

- **After 10 bps the order is the order of the number of trades,** whichever measure is used. Rank correlation with "fewer trades is better": the net Sharpe ratio 0.94 on set A and 0.90 on set
  B, the money itself 0.99 and 0.96. Before costs no losing row of set A earns more than 1.0 bps a trade (set B: 3.9), and most earn nothing; a round trip costs 20.
- So a table after costs cannot tell apart networks that feed the same strategy. The default strategy on the six networks trades 493 to 518 times a block and loses 62% to 64%. Six networks are too
  few to say what orders them (0.94 with the number of trades, 0.49 with the Sharpe ratio before costs).

## At what cost does each row come out at zero? (13:06, descriptive, after the verdicts; checked at 13:26)

`breakeven.py`, asked for by [edge_size_s1](../edge_size_s1/REPORT.md). The account loses the same share for every basis point of cost, so the growth at 0 and at 10 bps gives the cost per side at which
a row makes nothing. The project's engine, run at that cost for seven rows, gave between +0.001% and +0.030% a block. Intervals resample the blocks.

| | set A, nine blocks | set B, five blocks, three seeds averaged |
|---|---|---|
| rows that trade (30 trades or more, not always in the market) | 44 | 14 |
| the best of them | `ta_rsi`, 0.51 bps per side [-0.16, +1.17] | `liberal` on `hygiene`, 0.78 [+0.33, +1.22] |
| above zero | 19 | 7 |
| **at 1 bp or more** | **none** | **none** |
| the default strategy on its networks | -0.02 to +0.16 | +0.23 and +0.30 |
| rows whose interval reaches 1 bp | 12 | 2 |
| the highest upper bound of any | 5.1 (`enhanced_multi_horizon` on `hyg_noLET`, 9 trades a block) | 1.2 |

- **No row that trades is estimated to pay 1 bp per side.** The best come out at zero at 0.51 and 0.78 bps. Their intervals reach 1.2 bps, one rarely trading row's 5.1, so for about a quarter of set A's rows
  these days do not exclude 1 bp. None comes near Binance's 10. At cost 0 the table ranks differences of half a basis point.
- **The line of 30 trades decides who stands first on set B.** `enhanced_multi_horizon` on `hygiene`, with 23 trades, comes out at zero at 3.84 bps [-5.67, +4.80]. A line at 10 trades would put it first; with a line at
  100 trades the sentence above holds as it stands (41 and 14 rows).
- **The best row of set B differs between its three trainings:** 1.12, 0.78 and 0.52 bps.
- Left out are rows that hold bitcoin all the time (`buy_and_hold`, `vol_target`: 16 to 208 bps on set A and -18 to -163 on set B, which is the market's rise and fall and not the row's skill) and ten
  rows with fewer than 30 trades.
- **As a column of the leaderboard** the number needs no choice between the options of question L, and it shows at once how far a row is from the exchange's price. It must stand beside "against holding",
  because of the rows that hold.

## What follows for question L

Decided by the owner after this report: option (a), no costs in the order. The points below were the advice; the third holds in any case.

1. **Count the costs.** (b) and (c) give the same winners here: nobody. An empty table when nothing earns is an honest answer. The numbers give no reason to prefer one to the other.
2. If (b): it failed its own test among losers, by a little. Rows that lose at 10 bps should be shown by their money and marked as losing.
3. Networks stay judged by the forecast (CRPS, AUC), under every option.

## Limits

- The 57 rows are not 57 opinions: six networks that differ in a few settings, one seed each, on the same nine blocks. A winner's figures from one seed say little:
  set B shows how far seeds can lie apart. There is no interval around a place in the table.
- The difference between the rules rests on one row of set B, on five blocks, and on one strategy whose result varies strongly between seeds.
- Strategies at default parameters; `edge_over_cost` and `net_edge_kelly` believe that costs are zero, as on the leaderboard today. A sweep at 10 bps would find rows that trade less.
- Bitcoin rose on set A and fell on set B, which decides the sign of every row that is always long.
- No strategy and no network is chosen from this.

## Corrections after the independent checks

At 10:36:

- The first version said that (b) "puts first a strategy that earns", and drew from it that the night's numbers support (b). It left out the leaderboard's guard-rails. With them the row that earns
  (+1.8%, less than holding) does not win, and (b) and (c) cannot be told apart.
- It called the 7.4% "small". It fails the line set in advance.
- It said that the order by (b) measures the number of trades "not skill", as a flaw of (b). Money has the same property here.

At 11:28:

- On set B `run.py` had taken only the first of the three seeds of each block, as the SPEC had set, while the leaderboard averages all three. The winner's figures were therefore too good: Sharpe 9.30 (now 6.2),
  +1.7% (now +1.1%), rank 96 (now 88). `seeds.py` has all three seeds. The winners of the three rules are the same.
- The loss after costs, 12.1%, was a compounded figure in a table that promised arithmetic means. The arithmetic mean was 11.7% on that seed and is 10.9% on all three (compounded 12.2%).

At 13:26 (the break-even costs; every number reproduced with other resampling and by gross profit per trade / 2):

- The first version said that no row "pays even one basis point per side". That is the estimate; the intervals of 12 rows on set A and 2 on set B reach 1 bp (13 on set A by the check's own resampling). It also
  left out what the line of 30 trades does.

Files: `run.py` (81 s, six processes) -> `out/rows.json`; `report.py` -> `out/verdicts.json`, `out/report.txt`; `extra.py` -> `out/extra.json`; `rails.py` -> `out/rails.json`,
`out/rails.txt` (its set B has the first seeds only); `seeds.py` (50 s, five processes) -> `out/seeds.json`, `out/seeds.txt`; `breakeven.py` (12 s) ->
`out/breakeven.json`, `out/breakeven.txt`.
