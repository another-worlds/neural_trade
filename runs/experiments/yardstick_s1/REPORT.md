# yardstick_s1: how would the leaderboard's real rows be ordered under each way of counting costs?

Stage 1, CPU, 2026-12-23. Plan, scripts and rules committed at 10:16 (69038064), first number at 10:18. Not checked by anybody else yet. For the owner's question L.

**Answer.** Counting costs matters more than which way. Today's order (cost 0) puts first a strategy that loses a quarter of the account in ten days once it pays 10 bps per side. Option (b),
the net Sharpe ratio at 10 bps, puts first a strategy that earns. Its flaw found on made-up markets (`null_size_s1`: among losers it favours larger swings) is small on real rows: 7% of the
pairs of losing rows stand in the opposite order to the money, a little more than the 5% allowed in advance. Its other property is larger: among losing rows it orders by the number of trades,
not by skill, so it should choose strategies and not networks.

## Who stands first (out/extra.json; holding is shown as the baseline, not as a candidate)

| rule | set A, nine blocks of 10 days | Sharpe at 0 | account after 10 bps, per block | set B, five blocks | account after 10 bps, per block |
|---|---|---|---|---|---|
| (a) Sharpe at cost 0, today | `liberal` on `hyg_noTIN` | 4.36 | **-25.9%** (worst block -63.8%) | `liberal` on `hygiene`, Sharpe 9.30 | **-12.1%** |
| (b) Sharpe at 10 bps per side | `vol_target` on `hygiene` | 3.69 | +1.8% | `liberal` on `control`, two trades in 50 days | -0.1% |
| (c) as (a), rows that lose at 10 bps removed | `vol_target` on `hyg_noTIN` | 3.92 | +1.6% | nobody is left | |
| holding | | 3.79 | +4.0% | | -3.5% |

`vol_target` holds bitcoin with a size that falls when the predicted volatility rises. It earned less than holding on set A and lost more on set B.

## The rules fixed in advance (set A, 57 rows)

| | rule | value | |
|---|---|---|---|
| Y1 | at least three rows with a forecast earn at 10 bps | 8 of 53 | passes, but thin: six are `vol_target`, long bitcoin while it rose, and two are `threshold_spike`, which hardly traded |
| Y2 | at most 5% of the pairs of losing rows in the opposite order by (b) and by money, the first by (b) among the three that lose least | 7.4%; the first is the second by money | **fails** on the pairs |
| Y3 | the rank correlation between (a) and the money at 10 bps is above zero | +0.23 | passes, weakly |

Set B (19 rows, five blocks, decides nothing): no row earns; 6.4% of the pairs; -0.05. One row of set A and three of set B made no trade in any block and are left out (`out/report.txt`).

## What the net Sharpe ratio measures among losing rows (after the verdicts, exploratory)

- Its order agrees with the order "fewer trades is better" at a rank correlation of 0.94 on set A and 0.90 on set B, with the money at 0.96 and 0.95, with the Sharpe ratio before costs at -0.22 and
  -0.15.
- The default strategy on the six networks trades 493 to 518 times a block and loses 62% to 64%. The order by (b) is the order of the number of trades (0.94), not of the gain before costs (0.49).
  A network that improved the forecast and made the strategy trade more would fall in such a table.

## What follows for question L

1. (b) for choosing a strategy, as the lead recommends. (c) gives nearly the same answer and an empty table when nothing earns, which is also an honest answer.
2. Rows that lose money at 10 bps should be shown by their money, and marked as losing.
3. Networks stay judged by the forecast (CRPS, AUC) and not by either table, because the strategy's number of trades swamps the difference.

## Limits

- The 57 rows are not 57 opinions: six networks that differ in a few settings, one seed each, on the same nine blocks. There is no interval around a place in the table.
- Strategies at default parameters; `edge_over_cost` and `net_edge_kelly` believe that costs are zero, as on the leaderboard today. A sweep at 10 bps would find rows that trade less.
- Bitcoin rose on set A and fell on set B, which decides the sign of every row that is always long.
- No strategy and no network is chosen from this.

Files: `run.py` (81 s, six processes) -> `out/rows.json`; `report.py` -> `out/verdicts.json`, `out/report.txt`; `extra.py` -> `out/extra.json`.
