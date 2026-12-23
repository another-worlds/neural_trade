# yardstick_s1 (stage 1, CPU): how would the leaderboard's real rows be ordered under each way of counting costs?

Written on 2026-12-23 before any of its numbers were computed. For the owner's question L (STATUS). `null_size_s1` showed on made-up markets that among strategies that lose, the net
Sharpe ratio at 10 bps per side favours the one with the larger swings; how often that changes the order of real rows was not measured. This study measures it.

**Rows.** The six arms of `funnel_night_v1` with stored predictions on the nine folds of its set A (`control`, `skipfix`, `hygiene`, `hyg_noLET`, `hyg_noTIN`, `hyg_noVC`; seed 0), each with
the nine registered strategies that read a forecast, at their default parameters: `calibrated_quantile` (the default), `threshold_spike`, `enhanced_multi_horizon`, `liberal`, `edge_over_cost`,
`net_edge_kelly`, `vol_target`, `vol_regime_long`, `gated_ta`. That is 54 rows. Four rows without a forecast are added: `buy_and_hold`, `ta_ma_cross`, `ta_rsi`, `ta_bollinger`. A row that makes
no trade in any block is left out and named. Repeated on set B (`control` and `hygiene`, five folds, seed 0): 22 rows.

**Numbers of a row,** by the project's own engine (`run_backtest`), each averaged over the blocks as the leaderboard does: the net Sharpe ratio at cost 0 (option (a), today); the net Sharpe
ratio at 10 bps per side (option (b)); the money: the logarithm of the account's growth at 10 bps per side. Option (c) orders by (a) and removes a row whose money is below zero.

**Fixed in advance, judged on set A:**

- **Y1, option (c) leaves a table to rank:** at least three of the rows with a forecast earn money at 10 bps per side.
- **Y2, option (b) orders the losers by money:** among the rows that lose money at 10 bps, at most 5% of the pairs stand in the opposite order by net Sharpe ratio and by money, and the row that the
  Sharpe ratio puts first is one of the three that lose least.
- **Y3, today's order (a) says something about money after costs:** the rank correlation between (a) and the money at 10 bps is above zero.

Set B is shown beside each and decides nothing. No strategy or network is chosen from this study: its rows are for the question how to count, all their blocks were scored before, and the five
closed Binance blocks are not among them. The strategies' own cost parameters stay at their default, zero, as on the leaderboard today.

Run: `python run.py <processes>` -> `out/rows.json`; `python report.py` -> the tables and `out/verdicts.json`.
