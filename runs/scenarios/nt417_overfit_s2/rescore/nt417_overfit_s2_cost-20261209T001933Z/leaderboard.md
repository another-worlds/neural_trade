# Strategy study `nt417_overfit_s2_cost` on scenario `nt417_overfit_s2`

2 configurations x 18 stored cells (18 dev, 0 test); 0 run directories skipped, 18 cells without a usable run (meta.json lists them). Git 1ba20f8e, scenario spec hash 23d041457946.

Each configuration is fitted on each cell's calibration block only and backtests its out-of-sample block: next-open fills, stops on high/low, the scenario's backtest settings (the default cost profile (0 per side, D-044)) with the entry's on top.

**Ranked by the mean net Sharpe over the dev cells.** sd is the sample standard deviation over the dev cells (n = n dev); the random-null percentile is the share of size-matched random seeds with a lower net Sharpe. The test cells are in the second table: shown, never used to rank or choose (D-020).

## Ranking (dev cells)

| rank | configuration | n dev | net Sharpe mean | sd | net return | max drawdown | trades | beats buy-and-hold | random-null pctile |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `cq_c0` | 18 | +2.71 | 4.74 | +2.02% | 4.77% | 481.8 | 56% | 66 |
| 2 | `cq_c10` | 18 | -93.55 | 28.56 | -58.67% | 58.70% | 481.8 | 0% | 98 |

## Test cells (shown, never used to rank or choose; D-020)

Same order as the ranking above.

| rank | configuration | n test | net Sharpe mean | sd | net return | max drawdown | trades | beats buy-and-hold | random-null pctile |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `cq_c0` | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 2 | `cq_c10` | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
