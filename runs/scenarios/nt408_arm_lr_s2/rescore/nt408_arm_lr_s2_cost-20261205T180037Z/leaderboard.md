# Strategy study `nt408_arm_lr_s2_cost` on scenario `nt408_arm_lr_s2`

2 configurations x 20 stored cells (20 dev, 0 test); 0 run directories skipped, 8 cells without a usable run (meta.json lists them). Git 2e05c216, scenario spec hash c57d95686541.

Each configuration is fitted on each cell's calibration block only and backtests its out-of-sample block: next-open fills, stops on high/low, the scenario's backtest settings (the default cost profile (0 per side, D-044)) with the entry's on top.

**Ranked by the mean net Sharpe over the dev cells.** sd is the sample standard deviation over the dev cells (n = n dev); the random-null percentile is the share of size-matched random seeds with a lower net Sharpe. The test cells are in the second table: shown, never used to rank or choose (D-020).

## Ranking (dev cells)

| rank | configuration | n dev | net Sharpe mean | sd | net return | max drawdown | trades | beats buy-and-hold | random-null pctile |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `cq_c0` | 20 | +3.32 | 3.77 | +2.39% | 3.74% | 569.3 | 60% | 70 |
| 2 | `cq_c10` | 20 | -117.45 | 46.53 | -63.66% | 63.72% | 569.3 | 0% | 99 |

## Test cells (shown, never used to rank or choose; D-020)

Same order as the ranking above.

| rank | configuration | n test | net Sharpe mean | sd | net return | max drawdown | trades | beats buy-and-hold | random-null pctile |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `cq_c0` | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 2 | `cq_c10` | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
