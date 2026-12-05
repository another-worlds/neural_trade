# Strategy study `nt107_nt395_s2_cost` on scenario `nt107_nt395_s2`

2 configurations x 21 stored cells (21 dev, 0 test); 0 run directories skipped, 6 cells without a usable run (meta.json lists them). Git c0d9ba12, scenario spec hash 8d3a8a59a928.

Each configuration is fitted on each cell's calibration block only and backtests its out-of-sample block: next-open fills, stops on high/low, the scenario's backtest settings (the default cost profile (0 per side, D-044)) with the entry's on top.

**Ranked by the mean net Sharpe over the dev cells.** sd is the sample standard deviation over the dev cells (n = n dev); the random-null percentile is the share of size-matched random seeds with a lower net Sharpe. The test cells are in the second table: shown, never used to rank or choose (D-020).

## Ranking (dev cells)

| rank | configuration | n dev | net Sharpe mean | sd | net return | max drawdown | trades | beats buy-and-hold | random-null pctile |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `cq_c0` | 21 | +1.92 | 3.68 | +1.55% | 4.11% | 514.2 | 52% | 63 |
| 2 | `cq_c10` | 21 | -103.68 | 43.26 | -60.51% | 60.54% | 514.2 | 0% | 99 |

## Test cells (shown, never used to rank or choose; D-020)

Same order as the ranking above.

| rank | configuration | n test | net Sharpe mean | sd | net return | max drawdown | trades | beats buy-and-hold | random-null pctile |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `cq_c0` | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| 2 | `cq_c10` | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
