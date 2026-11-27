# acc_recheck_h1_chan_norm_vs_control

Does standardising each trunk input channel with training-block statistics (the indicator channels reach the GRU with standard deviations 0.06-229 today) raise h1 direction AUC over today's default on 9 Binance judgement folds no choice used? Minimum effect and non-inferiority margin 0.01.


**A** = `acc_recheck_h1`, **B** = `acc_recheck_binance` · metric `h1/direction/auc` (higher_better, diff) · minimum effect 0.01 · judgement folds [-10, -9, -8, -7, -6, -5, -4, -3, -2] (min_folds 5) · alpha 0.05

spec hash `1d9b210ed97d` · registered 2026-11-27T00:00:00Z (effective 2026-11-27T21:13:30+05:00, source git_commit_time)

**Verdict: inconclusive** (mean: 0.0009474, 95% CI [-0.01176, 0.01366], n = 9 folds, 9 pairs)

| fold | seeds | mean diff |
|---|---|---|
| -10 | [0] | 0.005962 |
| -9 | [0] | -0.002073 |
| -8 | [0] | -0.01545 |
| -7 | [0] | -0.005344 |
| -6 | [0] | -0.009189 |
| -5 | [0] | -0.01798 |
| -4 | [0] | -0.001677 |
| -3 | [0] | 0.0287 |
| -2 | [0] | 0.02559 |

| seed | fold | A | B | diff |
|---|---|---|---|---|
| 0 | -10 | 0.5406 | 0.5346 | 0.005962 |
| 0 | -9 | 0.515 | 0.517 | -0.002073 |
| 0 | -8 | 0.5232 | 0.5386 | -0.01545 |
| 0 | -7 | 0.5308 | 0.5361 | -0.005344 |
| 0 | -6 | 0.5079 | 0.5171 | -0.009189 |
| 0 | -5 | 0.5101 | 0.5281 | -0.01798 |
| 0 | -4 | 0.5203 | 0.522 | -0.001677 |
| 0 | -3 | 0.5619 | 0.5332 | 0.0287 |
| 0 | -2 | 0.5404 | 0.5149 | 0.02559 |

1 pair(s) excluded:

- seed 0, fold -1: side A: no matching (seed, fold) run

## Guard-rails

| metric | verdict | estimate | CI |
|---|---|---|---|
| h1/variance/crpss | pass | 0.008899 | [-0.00208, 0.01988] |
| h0/variance/crpss | pass | 0.006613 | [-0.004371, 0.0176] |
| h2/variance/crpss | pass | 0.0109 | [0.0003459, 0.02145] |
| h0/direction/auc | pass | 0.009189 | [-0.006894, 0.02527] |
| h2/direction/auc | pass | 0.009624 | [-0.003039, 0.02229] |
| h1/direction/brier | pass | 5.274e-06 | [-0.0004777, 0.0004882] |

Non-inferiority (margin 0.01): **undecided**