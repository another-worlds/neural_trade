# acc_recheck_h2_var_context_vs_control

Does giving each variance head the information a HAR forecast uses (long-horizon realised variance and the time of day, which the 60-bar window cannot see) raise h1 CRPSS over today's default on 9 Binance judgement folds no choice used? Minimum effect and non-inferiority margin 0.005 CRPSS.


**A** = `acc_recheck_h2`, **B** = `acc_recheck_binance` · metric `h1/variance/crpss` (higher_better, diff) · minimum effect 0.005 · judgement folds [-10, -9, -8, -7, -6, -5, -4, -3, -2] (min_folds 5) · alpha 0.05

spec hash `020d760b9e70` · registered 2026-11-27T00:00:00Z (effective 2026-11-27T21:13:30+05:00, source git_commit_time)

**Verdict: inconclusive** (mean: 0.002636, 95% CI [-0.006448, 0.01172], n = 9 folds, 9 pairs)

| fold | seeds | mean diff |
|---|---|---|
| -10 | [0] | -0.005294 |
| -9 | [0] | 0.00415 |
| -8 | [0] | 0.002055 |
| -7 | [0] | 0.008284 |
| -6 | [0] | 0.02634 |
| -5 | [0] | 0.003163 |
| -4 | [0] | -0.0007924 |
| -3 | [0] | -0.01842 |
| -2 | [0] | 0.004241 |

| seed | fold | A | B | diff |
|---|---|---|---|---|
| 0 | -10 | 0.1411 | 0.1464 | -0.005294 |
| 0 | -9 | 0.04399 | 0.03984 | 0.00415 |
| 0 | -8 | 0.01037 | 0.008319 | 0.002055 |
| 0 | -7 | 0.1407 | 0.1324 | 0.008284 |
| 0 | -6 | 0.115 | 0.08864 | 0.02634 |
| 0 | -5 | 0.01852 | 0.01536 | 0.003163 |
| 0 | -4 | 0.02514 | 0.02594 | -0.0007924 |
| 0 | -3 | 0.173 | 0.1914 | -0.01842 |
| 0 | -2 | 0.03374 | 0.0295 | 0.004241 |

1 pair(s) excluded:

- seed 0, fold -1: side A: no matching (seed, fold) run

## Guard-rails

| metric | verdict | estimate | CI |
|---|---|---|---|
| h0/variance/crpss | pass | 0.0109 | [0.0004026, 0.02139] |
| h2/variance/crpss | pass | 0.005229 | [-0.001622, 0.01208] |
| h1/direction/auc | pass | 0.005944 | [-0.003669, 0.01556] |
| h1/direction/brier | pass | -5.646e-05 | [-0.0009167, 0.0008038] |

Non-inferiority (margin 0.005): **undecided**