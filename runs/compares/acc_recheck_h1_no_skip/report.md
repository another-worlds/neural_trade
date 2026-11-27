# acc_recheck_h1_no_skip_vs_control

Does removing the direction skip (DIRECTION_SKIP false) raise h1 direction AUC over today's default on 9 Binance judgement folds no choice used? The skip's kernel stays at its random initialisation in training and its logit is anti-predictive on the stored cells. Minimum effect and non-inferiority margin 0.01.


**A** = `acc_recheck_h1`, **B** = `acc_recheck_binance` · metric `h1/direction/auc` (higher_better, diff) · minimum effect 0.01 · judgement folds [-10, -9, -8, -7, -6, -5, -4, -3, -2] (min_folds 5) · alpha 0.05

spec hash `c1f08de6a12d` · registered 2026-11-27T00:00:00Z (effective 2026-11-27T22:22:57+05:00, source git_commit_time)

**Verdict: inconclusive** (mean: -0.005482, 95% CI [-0.01809, 0.007128], n = 9 folds, 9 pairs)

| fold | seeds | mean diff |
|---|---|---|
| -10 | [0] | -0.0257 |
| -9 | [0] | 0.01088 |
| -8 | [0] | 0.01921 |
| -7 | [0] | -0.01492 |
| -6 | [0] | -0.02889 |
| -5 | [0] | -0.009884 |
| -4 | [0] | 0.008745 |
| -3 | [0] | -0.002706 |
| -2 | [0] | -0.006072 |

| seed | fold | A | B | diff |
|---|---|---|---|---|
| 0 | -10 | 0.5089 | 0.5346 | -0.0257 |
| 0 | -9 | 0.5279 | 0.517 | 0.01088 |
| 0 | -8 | 0.5578 | 0.5386 | 0.01921 |
| 0 | -7 | 0.5212 | 0.5361 | -0.01492 |
| 0 | -6 | 0.4882 | 0.5171 | -0.02889 |
| 0 | -5 | 0.5182 | 0.5281 | -0.009884 |
| 0 | -4 | 0.5307 | 0.522 | 0.008745 |
| 0 | -3 | 0.5305 | 0.5332 | -0.002706 |
| 0 | -2 | 0.5088 | 0.5149 | -0.006072 |

1 pair(s) excluded:

- seed 0, fold -1: side A: no matching (seed, fold) run

## Guard-rails

| metric | verdict | estimate | CI |
|---|---|---|---|
| h1/variance/crpss | undecided | -0.01444 | [-0.0254, -0.003472] |
| h0/variance/crpss | undecided | -0.007951 | [-0.01614, 0.0002391] |
| h2/variance/crpss | undecided | -0.009468 | [-0.01674, -0.002194] |
| h0/direction/auc | pass | 0.01495 | [-0.006147, 0.03605] |
| h2/direction/auc | pass | 0.01263 | [-0.004455, 0.02971] |
| h1/direction/brier | pass | -0.0003356 | [-0.001006, 0.0003351] |

Non-inferiority (margin 0.01): **undecided**