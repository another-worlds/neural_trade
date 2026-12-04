v4 sha256 e142fbc174dc68b8ec9fda1518f447372ed556905c5b6f616e4240a06dbb181d
calibration: 42 cells, 23 windows, 9 periods

| detector | W | k | window statistic | threshold v4 | v3 | runs beyond v3 | expected rate at most | Beta 5%-95% | LOWO | LOPO | ICC window | ICC period |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gap_growth | 23 | 0 | 2.33024 | 2.331 | 1.868 | 2/42 | 0.042 | 0.0022-0.1221 | 1/42 | 1/42 | 0.353 | 0.029 |
| val_far_below_baseline | 23 | 0 | 0.673658 | 0.6737 | 0.5401 | 2/42 | 0.042 | 0.0022-0.1221 | 1/42 | 1/42 | 0.162 | 0.0 |

Other epoch detectors under R_W on the 42 cells (information): would any change?

- loss_flat: R_W 0.01 vs v3 0.01: same
- loss_growth: R_W 2.0 vs v3 2: same
- oscillation_clipped: R_W 0.25 vs v3 0.25: same
- value_share_low: R_W 0.01 vs v3 0.01: same
- value_share_high: R_W 0.8 vs v3 0.8: same
- p_up_collapsed: R_W 0.02 vs v3 0.02: same
- p_up_constant: not evaluated
- sigma_collapse: not evaluated
- sigma_explode: not evaluated
- gru_saturation: not evaluated
- periods_at_bounds: R_W 0.25 vs v3 0.25: same
- lambda_at_clamp: R_W 0.5 vs v3 0.5: same
