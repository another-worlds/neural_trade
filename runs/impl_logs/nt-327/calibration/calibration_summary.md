healthy runs: calibration 82, holdout 84; other scenarios or unhealthy (not used): 0

| detector | op | threshold | calibration fired | holdout fired | calibration min / median / max |
|---|---|---|---|---|---|
| loss_flat | lt | 0.01 | 0/70 | 0/84 | 0.04954 / 0.1244 / 0.2095 |
| loss_growth | gt | 2 | 0/73 | 0/84 | 0.892 / 0.9804 / 1.001 |
| oscillation_clipped | gt | 0.25 | 0/66 | 0/84 | 0 / 0 / 0 |
| grad_share_low | lt | n/a | n/a | n/a | n/a |
| grad_share_high | gt | n/a | n/a | n/a | n/a |
| value_share_low | lt | 0.01 | 0/82 | 0/84 | 0.0961 / 0.1701 / 0.1851 |
| value_share_high | gt | 0.8 | 0/82 | 0/84 | 0.2652 / 0.3016 / 0.4358 |
| p_up_collapsed | lt | 0.02 | 0/73 | 0/84 | 0.06034 / 0.2449 / 0.3608 |
| p_up_constant | lt | n/a | n/a | n/a | n/a |
| sigma_collapse | lt | n/a | n/a | n/a | n/a |
| sigma_explode | gt | n/a | n/a | n/a | n/a |
| gru_saturation | gt | n/a | n/a | n/a | n/a |
| periods_at_bounds | gt | 0.25 | 0/82 | 0/84 | 0 / 0 / 0.1852 |
| lambda_at_clamp | gt | 0.5 | 0/82 | 0/84 | 0 / 0 / 0 |
| gap_growth | gt | 1.3519 | 3/66 | 9/84 | 0 / 0.3247 / 1.722 |
| val_below_baseline | gt | 0.43662 | 3/73 | 11/84 | 0.06469 / 0.1925 / 0.6069 |
