# monitor_v5 calibration (SPEC 71a9fec7)

- healthy calibration cells: 12; unhealthy or not done: 0 []
- v5 sha256 (LF): 44707b23e527cf75276925a2bf7a671f3a58a67eea61c7ea73452491ebdcafcc

| detector | W | k | order statistic | bound | binds | threshold | stated budget | Beta 5%-95% |
|---|---|---|---|---|---|---|---|---|
| grad_share_low | 12 | -1 | 0.00363568 | 0.01 | order statistic | 0.003635 | 0.0769 | 0.0043-0.2209 |
| grad_share_high | 12 | -1 | 0.473757 | 0.5 | structural bound | 0.5 | 0.0769 | 0.0043-0.2209 |

In sample, v5 (soft replay): fired / evaluated cells per detector:

- loss_flat: 0/12
- loss_growth: 0/12
- oscillation_clipped: 0/12
- grad_share_low: 0/12
- grad_share_high: 0/12
- value_share_low: 0/12
- value_share_high: 0/12
- p_up_collapsed: 0/12
- p_up_constant: 0/12
- sigma_collapse: 0/12
- sigma_explode: 0/12
- gru_saturation: 0/12
- periods_at_bounds: 0/12
- lambda_at_clamp: 0/12
- gap_growth: 1/12
- val_far_below_baseline: 1/12
- loss_spike: 0/12
- divergence: 0/12

Window statistics:

- grad_share_low: A:-3 0.0036357, A:-10 0.005888, B:-2 0.005988, B:-6 0.0064249, A:-6 0.0071924, A:-9 0.009008, B:-4 0.0092126, A:-2 0.010094, A:-8 0.010837, B:-10 0.012222, B:-5 0.012387, B:-7 0.013628
- grad_share_high: B:-10 0.32876, B:-4 0.35713, A:-9 0.35761, A:-2 0.36247, A:-3 0.36647, B:-7 0.37135, A:-10 0.41168, B:-6 0.41343, B:-5 0.41423, B:-2 0.42648, A:-6 0.47308, A:-8 0.47376
