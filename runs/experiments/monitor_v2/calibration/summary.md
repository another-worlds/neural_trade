v2 sha256 325fb15963c7640ce57274ca0bb65d0b1fea2d8332893e561d81a8662e73b078; v1 sha256 98abc36410c1e44ac0445a632d16ec663fde154340aaff3214fd2d5552d6cd5a
healthy cells 18 (folds [-10, -9, -8, -7, -6, -5, -4, -3, -2], seeds [0, 1]); excluded 0

| detector | sev | op | v1 | v2 | healthy min | median | max | n | v2 in sample | v1 live (new cells) | held out v2 | held out v1 | LOFO v2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loss_spike | soft | gt | 15.01 | 9.949 | 0.616 | - | 0.9949 | 464 values | 0/18 | 0/18 | n/a | n/a | 0/18 |
| divergence | hard | gt | 20 | 20 | 0.4534 | - | 0.9954 | 518 values | 0/18 | 0/18 | n/a | n/a | 0/18 |
| loss_flat | soft | lt | 0.01 | 0.01 | 0.05684 | 0.07578 | 0.1018 | 18 runs | 0/18 | 0/18 | 0/24 | 0/24 | 0/18 |
| loss_growth | hard | gt | 2 | 2 | 0.9566 | 0.9748 | 0.9865 | 18 runs | 0/18 | 0/18 | 0/24 | 0/24 | 0/18 |
| oscillation_clipped | soft | gt | 0.25 | 0.25 | 0 | 0 | 0 | 18 runs | 0/18 | 0/18 | 0/24 | 0/24 | 0/18 |
| grad_share_low | soft | lt | 0.0001 | 0.0001 | - | - | - | 0 - | n/a | 0/18 | n/a | n/a | n/a |
| grad_share_high | soft | gt | 0.95 | 0.95 | - | - | - | 0 - | n/a | 0/18 | n/a | n/a | n/a |
| value_share_low | soft | lt | 0.01 | 0.01 | 0.1586 | 0.1645 | 0.1772 | 18 runs | 0/18 | 0/18 | 0/24 | 0/24 | 0/18 |
| value_share_high | soft | gt | 0.8 | 0.8 | 0.3074 | 0.3389 | 0.3662 | 18 runs | 0/18 | 0/18 | 0/24 | 0/24 | 0/18 |
| p_up_collapsed | soft | lt | 0.02 | 0.02 | 0.1154 | 0.2222 | 0.4022 | 18 runs | 0/18 | 0/18 | 0/24 | 0/24 | 0/18 |
| p_up_constant | soft | lt | 0.002982 | 0.0008957 | 0.008957 | - | 0.37 | 456 values | 0/18 | 0/18 | n/a | n/a | 0/18 |
| sigma_collapse | soft | lt | 0.05161 | 0.03744 | 0.3745 | - | 3.669 | 456 values | 0/18 | 0/18 | n/a | n/a | 0/18 |
| sigma_explode | soft | gt | 27.32 | 36.69 | 0.3745 | - | 3.669 | 456 values | 0/18 | 0/18 | n/a | n/a | 0/18 |
| gru_saturation | soft | gt | 0.9 | 0.9 | 5.086e-07 | - | 0.00497 | 152 values | 0/18 | 0/18 | n/a | n/a | 0/18 |
| periods_at_bounds | soft | gt | 0.25 | 0.25 | 0 | 0 | 0.01852 | 18 runs | 0/18 | 0/18 | 0/24 | 0/24 | 0/18 |
| lambda_at_clamp | soft | gt | 0.5 | 0.5 | 0 | 0 | 0 | 18 runs | 0/18 | 0/18 | 0/24 | 0/24 | 0/18 |
| gap_growth | soft | gt | 1.572 | 1.868 | 0.7368 | 1.076 | 1.868 | 18 runs | 0/18 | 1/18 | 2/24 | 2/24 | 1/18 |
| val_far_below_baseline | soft | gt | 0.5266 | 0.5401 | 0.1135 | 0.2912 | 0.54 | 18 runs | 0/18 | 1/18 | 2/24 | 2/24 | 1/18 |
