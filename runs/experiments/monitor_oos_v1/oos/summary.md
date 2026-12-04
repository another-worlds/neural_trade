held-out healthy cells: binance_timed 15, reference 6 (of 24 run); v4 sha256 e142fbc174dc68b8ec9fda1518f447372ed556905c5b6f616e4240a06dbb181d
v2's replay reproduces the live alarms on every cell: True

## binance_timed

| detector | sev | alpha | v2 thr | v2 y/m | v3 thr | v3 y/m | v4 thr | v4 y/m | 95% CI (v4) | p (v4) | verdict v2 / v3 / v4 | held-out worst min-median-max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loss_spike | soft | 0.05 | 9.949 | 0/15 | 9.949 | 0/15 | 9.949 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.9682-0.9821-0.9917 |
| divergence | hard | 0.01 | 20 | 0/15 | 20 | 0/15 | 20 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.9589-0.979-0.9926 |
| loss_flat | soft | 0.05 | 0.01 | 0/15 | 0.01 | 0/15 | 0.01 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.06241-0.08211-0.0999 |
| loss_growth | hard | 0.01 | 2 | 0/15 | 2 | 0/15 | 2 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.9687-0.9805-0.9844 |
| oscillation_clipped | soft | 0.05 | 0.25 | 0/15 | 0.25 | 0/15 | 0.25 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0-0-0 |
| grad_share_low | soft | 0.05 | 0.0001 | n/a | 0.0001 | n/a | 0.0001 | n/a | - | - | n/a / n/a / n/a | ----- |
| grad_share_high | soft | 0.05 | 0.95 | n/a | 0.95 | n/a | 0.95 | n/a | - | - | n/a / n/a / n/a | ----- |
| value_share_low | soft | 0.05 | 0.01 | 0/15 | 0.01 | 0/15 | 0.01 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.138-0.1678-0.1772 |
| value_share_high | soft | 0.05 | 0.8 | 0/15 | 0.8 | 0/15 | 0.8 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.3234-0.3413-0.4463 |
| p_up_collapsed | soft | 0.05 | 0.02 | 0/15 | 0.02 | 0/15 | 0.02 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.07089-0.285-0.3448 |
| p_up_constant | soft | 0.05 | 0.0008957 | 0/15 | 0.0008957 | 0/15 | 0.0008957 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.009904-0.02161-0.06521 |
| sigma_collapse | soft | 0.05 | 0.03744 | 0/15 | 0.03744 | 0/15 | 0.03744 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.4325-0.7158-0.9169 |
| sigma_explode | soft | 0.05 | 36.69 | 0/15 | 36.69 | 0/15 | 36.69 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.6427-1.263-2.188 |
| gru_saturation | soft | 0.05 | 0.9 | 0/15 | 0.9 | 0/15 | 0.9 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.0002223-0.001546-0.09341 |
| periods_at_bounds | soft | 0.05 | 0.25 | 0/15 | 0.25 | 0/15 | 0.25 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0-0-0.01852 |
| lambda_at_clamp | soft | 0.05 | 0.5 | 0/15 | 0.5 | 0/15 | 0.5 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0-0-0 |
| gap_growth | soft | 0.05 | 1.868 | 0/15 | 1.868 | 0/15 | 2.331 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.6095-0.9659-1.47 |
| val_far_below_baseline | soft | 0.05 | 0.5401 | 0/15 | 0.5401 | 0/15 | 0.6737 | 0/15 | 0.0-21.8% | 1 | ok / ok / ok | 0.1181-0.2331-0.4596 |

v2: cells with any alarm 0/15: {}

v3: cells with any alarm 0/15: {}

v4: cells with any alarm 0/15: {}

## reference

| detector | sev | alpha | v2 thr | v2 y/m | v3 thr | v3 y/m | v4 thr | v4 y/m | 95% CI (v4) | p (v4) | verdict v2 / v3 / v4 | held-out worst min-median-max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loss_spike | soft | 0.05 | 9.949 | 0/6 | 9.949 | 0/6 | 9.949 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0.9785-1.052-1.088 |
| divergence | hard | 0.01 | 20 | 0/6 | 20 | 0/6 | 20 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0.9869-1.015-1.026 |
| loss_flat | soft | 0.05 | 0.01 | 0/6 | 0.01 | 0/6 | 0.01 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0.04027-0.04632-0.09915 |
| loss_growth | hard | 0.01 | 2 | 0/6 | 2 | 0/6 | 2 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0.9691-0.9906-0.9976 |
| oscillation_clipped | soft | 0.05 | 0.25 | 0/6 | 0.25 | 0/6 | 0.25 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0-0-0 |
| grad_share_low | soft | 0.05 | 0.0001 | n/a | 0.0001 | n/a | 0.0001 | n/a | - | - | n/a / n/a / n/a | ----- |
| grad_share_high | soft | 0.05 | 0.95 | n/a | 0.95 | n/a | 0.95 | n/a | - | - | n/a / n/a / n/a | ----- |
| value_share_low | soft | 0.05 | 0.01 | 0/6 | 0.01 | 0/6 | 0.01 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0.1394-0.1451-0.1716 |
| value_share_high | soft | 0.05 | 0.8 | 0/6 | 0.8 | 0/6 | 0.8 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0.3302-0.3866-0.4382 |
| p_up_collapsed | soft | 0.05 | 0.02 | 0/6 | 0.02 | 0/6 | 0.02 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0.08413-0.1929-0.2584 |
| p_up_constant | soft | 0.05 | 0.0008957 | 0/6 | 0.0008957 | 0/6 | 0.0008957 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0.01343-0.01528-0.05178 |
| sigma_collapse | soft | 0.05 | 0.03744 | 0/6 | 0.03744 | 0/6 | 0.03744 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0.405-0.9599-1.092 |
| sigma_explode | soft | 0.05 | 36.69 | 0/6 | 36.69 | 0/6 | 36.69 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 1.207-1.382-1.669 |
| gru_saturation | soft | 0.05 | 0.9 | 0/6 | 0.9 | 0/6 | 0.9 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0.000324-0.002413-0.006228 |
| periods_at_bounds | soft | 0.05 | 0.25 | 0/6 | 0.25 | 0/6 | 0.25 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0-0-0.01852 |
| lambda_at_clamp | soft | 0.05 | 0.5 | 0/6 | 0.5 | 0/6 | 0.5 | 0/6 | 0.0-45.9% | 1 | ok / ok / ok | 0-0-0 |
| gap_growth | soft | 0.05 | 1.868 | 1/6 | 0.5 | 4/6 | 0.5 | 4/6 | 22.3-95.7% | 8.641e-05 | ok / OVER / OVER | 0.3339-0.5055-1.915 |
| val_far_below_baseline | soft | 0.05 | 0.5401 | 0/6 | 0.25 | 2/6 | 0.25 | 2/6 | 4.3-77.7% | 0.03277 | ok / OVER / OVER | 0.133-0.2046-0.491 |

v2: cells with any alarm 1/6: {'20261204T085942Z-ff914f88-dirty-8071d872-default__f-4__s12-7fde53': ['gap_growth']}

v3: cells with any alarm 4/6: {'20261204T072716Z-b8da0d32-f75eb594-default__f-2__s11-1cc8e6': ['gap_growth', 'val_far_below_baseline'], '20261204T074812Z-b8da0d32-cea588fc-default__f-4__s11-1cc8e6': ['gap_growth'], '20261204T085942Z-ff914f88-dirty-8071d872-default__f-4__s12-7fde53': ['gap_growth', 'val_far_below_baseline'], '20261204T092902Z-717fb7bb-dirty-d6aabd29-default__f-3__s12-7fde53': ['gap_growth']}

v4: cells with any alarm 4/6: {'20261204T072716Z-b8da0d32-f75eb594-default__f-2__s11-1cc8e6': ['gap_growth', 'val_far_below_baseline'], '20261204T074812Z-b8da0d32-cea588fc-default__f-4__s11-1cc8e6': ['gap_growth'], '20261204T085942Z-ff914f88-dirty-8071d872-default__f-4__s12-7fde53': ['gap_growth', 'val_far_below_baseline'], '20261204T092902Z-717fb7bb-dirty-d6aabd29-default__f-3__s12-7fde53': ['gap_growth']}

- predictive tail v2 gap_growth: y=0 of m=15: runs 1.000, windows 1.000
- predictive tail v2 val_far_below_baseline: y=0 of m=15: runs 1.000, windows 1.000
- predictive tail v3 gap_growth: y=0 of m=15: runs 1.000, windows 1.000
- predictive tail v3 val_far_below_baseline: y=0 of m=15: runs 1.000, windows 1.000
- predictive tail v4 gap_growth: y=0 of m=15: runs 1.000, windows 1.000
- predictive tail v4 val_far_below_baseline: y=0 of m=15: runs 1.000, windows 1.000

over-budget pairs: {'v2': [], 'v3': ['gap_growth@reference', 'val_far_below_baseline@reference'], 'v4': ['gap_growth@reference', 'val_far_below_baseline@reference']}
recommended by the SPEC's rule: v2
