# monitor_v5 held-out and other analyses (v5 committed: 79e19fc28baa77f6b403f032ebd933e121c3dcbe 2026-12-09T00:02:34+05:00)

- held-out healthy cells: 3; unhealthy: []

| detector | alpha | v5 y/m | p | verdict | CP 95% | v2 y/m |
|---|---|---|---|---|---|---|
| loss_spike | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| divergence | 0.01 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| loss_flat | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| loss_growth | 0.01 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| oscillation_clipped | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| grad_share_low | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| grad_share_high | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| value_share_low | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| value_share_high | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| p_up_collapsed | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| p_up_constant | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| sigma_collapse | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| sigma_explode | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| gru_saturation | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| periods_at_bounds | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| lambda_at_clamp | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| gap_growth | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
| val_far_below_baseline | 0.05 | 0/3 | 1.000 | within | 0.000-0.708 | 0/3 |
- grad_share_low: threshold 0.003635; predictive tail 1.000; margins H1:-10 0.006177, H1:-6 0.008312, H2:-8 0.03189
- grad_share_high: threshold 0.5; predictive tail 1.000; margins H1:-6 0.3237, H1:-10 0.3275, H2:-8 0.4601

- live check: 19 of 19 cells reproduce alarms.jsonl; differing: []
- injected (GPU): I:nll_x1000 pass True fired ['grad_share_high', 'grad_share_low', 'value_share_high', 'value_share_low']; I:dir_x0001 pass True fired ['grad_share_low', 'value_share_low']
- injected (CPU scaling): pass True; fails []
- pilot: identical (); weights {'det_off': '0efb52a85ed0a88d', 'det_on': '0efb52a85ed0a88d'}
- paired comparison: 15 pairs; {'served_val_loss': {'n': 15, 'p': 0.33026123046875, 'median_diff': -0.0020303726196289062, 'min': -0.015340805053710938, 'max': 0.03484916687011719, 'median_abs': 0.007294178009033203}, 'epoch1_val_loss': {'n': 15, 'p': 0.76153564453125, 'median_diff': -0.0006103515625, 'min': -0.009364604949951172, 'max': 0.03484916687011719, 'median_abs': 0.007803440093994141}, 'served_epoch': {'n': 15, 'nonzero': 2, 'positive': 2, 'p': 0.5}}; label: probe-on runs; no difference from the probe-off twins was detected
- probe cost, fast path (probed minus unprobed epoch seconds per cell): {'pair': None, 'single': {'n': 15, 'median_s': 4.944229006767273, 'min': 1.9326509237289429, 'max': 8.04169511795044}}
- GPU time: {'occupancy_s': 9890.499999761581, 'sum_of_walls_s': 10325.699999999999, 'launches': 20, 'groups': 19, 'by_phase_occupancy_s': {'P': 945.5999999046326, 'I': 900.5, 'C': 6483.499999761581, 'H': 1560.9000000953674}, 'pair_groups': 0, 'statuses': {'done': 19, 'no_result': 1}}
