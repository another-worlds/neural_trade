# Evaluation report - test split - run `20261202T132725Z-55554c6f-93a5d5d0-NEW_mon_r1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.5199 | 0.4681 | 0.5861 |
| accuracy | 0.4941 | 0.4743 | 0.4782 |
| balanced accuracy | 0.4935 | 0.4752 | 0.4749 |
| precision (up) | 0.5077 | 0.4882 | 0.4975 |
| recall / sensitivity (up) | 0.5137 | 0.4441 | 0.5620 |
| specificity (down) | 0.4734 | 0.5063 | 0.3878 |
| F1 (up) | 0.5107 | 0.4651 | 0.5278 |
| MCC | -0.0129 | -0.0497 | -0.0509 |
| AUC | 0.4945 | 0.4727 | 0.4743 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0139 | 0.0258 | 0.0218 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1411 / 1368 / 1230 / 1336 | 1302 / 1365 / 1400 / 1630 | 1713 / 1730 / 1096 / 1335 |
| Gaussian readout: calls up | 0.5373 | 0.6207 | 0.5707 |
| Gaussian readout: MCC | -0.0586 | -0.0896 | -0.0939 |
| Gaussian readout: AUC | 0.4634 | 0.4723 | 0.4643 |
| Gaussian readout: Brier | 0.2508 | 0.2510 | 0.2522 |
| Gaussian readout: ECE | 0.0351 | 0.0498 | 0.0607 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.57 | 237.03 | 271.60 |
| RMSE ($), raw heads | 198.19 | 245.13 | 291.48 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.94 | 176.20 | 201.34 |
| MAE ($), raw heads | 147.24 | 181.67 | 214.95 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0037 | -0.0079 | -0.0186 |
| skill vs zero, raw heads | -0.0203 | -0.0779 | -0.1732 |
| EV, served | -0.0033 | -0.0075 | -0.0172 |
| EV, raw heads | -0.0185 | -0.0748 | -0.1611 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0595 | -0.1084 | -0.1306 |
| corr, Spearman, raw heads | -0.0614 | -0.0735 | -0.0835 |
| mean predicted ($), served | -1.05 | -1.14 | -3.75 |
| mean predicted ($), raw heads | -4.06 | -6.99 | -20.07 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5517 | 0.6383 | 0.5873 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.2597 | 0.1634 | 0.1867 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.53 | 127.18 | 145.77 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6331 | 6.8256 | 6.9621 |
| PIT KS | 0.0507 | 0.0464 | 0.0502 |
| var / err^2 Spearman | 0.2971 | 0.2813 | 0.2889 |
| coverage of the 90% interval | 0.9013 | 0.9087 | 0.9125 |
| width of the 90% interval ($) | 640.92 | 793.56 | 915.00 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0124 | [-0.0577, 0.0350] | NOISE |
| h1 | -0.0192 | [-0.0722, 0.0388] | NOISE |
| h2 | -0.0142 | [-0.0628, 0.0374] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.260 / h1 0.163 / h2 0.187) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.9344 | 0.8552 | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8886 | 0.9132 | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.8302 | 0.7883 | 0.3159 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6338 | 0.7939 | 0.8332 | 0.5579 |
| expected if the two signs were independent | 0.5042 | 0.4970 | 0.5181 | 0.3240 |

- P(up) unanimity (all three horizons call the same side): 0.7692
