# Evaluation report - test split - run `20261202T175949Z-abe61fee-8a0ecc74-P58_a`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.4587 | 0.5161 | 0.2800 |
| accuracy | 0.5175 | 0.4702 | 0.5109 |
| balanced accuracy | 0.5187 | 0.4698 | 0.5192 |
| precision (up) | 0.5343 | 0.4854 | 0.5532 |
| recall / sensitivity (up) | 0.4769 | 0.4867 | 0.2986 |
| specificity (down) | 0.5604 | 0.4528 | 0.7399 |
| F1 (up) | 0.5039 | 0.4860 | 0.3878 |
| MCC | 0.0374 | -0.0605 | 0.0428 |
| AUC | 0.5354 | 0.4674 | 0.5254 |
| Brier | 0.2500 | 0.2500 | 0.2501 |
| ECE (positive class) | 0.0174 | 0.0299 | 0.0282 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1310 / 1142 / 1456 / 1437 | 1427 / 1513 / 1252 / 1505 | 910 / 735 / 2091 / 2138 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.0889 | 0.3270 | 0.3500 |
| Gaussian readout of the raw heads: MCC | -0.0278 | -0.0680 | -0.0578 |
| Gaussian readout of the raw heads: AUC | 0.4696 | 0.4460 | 0.4519 |
| Gaussian readout of the raw heads: Brier | 0.2605 | 0.2588 | 0.2641 |
| Gaussian readout of the raw heads: ECE | 0.0719 | 0.0770 | 0.0926 |


**No usable direction signal on h0, h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 200.49 | 242.24 | 280.66 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 149.57 | 180.58 | 208.73 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0441 | -0.0527 | -0.0877 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0264 | -0.0425 | -0.0686 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0407 | -0.0942 | -0.1036 |
| corr, Spearman, raw heads | -0.0491 | -0.0985 | -0.1005 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -20.57 | -16.26 | -26.99 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.0920 | 0.3192 | 0.3662 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.90 | 127.78 | 145.59 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6556 | 6.8468 | 6.9748 |
| PIT KS | 0.0454 | 0.0529 | 0.0494 |
| var / err^2 Spearman | 0.2478 | 0.2329 | 0.2211 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0625 | [0.0217, 0.1055] | WORKS |
| h1 | -0.0217 | [-0.0616, 0.0221] | NOISE |
| h2 | 0.0080 | [-0.0321, 0.0496] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4935 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8036 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.3495 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5115 | 0.5648 | 0.5634 | 0.1768 |
| expected if the two signs were independent | 0.5454 | 0.4871 | 0.5602 | 0.1334 |

- P(up) unanimity (all three horizons call the same side): 0.1669
