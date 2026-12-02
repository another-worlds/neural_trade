# Evaluation report - test split - run `20261202T124028Z-55554c6f-28c04e42-OLD_r1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.7274 | 0.0930 | 0.9457 |
| accuracy | 0.5160 | 0.5008 | 0.5106 |
| balanced accuracy | 0.5097 | 0.5127 | 0.4937 |
| precision (up) | 0.5206 | 0.5830 | 0.5156 |
| recall / sensitivity (up) | 0.7368 | 0.1054 | 0.9396 |
| specificity (down) | 0.2825 | 0.9201 | 0.0478 |
| F1 (up) | 0.6101 | 0.1785 | 0.6658 |
| MCC | 0.0217 | 0.0438 | -0.0278 |
| AUC | 0.5141 | 0.5484 | 0.4808 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0158 | 0.0157 | 0.0187 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 2024 / 1864 / 734 / 723 | 309 / 221 / 2544 / 2623 | 2864 / 2691 / 135 / 184 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.4411 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0472 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5296 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2501 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0186 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.8602 | 0.4411 | 0.9176 |
| Gaussian readout of the raw heads: MCC | 0.0280 | 0.0472 | 0.0002 |
| Gaussian readout of the raw heads: AUC | 0.5157 | 0.5296 | 0.5262 |
| Gaussian readout of the raw heads: Brier | 0.2519 | 0.2501 | 0.2527 |
| Gaussian readout of the raw heads: ECE | 0.0366 | 0.0186 | 0.0578 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 196.92 | 236.10 | 269.87 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.61 | 199.93 |
| MAE ($), raw heads | 146.48 | 175.61 | 200.93 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0000 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0073 | 0.0000 | -0.0057 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0009 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0036 | 0.0009 | -0.0010 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0184 | 0.0394 | 0.0368 |
| corr, Spearman, raw heads | 0.0284 | 0.0400 | 0.0508 |
| mean predicted ($), served | 0.00 | -2.32 | 0.00 |
| mean predicted ($), raw heads | 19.68 | -2.32 | 34.54 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.8665 | 0.4504 | 0.9143 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 1.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.34 | 127.53 | 145.80 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6725 | 6.8880 | 7.0053 |
| PIT KS | 0.0474 | 0.0280 | 0.0267 |
| var / err^2 Spearman | 0.2099 | 0.2073 | 0.1602 |
| coverage of the 90% interval | 0.9027 | 0.9069 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 783.43 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0257 | [-0.0242, 0.0843] | NOISE |
| h1 | 0.0565 | [0.0024, 0.1100] | WORKS |
| h2 | -0.0197 | [-0.0655, 0.0313] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 1.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.2753 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7986 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.1205 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6433 | 0.5562 | 0.8676 | 0.2511 |
| expected if the two signs were independent | 0.6727 | 0.5403 | 0.8692 | 0.2876 |

- P(up) unanimity (all three horizons call the same side): 0.0605
