# Evaluation report - test split - run `20261202T205031Z-d1f6fa93-34f53647-H_F2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.6892 | 0.0609 | 0.9583 |
| accuracy | 0.5152 | 0.4936 | 0.5143 |
| balanced accuracy | 0.5100 | 0.5065 | 0.4970 |
| precision (up) | 0.5212 | 0.5677 | 0.5173 |
| recall / sensitivity (up) | 0.6989 | 0.0672 | 0.9554 |
| specificity (down) | 0.3210 | 0.9458 | 0.0386 |
| F1 (up) | 0.5971 | 0.1202 | 0.6712 |
| MCC | 0.0216 | 0.0270 | -0.0151 |
| AUC | 0.5109 | 0.5320 | 0.5120 |
| Brier | 0.2534 | 0.2576 | 0.2540 |
| ECE (positive class) | 0.0476 | 0.0856 | 0.0610 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1920 / 1764 / 834 / 827 | 197 / 150 / 2615 / 2735 | 2912 / 2717 / 109 / 136 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.5980 | 0.9365 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0685 | 0.0441 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5428 | 0.5264 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2486 | 0.2497 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0067 | 0.0228 |
| Gaussian readout of the raw heads: calls up | 0.6739 | 0.5980 | 0.9365 |
| Gaussian readout of the raw heads: MCC | 0.0342 | 0.0685 | 0.0441 |
| Gaussian readout of the raw heads: AUC | 0.5163 | 0.5428 | 0.5264 |
| Gaussian readout of the raw heads: Brier | 0.2503 | 0.2488 | 0.2514 |
| Gaussian readout of the raw heads: ECE | 0.0142 | 0.0102 | 0.0427 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 235.88 | 268.98 |
| RMSE ($), raw heads | 196.61 | 236.04 | 269.79 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.17 | 199.80 |
| MAE ($), raw heads | 145.89 | 175.23 | 200.78 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0019 | 0.0010 |
| skill vs zero, raw heads | -0.0041 | 0.0005 | -0.0051 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0012 | 0.0003 |
| EV, raw heads | -0.0051 | -0.0004 | -0.0021 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0160 | 0.0432 | 0.0285 |
| corr, Spearman, raw heads | 0.0217 | 0.0662 | 0.0378 |
| mean predicted ($), served | 0.00 | 2.43 | 2.17 |
| mean predicted ($), raw heads | 6.33 | 3.15 | 31.58 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6947 | 0.6048 | 0.9344 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.7713 | 0.0686 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.84 | 127.17 | 145.44 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6800 | 6.8763 | 6.9827 |
| PIT KS | 0.0594 | 0.0222 | 0.0349 |
| var / err^2 Spearman | 0.2105 | 0.2075 | 0.1884 |
| coverage of the 90% interval | 0.9027 | 0.9092 | 0.9127 |
| width of the 90% interval ($) | 643.12 | 785.83 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0087 | [-0.0414, 0.0669] | NOISE |
| h1 | 0.0437 | [-0.0105, 0.0930] | NOISE |
| h2 | 0.0235 | [-0.0328, 0.0782] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.771 / h2 0.069) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6103 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7405 | 0.0629 | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.3860 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5336 | 0.4258 | 0.8973 | 0.1509 |
| expected if the two signs were independent | 0.5767 | 0.4085 | 0.8986 | 0.1628 |

- P(up) unanimity (all three horizons call the same side): 0.0410
