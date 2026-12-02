# Evaluation report - test split - run `20261202T202626Z-3299839a-b77751dd-P6_b`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3285 | 0.8145 | 0.2680 |
| accuracy | 0.5081 | 0.5212 | 0.4910 |
| balanced accuracy | 0.5129 | 0.5119 | 0.4997 |
| precision (up) | 0.5336 | 0.5220 | 0.5184 |
| recall / sensitivity (up) | 0.3411 | 0.8261 | 0.2677 |
| specificity (down) | 0.6848 | 0.1978 | 0.7318 |
| F1 (up) | 0.4162 | 0.6397 | 0.3531 |
| MCC | 0.0275 | 0.0307 | -0.0006 |
| AUC | 0.5198 | 0.5237 | 0.5001 |
| Brier | 0.2518 | 0.2503 | 0.2545 |
| ECE (positive class) | 0.0367 | 0.0236 | 0.0529 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 937 / 819 / 1779 / 1810 | 2422 / 2218 / 547 / 510 | 816 / 758 / 2068 / 2232 |
| Gaussian readout: calls up | 0.6232 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0200 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4965 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0138 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6232 | 0.4811 | 0.5674 |
| Gaussian readout of the raw heads: MCC | -0.0200 | -0.0680 | 0.0231 |
| Gaussian readout of the raw heads: AUC | 0.4965 | 0.4635 | 0.4949 |
| Gaussian readout of the raw heads: Brier | 0.2513 | 0.2605 | 0.2540 |
| Gaussian readout of the raw heads: ECE | 0.0306 | 0.0871 | 0.0313 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.22 | 236.10 | 269.11 |
| RMSE ($), raw heads | 197.05 | 251.42 | 274.20 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.67 | 175.66 | 199.93 |
| MAE ($), raw heads | 146.36 | 183.68 | 203.32 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0001 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0085 | -0.1340 | -0.0382 |
| EV, served | -0.0001 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0091 | -0.1305 | -0.0395 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0173 | -0.0666 | -0.0678 |
| corr, Spearman, raw heads | -0.0080 | -0.0743 | -0.0150 |
| mean predicted ($), served | 0.06 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 2.09 | -7.88 | 4.19 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6415 | 0.4953 | 0.5586 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0304 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.88 | 129.02 | 147.31 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6798 | 6.8786 | 7.0060 |
| PIT KS | 0.0623 | 0.0653 | 0.0682 |
| var / err^2 Spearman | 0.1950 | 0.1736 | 0.2160 |
| coverage of the 90% interval | 0.9030 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 644.54 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0211 | [-0.0114, 0.0530] | NOISE |
| h1 | 0.0051 | [-0.0366, 0.0497] | NOISE |
| h2 | -0.0107 | [-0.0542, 0.0307] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.030 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7696 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.4764 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.2928 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4938 | 0.4757 | 0.5739 | 0.1095 |
| expected if the two signs were independent | 0.4504 | 0.4970 | 0.4715 | 0.0856 |

- P(up) unanimity (all three horizons call the same side): 0.1360
