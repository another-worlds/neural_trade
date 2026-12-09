# Evaluation report - test split - run `20261209T003311Z-c2aeef06-95df26da-nt424m_lone`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.4647 | 0.3712 | 0.4229 |
| accuracy | 0.5220 | 0.5038 | 0.5049 |
| balanced accuracy | 0.5230 | 0.5076 | 0.5079 |
| precision (up) | 0.5386 | 0.5248 | 0.5282 |
| recall / sensitivity (up) | 0.4871 | 0.3786 | 0.4304 |
| specificity (down) | 0.5589 | 0.6365 | 0.5853 |
| F1 (up) | 0.5116 | 0.4399 | 0.4743 |
| MCC | 0.0461 | 0.0156 | 0.0159 |
| AUC | 0.5225 | 0.5152 | 0.5146 |
| AUC unmasked (every bar that moved, no deadband) | 0.5177 | 0.5157 | 0.5092 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0220 | 0.0148 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1338 / 1146 / 1452 / 1409 | 1110 / 1005 / 1760 / 1822 | 1312 / 1172 / 1654 / 1736 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.4522 | 0.3912 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0086 | 0.0074 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5039 | 0.5064 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2500 | 0.2501 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0151 | 0.0212 |
| Gaussian readout of the raw heads: calls up | 0.6245 | 0.4522 | 0.3912 |
| Gaussian readout of the raw heads: MCC | -0.0429 | 0.0086 | 0.0074 |
| Gaussian readout of the raw heads: AUC | 0.4806 | 0.5039 | 0.5064 |
| Gaussian readout of the raw heads: Brier | 0.2547 | 0.2544 | 0.2567 |
| Gaussian readout of the raw heads: ECE | 0.0652 | 0.0498 | 0.0668 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.11 | 269.24 |
| RMSE ($), raw heads | 198.24 | 239.76 | 275.93 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.65 | 199.96 |
| MAE ($), raw heads | 147.40 | 178.08 | 205.29 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0000 | -0.0010 |
| skill vs zero, raw heads | -0.0208 | -0.0313 | -0.0514 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0000 | -0.0006 |
| EV, raw heads | -0.0216 | -0.0294 | -0.0489 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0054 | 0.0063 | 0.0178 |
| corr, Spearman, raw heads | -0.0288 | -0.0012 | 0.0140 |
| mean predicted ($), served | 0.00 | -0.22 | -1.21 |
| mean predicted ($), raw heads | 3.16 | -4.57 | -6.09 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6494 | 0.4502 | 0.3794 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0474 | 0.1992 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.54 | 126.74 | 145.51 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6395 | 6.8248 | 6.9702 |
| PIT KS | 0.0530 | 0.0467 | 0.0592 |
| var / err^2 Spearman | 0.3023 | 0.2943 | 0.2882 |
| coverage of the 90% interval | 0.9027 | 0.9062 | 0.9135 |
| width of the 90% interval ($) | 643.12 | 781.41 | 915.70 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0099 | [-0.0551, 0.0357] | NOISE |
| h1 | 0.0383 | [-0.0107, 0.0789] | NOISE |
| h2 | 0.0157 | [-0.0388, 0.0679] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.047 / h2 0.199) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5767 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7304 | 0.9335 | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.4078 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5278 | 0.6417 | 0.6092 | 0.2887 |
| expected if the two signs were independent | 0.4912 | 0.5131 | 0.5199 | 0.2240 |

- P(up) unanimity (all three horizons call the same side): 0.6714
