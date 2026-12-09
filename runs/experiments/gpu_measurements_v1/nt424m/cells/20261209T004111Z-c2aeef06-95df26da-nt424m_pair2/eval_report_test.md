# Evaluation report - test split - run `20261209T004111Z-c2aeef06-95df26da-nt424m_pair2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3022 | 0.3435 | 0.3238 |
| accuracy | 0.4866 | 0.4887 | 0.4862 |
| balanced accuracy | 0.4921 | 0.4933 | 0.4929 |
| precision (up) | 0.5009 | 0.5049 | 0.5079 |
| recall / sensitivity (up) | 0.2945 | 0.3370 | 0.3169 |
| specificity (down) | 0.6898 | 0.6495 | 0.6688 |
| F1 (up) | 0.3709 | 0.4042 | 0.3903 |
| MCC | -0.0171 | -0.0142 | -0.0152 |
| AUC | 0.4830 | 0.4857 | 0.4729 |
| AUC unmasked (every bar that moved, no deadband) | 0.4895 | 0.4906 | 0.4784 |
| Brier | 0.2501 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0148 | 0.0147 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 809 / 806 / 1792 / 1938 | 988 / 969 / 1796 / 1944 | 966 / 936 / 1890 / 2082 |
| Gaussian readout: calls up | 0.5375 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0650 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4563 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2504 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0344 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5375 | 0.5415 | 0.4801 |
| Gaussian readout of the raw heads: MCC | -0.0650 | -0.0823 | -0.0773 |
| Gaussian readout of the raw heads: AUC | 0.4563 | 0.4519 | 0.4460 |
| Gaussian readout of the raw heads: Brier | 0.2703 | 0.2698 | 0.2735 |
| Gaussian readout of the raw heads: ECE | 0.1048 | 0.1200 | 0.1340 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.43 | 236.10 | 269.11 |
| RMSE ($), raw heads | 208.06 | 251.12 | 292.18 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.80 | 175.66 | 199.93 |
| MAE ($), raw heads | 154.36 | 187.27 | 218.04 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0022 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.1244 | -0.1313 | -0.1788 |
| EV, served | -0.0019 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.1061 | -0.1168 | -0.1610 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0913 | -0.1056 | -0.1119 |
| corr, Spearman, raw heads | -0.0741 | -0.0881 | -0.1071 |
| mean predicted ($), served | -0.85 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -21.07 | -20.71 | -25.98 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5670 | 0.5609 | 0.4946 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0402 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.81 | 127.15 | 145.98 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6448 | 6.8322 | 6.9786 |
| PIT KS | 0.0566 | 0.0529 | 0.0611 |
| var / err^2 Spearman | 0.2935 | 0.2836 | 0.2715 |
| coverage of the 90% interval | 0.9038 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 645.92 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0297 | [-0.0848, 0.0256] | NOISE |
| h1 | -0.0287 | [-0.0782, 0.0233] | NOISE |
| h2 | -0.0615 | [-0.1301, 0.0122] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.040 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8539 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8436 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.7181 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6535 | 0.6640 | 0.7231 | 0.5481 |
| expected if the two signs were independent | 0.4761 | 0.4819 | 0.5017 | 0.3529 |

- P(up) unanimity (all three horizons call the same side): 0.8202
