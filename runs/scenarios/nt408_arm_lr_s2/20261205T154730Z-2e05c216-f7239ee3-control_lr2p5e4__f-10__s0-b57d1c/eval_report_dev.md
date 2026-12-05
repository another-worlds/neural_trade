# Evaluation report - dev split - run `20261205T154730Z-2e05c216-f7239ee3-control_lr2p5e4__f-10__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.1347 | 0.0275 | 0.0129 |
| accuracy | 0.5062 | 0.4928 | 0.4880 |
| balanced accuracy | 0.5106 | 0.5025 | 0.4991 |
| precision (up) | 0.5452 | 0.5564 | 0.4776 |
| recall / sensitivity (up) | 0.1451 | 0.0300 | 0.0120 |
| specificity (down) | 0.8760 | 0.9751 | 0.9862 |
| F1 (up) | 0.2292 | 0.0569 | 0.0234 |
| MCC | 0.0310 | 0.0155 | -0.0077 |
| AUC | 0.5170 | 0.5283 | 0.5348 |
| AUC unmasked (every bar that moved, no deadband) | 0.5110 | 0.5308 | 0.5315 |
| Brier | 0.2499 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0131 | 0.0104 | 0.0120 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 639 / 533 / 3766 / 3764 | 148 / 118 / 4622 / 4792 | 64 / 70 / 5020 / 5263 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.2090 | 0.2431 | 0.2556 |
| Gaussian readout of the raw heads: MCC | 0.0043 | 0.0251 | -0.0052 |
| Gaussian readout of the raw heads: AUC | 0.4969 | 0.5012 | 0.5005 |
| Gaussian readout of the raw heads: Brier | 0.2541 | 0.2545 | 0.2570 |
| Gaussian readout of the raw heads: ECE | 0.0462 | 0.0487 | 0.0775 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.63 | 172.52 | 197.34 |
| RMSE ($), raw heads | 144.77 | 175.66 | 202.63 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.83 | 113.81 | 131.31 |
| MAE ($), raw heads | 94.82 | 116.65 | 136.26 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0303 | -0.0367 | -0.0543 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0227 | -0.0274 | -0.0381 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0183 | -0.0107 | -0.0047 |
| corr, Spearman, raw heads | -0.0097 | -0.0021 | -0.0046 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -10.45 | -13.66 | -21.02 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.2279 | 0.2408 | 0.2471 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 71.93 | 87.04 | 101.01 |
| CRPSS vs constant variance | 0.1135 | 0.1171 | 0.1101 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1666 | 0.1631 | 0.1661 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1616 | 0.1579 | 0.1606 |
| NLL | 6.2965 | 6.4786 | 6.6430 |
| PIT KS | 0.1194 | 0.1110 | 0.1146 |
| var / err^2 Spearman | 0.4627 | 0.4685 | 0.4935 |
| coverage of the 90% interval | 0.8811 | 0.8852 | 0.8931 |
| width of the 90% interval ($) | 390.54 | 482.45 | 559.74 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0054 | [-0.0362, 0.0253] | NOISE |
| h1 | 0.0492 | [0.0086, 0.0855] | WORKS |
| h2 | 0.0507 | [0.0028, 0.0995] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7324 | n/a (beta = 0: served delta is 0) | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.7509 | n/a (beta = 0: served delta is 0) | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.5379 | n/a (beta = 0: served delta is 0) | 0.3260 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7085 | 0.7598 | 0.7605 | 0.5825 |
| expected if the two signs were independent | 0.7121 | 0.7479 | 0.7475 | 0.5660 |

- P(up) unanimity (all three horizons call the same side): 0.8927

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0310 vs 0.0327 (-0.0018): does not beat, noise (boot z -0.15) | 0.0155 vs 0.0296 (-0.0141): does not beat, noise (boot z -1.24) | -0.0077 vs 0.0107 (-0.0184): does not beat, noise (boot z -1.06) |
| logreg_lags | direction/auc | 0.5170 vs 0.5254 (-0.0084): does not beat, noise (boot z -1.88) | 0.5283 vs 0.5321 (-0.0038): does not beat, noise (boot z -0.67) | 0.5348 vs 0.5523 (-0.0174): does not beat, significantly worse (boot z -2.18) |
| logreg_lags | direction/brier | 0.2499 vs 0.2501 (+0.0002): beats, noise (DM z +0.54) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0131 vs 0.0225 (+0.0094): beats, noise (boot z +1.66) | 0.0104 vs 0.0291 (+0.0188): beats (boot z +2.07) | 0.0120 vs 0.0299 (+0.0179): beats, noise (boot z +1.95) |
| logreg_lags | direction/acc | 0.5062 vs 0.5040 (+0.0022): beats, noise (DM z +0.59) | 0.4928 vs 0.4961 (-0.0033): does not beat, noise (DM z -1.61) | 0.4880 vs 0.4912 (-0.0032): does not beat, noise (DM z -0.96) |
| logreg_lags | direction/bal_acc | 0.5106 vs 0.5090 (+0.0016): beats, noise (boot z +0.40) | 0.5025 vs 0.5056 (-0.0031): does not beat, noise (boot z -1.46) | 0.4991 vs 0.5019 (-0.0027): does not beat, noise (boot z -0.95) |
| contrarian | direction/mcc | 0.0310 vs 0.0307 (+0.0003): beats, noise (boot z +0.01) | 0.0155 vs 0.0375 (-0.0220): does not beat, noise (boot z -1.23) | -0.0077 vs 0.0584 (-0.0661): does not beat, significantly worse (boot z -4.30) |
| contrarian | direction/auc | 0.5170 vs 0.5223 (-0.0052): does not beat, noise (boot z -0.46) | 0.5283 vs 0.5451 (-0.0168): does not beat, noise (boot z -1.74) | 0.5348 vs 0.5628 (-0.0280): does not beat, noise (boot z -1.92) |
| contrarian | direction/brier | 0.2499 vs 0.2502 (+0.0003): beats, noise (DM z +1.09) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.49) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.14) |
| contrarian | direction/ece_pos | 0.0131 vs 0.0223 (+0.0092): beats, noise (boot z +1.49) | 0.0104 vs 0.0277 (+0.0174): beats, noise (boot z +1.92) | 0.0120 vs 0.0277 (+0.0158): beats (boot z +2.05) |
| contrarian | direction/acc | 0.5062 vs 0.4964 (+0.0098): beats, noise (DM z +1.50) | 0.4928 vs 0.4923 (+0.0005): beats, noise (DM z +0.22) | 0.4880 vs 0.4949 (-0.0068): does not beat, significantly worse (DM z -2.96) |
| contrarian | direction/bal_acc | 0.5106 vs 0.5023 (+0.0082): beats, noise (boot z +1.32) | 0.5025 vs 0.5025 (+0.0000): beats, noise (boot z +0.02) | 0.4991 vs 0.5060 (-0.0069): does not beat, significantly worse (boot z -3.07) |
| class_prior | direction/mcc | 0.0310 vs 0.0000 (+0.0310): beats, noise (boot z +1.71) | 0.0155 vs 0.0000 (+0.0155): beats, noise (boot z +1.11) | -0.0077 vs 0.0000 (-0.0077): does not beat, noise (boot z -0.50) |
| class_prior | direction/auc | 0.5170 vs 0.5000 (+0.0170): beats, noise (boot z +1.56) | 0.5283 vs 0.5000 (+0.0283): beats (boot z +2.31) | 0.5348 vs 0.5000 (+0.0348): beats (boot z +2.13) |
| class_prior | direction/brier | 0.2499 vs 0.2504 (+0.0005): beats, noise (DM z +1.82) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0131 vs 0.0220 (+0.0090): beats, noise (boot z +1.40) | 0.0104 vs 0.0274 (+0.0170): beats, noise (boot z +1.84) | 0.0120 vs 0.0272 (+0.0153): beats, noise (boot z +1.81) |
| class_prior | direction/acc | 0.5062 vs 0.4940 (+0.0122): beats, noise (DM z +1.86) | 0.4928 vs 0.4897 (+0.0031): beats, noise (DM z +1.25) | 0.4880 vs 0.4886 (-0.0006): does not beat, noise (DM z -0.30) |
| class_prior | direction/bal_acc | 0.5106 vs 0.5000 (+0.0106): beats, noise (boot z +1.71) | 0.5025 vs 0.5000 (+0.0025): beats, noise (boot z +1.13) | 0.4991 vs 0.5000 (-0.0009): does not beat, noise (boot z -0.50) |
| zero_delta | delta/rmse | 142.63 vs 142.63 (+0.00, +0.00%): does not beat | 172.52 vs 172.52 (+0.00, +0.00%): does not beat | 197.34 vs 197.34 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 92.83 vs 92.83 (+0.00, +0.00%): does not beat | 113.81 vs 113.81 (+0.00, +0.00%): does not beat | 131.31 vs 131.31 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 142.63 vs 142.87 (+0.25, +0.17%): beats, noise (DM z +1.65) | 172.52 vs 172.98 (+0.46, +0.26%): beats, noise (DM z +1.71) | 197.34 vs 198.05 (+0.71, +0.36%): beats, noise (DM z +1.77) |
| mean_delta | delta/mae | 92.83 vs 93.12 (+0.30, +0.32%): beats (DM z +2.30) | 113.81 vs 114.38 (+0.57, +0.50%): beats (DM z +2.48) | 131.31 vs 132.08 (+0.77, +0.59%): beats (DM z +2.25) |
| const_var | variance/crps | 71.93 vs 81.14 (+9.21, +11.35%): beats (DM z +28.43) | 87.04 vs 98.59 (+11.55, +11.71%): beats (DM z +22.27) | 101.01 vs 113.51 (+12.50, +11.01%): beats (DM z +20.42) |
| const_var | variance/nll | 6.2965 vs 6.5293 (+0.2328): beats (DM z +21.59) | 6.4786 vs 6.7201 (+0.2416): beats (DM z +15.79) | 6.6430 vs 6.8607 (+0.2177): beats (DM z +15.08) |
| const_var | variance/pit_ks | 0.1194 vs 0.1771 (+0.0576): beats (boot z +7.25) | 0.1110 vs 0.1768 (+0.0658): beats (boot z +6.94) | 0.1146 vs 0.1837 (+0.0691): beats (boot z +7.91) |
| const_var | variance/corr_var_err2_spearman | 0.4627 vs 0.0000 (+0.4627): beats (boot z +20.06) | 0.4685 vs 0.0000 (+0.4685): beats (boot z +19.92) | 0.4935 vs 0.0000 (+0.4935): beats (boot z +19.60) |
| rv_gauss | variance/crps | 71.93 vs 68.03 (-3.90, -5.73%): does not beat, significantly worse (DM z -12.52) | 87.04 vs 83.02 (-4.02, -4.84%): does not beat, significantly worse (DM z -9.48) | 101.01 vs 95.28 (-5.73, -6.01%): does not beat, significantly worse (DM z -9.45) |
| rv_gauss | variance/nll | 6.2965 vs 6.2109 (-0.0856): does not beat, significantly worse (DM z -1.98) | 6.4786 vs 6.4079 (-0.0706): does not beat, noise (DM z -1.66) | 6.6430 vs 6.5370 (-0.1060): does not beat, significantly worse (DM z -2.26) |
| rv_gauss | variance/pit_ks | 0.1194 vs 0.0317 (-0.0877): does not beat, significantly worse (boot z -9.28) | 0.1110 vs 0.0352 (-0.0759): does not beat, significantly worse (boot z -7.25) | 0.1146 vs 0.0321 (-0.0825): does not beat, significantly worse (boot z -6.85) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4627 vs 0.4709 (-0.0083): does not beat, noise (boot z -1.25) | 0.4685 vs 0.4708 (-0.0024): does not beat, noise (boot z -0.37) | 0.4935 vs 0.4833 (+0.0101): beats, noise (boot z +1.50) |
| har | variance/crps | 71.93 vs 67.62 (-4.31, -6.37%): does not beat, significantly worse (DM z -14.66) | 87.04 vs 82.51 (-4.53, -5.50%): does not beat, significantly worse (DM z -11.58) | 101.01 vs 94.65 (-6.36, -6.72%): does not beat, significantly worse (DM z -11.40) |
| har | variance/nll | 6.2965 vs 6.1640 (-0.1325): does not beat, significantly worse (DM z -4.17) | 6.4786 vs 6.3525 (-0.1260): does not beat, significantly worse (DM z -3.52) | 6.6430 vs 6.4776 (-0.1654): does not beat, significantly worse (DM z -4.19) |
| har | variance/pit_ks | 0.1194 vs 0.0251 (-0.0943): does not beat, significantly worse (boot z -10.21) | 0.1110 vs 0.0237 (-0.0873): does not beat, significantly worse (boot z -8.35) | 0.1146 vs 0.0211 (-0.0935): does not beat, significantly worse (boot z -7.86) |
| har | variance/corr_var_err2_spearman | 0.4627 vs 0.4888 (-0.0261): does not beat, significantly worse (boot z -3.42) | 0.4685 vs 0.4863 (-0.0178): does not beat, significantly worse (boot z -2.49) | 0.4935 vs 0.4975 (-0.0040): does not beat, noise (boot z -0.59) |

## Backtest (costs included)

- n_trades: 966
- total_return: -0.0159
- sharpe_net: -1.9397
- sharpe_gross: -1.9397
- sortino: -2.6749
- max_drawdown: 0.0624
- hit_rate: 0.5776
- hit_rate_gross: 0.5776
- profit_factor: 0.9674
- avg_hold_bars: 5.5932
- exposure: 0.3638
- turnover: 1939.1689
- fees_paid: 0.0000
- traded_notional: 19391661.3218
- breakeven_cost_bps: -0.1638
- gross_edge_per_trade_bps: -0.1546
- costs_paid: 0.0000
- gross_pnl: -158.8145
- net_pnl: -158.8145

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 31.8083, indicator 90.5659 (clip 20).
Clipped steps over the run: main 3.0000, indicator 20.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8083 / 23.9061 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.4842 / 10.3831 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.8200 / 9.7193 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 2.6420 / 2.2820 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 3.6673 / 7.9611 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 8.9937 / 71.4393 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.3741 / 37.7895 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 14.6980 / 22.4288 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 14.8837 / 27.3493 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3888.0000 / 4053.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 16.7371 / 90.5659 | 0.0000 / 7.0000 | 0.0% / 16.3% | 0.0000 | 3857.0000 / 4040.0000 / 4196.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 14.7789 / 47.1993 | 0.0000 / 6.0000 | 0.0% / 14.0% | 0.0000 | 3963.0000 / 4135.0000 / 4258.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.925 (corr skip/tower=-0.028), h1=0.923 (corr skip/tower=-0.068), h2=0.900 (corr skip/tower=-0.212).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4709, long_above 0.4999, short_below 0.4862, median 0.4941. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.59% | -1.94 | +6.24% | 966 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.54% .. +5.60%) | -0.20% | -0.37 | | |

The random null enters at the strategy's rate (0.1022 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 33% of its seeds on net return, 41% on net Sharpe and 33% on gross return.
