# Evaluation report - dev split - run `20261223T122428Z-670a0c9c-dirty-6bd8d84a-b236__f-2__s12-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11008 | 11709 | 12159 |
| n_eff of the scored moves (n scored // bars ahead) | 1100 | 780 | 607 |
| true up-rate | 0.5074 | 0.5026 | 0.5078 |
| calls up (predicted up-rate) | 0.5279 | 0.5778 | 0.5746 |
| accuracy | 0.5151 | 0.5196 | 0.5167 |
| balanced accuracy | 0.5147 | 0.5192 | 0.5155 |
| precision (up) | 0.5213 | 0.5192 | 0.5213 |
| recall / sensitivity (up) | 0.5423 | 0.5969 | 0.5899 |
| specificity (down) | 0.4870 | 0.4414 | 0.4411 |
| F1 (up) | 0.5316 | 0.5554 | 0.5535 |
| MCC | 0.0294 | 0.0389 | 0.0313 |
| AUC | 0.5130 | 0.5137 | 0.5208 |
| AUC unmasked (every bar that moved, no deadband) | 0.5135 | 0.5150 | 0.5195 |
| Brier | 0.2502 | 0.2504 | 0.2496 |
| ECE (positive class) | 0.0035 | 0.0066 | 0.0011 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0026 | 0.0078 |
| TP / FP / TN / FN | 3029 / 2782 / 2641 / 2556 | 3513 / 3253 / 2571 / 2372 | 3642 / 3345 / 2640 / 2532 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4265 | 0.5602 | 0.6362 |
| Gaussian readout of the raw heads: MCC | -0.0066 | 0.0167 | 0.0212 |
| Gaussian readout of the raw heads: AUC | 0.5050 | 0.5120 | 0.5075 |
| Gaussian readout of the raw heads: Brier | 0.2550 | 0.2551 | 0.2571 |
| Gaussian readout of the raw heads: ECE | 0.0647 | 0.0537 | 0.0625 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 151.66 | 188.38 | 218.04 |
| RMSE ($), raw heads | 153.64 | 190.24 | 221.98 |
| RMSE ($), zero prediction | 151.66 | 188.38 | 218.04 |
| MAE ($), served | 105.77 | 130.67 | 151.41 |
| MAE ($), raw heads | 107.17 | 131.82 | 153.91 |
| MAE ($), zero prediction | 105.77 | 130.67 | 151.41 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0263 | -0.0199 | -0.0364 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0258 | -0.0204 | -0.0379 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0181 | -0.0144 | -0.0333 |
| corr, Spearman, raw heads | 0.0038 | 0.0197 | 0.0108 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -1.16 | 1.79 | 7.06 |
| mean realised ($) | 4.24 | 6.30 | 8.38 |
| share predicted up, raw heads | 0.4068 | 0.5462 | 0.6297 |
| share realised up | 0.4991 | 0.5002 | 0.5021 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 76.47 | 95.03 | 109.75 |
| CRPSS vs constant variance | 0.0331 | 0.0283 | 0.0300 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0384 | 0.0390 | 0.0384 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0335 | 0.0345 | 0.0340 |
| NLL | 6.2884 | 6.5650 | 6.6948 |
| PIT KS | 0.0152 | 0.0268 | 0.0215 |
| var / err^2 Spearman | 0.3783 | 0.3737 | 0.3846 |
| coverage of the 90% interval | 0.9013 | 0.9012 | 0.9043 |
| width of the 90% interval ($) | 468.71 | 569.11 | 655.97 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0086 | [-0.0393, 0.0205] | NOISE |
| h1 | -0.0236 | [-0.0578, 0.0096] | NOISE |
| h2 | 0.0135 | [-0.0244, 0.0510] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5959 | n/a (beta = 0: served delta is 0) | 0.6178 |
| abs(d h1) <= abs(d h2) | 0.7439 | n/a (beta = 0: served delta is 0) | 0.6006 |
| full chain h0 <= h1 <= h2 | 0.4275 | n/a (beta = 0: served delta is 0) | 0.3386 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7188 | 0.7026 | 0.7263 | 0.4996 |
| expected if the two signs were independent | 0.4998 | 0.5064 | 0.5131 | 0.2883 |

- P(up) unanimity (all three horizons call the same side): 0.7960

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0294 vs 0.0100 (+0.0194): beats, noise (boot z +1.54) | 0.0389 vs 0.0106 (+0.0283): beats (boot z +2.73) | 0.0313 vs 0.0248 (+0.0065): beats, noise (boot z +0.43) |
| logreg_lags | direction/auc | 0.5130 vs 0.5057 (+0.0074): beats, noise (boot z +1.28) | 0.5137 vs 0.5108 (+0.0029): beats, noise (boot z +0.81) | 0.5208 vs 0.5227 (-0.0019): does not beat, noise (boot z -0.23) |
| logreg_lags | direction/brier | 0.2502 vs 0.2510 (+0.0009): beats (DM z +2.54) | 0.2504 vs 0.2507 (+0.0003): beats, noise (DM z +0.82) | 0.2496 vs 0.2497 (+0.0001): beats, noise (DM z +0.21) |
| logreg_lags | direction/ece_pos | 0.0035 vs 0.0192 (+0.0157): beats (boot z +2.20) | 0.0066 vs 0.0195 (+0.0129): beats, noise (boot z +1.45) | 0.0011 vs 0.0092 (+0.0081): beats, noise (boot z +1.17) |
| logreg_lags | direction/acc | 0.5151 vs 0.5048 (+0.0103): beats, noise (DM z +1.70) | 0.5196 vs 0.5051 (+0.0145): beats (DM z +2.34) | 0.5167 vs 0.5116 (+0.0050): beats, noise (DM z +0.59) |
| logreg_lags | direction/bal_acc | 0.5147 vs 0.5050 (+0.0097): beats, noise (boot z +1.54) | 0.5192 vs 0.5053 (+0.0139): beats (boot z +2.72) | 0.5155 vs 0.5124 (+0.0031): beats, noise (boot z +0.42) |
| contrarian | direction/mcc | 0.0294 vs -0.0003 (+0.0297): beats, noise (boot z +1.66) | 0.0389 vs -0.0021 (+0.0409): beats (boot z +2.29) | 0.0313 vs 0.0102 (+0.0211): beats, noise (boot z +0.76) |
| contrarian | direction/auc | 0.5130 vs 0.4979 (+0.0152): beats, noise (boot z +1.68) | 0.5137 vs 0.4994 (+0.0143): beats, noise (boot z +1.51) | 0.5208 vs 0.5105 (+0.0104): beats, noise (boot z +0.69) |
| contrarian | direction/brier | 0.2502 vs 0.2512 (+0.0010): beats (DM z +2.49) | 0.2504 vs 0.2509 (+0.0005): beats, noise (DM z +0.96) | 0.2496 vs 0.2502 (+0.0006): beats, noise (DM z +0.92) |
| contrarian | direction/ece_pos | 0.0035 vs 0.0206 (+0.0170): beats (boot z +2.04) | 0.0066 vs 0.0220 (+0.0154): beats, noise (boot z +1.64) | 0.0011 vs 0.0108 (+0.0097): beats, noise (boot z +1.08) |
| contrarian | direction/acc | 0.5151 vs 0.5004 (+0.0147): beats, noise (DM z +1.61) | 0.5196 vs 0.4991 (+0.0205): beats (DM z +2.26) | 0.5167 vs 0.5058 (+0.0109): beats, noise (DM z +0.74) |
| contrarian | direction/bal_acc | 0.5147 vs 0.4999 (+0.0148): beats, noise (boot z +1.66) | 0.5192 vs 0.4990 (+0.0202): beats (boot z +2.28) | 0.5155 vs 0.5051 (+0.0104): beats, noise (boot z +0.75) |
| class_prior | direction/mcc | 0.0294 vs 0.0000 (+0.0294): beats, noise (boot z +1.39) | 0.0389 vs 0.0000 (+0.0389): beats, noise (boot z +1.68) | 0.0313 vs 0.0000 (+0.0313): beats, noise (boot z +1.14) |
| class_prior | direction/auc | 0.5130 vs 0.5000 (+0.0130): beats, noise (boot z +1.00) | 0.5137 vs 0.5000 (+0.0137): beats, noise (boot z +0.96) | 0.5208 vs 0.5000 (+0.0208): beats, noise (boot z +1.20) |
| class_prior | direction/brier | 0.2502 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.37) | 0.2504 vs 0.2500 (-0.0004): does not beat, noise (DM z -0.55) | 0.2496 vs 0.2500 (+0.0003): beats, noise (DM z +0.51) |
| class_prior | direction/ece_pos | 0.0035 vs 0.0054 (+0.0019): beats, noise (boot z +0.30) | 0.0066 vs 0.0009 (-0.0057): does not beat, noise (boot z -0.83) | 0.0011 vs 0.0055 (+0.0044): beats, noise (boot z +0.56) |
| class_prior | direction/acc | 0.5151 vs 0.5074 (+0.0077): beats, noise (DM z +0.49) | 0.5196 vs 0.5026 (+0.0170): beats, noise (DM z +1.04) | 0.5167 vs 0.5078 (+0.0089): beats, noise (DM z +0.47) |
| class_prior | direction/bal_acc | 0.5147 vs 0.5000 (+0.0147): beats, noise (boot z +1.39) | 0.5192 vs 0.5000 (+0.0192): beats, noise (boot z +1.68) | 0.5155 vs 0.5000 (+0.0155): beats, noise (boot z +1.14) |
| zero_delta | delta/rmse | 151.66 vs 151.66 (+0.00, +0.00%): does not beat | 188.38 vs 188.38 (+0.00, +0.00%): does not beat | 218.04 vs 218.04 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 105.77 vs 105.77 (+0.00, +0.00%): does not beat | 130.67 vs 130.67 (+0.00, +0.00%): does not beat | 151.41 vs 151.41 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 151.66 vs 151.67 (+0.01, +0.01%): beats, noise (DM z +1.20) | 188.38 vs 188.40 (+0.02, +0.01%): beats, noise (DM z +1.18) | 218.04 vs 218.07 (+0.03, +0.01%): beats, noise (DM z +1.17) |
| mean_delta | delta/mae | 105.77 vs 105.77 (+0.00, +0.00%): beats, noise (DM z +0.29) | 130.67 vs 130.67 (+0.00, +0.00%): beats, noise (DM z +0.34) | 151.41 vs 151.42 (+0.01, +0.00%): beats, noise (DM z +0.36) |
| const_var | variance/crps | 76.47 vs 79.08 (+2.62, +3.31%): beats (DM z +11.93) | 95.03 vs 97.79 (+2.77, +2.83%): beats (DM z +9.75) | 109.75 vs 113.14 (+3.39, +3.00%): beats (DM z +8.79) |
| const_var | variance/nll | 6.2884 vs 6.4951 (+0.2067): beats (DM z +8.00) | 6.5650 vs 6.7240 (+0.1589): beats (DM z +5.76) | 6.6948 vs 6.8753 (+0.1805): beats (DM z +5.23) |
| const_var | variance/pit_ks | 0.0152 vs 0.0291 (+0.0138): beats (boot z +2.16) | 0.0268 vs 0.0318 (+0.0050): beats, noise (boot z +0.66) | 0.0215 vs 0.0321 (+0.0106): beats, noise (boot z +1.45) |
| const_var | variance/corr_var_err2_spearman | 0.3783 vs 0.0000 (+0.3783): beats (boot z +17.66) | 0.3737 vs 0.0000 (+0.3737): beats (boot z +15.04) | 0.3846 vs 0.0000 (+0.3846): beats (boot z +14.27) |
| rv_gauss | variance/crps | 76.47 vs 76.43 (-0.04, -0.05%): does not beat, noise (DM z -0.20) | 95.03 vs 94.42 (-0.61, -0.64%): does not beat, noise (DM z -1.90) | 109.75 vs 109.30 (-0.45, -0.41%): does not beat, noise (DM z -1.14) |
| rv_gauss | variance/nll | 6.2884 vs 6.2954 (+0.0070): beats, noise (DM z +0.53) | 6.5650 vs 6.5094 (-0.0556): does not beat, significantly worse (DM z -2.12) | 6.6948 vs 6.6681 (-0.0266): does not beat, noise (DM z -1.20) |
| rv_gauss | variance/pit_ks | 0.0152 vs 0.0172 (+0.0020): beats, noise (boot z +0.72) | 0.0268 vs 0.0193 (-0.0075): does not beat, noise (boot z -1.68) | 0.0215 vs 0.0186 (-0.0029): does not beat, noise (boot z -0.75) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3783 vs 0.3790 (-0.0006): does not beat, noise (boot z -0.11) | 0.3737 vs 0.3830 (-0.0094): does not beat, noise (boot z -1.39) | 0.3846 vs 0.3890 (-0.0045): does not beat, noise (boot z -0.67) |
| har | variance/crps | 76.47 vs 76.05 (-0.42, -0.55%): does not beat, significantly worse (DM z -2.94) | 95.03 vs 93.98 (-1.05, -1.11%): does not beat, significantly worse (DM z -3.86) | 109.75 vs 108.80 (-0.96, -0.88%): does not beat, significantly worse (DM z -3.32) |
| har | variance/nll | 6.2884 vs 6.2687 (-0.0197): does not beat, significantly worse (DM z -2.09) | 6.5650 vs 6.4850 (-0.0800): does not beat, significantly worse (DM z -3.33) | 6.6948 vs 6.6435 (-0.0513): does not beat, significantly worse (DM z -2.77) |
| har | variance/pit_ks | 0.0152 vs 0.0139 (-0.0013): does not beat, noise (boot z -0.57) | 0.0268 vs 0.0152 (-0.0116): does not beat, significantly worse (boot z -2.89) | 0.0215 vs 0.0193 (-0.0022): does not beat, noise (boot z -0.63) |
| har | variance/corr_var_err2_spearman | 0.3783 vs 0.3902 (-0.0119): does not beat, noise (boot z -1.75) | 0.3737 vs 0.3950 (-0.0214): does not beat, significantly worse (boot z -2.42) | 0.3846 vs 0.4013 (-0.0168): does not beat, noise (boot z -1.92) |

## Backtest (costs included)

- n_trades: 723
- total_return: 0.0111
- sharpe_net: 1.1600
- sharpe_gross: 1.1600
- sortino: 1.6382
- max_drawdown: 0.0671
- hit_rate: 0.5920
- hit_rate_gross: 0.5920
- profit_factor: 1.0163
- avg_hold_bars: 9.6501
- exposure: 0.4698
- turnover: 1432.0342
- fees_paid: 0.0000
- traded_notional: 14320706.8117
- breakeven_cost_bps: 0.1553
- gross_edge_per_trade_bps: 0.1845
- costs_paid: 0.0000
- gross_pnl: 111.1923
- net_pnl: 111.1923

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 327.3163, indicator 525.9042 (clip 20).
Clipped steps over the run: main 15.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 110.8070 / 100.4873 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3642.0000 / 3908.0000 / 4056.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.5426 / 1.9384 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3662.0000 / 3868.0000 / 4065.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.2237 / 4.9200 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3667.0000 / 3868.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 51.0085 / 113.8387 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 4387.0000 / 4679.0000 / 4830.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.2308 / 18.7872 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3638.0000 / 3845.0000 / 4040.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 28.5743 / 90.7882 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3665.0000 / 3892.0000 / 4078.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 327.3163 / 525.9042 | 8.0000 / 4.0000 | 18.6% / 9.3% | 0.0000 | 3774.0000 / 4057.0000 / 4203.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 78.6732 / 81.7142 | 4.0000 / 3.0000 | 9.3% / 7.0% | 0.0000 | 3639.0000 / 3908.0000 / 4043.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.675 (corr skip/tower=0.369), h1=0.793 (corr skip/tower=0.534), h2=0.449 (corr skip/tower=0.504).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2024-10-28T21:56:00 .. 2024-11-08T05:26:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.47, long_above 0.5238, short_below 0.4800, median 0.4944. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.11% | +1.16 | +6.71% | 723 |
| buy and hold | +9.01% | +6.36 | +9.20% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.89% .. +9.17%) | +0.98% | +1.03 | | |

The random null enters at the strategy's rate (0.0918 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 52% of its seeds on net return, 51% on net Sharpe and 52% on gross return.
