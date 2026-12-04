# Evaluation report - dev split - run `20261204T085942Z-ff914f88-dirty-8071d872-default__f-4__s12-7fde53`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 4785 | 5175 | 5413 |
| n_eff of the scored moves (n scored // bars ahead) | 478 | 345 | 270 |
| true up-rate | 0.5087 | 0.5157 | 0.5199 |
| calls up (predicted up-rate) | 0.2324 | 0.2282 | 0.1956 |
| accuracy | 0.5072 | 0.4976 | 0.4818 |
| balanced accuracy | 0.5119 | 0.5062 | 0.4939 |
| precision (up) | 0.5342 | 0.5292 | 0.5042 |
| recall / sensitivity (up) | 0.2440 | 0.2342 | 0.1898 |
| specificity (down) | 0.7797 | 0.7781 | 0.7980 |
| F1 (up) | 0.3350 | 0.3247 | 0.2758 |
| MCC | 0.0281 | 0.0146 | -0.0154 |
| AUC | 0.5226 | 0.5104 | 0.4964 |
| AUC unmasked (every bar that moved, no deadband) | 0.5162 | 0.5024 | 0.4988 |
| Brier | 0.2499 | 0.2507 | 0.2515 |
| ECE (positive class) | 0.0199 | 0.0293 | 0.0391 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0087 | 0.0157 | 0.0199 |
| TP / FP / TN / FN | 594 / 518 / 1833 / 1840 | 625 / 556 / 1950 / 2044 | 534 / 525 / 2074 / 2280 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4522 | 0.3913 | 0.3141 |
| Gaussian readout of the raw heads: MCC | 0.0086 | -0.0066 | -0.0229 |
| Gaussian readout of the raw heads: AUC | 0.4938 | 0.4946 | 0.4944 |
| Gaussian readout of the raw heads: Brier | 0.2764 | 0.2851 | 0.2922 |
| Gaussian readout of the raw heads: ECE | 0.1163 | 0.1458 | 0.1657 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 202.13 | 245.99 | 282.80 |
| RMSE ($), raw heads | 217.36 | 272.15 | 319.09 |
| RMSE ($), zero prediction | 202.13 | 245.99 | 282.80 |
| MAE ($), served | 133.33 | 160.32 | 184.39 |
| MAE ($), raw heads | 148.96 | 183.11 | 215.08 |
| MAE ($), zero prediction | 133.33 | 160.32 | 184.39 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.1564 | -0.2240 | -0.2731 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.1532 | -0.1998 | -0.2268 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0482 | -0.0713 | -0.0632 |
| corr, Spearman, raw heads | -0.0078 | -0.0043 | -0.0094 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -7.63 | -31.51 | -51.58 |
| mean realised ($) | 5.09 | 7.68 | 10.35 |
| share predicted up, raw heads | 0.4447 | 0.3899 | 0.3223 |
| share realised up | 0.5117 | 0.5077 | 0.5126 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 101.78 | 121.11 | 140.42 |
| CRPSS vs constant variance | 0.0456 | 0.0525 | 0.0422 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0732 | 0.0651 | 0.0610 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0797 | 0.0767 | 0.0783 |
| NLL | 6.6337 | 6.8334 | 7.0051 |
| PIT KS | 0.0953 | 0.0821 | 0.0844 |
| var / err^2 Spearman | 0.2811 | 0.3182 | 0.2763 |
| coverage of the 90% interval | 0.9080 | 0.9116 | 0.9120 |
| width of the 90% interval ($) | 609.99 | 736.34 | 835.13 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0256 | [-0.0229, 0.0823] | NOISE |
| h1 | 0.0125 | [-0.0556, 0.0798] | NOISE |
| h2 | 0.0299 | [-0.0501, 0.1133] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6501 | n/a (beta = 0: served delta is 0) | 0.5828 |
| abs(d h1) <= abs(d h2) | 0.6714 | n/a (beta = 0: served delta is 0) | 0.5652 |
| full chain h0 <= h1 <= h2 | 0.4414 | n/a (beta = 0: served delta is 0) | 0.2937 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5629 | 0.6327 | 0.6751 | 0.4784 |
| expected if the two signs were independent | 0.5344 | 0.5676 | 0.6170 | 0.4292 |

- P(up) unanimity (all three horizons call the same side): 0.9244

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0281 vs 0.0451 (-0.0170): does not beat, noise (boot z -1.82) | 0.0146 vs 0.0149 (-0.0003): does not beat, noise (boot z -0.02) | -0.0154 vs -0.0162 (+0.0008): beats, noise (boot z +0.05) |
| logreg_lags | direction/auc | 0.5226 vs 0.5384 (-0.0157): does not beat, significantly worse (boot z -2.66) | 0.5104 vs 0.5229 (-0.0125): does not beat, significantly worse (boot z -1.98) | 0.4964 vs 0.5108 (-0.0143): does not beat, noise (boot z -1.87) |
| logreg_lags | direction/brier | 0.2499 vs 0.2525 (+0.0025): beats, noise (DM z +1.28) | 0.2507 vs 0.2557 (+0.0049): beats (DM z +2.19) | 0.2515 vs 0.2564 (+0.0049): beats (DM z +2.25) |
| logreg_lags | direction/ece_pos | 0.0199 vs 0.0509 (+0.0310): beats (boot z +3.25) | 0.0293 vs 0.0714 (+0.0421): beats (boot z +5.09) | 0.0391 vs 0.0812 (+0.0421): beats (boot z +5.32) |
| logreg_lags | direction/acc | 0.5072 vs 0.5137 (-0.0065): does not beat, noise (DM z -1.71) | 0.4976 vs 0.4966 (+0.0010): beats, noise (DM z +0.21) | 0.4818 vs 0.4816 (+0.0002): beats, noise (DM z +0.03) |
| logreg_lags | direction/bal_acc | 0.5119 vs 0.5186 (-0.0067): does not beat, noise (boot z -1.73) | 0.5062 vs 0.5060 (+0.0002): beats, noise (boot z +0.03) | 0.4939 vs 0.4935 (+0.0004): beats, noise (boot z +0.06) |
| contrarian | direction/mcc | 0.0281 vs 0.0570 (-0.0289): does not beat, noise (boot z -0.92) | 0.0146 vs 0.0590 (-0.0443): does not beat, noise (boot z -1.42) | -0.0154 vs 0.0493 (-0.0648): does not beat, noise (boot z -1.68) |
| contrarian | direction/auc | 0.5226 vs 0.5546 (-0.0320): does not beat, noise (boot z -1.66) | 0.5104 vs 0.5526 (-0.0422): does not beat, noise (boot z -1.80) | 0.4964 vs 0.5599 (-0.0635): does not beat, significantly worse (boot z -2.25) |
| contrarian | direction/brier | 0.2499 vs 0.2489 (-0.0010): does not beat, noise (DM z -0.82) | 0.2507 vs 0.2498 (-0.0009): does not beat, noise (DM z -0.75) | 0.2515 vs 0.2501 (-0.0014): does not beat, noise (DM z -1.26) |
| contrarian | direction/ece_pos | 0.0199 vs 0.0309 (+0.0110): beats, noise (boot z +1.60) | 0.0293 vs 0.0367 (+0.0074): beats, noise (boot z +1.03) | 0.0391 vs 0.0376 (-0.0015): does not beat, noise (boot z -0.12) |
| contrarian | direction/acc | 0.5072 vs 0.5187 (-0.0115): does not beat, noise (DM z -0.95) | 0.4976 vs 0.5127 (-0.0151): does not beat, noise (DM z -1.13) | 0.4818 vs 0.5029 (-0.0211): does not beat, noise (DM z -1.44) |
| contrarian | direction/bal_acc | 0.5119 vs 0.5236 (-0.0117): does not beat, noise (boot z -0.90) | 0.5062 vs 0.5227 (-0.0166): does not beat, noise (boot z -1.30) | 0.4939 vs 0.5172 (-0.0233): does not beat, noise (boot z -1.54) |
| class_prior | direction/mcc | 0.0281 vs 0.0000 (+0.0281): beats, noise (boot z +0.91) | 0.0146 vs 0.0000 (+0.0146): beats, noise (boot z +0.40) | -0.0154 vs 0.0000 (-0.0154): does not beat, noise (boot z -0.34) |
| class_prior | direction/auc | 0.5226 vs 0.5000 (+0.0226): beats, noise (boot z +1.17) | 0.5104 vs 0.5000 (+0.0104): beats, noise (boot z +0.45) | 0.4964 vs 0.5000 (-0.0036): does not beat, noise (boot z -0.13) |
| class_prior | direction/brier | 0.2499 vs 0.2508 (+0.0008): beats, noise (DM z +1.33) | 0.2507 vs 0.2510 (+0.0003): beats, noise (DM z +0.32) | 0.2515 vs 0.2509 (-0.0005): does not beat, noise (DM z -0.64) |
| class_prior | direction/ece_pos | 0.0199 vs 0.0289 (+0.0091): beats, noise (boot z +1.21) | 0.0293 vs 0.0351 (+0.0059): beats, noise (boot z +0.76) | 0.0391 vs 0.0364 (-0.0027): does not beat, noise (boot z -0.23) |
| class_prior | direction/acc | 0.5072 vs 0.4913 (+0.0159): beats, noise (DM z +1.02) | 0.4976 vs 0.4843 (+0.0133): beats, noise (DM z +0.72) | 0.4818 vs 0.4801 (+0.0017): beats, noise (DM z +0.09) |
| class_prior | direction/bal_acc | 0.5119 vs 0.5000 (+0.0119): beats, noise (boot z +0.94) | 0.5062 vs 0.5000 (+0.0062): beats, noise (boot z +0.41) | 0.4939 vs 0.5000 (-0.0061): does not beat, noise (boot z -0.35) |
| zero_delta | delta/rmse | 202.13 vs 202.13 (+0.00, +0.00%): does not beat | 245.99 vs 245.99 (+0.00, +0.00%): does not beat | 282.80 vs 282.80 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 133.33 vs 133.33 (+0.00, +0.00%): does not beat | 160.32 vs 160.32 (+0.00, +0.00%): does not beat | 184.39 vs 184.39 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 202.13 vs 202.25 (+0.12, +0.06%): beats, noise (DM z +1.01) | 245.99 vs 246.21 (+0.23, +0.09%): beats, noise (DM z +1.02) | 282.80 vs 283.15 (+0.36, +0.13%): beats, noise (DM z +1.03) |
| mean_delta | delta/mae | 133.33 vs 133.46 (+0.13, +0.10%): beats, noise (DM z +1.31) | 160.32 vs 160.48 (+0.17, +0.10%): beats, noise (DM z +0.93) | 184.39 vs 184.70 (+0.32, +0.17%): beats, noise (DM z +1.18) |
| const_var | variance/crps | 101.78 vs 106.64 (+4.86, +4.56%): beats (DM z +12.63) | 121.11 vs 127.82 (+6.71, +5.25%): beats (DM z +11.40) | 140.42 vs 146.60 (+6.18, +4.22%): beats (DM z +8.59) |
| const_var | variance/nll | 6.6337 vs 6.7571 (+0.1234): beats (DM z +6.59) | 6.8334 vs 6.9471 (+0.1137): beats (DM z +5.86) | 7.0051 vs 7.0834 (+0.0784): beats (DM z +3.13) |
| const_var | variance/pit_ks | 0.0953 vs 0.1282 (+0.0329): beats (boot z +7.51) | 0.0821 vs 0.1305 (+0.0483): beats (boot z +8.25) | 0.0844 vs 0.1283 (+0.0439): beats (boot z +5.56) |
| const_var | variance/corr_var_err2_spearman | 0.2811 vs 0.0000 (+0.2811): beats (boot z +7.88) | 0.3182 vs 0.0000 (+0.3182): beats (boot z +9.25) | 0.2763 vs 0.0000 (+0.2763): beats (boot z +7.72) |
| rv_gauss | variance/crps | 101.78 vs 98.14 (-3.64, -3.71%): does not beat, significantly worse (DM z -6.31) | 121.11 vs 118.02 (-3.09, -2.62%): does not beat, significantly worse (DM z -4.16) | 140.42 vs 135.12 (-5.30, -3.92%): does not beat, significantly worse (DM z -5.06) |
| rv_gauss | variance/nll | 6.6337 vs 6.6354 (+0.0017): beats, noise (DM z +0.02) | 6.8334 vs 6.8161 (-0.0173): does not beat, noise (DM z -0.23) | 7.0051 vs 6.9312 (-0.0739): does not beat, noise (DM z -0.86) |
| rv_gauss | variance/pit_ks | 0.0953 vs 0.0264 (-0.0689): does not beat, significantly worse (boot z -5.72) | 0.0821 vs 0.0261 (-0.0560): does not beat, significantly worse (boot z -4.63) | 0.0844 vs 0.0264 (-0.0580): does not beat, significantly worse (boot z -4.38) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2811 vs 0.4043 (-0.1232): does not beat, significantly worse (boot z -6.71) | 0.3182 vs 0.4024 (-0.0842): does not beat, significantly worse (boot z -5.17) | 0.2763 vs 0.4011 (-0.1248): does not beat, significantly worse (boot z -5.76) |
| har | variance/crps | 101.78 vs 98.83 (-2.94, -2.98%): does not beat, significantly worse (DM z -6.14) | 121.11 vs 119.50 (-1.61, -1.35%): does not beat, significantly worse (DM z -3.05) | 140.42 vs 137.65 (-2.76, -2.01%): does not beat, significantly worse (DM z -3.41) |
| har | variance/nll | 6.6337 vs 6.6490 (+0.0153): beats, noise (DM z +0.33) | 6.8334 vs 6.8680 (+0.0346): beats, noise (DM z +0.84) | 7.0051 vs 7.0019 (-0.0031): does not beat, noise (DM z -0.06) |
| har | variance/pit_ks | 0.0953 vs 0.0264 (-0.0689): does not beat, significantly worse (boot z -8.08) | 0.0821 vs 0.0326 (-0.0495): does not beat, significantly worse (boot z -6.65) | 0.0844 vs 0.0372 (-0.0472): does not beat, significantly worse (boot z -5.91) |
| har | variance/corr_var_err2_spearman | 0.2811 vs 0.3314 (-0.0503): does not beat, significantly worse (boot z -2.17) | 0.3182 vs 0.2814 (+0.0368): beats, noise (boot z +1.47) | 0.2763 vs 0.2629 (+0.0134): beats, noise (boot z +0.39) |

## Backtest (costs included)

- n_trades: 279
- total_return: 0.0088
- sharpe_net: 2.1233
- sharpe_gross: 2.1233
- sortino: 2.9746
- max_drawdown: 0.0496
- hit_rate: 0.5125
- hit_rate_gross: 0.5125
- profit_factor: 1.0421
- avg_hold_bars: 13.3262
- exposure: 0.5140
- turnover: 555.9141
- fees_paid: 0.0000
- traded_notional: 5559705.9772
- breakeven_cost_bps: 0.3179
- gross_edge_per_trade_bps: 0.3416
- costs_paid: 0.0000
- gross_pnl: 88.3680
- net_pnl: 88.3680

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 488.7337, indicator 881.0194 (clip 20).
Clipped steps over the run: main 14.0000, indicator 19.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 90.1496 / 37.6723 | 1.0000 / 1.0000 | 2.9% / 2.9% | 0.0000 | 787.0000 / 826.0000 / 836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.4767 / 8.1970 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 795.0000 / 848.0000 / 862.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.1004 / 10.6522 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1004.0000 / 1033.0000 / 1052.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 488.7337 / 881.0194 | 1.0000 / 1.0000 | 2.9% / 2.9% | 0.0000 | 789.0000 / 822.0000 / 839.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 25.0483 / 78.6216 | 2.0000 / 2.0000 | 5.9% / 5.9% | 0.0000 | 776.0000 / 820.0000 / 859.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.0349 / 46.6507 | 2.0000 / 3.0000 | 5.9% / 8.8% | 0.0000 | 772.0000 / 807.0000 / 845.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 24.4830 / 79.7341 | 3.0000 / 3.0000 | 8.8% / 8.8% | 0.0000 | 795.0000 / 833.0000 / 858.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 41.3901 / 39.3899 | 2.0000 / 6.0000 | 5.9% / 17.6% | 0.0000 | 1021.0000 / 1058.0000 / 1069.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 42.5821 / 108.3001 | 3.0000 / 3.0000 | 8.8% / 8.8% | 0.0000 | 778.0000 / 823.0000 / 856.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 9 | gap_growth | soft | 1.9146 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.004 (corr skip/tower=-0.161), h1=0.959 (corr skip/tower=-0.043), h2=0.917 (corr skip/tower=0.078).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 2, 5 usable folds); this report scores the fold's out-of-sample block: 7236 sequences, 2025-10-21T04:46:00+00:00 .. 2025-10-26T05:21:00+00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6789, long_above 0.5013, short_below 0.4700, median 0.4829. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.88% | +2.12 | +4.96% | 279 |
| buy and hold | +3.28% | +5.64 | +6.29% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.37% .. +6.09%) | -0.01% | -0.04 | | |

The random null enters at the strategy's rate (0.0793 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 58% of its seeds on net return, 56% on net Sharpe and 58% on gross return.
