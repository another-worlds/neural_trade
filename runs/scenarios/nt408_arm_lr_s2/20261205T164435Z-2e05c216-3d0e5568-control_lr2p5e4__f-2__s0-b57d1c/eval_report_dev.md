# Evaluation report - dev split - run `20261205T164435Z-2e05c216-3d0e5568-control_lr2p5e4__f-2__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4667 | 0.4439 | 0.4257 |
| accuracy | 0.5177 | 0.5070 | 0.4988 |
| balanced accuracy | 0.5182 | 0.5087 | 0.5011 |
| precision (up) | 0.5278 | 0.5250 | 0.5164 |
| recall / sensitivity (up) | 0.4847 | 0.4523 | 0.4268 |
| specificity (down) | 0.5518 | 0.5651 | 0.5754 |
| F1 (up) | 0.5053 | 0.4860 | 0.4674 |
| MCC | 0.0366 | 0.0175 | 0.0022 |
| AUC | 0.5234 | 0.5103 | 0.5073 |
| AUC unmasked (every bar that moved, no deadband) | 0.5167 | 0.5006 | 0.5001 |
| Brier | 0.2500 | 0.2511 | 0.2505 |
| ECE (positive class) | 0.0145 | 0.0225 | 0.0220 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 2200 / 1968 / 2423 / 2339 | 2287 / 2069 / 2688 / 2769 | 2262 / 2118 / 2870 / 3038 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4533 | 0.4578 | 0.4011 |
| Gaussian readout of the raw heads: MCC | -0.0191 | -0.0096 | 0.0170 |
| Gaussian readout of the raw heads: AUC | 0.4907 | 0.4953 | 0.5087 |
| Gaussian readout of the raw heads: Brier | 0.2585 | 0.2652 | 0.2633 |
| Gaussian readout of the raw heads: ECE | 0.0783 | 0.1041 | 0.0957 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.21 | 156.48 | 181.57 |
| RMSE ($), raw heads | 129.43 | 159.49 | 184.24 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.60 | 114.19 |
| MAE ($), raw heads | 82.61 | 100.98 | 116.52 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0191 | -0.0388 | -0.0296 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0189 | -0.0353 | -0.0221 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0208 | -0.0060 | 0.0200 |
| corr, Spearman, raw heads | -0.0145 | -0.0007 | 0.0222 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -0.39 | -4.09 | -7.98 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.4988 | 0.4893 | 0.4253 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.76 | 73.47 | 85.84 |
| CRPSS vs constant variance | 0.0271 | 0.0274 | 0.0202 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0430 | 0.0395 | 0.0384 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0381 | 0.0340 | 0.0311 |
| NLL | 6.1886 | 6.4042 | 6.6683 |
| PIT KS | 0.0291 | 0.0307 | 0.0409 |
| var / err^2 Spearman | 0.3758 | 0.3759 | 0.3815 |
| coverage of the 90% interval | 0.8970 | 0.8995 | 0.8968 |
| width of the 90% interval ($) | 358.84 | 439.25 | 508.52 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0087 | [-0.0287, 0.0492] | NOISE |
| h1 | 0.0056 | [-0.0351, 0.0520] | NOISE |
| h2 | 0.0078 | [-0.0312, 0.0484] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7905 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.6462 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.4804 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6007 | 0.6137 | 0.6577 | 0.4316 |
| expected if the two signs were independent | 0.4999 | 0.4998 | 0.5020 | 0.3141 |

- P(up) unanimity (all three horizons call the same side): 0.8110

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0366 vs 0.0716 (-0.0350): does not beat, significantly worse (boot z -2.23) | 0.0175 vs 0.0301 (-0.0126): does not beat, noise (boot z -0.84) | 0.0022 vs 0.0353 (-0.0331): does not beat, noise (boot z -1.75) |
| logreg_lags | direction/auc | 0.5234 vs 0.5394 (-0.0160): does not beat, significantly worse (boot z -2.23) | 0.5103 vs 0.5258 (-0.0155): does not beat, noise (boot z -1.81) | 0.5073 vs 0.5259 (-0.0186): does not beat, noise (boot z -1.62) |
| logreg_lags | direction/brier | 0.2500 vs 0.2496 (-0.0004): does not beat, noise (DM z -1.25) | 0.2511 vs 0.2506 (-0.0005): does not beat, noise (DM z -1.22) | 0.2505 vs 0.2503 (-0.0002): does not beat, noise (DM z -0.42) |
| logreg_lags | direction/ece_pos | 0.0145 vs 0.0195 (+0.0049): beats, noise (boot z +0.59) | 0.0225 vs 0.0182 (-0.0043): does not beat, noise (boot z -0.81) | 0.0220 vs 0.0182 (-0.0037): does not beat, noise (boot z -0.45) |
| logreg_lags | direction/acc | 0.5177 vs 0.5352 (-0.0175): does not beat, significantly worse (DM z -2.36) | 0.5070 vs 0.5161 (-0.0091): does not beat, noise (DM z -1.20) | 0.4988 vs 0.5183 (-0.0194): does not beat, significantly worse (DM z -2.03) |
| logreg_lags | direction/bal_acc | 0.5182 vs 0.5357 (-0.0175): does not beat, significantly worse (boot z -2.23) | 0.5087 vs 0.5150 (-0.0063): does not beat, noise (boot z -0.85) | 0.5011 vs 0.5176 (-0.0165): does not beat, noise (boot z -1.76) |
| contrarian | direction/mcc | 0.0366 vs 0.0670 (-0.0305): does not beat, noise (boot z -1.32) | 0.0175 vs 0.0384 (-0.0209): does not beat, noise (boot z -0.80) | 0.0022 vs 0.0385 (-0.0364): does not beat, noise (boot z -1.27) |
| contrarian | direction/auc | 0.5234 vs 0.5329 (-0.0094): does not beat, noise (boot z -0.74) | 0.5103 vs 0.5211 (-0.0109): does not beat, noise (boot z -0.70) | 0.5073 vs 0.5267 (-0.0193): does not beat, noise (boot z -1.15) |
| contrarian | direction/brier | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -1.02) | 0.2511 vs 0.2500 (-0.0011): does not beat, noise (DM z -1.60) | 0.2505 vs 0.2497 (-0.0008): does not beat, noise (DM z -1.28) |
| contrarian | direction/ece_pos | 0.0145 vs 0.0171 (+0.0026): beats, noise (boot z +0.29) | 0.0225 vs 0.0158 (-0.0067): does not beat, noise (boot z -0.79) | 0.0220 vs 0.0170 (-0.0049): does not beat, noise (boot z -0.55) |
| contrarian | direction/acc | 0.5177 vs 0.5324 (-0.0147): does not beat, noise (DM z -1.28) | 0.5070 vs 0.5197 (-0.0127): does not beat, noise (DM z -1.03) | 0.4988 vs 0.5191 (-0.0202): does not beat, noise (DM z -1.45) |
| contrarian | direction/bal_acc | 0.5182 vs 0.5333 (-0.0151): does not beat, noise (boot z -1.31) | 0.5087 vs 0.5192 (-0.0105): does not beat, noise (boot z -0.81) | 0.5011 vs 0.5193 (-0.0182): does not beat, noise (boot z -1.28) |
| class_prior | direction/mcc | 0.0366 vs 0.0000 (+0.0366): beats, noise (boot z +1.49) | 0.0175 vs 0.0000 (+0.0175): beats, noise (boot z +0.63) | 0.0022 vs 0.0000 (+0.0022): beats, noise (boot z +0.07) |
| class_prior | direction/auc | 0.5234 vs 0.5000 (+0.0234): beats, noise (boot z +1.47) | 0.5103 vs 0.5000 (+0.0103): beats, noise (boot z +0.54) | 0.5073 vs 0.5000 (+0.0073): beats, noise (boot z +0.36) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.02) | 0.2511 vs 0.2500 (-0.0011): does not beat, noise (DM z -1.07) | 0.2505 vs 0.2500 (-0.0005): does not beat, noise (DM z -0.68) |
| class_prior | direction/ece_pos | 0.0145 vs 0.0100 (-0.0045): does not beat, noise (boot z -0.82) | 0.0225 vs 0.0146 (-0.0079): does not beat, noise (boot z -1.20) | 0.0220 vs 0.0152 (-0.0068): does not beat, noise (boot z -0.85) |
| class_prior | direction/acc | 0.5177 vs 0.4917 (+0.0260): beats, noise (DM z +1.53) | 0.5070 vs 0.5152 (-0.0083): does not beat, noise (DM z -0.38) | 0.4988 vs 0.4848 (+0.0140): beats, noise (DM z +0.69) |
| class_prior | direction/bal_acc | 0.5182 vs 0.5000 (+0.0182): beats, noise (boot z +1.49) | 0.5087 vs 0.5000 (+0.0087): beats, noise (boot z +0.63) | 0.5011 vs 0.5000 (+0.0011): beats, noise (boot z +0.07) |
| zero_delta | delta/rmse | 128.21 vs 128.21 (+0.00, +0.00%): does not beat | 156.48 vs 156.48 (+0.00, +0.00%): does not beat | 181.57 vs 181.57 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 81.64 vs 81.64 (+0.00, +0.00%): does not beat | 98.60 vs 98.60 (+0.00, +0.00%): does not beat | 114.19 vs 114.19 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 128.21 vs 128.19 (-0.02, -0.02%): does not beat, noise (DM z -1.83) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.84) | 181.57 vs 181.51 (-0.07, -0.04%): does not beat, noise (DM z -1.84) |
| mean_delta | delta/mae | 81.64 vs 81.63 (-0.01, -0.01%): does not beat, noise (DM z -0.49) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 114.19 vs 114.18 (-0.01, -0.00%): does not beat, noise (DM z -0.19) |
| const_var | variance/crps | 60.76 vs 62.45 (+1.69, +2.71%): beats (DM z +11.00) | 73.47 vs 75.54 (+2.07, +2.74%): beats (DM z +9.50) | 85.84 vs 87.60 (+1.77, +2.02%): beats (DM z +8.38) |
| const_var | variance/nll | 6.1886 vs 6.4307 (+0.2421): beats (DM z +4.49) | 6.4042 vs 6.6279 (+0.2237): beats (DM z +4.36) | 6.6683 vs 6.7843 (+0.1160): beats (DM z +3.39) |
| const_var | variance/pit_ks | 0.0291 vs 0.0348 (+0.0058): beats, noise (boot z +0.81) | 0.0307 vs 0.0428 (+0.0121): beats, noise (boot z +1.41) | 0.0409 vs 0.0450 (+0.0041): beats, noise (boot z +0.43) |
| const_var | variance/corr_var_err2_spearman | 0.3758 vs 0.0000 (+0.3758): beats (boot z +12.94) | 0.3759 vs 0.0000 (+0.3759): beats (boot z +12.21) | 0.3815 vs 0.0000 (+0.3815): beats (boot z +11.84) |
| rv_gauss | variance/crps | 60.76 vs 60.07 (-0.69, -1.15%): does not beat, significantly worse (DM z -3.04) | 73.47 vs 72.97 (-0.50, -0.68%): does not beat, noise (DM z -1.66) | 85.84 vs 84.88 (-0.96, -1.13%): does not beat, significantly worse (DM z -2.23) |
| rv_gauss | variance/nll | 6.1886 vs 6.1424 (-0.0462): does not beat, noise (DM z -1.47) | 6.4042 vs 6.4108 (+0.0066): beats, noise (DM z +0.16) | 6.6683 vs 6.6172 (-0.0511): does not beat, noise (DM z -1.08) |
| rv_gauss | variance/pit_ks | 0.0291 vs 0.0244 (-0.0047): does not beat, noise (boot z -1.21) | 0.0307 vs 0.0235 (-0.0072): does not beat, noise (boot z -1.55) | 0.0409 vs 0.0245 (-0.0164): does not beat, significantly worse (boot z -2.63) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3758 vs 0.4047 (-0.0289): does not beat, significantly worse (boot z -3.10) | 0.3759 vs 0.3970 (-0.0210): does not beat, significantly worse (boot z -2.06) | 0.3815 vs 0.3902 (-0.0087): does not beat, noise (boot z -0.74) |
| har | variance/crps | 60.76 vs 59.77 (-0.99, -1.66%): does not beat, significantly worse (DM z -5.38) | 73.47 vs 72.56 (-0.91, -1.26%): does not beat, significantly worse (DM z -3.80) | 85.84 vs 84.24 (-1.60, -1.90%): does not beat, significantly worse (DM z -4.42) |
| har | variance/nll | 6.1886 vs 6.0691 (-0.1195): does not beat, significantly worse (DM z -3.71) | 6.4042 vs 6.2998 (-0.1044): does not beat, significantly worse (DM z -2.35) | 6.6683 vs 6.4803 (-0.1880): does not beat, significantly worse (DM z -2.45) |
| har | variance/pit_ks | 0.0291 vs 0.0182 (-0.0109): does not beat, significantly worse (boot z -2.44) | 0.0307 vs 0.0266 (-0.0042): does not beat, noise (boot z -0.57) | 0.0409 vs 0.0296 (-0.0113): does not beat, noise (boot z -1.20) |
| har | variance/corr_var_err2_spearman | 0.3758 vs 0.4177 (-0.0419): does not beat, significantly worse (boot z -4.46) | 0.3759 vs 0.4129 (-0.0370): does not beat, significantly worse (boot z -3.45) | 0.3815 vs 0.4135 (-0.0321): does not beat, significantly worse (boot z -2.62) |

## Backtest (costs included)

- n_trades: 595
- total_return: -0.0187
- sharpe_net: -2.2882
- sharpe_gross: -2.2882
- sortino: -3.1347
- max_drawdown: 0.0578
- hit_rate: 0.5630
- hit_rate_gross: 0.5630
- profit_factor: 0.9566
- avg_hold_bars: 10.6084
- exposure: 0.4251
- turnover: 1179.4192
- fees_paid: 0.0000
- traded_notional: 11794675.6393
- breakeven_cost_bps: -0.3171
- gross_edge_per_trade_bps: -0.2987
- costs_paid: 0.0000
- gross_pnl: -186.9824
- net_pnl: -186.9824

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 36.2371, indicator 204.5861 (clip 20).
Clipped steps over the run: main 4.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8694 / 3.9478 | 2.0000 / 0.0000 | 4.7% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.1308 / 164.4188 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.8832 / 9.2866 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 4.5453 / 4.5751 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 4.0306 / 7.7178 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 8.0903 / 9.3096 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 11.2882 / 7.8978 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 13.2132 / 29.6710 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 36.2371 / 204.5861 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 3087.0000 / 3358.0000 / 3613.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 12.6172 / 146.4614 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3069.0000 / 3395.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 19.1035 / 38.4580 | 0.0000 / 5.0000 | 0.0% / 11.6% | 0.0000 | 3015.0000 / 3403.0000 / 3611.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.908 (corr skip/tower=0.458), h1=0.890 (corr skip/tower=0.412), h2=0.855 (corr skip/tower=0.443).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.999, long_above 0.5181, short_below 0.4700, median 0.4991. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.87% | -2.29 | +5.78% | 595 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.83% .. +6.96%) | -0.41% | -0.61 | | |

The random null enters at the strategy's rate (0.0697 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 39% of its seeds on net return, 40% on net Sharpe and 39% on gross return.
