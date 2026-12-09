# Evaluation report - dev split - run `20261208T204102Z-1ba20f8e-be11d9d4-compact__f-4__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5484 | 0.5565 | 0.5420 |
| accuracy | 0.5200 | 0.5223 | 0.5108 |
| balanced accuracy | 0.5207 | 0.5222 | 0.5107 |
| precision (up) | 0.5114 | 0.5208 | 0.5112 |
| recall / sensitivity (up) | 0.5694 | 0.5787 | 0.5527 |
| specificity (down) | 0.4720 | 0.4657 | 0.4688 |
| F1 (up) | 0.5388 | 0.5482 | 0.5311 |
| MCC | 0.0416 | 0.0446 | 0.0215 |
| AUC | 0.5262 | 0.5289 | 0.5231 |
| AUC unmasked (every bar that moved, no deadband) | 0.5209 | 0.5304 | 0.5280 |
| Brier | 0.2495 | 0.2495 | 0.2496 |
| ECE (positive class) | 0.0095 | 0.0130 | 0.0019 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2487 / 2376 / 2124 / 1881 | 2836 / 2609 / 2274 / 2065 | 2864 / 2739 / 2417 / 2318 |
| Gaussian readout: calls up | 0.1832 | n/a (beta = 0: readout is the constant 0.5) | 0.2817 |
| Gaussian readout: MCC | 0.0167 | n/a (beta = 0: readout is the constant 0.5) | 0.0014 |
| Gaussian readout: AUC | 0.5003 | n/a (beta = 0: readout is the constant 0.5) | 0.5007 |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | 0.2503 |
| Gaussian readout: ECE | 0.0092 | n/a (beta = 0: readout is the constant 0.5) | 0.0155 |
| Gaussian readout of the raw heads: calls up | 0.1832 | 0.1453 | 0.2817 |
| Gaussian readout of the raw heads: MCC | 0.0167 | 0.0062 | 0.0014 |
| Gaussian readout of the raw heads: AUC | 0.5003 | 0.4976 | 0.5007 |
| Gaussian readout of the raw heads: Brier | 0.2506 | 0.2532 | 0.2519 |
| Gaussian readout of the raw heads: ECE | 0.0196 | 0.0475 | 0.0369 |

beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.91 | 107.47 | 123.44 |
| RMSE ($), raw heads | 87.85 | 107.72 | 123.79 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.63 | 74.31 | 85.76 |
| MAE ($), raw heads | 60.77 | 74.85 | 86.19 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0005 | n/a (beta = 0: served delta is 0) | 0.0016 |
| skill vs zero, raw heads | 0.0019 | -0.0048 | -0.0041 |
| EV, served | 0.0006 | n/a (beta = 0: served delta is 0) | 0.0023 |
| EV, raw heads | 0.0044 | 0.0034 | -0.0019 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0664 | 0.0655 | 0.0479 |
| corr, Spearman, raw heads | 0.0147 | 0.0184 | 0.0117 |
| mean predicted ($), served | -0.22 | 0.00 | -1.55 |
| mean predicted ($), raw heads | -3.36 | -8.08 | -3.84 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.1606 | 0.1314 | 0.2800 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0660 | 0.0000 | 0.4049 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 45.05 | 55.46 | 63.80 |
| CRPSS vs constant variance | 0.0489 | 0.0420 | 0.0429 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.7965 | 6.0099 | 6.1493 |
| PIT KS | 0.0685 | 0.0684 | 0.0732 |
| var / err^2 Spearman | 0.3475 | 0.3170 | 0.3247 |
| coverage of the 90% interval | 0.8927 | 0.8931 | 0.8960 |
| width of the 90% interval ($) | 264.05 | 329.73 | 382.08 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0119 | [-0.0197, 0.0401] | NOISE |
| h1 | 0.0078 | [-0.0246, 0.0375] | NOISE |
| h2 | 0.0309 | [-0.0039, 0.0662] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.066 / h1 0.000 / h2 0.405) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8069 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.3528 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.2183 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4423 | 0.4928 | 0.5986 | 0.2986 |
| expected if the two signs were independent | 0.4569 | 0.4430 | 0.4731 | 0.2541 |

- P(up) unanimity (all three horizons call the same side): 0.8129

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0416 vs 0.0405 (+0.0011): beats, noise (boot z +0.16) | 0.0446 vs 0.0507 (-0.0060): does not beat, noise (boot z -0.69) | 0.0215 vs 0.0409 (-0.0194): does not beat, significantly worse (boot z -2.29) |
| logreg_lags | direction/auc | 0.5262 vs 0.5252 (+0.0010): beats, noise (boot z +0.37) | 0.5289 vs 0.5308 (-0.0019): does not beat, noise (boot z -0.42) | 0.5231 vs 0.5261 (-0.0031): does not beat, noise (boot z -0.65) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.00) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.52) | 0.2496 vs 0.2494 (-0.0002): does not beat, noise (DM z -0.44) |
| logreg_lags | direction/ece_pos | 0.0095 vs 0.0108 (+0.0013): beats, noise (boot z +0.23) | 0.0130 vs 0.0098 (-0.0032): does not beat, noise (boot z -0.70) | 0.0019 vs 0.0047 (+0.0028): beats, noise (boot z +1.00) |
| logreg_lags | direction/acc | 0.5200 vs 0.5201 (-0.0001): does not beat, noise (DM z -0.03) | 0.5223 vs 0.5253 (-0.0031): does not beat, noise (DM z -0.69) | 0.5108 vs 0.5204 (-0.0096): does not beat, significantly worse (DM z -1.99) |
| logreg_lags | direction/bal_acc | 0.5207 vs 0.5202 (+0.0005): beats, noise (boot z +0.14) | 0.5222 vs 0.5253 (-0.0031): does not beat, noise (boot z -0.72) | 0.5107 vs 0.5204 (-0.0097): does not beat, significantly worse (boot z -2.30) |
| contrarian | direction/mcc | 0.0416 vs 0.0385 (+0.0030): beats, noise (boot z +0.24) | 0.0446 vs 0.0359 (+0.0087): beats, noise (boot z +0.61) | 0.0215 vs 0.0339 (-0.0123): does not beat, noise (boot z -0.74) |
| contrarian | direction/auc | 0.5262 vs 0.5223 (+0.0039): beats, noise (boot z +0.69) | 0.5289 vs 0.5263 (+0.0027): beats, noise (boot z +0.41) | 0.5231 vs 0.5240 (-0.0010): does not beat, noise (boot z -0.11) |
| contrarian | direction/brier | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +0.80) | 0.2495 vs 0.2494 (-0.0000): does not beat, noise (DM z -0.15) | 0.2496 vs 0.2495 (-0.0001): does not beat, noise (DM z -0.19) |
| contrarian | direction/ece_pos | 0.0095 vs 0.0104 (+0.0009): beats, noise (boot z +0.15) | 0.0130 vs 0.0039 (-0.0091): does not beat, noise (boot z -1.29) | 0.0019 vs 0.0028 (+0.0009): beats, noise (boot z +0.18) |
| contrarian | direction/acc | 0.5200 vs 0.5192 (+0.0008): beats, noise (DM z +0.11) | 0.5223 vs 0.5180 (+0.0043): beats, noise (DM z +0.57) | 0.5108 vs 0.5168 (-0.0060): does not beat, noise (DM z -0.67) |
| contrarian | direction/bal_acc | 0.5207 vs 0.5193 (+0.0014): beats, noise (boot z +0.22) | 0.5222 vs 0.5180 (+0.0042): beats, noise (boot z +0.59) | 0.5107 vs 0.5169 (-0.0062): does not beat, noise (boot z -0.74) |
| class_prior | direction/mcc | 0.0416 vs 0.0000 (+0.0416): beats, noise (boot z +1.88) | 0.0446 vs 0.0000 (+0.0446): beats (boot z +1.99) | 0.0215 vs 0.0000 (+0.0215): beats, noise (boot z +0.92) |
| class_prior | direction/auc | 0.5262 vs 0.5000 (+0.0262): beats, noise (boot z +1.91) | 0.5289 vs 0.5000 (+0.0289): beats (boot z +2.05) | 0.5231 vs 0.5000 (+0.0231): beats, noise (boot z +1.53) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.52) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.63) | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +1.28) |
| class_prior | direction/ece_pos | 0.0095 vs 0.0078 (-0.0016): does not beat, noise (boot z -0.23) | 0.0130 vs 0.0001 (-0.0129): does not beat, noise (boot z -1.51) | 0.0019 vs 0.0019 (+0.0000): beats, noise (boot z +0.01) |
| class_prior | direction/acc | 0.5200 vs 0.4926 (+0.0274): beats, noise (DM z +1.67) | 0.5223 vs 0.5009 (+0.0214): beats, noise (DM z +1.20) | 0.5108 vs 0.4987 (+0.0121): beats, noise (DM z +0.53) |
| class_prior | direction/bal_acc | 0.5207 vs 0.5000 (+0.0207): beats, noise (boot z +1.87) | 0.5222 vs 0.5000 (+0.0222): beats (boot z +1.99) | 0.5107 vs 0.5000 (+0.0107): beats, noise (boot z +0.92) |
| zero_delta | delta/rmse | 87.91 vs 87.94 (+0.02, +0.03%): beats, noise (DM z +1.94) | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.44 vs 123.54 (+0.10, +0.08%): beats, noise (DM z +0.48) |
| zero_delta | delta/mae | 60.63 vs 60.64 (+0.01, +0.01%): beats, noise (DM z +0.56) | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.76 vs 85.71 (-0.05, -0.06%): does not beat, noise (DM z -0.34) |
| mean_delta | delta/rmse | 87.91 vs 87.95 (+0.04, +0.04%): beats (DM z +2.10) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.44 vs 123.58 (+0.14, +0.11%): beats, noise (DM z +0.69) |
| mean_delta | delta/mae | 60.63 vs 60.64 (+0.01, +0.01%): beats, noise (DM z +0.61) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.76 vs 85.74 (-0.03, -0.03%): does not beat, noise (DM z -0.20) |
| const_var | variance/crps | 45.05 vs 47.37 (+2.32, +4.89%): beats (DM z +14.17) | 55.46 vs 57.89 (+2.43, +4.20%): beats (DM z +10.68) | 63.80 vs 66.66 (+2.86, +4.29%): beats (DM z +10.28) |
| const_var | variance/nll | 5.7965 vs 5.9261 (+0.1295): beats (DM z +9.76) | 6.0099 vs 6.1233 (+0.1134): beats (DM z +7.83) | 6.1493 vs 6.2611 (+0.1118): beats (DM z +7.40) |
| const_var | variance/pit_ks | 0.0685 vs 0.1063 (+0.0378): beats (boot z +7.73) | 0.0684 vs 0.1055 (+0.0372): beats (boot z +7.93) | 0.0732 vs 0.1009 (+0.0276): beats (boot z +5.96) |
| const_var | variance/corr_var_err2_spearman | 0.3475 vs 0.0000 (+0.3475): beats (boot z +13.52) | 0.3170 vs 0.0000 (+0.3170): beats (boot z +11.02) | 0.3247 vs 0.0000 (+0.3247): beats (boot z +10.76) |
| rv_gauss | variance/crps | 45.05 vs 44.59 (-0.47, -1.04%): does not beat, significantly worse (DM z -3.74) | 55.46 vs 54.83 (-0.62, -1.14%): does not beat, significantly worse (DM z -3.38) | 63.80 vs 63.32 (-0.48, -0.76%): does not beat, significantly worse (DM z -1.97) |
| rv_gauss | variance/nll | 5.7965 vs 5.8784 (+0.0819): beats (DM z +2.02) | 6.0099 vs 6.0907 (+0.0808): beats, noise (DM z +1.71) | 6.1493 vs 6.2328 (+0.0836): beats, noise (DM z +1.75) |
| rv_gauss | variance/pit_ks | 0.0685 vs 0.0261 (-0.0424): does not beat, significantly worse (boot z -5.07) | 0.0684 vs 0.0267 (-0.0416): does not beat, significantly worse (boot z -4.61) | 0.0732 vs 0.0246 (-0.0486): does not beat, significantly worse (boot z -4.88) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3475 vs 0.3373 (+0.0102): beats, noise (boot z +1.23) | 0.3170 vs 0.3188 (-0.0018): does not beat, noise (boot z -0.20) | 0.3247 vs 0.3207 (+0.0040): beats, noise (boot z +0.36) |
| har | variance/crps | 45.05 vs 44.28 (-0.77, -1.75%): does not beat, significantly worse (DM z -7.15) | 55.46 vs 54.40 (-1.06, -1.94%): does not beat, significantly worse (DM z -6.80) | 63.80 vs 62.77 (-1.04, -1.65%): does not beat, significantly worse (DM z -5.29) |
| har | variance/nll | 5.7965 vs 5.7795 (-0.0171): does not beat, noise (DM z -1.10) | 6.0099 vs 5.9815 (-0.0285): does not beat, noise (DM z -1.76) | 6.1493 vs 6.1226 (-0.0267): does not beat, noise (DM z -1.61) |
| har | variance/pit_ks | 0.0685 vs 0.0172 (-0.0513): does not beat, significantly worse (boot z -9.81) | 0.0684 vs 0.0166 (-0.0517): does not beat, significantly worse (boot z -10.11) | 0.0732 vs 0.0214 (-0.0518): does not beat, significantly worse (boot z -8.83) |
| har | variance/corr_var_err2_spearman | 0.3475 vs 0.3574 (-0.0098): does not beat, noise (boot z -1.13) | 0.3170 vs 0.3401 (-0.0231): does not beat, significantly worse (boot z -2.55) | 0.3247 vs 0.3431 (-0.0185): does not beat, noise (boot z -1.64) |

## Backtest (costs included)

- n_trades: 438
- total_return: 0.0304
- sharpe_net: 4.9560
- sharpe_gross: 4.9560
- sortino: 6.8261
- max_drawdown: 0.0279
- hit_rate: 0.6507
- hit_rate_gross: 0.6507
- profit_factor: 1.1086
- avg_hold_bars: 9.5662
- exposure: 0.2821
- turnover: 887.8374
- fees_paid: 0.0000
- traded_notional: 8878396.9976
- breakeven_cost_bps: 0.6849
- gross_edge_per_trade_bps: 0.6991
- costs_paid: 0.0000
- gross_pnl: 304.0619
- net_pnl: 304.0619

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 44.8205, indicator 96.4538 (clip 20).
Clipped steps over the run: main 2.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 8.7648 / 5.6634 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.7437 / 0.6866 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.3477 / 7.1590 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 44.8205 / 17.5833 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 6.3601 / 34.4969 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 6.3157 / 12.2405 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 21.2780 / 96.4538 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 13.8584 / 20.1229 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.980 (corr skip/tower=-0.018), h1=0.980 (corr skip/tower=-0.163), h2=0.994 (corr skip/tower=-0.224).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.882, long_above 0.5172, short_below 0.4844, median 0.5008. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.04% | +4.96 | +2.79% | 438 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.37% .. +4.68%) | -0.13% | -0.22 | | |

The random null enters at the strategy's rate (0.0411 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 88% of its seeds on net return, 85% on net Sharpe and 88% on gross return.
