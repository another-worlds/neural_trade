# Evaluation report - dev split - run `20261223T082228Z-9a19e30c-dirty-28b60622-ind_skip_B__f-7__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9069 | 10113 | 10763 |
| n_eff of the scored moves (n scored // bars ahead) | 906 | 674 | 538 |
| true up-rate | 0.5144 | 0.5153 | 0.5136 |
| calls up (predicted up-rate) | 0.4459 | 0.4478 | 0.3952 |
| accuracy | 0.5407 | 0.5443 | 0.5519 |
| balanced accuracy | 0.5423 | 0.5460 | 0.5548 |
| precision (up) | 0.5618 | 0.5666 | 0.5829 |
| recall / sensitivity (up) | 0.4870 | 0.4924 | 0.4484 |
| specificity (down) | 0.5976 | 0.5996 | 0.6611 |
| F1 (up) | 0.5218 | 0.5269 | 0.5069 |
| MCC | 0.0851 | 0.0924 | 0.1120 |
| AUC | 0.5592 | 0.5707 | 0.5773 |
| AUC unmasked (every bar that moved, no deadband) | 0.5507 | 0.5560 | 0.5598 |
| Brier | 0.2484 | 0.2475 | 0.2480 |
| ECE (positive class) | 0.0238 | 0.0237 | 0.0374 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0144 | 0.0153 | 0.0136 |
| TP / FP / TN / FN | 2272 / 1772 / 2632 / 2393 | 2566 / 1963 / 2939 / 2645 | 2479 / 1774 / 3461 / 3049 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7714 | 0.8266 | 0.7876 |
| Gaussian readout of the raw heads: MCC | 0.0301 | 0.0229 | 0.0669 |
| Gaussian readout of the raw heads: AUC | 0.5175 | 0.5309 | 0.5406 |
| Gaussian readout of the raw heads: Brier | 0.2515 | 0.2514 | 0.2503 |
| Gaussian readout of the raw heads: ECE | 0.0328 | 0.0444 | 0.0373 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 115.76 | 142.07 | 162.99 |
| RMSE ($), raw heads | 116.17 | 142.75 | 164.11 |
| RMSE ($), zero prediction | 115.76 | 142.07 | 162.99 |
| MAE ($), served | 77.81 | 96.49 | 111.55 |
| MAE ($), raw heads | 78.57 | 97.80 | 113.28 |
| MAE ($), zero prediction | 77.81 | 96.49 | 111.55 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0070 | -0.0096 | -0.0138 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0018 | 0.0017 | -0.0026 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0478 | 0.0703 | 0.0750 |
| corr, Spearman, raw heads | 0.0356 | 0.0540 | 0.0672 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 8.84 | 15.87 | 18.33 |
| mean realised ($) | 0.47 | 0.73 | 1.03 |
| share predicted up, raw heads | 0.7953 | 0.8410 | 0.7995 |
| share realised up | 0.5131 | 0.5086 | 0.5132 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 58.79 | 72.82 | 84.99 |
| CRPSS vs constant variance | 0.0930 | 0.0872 | 0.0741 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1118 | 0.1063 | 0.1026 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1048 | 0.0985 | 0.0944 |
| NLL | 6.0998 | 6.3065 | 6.4736 |
| PIT KS | 0.0809 | 0.0851 | 0.0975 |
| var / err^2 Spearman | 0.3033 | 0.2919 | 0.2794 |
| coverage of the 90% interval | 0.8929 | 0.8898 | 0.8882 |
| width of the 90% interval ($) | 345.90 | 428.21 | 494.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0421 | [0.0069, 0.0807] | WORKS |
| h1 | 0.0781 | [0.0404, 0.1188] | WORKS |
| h2 | 0.0612 | [0.0207, 0.1020] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8473 | n/a (beta = 0: served delta is 0) | 0.6004 |
| abs(d h1) <= abs(d h2) | 0.6539 | n/a (beta = 0: served delta is 0) | 0.5755 |
| full chain h0 <= h1 <= h2 | 0.5406 | n/a (beta = 0: served delta is 0) | 0.3114 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5063 | 0.5102 | 0.5157 | 0.3712 |
| expected if the two signs were independent | 0.4612 | 0.4571 | 0.4341 | 0.3114 |

- P(up) unanimity (all three horizons call the same side): 0.8305

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0851 vs 0.0594 (+0.0257): beats, noise (boot z +0.98) | 0.0924 vs 0.0448 (+0.0476): beats, noise (boot z +1.66) | 0.1120 vs 0.0618 (+0.0502): beats, noise (boot z +1.63) |
| logreg_lags | direction/auc | 0.5592 vs 0.5461 (+0.0131): beats, noise (boot z +0.90) | 0.5707 vs 0.5450 (+0.0257): beats, noise (boot z +1.56) | 0.5773 vs 0.5451 (+0.0322): beats, noise (boot z +1.73) |
| logreg_lags | direction/brier | 0.2484 vs 0.2491 (+0.0007): beats, noise (DM z +1.35) | 0.2475 vs 0.2492 (+0.0017): beats (DM z +2.53) | 0.2480 vs 0.2493 (+0.0013): beats, noise (DM z +1.83) |
| logreg_lags | direction/ece_pos | 0.0238 vs 0.0228 (-0.0010): does not beat, noise (boot z -0.10) | 0.0237 vs 0.0262 (+0.0026): beats, noise (boot z +0.21) | 0.0374 vs 0.0289 (-0.0086): does not beat, noise (boot z -0.47) |
| logreg_lags | direction/acc | 0.5407 vs 0.5197 (+0.0211): beats, noise (DM z +1.71) | 0.5443 vs 0.5114 (+0.0329): beats (DM z +2.32) | 0.5519 vs 0.5163 (+0.0356): beats (DM z +2.35) |
| logreg_lags | direction/bal_acc | 0.5423 vs 0.5264 (+0.0160): beats, noise (boot z +1.30) | 0.5460 vs 0.5193 (+0.0267): beats (boot z +1.99) | 0.5548 vs 0.5246 (+0.0302): beats (boot z +2.15) |
| contrarian | direction/mcc | 0.0851 vs 0.0375 (+0.0476): beats, noise (boot z +1.74) | 0.0924 vs 0.0684 (+0.0240): beats, noise (boot z +0.79) | 0.1120 vs 0.0936 (+0.0185): beats, noise (boot z +0.54) |
| contrarian | direction/auc | 0.5592 vs 0.5291 (+0.0300): beats, noise (boot z +1.80) | 0.5707 vs 0.5498 (+0.0208): beats, noise (boot z +1.14) | 0.5773 vs 0.5602 (+0.0171): beats, noise (boot z +0.82) |
| contrarian | direction/brier | 0.2484 vs 0.2495 (+0.0012): beats (DM z +2.21) | 0.2475 vs 0.2490 (+0.0015): beats (DM z +2.26) | 0.2480 vs 0.2488 (+0.0008): beats, noise (DM z +1.55) |
| contrarian | direction/ece_pos | 0.0238 vs 0.0117 (-0.0121): does not beat, noise (boot z -1.26) | 0.0237 vs 0.0238 (+0.0001): beats, noise (boot z +0.01) | 0.0374 vs 0.0359 (-0.0016): does not beat, noise (boot z -0.10) |
| contrarian | direction/acc | 0.5407 vs 0.5212 (+0.0195): beats, noise (DM z +1.47) | 0.5443 vs 0.5360 (+0.0083): beats, noise (DM z +0.57) | 0.5519 vs 0.5468 (+0.0051): beats, noise (DM z +0.32) |
| contrarian | direction/bal_acc | 0.5423 vs 0.5184 (+0.0240): beats, noise (boot z +1.77) | 0.5460 vs 0.5338 (+0.0121): beats, noise (boot z +0.80) | 0.5548 vs 0.5468 (+0.0080): beats, noise (boot z +0.47) |
| class_prior | direction/mcc | 0.0851 vs 0.0000 (+0.0851): beats (boot z +3.41) | 0.0924 vs 0.0000 (+0.0924): beats (boot z +3.54) | 0.1120 vs 0.0000 (+0.1120): beats (boot z +3.93) |
| class_prior | direction/auc | 0.5592 vs 0.5000 (+0.0592): beats (boot z +3.74) | 0.5707 vs 0.5000 (+0.0707): beats (boot z +4.17) | 0.5773 vs 0.5000 (+0.0773): beats (boot z +4.18) |
| class_prior | direction/brier | 0.2484 vs 0.2499 (+0.0015): beats (DM z +2.84) | 0.2475 vs 0.2499 (+0.0024): beats (DM z +3.34) | 0.2480 vs 0.2500 (+0.0020): beats (DM z +3.81) |
| class_prior | direction/ece_pos | 0.0238 vs 0.0117 (-0.0121): does not beat, noise (boot z -1.19) | 0.0237 vs 0.0127 (-0.0110): does not beat, noise (boot z -1.04) | 0.0374 vs 0.0133 (-0.0242): does not beat, noise (boot z -1.50) |
| class_prior | direction/acc | 0.5407 vs 0.5144 (+0.0264): beats, noise (DM z +1.41) | 0.5443 vs 0.5153 (+0.0291): beats, noise (DM z +1.40) | 0.5519 vs 0.5136 (+0.0383): beats, noise (DM z +1.58) |
| class_prior | direction/bal_acc | 0.5423 vs 0.5000 (+0.0423): beats (boot z +3.42) | 0.5460 vs 0.5000 (+0.0460): beats (boot z +3.54) | 0.5548 vs 0.5000 (+0.0548): beats (boot z +3.93) |
| zero_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): does not beat | 142.07 vs 142.07 (+0.00, +0.00%): does not beat | 162.99 vs 162.99 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): does not beat | 96.49 vs 96.49 (+0.00, +0.00%): does not beat | 111.55 vs 111.55 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): beats, noise (DM z +0.18) | 142.07 vs 142.07 (+0.00, +0.00%): beats, noise (DM z +0.20) | 162.99 vs 162.99 (+0.00, +0.00%): beats, noise (DM z +0.21) |
| mean_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): beats, noise (DM z +1.42) | 96.49 vs 96.49 (+0.00, +0.00%): beats, noise (DM z +0.81) | 111.55 vs 111.56 (+0.00, +0.00%): beats, noise (DM z +1.07) |
| const_var | variance/crps | 58.79 vs 64.81 (+6.03, +9.30%): beats (DM z +23.57) | 72.82 vs 79.77 (+6.96, +8.72%): beats (DM z +18.46) | 84.99 vs 91.79 (+6.80, +7.41%): beats (DM z +16.54) |
| const_var | variance/nll | 6.0998 vs 6.2818 (+0.1819): beats (DM z +11.58) | 6.3065 vs 6.4835 (+0.1769): beats (DM z +10.53) | 6.4736 vs 6.6214 (+0.1478): beats (DM z +10.47) |
| const_var | variance/pit_ks | 0.0809 vs 0.1504 (+0.0695): beats (boot z +20.54) | 0.0851 vs 0.1487 (+0.0636): beats (boot z +18.99) | 0.0975 vs 0.1489 (+0.0514): beats (boot z +18.05) |
| const_var | variance/corr_var_err2_spearman | 0.3033 vs 0.0000 (+0.3033): beats (boot z +12.33) | 0.2919 vs 0.0000 (+0.2919): beats (boot z +10.47) | 0.2794 vs 0.0000 (+0.2794): beats (boot z +9.32) |
| rv_gauss | variance/crps | 58.79 vs 58.02 (-0.76, -1.32%): does not beat, significantly worse (DM z -4.60) | 72.82 vs 71.92 (-0.90, -1.25%): does not beat, significantly worse (DM z -3.55) | 84.99 vs 83.12 (-1.86, -2.24%): does not beat, significantly worse (DM z -4.64) |
| rv_gauss | variance/nll | 6.0998 vs 6.1997 (+0.0999): beats (DM z +2.33) | 6.3065 vs 6.4177 (+0.1112): beats (DM z +2.11) | 6.4736 vs 6.5705 (+0.0969): beats, noise (DM z +1.56) |
| rv_gauss | variance/pit_ks | 0.0809 vs 0.0245 (-0.0565): does not beat, significantly worse (boot z -9.23) | 0.0851 vs 0.0262 (-0.0589): does not beat, significantly worse (boot z -7.83) | 0.0975 vs 0.0264 (-0.0711): does not beat, significantly worse (boot z -7.89) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3033 vs 0.2990 (+0.0043): beats, noise (boot z +0.54) | 0.2919 vs 0.2875 (+0.0044): beats, noise (boot z +0.47) | 0.2794 vs 0.2808 (-0.0014): does not beat, noise (boot z -0.12) |
| har | variance/crps | 58.79 vs 57.57 (-1.22, -2.12%): does not beat, significantly worse (DM z -8.33) | 72.82 vs 71.29 (-1.52, -2.14%): does not beat, significantly worse (DM z -6.84) | 84.99 vs 82.37 (-2.62, -3.18%): does not beat, significantly worse (DM z -7.44) |
| har | variance/nll | 6.0998 vs 6.1226 (+0.0228): beats, noise (DM z +0.87) | 6.3065 vs 6.3306 (+0.0241): beats, noise (DM z +0.79) | 6.4736 vs 6.4808 (+0.0072): beats, noise (DM z +0.19) |
| har | variance/pit_ks | 0.0809 vs 0.0268 (-0.0541): does not beat, significantly worse (boot z -11.06) | 0.0851 vs 0.0256 (-0.0595): does not beat, significantly worse (boot z -12.24) | 0.0975 vs 0.0265 (-0.0710): does not beat, significantly worse (boot z -11.61) |
| har | variance/corr_var_err2_spearman | 0.3033 vs 0.3225 (-0.0192): does not beat, significantly worse (boot z -2.57) | 0.2919 vs 0.3146 (-0.0227): does not beat, significantly worse (boot z -2.31) | 0.2794 vs 0.3076 (-0.0282): does not beat, significantly worse (boot z -2.58) |

## Backtest (costs included)

- n_trades: 521
- total_return: 0.0884
- sharpe_net: 12.8745
- sharpe_gross: 12.8745
- sortino: 18.5470
- max_drawdown: 0.0260
- hit_rate: 0.6219
- hit_rate_gross: 0.6219
- profit_factor: 1.3138
- avg_hold_bars: 11.3397
- exposure: 0.3978
- turnover: 1088.9520
- fees_paid: 0.0000
- traded_notional: 10889679.3129
- breakeven_cost_bps: 1.6237
- gross_edge_per_trade_bps: 1.6418
- costs_paid: 0.0000
- gross_pnl: 884.0625
- net_pnl: 884.0625

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 59.7637, indicator 357.4927 (clip 20).
Clipped steps over the run: main 18.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.5087 / 10.7182 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3871.0000 / 4122.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.1124 / 18.9570 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3865.0000 / 4174.0000 / 4283.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.0199 / 10.5867 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3881.0000 / 4114.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 15.3875 / 25.9632 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4680.0000 / 4993.0000 / 5108.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.9765 / 15.3401 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3880.0000 / 4130.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 59.7637 / 357.4927 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3898.0000 / 4108.0000 / 4254.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 31.7785 / 61.1564 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3997.0000 / 4275.0000 / 4417.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 38.3887 / 100.4320 | 15.0000 / 6.0000 | 34.9% / 14.0% | 0.0000 | 3888.0000 / 4166.0000 / 4259.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.990 (corr skip/tower=0.043), h1=0.969 (corr skip/tower=0.222), h2=0.959 (corr skip/tower=0.160).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-20T15:53:00 .. 2026-04-30T23:23:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5426, long_above 0.5235, short_below 0.4706, median 0.4961. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +8.84% | +12.87 | +2.60% | 521 |
| buy and hold | +0.99% | +1.18 | +5.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.53% .. +5.09%) | -0.36% | -0.56 | | |

The random null enters at the strategy's rate (0.0583 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 100% on net Sharpe and 100% on gross return.
