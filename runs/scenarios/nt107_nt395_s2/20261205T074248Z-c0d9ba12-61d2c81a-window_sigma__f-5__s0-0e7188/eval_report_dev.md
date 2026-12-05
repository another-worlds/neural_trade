# Evaluation report - dev split - run `20261205T074248Z-c0d9ba12-61d2c81a-window_sigma__f-5__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.6312 | 0.6243 | 0.6384 |
| accuracy | 0.5137 | 0.5153 | 0.5090 |
| balanced accuracy | 0.5116 | 0.5133 | 0.5068 |
| precision (up) | 0.5173 | 0.5186 | 0.5132 |
| recall / sensitivity (up) | 0.6426 | 0.6374 | 0.6451 |
| specificity (down) | 0.3805 | 0.3893 | 0.3686 |
| F1 (up) | 0.5732 | 0.5719 | 0.5716 |
| MCC | 0.0240 | 0.0275 | 0.0142 |
| AUC | 0.5181 | 0.5174 | 0.5146 |
| AUC unmasked (every bar that moved, no deadband) | 0.5159 | 0.5154 | 0.5191 |
| Brier | 0.2498 | 0.2498 | 0.2498 |
| ECE (positive class) | 0.0058 | 0.0091 | 0.0055 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 3123 / 2914 / 1790 / 1737 | 3419 / 3174 / 2023 / 1945 | 3639 / 3452 / 2015 / 2002 |
| Gaussian readout: calls up | 0.8963 | 0.5863 | 0.5193 |
| Gaussian readout: MCC | 0.0179 | 0.0358 | 0.0425 |
| Gaussian readout: AUC | 0.5394 | 0.5258 | 0.5301 |
| Gaussian readout: Brier | 0.2496 | 0.2496 | 0.2497 |
| Gaussian readout: ECE | 0.0042 | 0.0090 | 0.0152 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.96 | 124.00 | 142.98 |
| RMSE ($), raw heads | 102.09 | 124.28 | 143.24 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.20 | 84.99 | 98.38 |
| MAE ($), raw heads | 69.29 | 85.12 | 98.41 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0003 | 0.0000 | 0.0007 |
| skill vs zero, raw heads | -0.0022 | -0.0044 | -0.0029 |
| EV, served | 0.0002 | -0.0001 | 0.0007 |
| EV, raw heads | -0.0013 | -0.0045 | -0.0031 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0139 | 0.0145 | 0.0273 |
| corr, Spearman, raw heads | 0.0311 | 0.0327 | 0.0451 |
| mean predicted ($), served | 1.27 | 0.71 | 0.14 |
| mean predicted ($), raw heads | 4.28 | 1.87 | 0.68 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.9046 | 0.5895 | 0.5240 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.2971 | 0.3772 | 0.2088 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.40 | 63.34 | 73.03 |
| CRPSS vs constant variance | 0.0504 | 0.0447 | 0.0472 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0617 | 0.0601 | 0.0582 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0566 | 0.0546 | 0.0519 |
| NLL | 5.9783 | 6.1745 | 6.3209 |
| PIT KS | 0.0520 | 0.0586 | 0.0485 |
| var / err^2 Spearman | 0.2650 | 0.2378 | 0.2249 |
| coverage of the 90% interval | 0.9059 | 0.9055 | 0.9049 |
| width of the 90% interval ($) | 321.04 | 396.98 | 459.74 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0214 | [-0.0186, 0.0601] | NOISE |
| h1 | 0.0204 | [-0.0174, 0.0589] | NOISE |
| h2 | 0.0148 | [-0.0234, 0.0513] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.297 / h1 0.377 / h2 0.209) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6207 | 0.7101 | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.6841 | 0.3043 | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.4070 | 0.1390 | 0.3134 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6817 | 0.7742 | 0.7632 | 0.5004 |
| expected if the two signs were independent | 0.5935 | 0.5220 | 0.5065 | 0.3184 |

- P(up) unanimity (all three horizons call the same side): 0.9020

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0240 vs 0.0412 (-0.0173): does not beat, noise (boot z -1.64) | 0.0275 vs 0.0409 (-0.0134): does not beat, noise (boot z -1.16) | 0.0142 vs 0.0257 (-0.0115): does not beat, noise (boot z -1.00) |
| logreg_lags | direction/auc | 0.5181 vs 0.5243 (-0.0062): does not beat, noise (boot z -1.45) | 0.5174 vs 0.5249 (-0.0075): does not beat, noise (boot z -1.68) | 0.5146 vs 0.5219 (-0.0073): does not beat, noise (boot z -1.60) |
| logreg_lags | direction/brier | 0.2498 vs 0.2499 (+0.0002): beats, noise (DM z +0.25) | 0.2498 vs 0.2498 (+0.0000): beats, noise (DM z +0.06) | 0.2498 vs 0.2497 (-0.0001): does not beat, noise (DM z -0.08) |
| logreg_lags | direction/ece_pos | 0.0058 vs 0.0063 (+0.0005): beats, noise (boot z +0.08) | 0.0091 vs 0.0070 (-0.0021): does not beat, noise (boot z -0.24) | 0.0055 vs 0.0098 (+0.0043): beats, noise (boot z +0.42) |
| logreg_lags | direction/acc | 0.5137 vs 0.5222 (-0.0085): does not beat, noise (DM z -1.68) | 0.5153 vs 0.5219 (-0.0066): does not beat, noise (DM z -1.16) | 0.5090 vs 0.5149 (-0.0059): does not beat, noise (DM z -1.00) |
| logreg_lags | direction/bal_acc | 0.5116 vs 0.5190 (-0.0074): does not beat, noise (boot z -1.48) | 0.5133 vs 0.5188 (-0.0055): does not beat, noise (boot z -1.00) | 0.5068 vs 0.5118 (-0.0049): does not beat, noise (boot z -0.89) |
| contrarian | direction/mcc | 0.0240 vs 0.0301 (-0.0061): does not beat, noise (boot z -0.25) | 0.0275 vs 0.0489 (-0.0214): does not beat, noise (boot z -1.22) | 0.0142 vs 0.0284 (-0.0142): does not beat, noise (boot z -0.70) |
| contrarian | direction/auc | 0.5181 vs 0.5218 (-0.0037): does not beat, noise (boot z -0.29) | 0.5174 vs 0.5273 (-0.0099): does not beat, noise (boot z -1.33) | 0.5146 vs 0.5216 (-0.0070): does not beat, noise (boot z -1.12) |
| contrarian | direction/brier | 0.2498 vs 0.2497 (-0.0001): does not beat, noise (DM z -0.21) | 0.2498 vs 0.2498 (-0.0000): does not beat, noise (DM z -0.05) | 0.2498 vs 0.2500 (+0.0001): beats, noise (DM z +0.18) |
| contrarian | direction/ece_pos | 0.0058 vs 0.0037 (-0.0021): does not beat, noise (boot z -0.25) | 0.0091 vs 0.0102 (+0.0011): beats, noise (boot z +0.14) | 0.0055 vs 0.0091 (+0.0036): beats, noise (boot z +0.35) |
| contrarian | direction/acc | 0.5137 vs 0.5168 (-0.0031): does not beat, noise (DM z -0.26) | 0.5153 vs 0.5252 (-0.0099): does not beat, noise (DM z -1.08) | 0.5090 vs 0.5162 (-0.0072): does not beat, noise (DM z -0.72) |
| contrarian | direction/bal_acc | 0.5116 vs 0.5117 (-0.0002): does not beat, noise (boot z -0.01) | 0.5133 vs 0.5214 (-0.0081): does not beat, noise (boot z -0.98) | 0.5068 vs 0.5122 (-0.0054): does not beat, noise (boot z -0.59) |
| class_prior | direction/mcc | 0.0240 vs 0.0000 (+0.0240): beats, noise (boot z +1.05) | 0.0275 vs 0.0000 (+0.0275): beats, noise (boot z +1.12) | 0.0142 vs 0.0000 (+0.0142): beats, noise (boot z +0.56) |
| class_prior | direction/auc | 0.5181 vs 0.5000 (+0.0181): beats, noise (boot z +1.23) | 0.5174 vs 0.5000 (+0.0174): beats, noise (boot z +1.10) | 0.5146 vs 0.5000 (+0.0146): beats, noise (boot z +0.86) |
| class_prior | direction/brier | 0.2498 vs 0.2499 (+0.0002): beats, noise (DM z +0.55) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.47) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.34) |
| class_prior | direction/ece_pos | 0.0058 vs 0.0031 (-0.0027): does not beat, noise (boot z -0.30) | 0.0091 vs 0.0036 (-0.0055): does not beat, noise (boot z -0.53) | 0.0055 vs 0.0059 (+0.0004): beats, noise (boot z +0.04) |
| class_prior | direction/acc | 0.5137 vs 0.5082 (+0.0055): beats, noise (DM z +0.37) | 0.5153 vs 0.5079 (+0.0074): beats, noise (DM z +0.44) | 0.5090 vs 0.5078 (+0.0012): beats, noise (DM z +0.07) |
| class_prior | direction/bal_acc | 0.5116 vs 0.5000 (+0.0116): beats, noise (boot z +1.05) | 0.5133 vs 0.5000 (+0.0133): beats, noise (boot z +1.12) | 0.5068 vs 0.5000 (+0.0068): beats, noise (boot z +0.56) |
| zero_delta | delta/rmse | 101.96 vs 101.98 (+0.01, +0.01%): beats, noise (DM z +0.21) | 124.00 vs 124.00 (+0.00, +0.00%): beats, noise (DM z +0.01) | 142.98 vs 143.03 (+0.05, +0.03%): beats, noise (DM z +0.45) |
| zero_delta | delta/mae | 69.20 vs 69.23 (+0.02, +0.03%): beats, noise (DM z +0.60) | 84.99 vs 85.06 (+0.07, +0.08%): beats, noise (DM z +0.86) | 98.38 vs 98.48 (+0.11, +0.11%): beats, noise (DM z +1.81) |
| mean_delta | delta/rmse | 101.96 vs 101.98 (+0.02, +0.02%): beats, noise (DM z +0.28) | 124.00 vs 124.01 (+0.01, +0.01%): beats, noise (DM z +0.04) | 142.98 vs 143.04 (+0.06, +0.04%): beats, noise (DM z +0.30) |
| mean_delta | delta/mae | 69.20 vs 69.24 (+0.04, +0.05%): beats, noise (DM z +1.05) | 84.99 vs 85.09 (+0.09, +0.11%): beats, noise (DM z +0.90) | 98.38 vs 98.52 (+0.14, +0.14%): beats, noise (DM z +1.06) |
| const_var | variance/crps | 51.40 vs 54.13 (+2.73, +5.04%): beats (DM z +10.88) | 63.34 vs 66.30 (+2.96, +4.47%): beats (DM z +7.19) | 73.03 vs 76.64 (+3.62, +4.72%): beats (DM z +6.47) |
| const_var | variance/nll | 5.9783 vs 6.0733 (+0.0949): beats (DM z +3.44) | 6.1745 vs 6.2715 (+0.0970): beats (DM z +3.39) | 6.3209 vs 6.4138 (+0.0929): beats (DM z +2.71) |
| const_var | variance/pit_ks | 0.0520 vs 0.1130 (+0.0609): beats (boot z +7.01) | 0.0586 vs 0.1103 (+0.0517): beats (boot z +5.27) | 0.0485 vs 0.1107 (+0.0622): beats (boot z +5.45) |
| const_var | variance/corr_var_err2_spearman | 0.2650 vs 0.0000 (+0.2650): beats (boot z +10.46) | 0.2378 vs 0.0000 (+0.2378): beats (boot z +8.29) | 0.2249 vs 0.0000 (+0.2249): beats (boot z +7.26) |
| rv_gauss | variance/crps | 51.40 vs 51.07 (-0.34, -0.66%): does not beat, significantly worse (DM z -5.02) | 63.34 vs 62.68 (-0.66, -1.05%): does not beat, significantly worse (DM z -5.29) | 73.03 vs 72.66 (-0.36, -0.50%): does not beat, significantly worse (DM z -3.19) |
| rv_gauss | variance/nll | 5.9783 vs 6.0338 (+0.0555): beats (DM z +2.81) | 6.1745 vs 6.2339 (+0.0594): beats (DM z +2.40) | 6.3209 vs 6.3744 (+0.0535): beats (DM z +2.64) |
| rv_gauss | variance/pit_ks | 0.0520 vs 0.0252 (-0.0268): does not beat, significantly worse (boot z -6.63) | 0.0586 vs 0.0221 (-0.0365): does not beat, significantly worse (boot z -7.05) | 0.0485 vs 0.0214 (-0.0271): does not beat, significantly worse (boot z -4.15) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2650 vs 0.2695 (-0.0045): does not beat, significantly worse (boot z -2.35) | 0.2378 vs 0.2433 (-0.0055): does not beat, significantly worse (boot z -2.97) | 0.2249 vs 0.2302 (-0.0052): does not beat, significantly worse (boot z -3.12) |
| har | variance/crps | 51.40 vs 50.79 (-0.62, -1.21%): does not beat, significantly worse (DM z -6.72) | 63.34 vs 62.32 (-1.02, -1.64%): does not beat, significantly worse (DM z -6.01) | 73.03 vs 72.18 (-0.85, -1.17%): does not beat, significantly worse (DM z -4.22) |
| har | variance/nll | 5.9783 vs 5.9838 (+0.0055): beats, noise (DM z +0.30) | 6.1745 vs 6.1718 (-0.0027): does not beat, noise (DM z -0.15) | 6.3209 vs 6.3089 (-0.0120): does not beat, noise (DM z -0.86) |
| har | variance/pit_ks | 0.0520 vs 0.0316 (-0.0205): does not beat, significantly worse (boot z -4.65) | 0.0586 vs 0.0295 (-0.0290): does not beat, significantly worse (boot z -8.65) | 0.0485 vs 0.0289 (-0.0196): does not beat, significantly worse (boot z -6.56) |
| har | variance/corr_var_err2_spearman | 0.2650 vs 0.2932 (-0.0283): does not beat, significantly worse (boot z -3.77) | 0.2378 vs 0.2687 (-0.0309): does not beat, significantly worse (boot z -3.56) | 0.2249 vs 0.2569 (-0.0320): does not beat, significantly worse (boot z -3.24) |

## Backtest (costs included)

- n_trades: 391
- total_return: -0.0263
- sharpe_net: -3.6022
- sharpe_gross: -3.6022
- sortino: -4.8588
- max_drawdown: 0.0476
- hit_rate: 0.5217
- hit_rate_gross: 0.5217
- profit_factor: 0.9080
- avg_hold_bars: 13.2404
- exposure: 0.3487
- turnover: 774.3387
- fees_paid: 0.0000
- traded_notional: 7743425.3194
- breakeven_cost_bps: -0.6804
- gross_edge_per_trade_bps: -0.6630
- costs_paid: 0.0000
- gross_pnl: -263.4492
- net_pnl: -263.4492

## Training health

7 epoch(s). Pre-clip gradient norm maximum over the run: main 40.7910, indicator 130.7559 (clip 20).
Clipped steps over the run: main 3.0000, indicator 13.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 29.0683 / 23.5672 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6591 / 2.1083 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.6508 / 13.2802 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 16.5667 / 25.1721 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.3578 / 37.6607 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 40.7910 / 130.7559 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 21.4457 / 46.2784 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.972 (corr skip/tower=0.748), h1=0.994 (corr skip/tower=0.711), h2=0.986 (corr skip/tower=0.706).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8903, long_above 0.5149, short_below 0.4930, median 0.5034. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -2.63% | -3.60 | +4.76% | 391 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.98% .. +6.24%) | +0.40% | +0.64 | | |

The random null enters at the strategy's rate (0.0404 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 18% of its seeds on net return, 22% on net Sharpe and 18% on gross return.
