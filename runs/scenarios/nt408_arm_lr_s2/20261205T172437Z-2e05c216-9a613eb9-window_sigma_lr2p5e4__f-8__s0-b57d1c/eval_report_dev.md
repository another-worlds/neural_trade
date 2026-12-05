# Evaluation report - dev split - run `20261205T172437Z-2e05c216-9a613eb9-window_sigma_lr2p5e4__f-8__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.5548 | 0.5782 | 0.6264 |
| accuracy | 0.5250 | 0.5254 | 0.5221 |
| balanced accuracy | 0.5251 | 0.5248 | 0.5215 |
| precision (up) | 0.5220 | 0.5255 | 0.5193 |
| recall / sensitivity (up) | 0.5799 | 0.6028 | 0.6478 |
| specificity (down) | 0.4702 | 0.4468 | 0.3952 |
| F1 (up) | 0.5495 | 0.5615 | 0.5765 |
| MCC | 0.0505 | 0.0502 | 0.0445 |
| AUC | 0.5362 | 0.5433 | 0.5381 |
| AUC unmasked (every bar that moved, no deadband) | 0.5349 | 0.5329 | 0.5315 |
| Brier | 0.2489 | 0.2484 | 0.2487 |
| ECE (positive class) | 0.0059 | 0.0041 | 0.0076 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 3199 / 2929 / 2600 / 2317 | 3551 / 3206 / 2589 / 2340 | 3990 / 3693 / 2413 / 2169 |
| Gaussian readout: calls up | 0.6513 | 0.5471 | 0.5909 |
| Gaussian readout: MCC | 0.0727 | 0.0352 | 0.0512 |
| Gaussian readout: AUC | 0.5426 | 0.5308 | 0.5374 |
| Gaussian readout: Brier | 0.2492 | 0.2495 | 0.2494 |
| Gaussian readout: ECE | 0.0204 | 0.0077 | 0.0177 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.06 | 188.79 | 216.51 |
| RMSE ($), raw heads | 155.05 | 189.63 | 217.42 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.50 | 132.22 | 152.87 |
| MAE ($), raw heads | 108.43 | 132.57 | 153.03 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0035 | 0.0007 | 0.0023 |
| skill vs zero, raw heads | 0.0036 | -0.0081 | -0.0060 |
| EV, served | 0.0039 | 0.0009 | 0.0025 |
| EV, raw heads | 0.0050 | -0.0073 | -0.0033 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0718 | 0.0293 | 0.0663 |
| corr, Spearman, raw heads | 0.0703 | 0.0419 | 0.0683 |
| mean predicted ($), served | 2.17 | 1.04 | 1.39 |
| mean predicted ($), raw heads | 4.99 | 4.18 | 9.63 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.6404 | 0.5438 | 0.5853 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.4347 | 0.2492 | 0.1448 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 79.32 | 97.29 | 111.68 |
| CRPSS vs constant variance | 0.0250 | 0.0178 | 0.0189 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0291 | 0.0260 | 0.0251 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0246 | 0.0212 | 0.0205 |
| NLL | 6.3946 | 6.6052 | 6.7441 |
| PIT KS | 0.0317 | 0.0399 | 0.0375 |
| var / err^2 Spearman | 0.3079 | 0.2858 | 0.2885 |
| coverage of the 90% interval | 0.9028 | 0.9036 | 0.9059 |
| width of the 90% interval ($) | 474.47 | 587.99 | 686.14 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0353 | [0.0014, 0.0649] | WORKS |
| h1 | 0.0582 | [0.0209, 0.0960] | WORKS |
| h2 | 0.0497 | [0.0127, 0.0866] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.435 / h1 0.249 / h2 0.145) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7604 | 0.5036 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.7488 | 0.4239 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.5431 | 0.1461 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6734 | 0.7256 | 0.8047 | 0.5322 |
| expected if the two signs were independent | 0.5123 | 0.5061 | 0.5202 | 0.3172 |

- P(up) unanimity (all three horizons call the same side): 0.8684

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0505 vs 0.0272 (+0.0233): beats, noise (boot z +1.80) | 0.0502 vs 0.0519 (-0.0018): does not beat, noise (boot z -0.16) | 0.0445 vs 0.0380 (+0.0064): beats, noise (boot z +0.60) |
| logreg_lags | direction/auc | 0.5362 vs 0.5190 (+0.0171): beats (boot z +2.85) | 0.5433 vs 0.5338 (+0.0095): beats, noise (boot z +1.68) | 0.5381 vs 0.5302 (+0.0078): beats, noise (boot z +1.34) |
| logreg_lags | direction/brier | 0.2489 vs 0.2503 (+0.0014): beats (DM z +2.65) | 0.2484 vs 0.2496 (+0.0013): beats, noise (DM z +1.90) | 0.2487 vs 0.2501 (+0.0014): beats, noise (DM z +1.47) |
| logreg_lags | direction/ece_pos | 0.0059 vs 0.0205 (+0.0147): beats, noise (boot z +1.53) | 0.0041 vs 0.0132 (+0.0091): beats, noise (boot z +1.55) | 0.0076 vs 0.0240 (+0.0164): beats, noise (boot z +1.79) |
| logreg_lags | direction/acc | 0.5250 vs 0.5135 (+0.0115): beats, noise (DM z +1.87) | 0.5254 vs 0.5263 (-0.0009): does not beat, noise (DM z -0.16) | 0.5221 vs 0.5190 (+0.0030): beats, noise (DM z +0.57) |
| logreg_lags | direction/bal_acc | 0.5251 vs 0.5136 (+0.0115): beats, noise (boot z +1.79) | 0.5248 vs 0.5257 (-0.0010): does not beat, noise (boot z -0.18) | 0.5215 vs 0.5186 (+0.0029): beats, noise (boot z +0.56) |
| contrarian | direction/mcc | 0.0505 vs 0.0360 (+0.0145): beats, noise (boot z +0.67) | 0.0502 vs 0.0239 (+0.0263): beats, noise (boot z +1.24) | 0.0445 vs 0.0288 (+0.0156): beats, noise (boot z +0.93) |
| contrarian | direction/auc | 0.5362 vs 0.5233 (+0.0129): beats, noise (boot z +1.03) | 0.5433 vs 0.5236 (+0.0197): beats, noise (boot z +1.65) | 0.5381 vs 0.5263 (+0.0118): beats, noise (boot z +1.39) |
| contrarian | direction/brier | 0.2489 vs 0.2495 (+0.0006): beats, noise (DM z +1.11) | 0.2484 vs 0.2493 (+0.0010): beats, noise (DM z +1.44) | 0.2487 vs 0.2496 (+0.0009): beats, noise (DM z +1.45) |
| contrarian | direction/ece_pos | 0.0059 vs 0.0036 (-0.0023): does not beat, noise (boot z -0.34) | 0.0041 vs 0.0103 (+0.0062): beats, noise (boot z +0.86) | 0.0076 vs 0.0181 (+0.0105): beats, noise (boot z +1.15) |
| contrarian | direction/acc | 0.5250 vs 0.5180 (+0.0071): beats, noise (DM z +0.65) | 0.5254 vs 0.5122 (+0.0132): beats, noise (DM z +1.25) | 0.5221 vs 0.5146 (+0.0075): beats, noise (DM z +0.82) |
| contrarian | direction/bal_acc | 0.5251 vs 0.5180 (+0.0071): beats, noise (boot z +0.66) | 0.5248 vs 0.5119 (+0.0129): beats, noise (boot z +1.23) | 0.5215 vs 0.5144 (+0.0071): beats, noise (boot z +0.86) |
| class_prior | direction/mcc | 0.0505 vs 0.0000 (+0.0505): beats (boot z +2.39) | 0.0502 vs 0.0000 (+0.0502): beats (boot z +2.09) | 0.0445 vs 0.0000 (+0.0445): beats, noise (boot z +1.79) |
| class_prior | direction/auc | 0.5362 vs 0.5000 (+0.0362): beats (boot z +2.98) | 0.5433 vs 0.5000 (+0.0433): beats (boot z +2.92) | 0.5381 vs 0.5000 (+0.0381): beats (boot z +2.36) |
| class_prior | direction/brier | 0.2489 vs 0.2500 (+0.0011): beats, noise (DM z +1.77) | 0.2484 vs 0.2500 (+0.0016): beats (DM z +1.97) | 0.2487 vs 0.2500 (+0.0013): beats, noise (DM z +1.70) |
| class_prior | direction/ece_pos | 0.0059 vs 0.0015 (-0.0044): does not beat, noise (boot z -0.77) | 0.0041 vs 0.0014 (-0.0027): does not beat, noise (boot z -0.40) | 0.0076 vs 0.0022 (-0.0053): does not beat, noise (boot z -0.83) |
| class_prior | direction/acc | 0.5250 vs 0.4994 (+0.0256): beats, noise (DM z +1.75) | 0.5254 vs 0.5041 (+0.0213): beats, noise (DM z +1.30) | 0.5221 vs 0.5022 (+0.0199): beats, noise (DM z +1.20) |
| class_prior | direction/bal_acc | 0.5251 vs 0.5000 (+0.0251): beats (boot z +2.39) | 0.5248 vs 0.5000 (+0.0248): beats (boot z +2.09) | 0.5215 vs 0.5000 (+0.0215): beats, noise (boot z +1.78) |
| zero_delta | delta/rmse | 155.06 vs 155.33 (+0.28, +0.18%): beats, noise (DM z +1.81) | 188.79 vs 188.86 (+0.07, +0.04%): beats, noise (DM z +0.46) | 216.51 vs 216.76 (+0.25, +0.12%): beats, noise (DM z +1.69) |
| zero_delta | delta/mae | 108.50 vs 108.76 (+0.26, +0.24%): beats (DM z +2.46) | 132.22 vs 132.39 (+0.17, +0.13%): beats, noise (DM z +1.47) | 152.87 vs 153.19 (+0.32, +0.21%): beats (DM z +2.72) |
| mean_delta | delta/rmse | 155.06 vs 155.33 (+0.28, +0.18%): beats, noise (DM z +1.81) | 188.79 vs 188.86 (+0.07, +0.04%): beats, noise (DM z +0.46) | 216.51 vs 216.76 (+0.25, +0.12%): beats, noise (DM z +1.70) |
| mean_delta | delta/mae | 108.50 vs 108.76 (+0.26, +0.24%): beats (DM z +2.47) | 132.22 vs 132.39 (+0.17, +0.13%): beats, noise (DM z +1.47) | 152.87 vs 153.19 (+0.31, +0.21%): beats (DM z +2.73) |
| const_var | variance/crps | 79.32 vs 81.35 (+2.03, +2.50%): beats (DM z +6.52) | 97.29 vs 99.04 (+1.76, +1.78%): beats (DM z +3.79) | 111.68 vs 113.83 (+2.15, +1.89%): beats (DM z +3.60) |
| const_var | variance/nll | 6.3946 vs 6.4797 (+0.0852): beats (DM z +3.63) | 6.6052 vs 6.6737 (+0.0685): beats (DM z +2.22) | 6.7441 vs 6.8097 (+0.0656): beats, noise (DM z +1.79) |
| const_var | variance/pit_ks | 0.0317 vs 0.0395 (+0.0078): beats, noise (boot z +1.20) | 0.0399 vs 0.0423 (+0.0025): beats, noise (boot z +0.39) | 0.0375 vs 0.0396 (+0.0021): beats, noise (boot z +0.26) |
| const_var | variance/corr_var_err2_spearman | 0.3079 vs 0.0000 (+0.3079): beats (boot z +11.40) | 0.2858 vs 0.0000 (+0.2858): beats (boot z +9.99) | 0.2885 vs 0.0000 (+0.2885): beats (boot z +9.79) |
| rv_gauss | variance/crps | 79.32 vs 79.35 (+0.03, +0.04%): beats, noise (DM z +0.27) | 97.29 vs 96.94 (-0.35, -0.36%): does not beat, significantly worse (DM z -2.06) | 111.68 vs 111.50 (-0.18, -0.16%): does not beat, noise (DM z -0.95) |
| rv_gauss | variance/nll | 6.3946 vs 6.4555 (+0.0610): beats (DM z +3.70) | 6.6052 vs 6.6668 (+0.0616): beats (DM z +3.26) | 6.7441 vs 6.8028 (+0.0587): beats (DM z +3.03) |
| rv_gauss | variance/pit_ks | 0.0317 vs 0.0231 (-0.0086): does not beat, noise (boot z -1.19) | 0.0399 vs 0.0246 (-0.0153): does not beat, noise (boot z -1.81) | 0.0375 vs 0.0249 (-0.0127): does not beat, noise (boot z -1.24) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3079 vs 0.3149 (-0.0070): does not beat, significantly worse (boot z -2.32) | 0.2858 vs 0.2873 (-0.0015): does not beat, noise (boot z -0.86) | 0.2885 vs 0.2917 (-0.0032): does not beat, significantly worse (boot z -2.03) |
| har | variance/crps | 79.32 vs 78.99 (-0.33, -0.42%): does not beat, significantly worse (DM z -2.79) | 97.29 vs 96.47 (-0.82, -0.85%): does not beat, significantly worse (DM z -4.32) | 111.68 vs 110.97 (-0.71, -0.64%): does not beat, significantly worse (DM z -3.01) |
| har | variance/nll | 6.3946 vs 6.4020 (+0.0074): beats, noise (DM z +0.56) | 6.6052 vs 6.6089 (+0.0037): beats, noise (DM z +0.28) | 6.7441 vs 6.7439 (-0.0001): does not beat, noise (DM z -0.01) |
| har | variance/pit_ks | 0.0317 vs 0.0172 (-0.0145): does not beat, significantly worse (boot z -2.51) | 0.0399 vs 0.0158 (-0.0240): does not beat, significantly worse (boot z -3.96) | 0.0375 vs 0.0166 (-0.0209): does not beat, significantly worse (boot z -2.56) |
| har | variance/corr_var_err2_spearman | 0.3079 vs 0.3264 (-0.0185): does not beat, significantly worse (boot z -2.64) | 0.2858 vs 0.2969 (-0.0111): does not beat, noise (boot z -1.43) | 0.2885 vs 0.2963 (-0.0078): does not beat, noise (boot z -0.87) |

## Backtest (costs included)

- n_trades: 433
- total_return: 0.0406
- sharpe_net: 4.2688
- sharpe_gross: 4.2688
- sortino: 5.9220
- max_drawdown: 0.0474
- hit_rate: 0.5635
- hit_rate_gross: 0.5635
- profit_factor: 1.1027
- avg_hold_bars: 13.1709
- exposure: 0.3840
- turnover: 870.8999
- fees_paid: 0.0000
- traded_notional: 8708390.6767
- breakeven_cost_bps: 0.9327
- gross_edge_per_trade_bps: 0.9542
- costs_paid: 0.0000
- gross_pnl: 406.1263
- net_pnl: 406.1263

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 27.3815, indicator 31.9931 (clip 20).
Clipped steps over the run: main 1.0000, indicator 2.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 27.3815 / 14.3130 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.6784 / 18.3759 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.0326 / 2.6614 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 2.8920 / 6.0464 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 4.5424 / 5.1266 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 7.4482 / 8.6658 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.9508 / 31.9931 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 19.7402 / 8.0412 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.993 (corr skip/tower=0.641), h1=0.991 (corr skip/tower=0.529), h2=0.993 (corr skip/tower=0.670).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9805, long_above 0.5433, short_below 0.4702, median 0.5062. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.06% | +4.27 | +4.74% | 433 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.54% .. +7.78%) | -0.24% | -0.26 | | |

The random null enters at the strategy's rate (0.0473 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 79% of its seeds on net return, 73% on net Sharpe and 79% on gross return.
