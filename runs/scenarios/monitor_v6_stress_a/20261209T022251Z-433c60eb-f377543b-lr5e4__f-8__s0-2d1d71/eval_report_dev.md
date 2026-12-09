# Evaluation report - dev split - run `20261209T022251Z-433c60eb-f377543b-lr5e4__f-8__s0-2d1d71`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.5253 | 0.4599 | 0.4459 |
| accuracy | 0.5149 | 0.5200 | 0.5165 |
| balanced accuracy | 0.5149 | 0.5204 | 0.5167 |
| precision (up) | 0.5136 | 0.5262 | 0.5209 |
| recall / sensitivity (up) | 0.5402 | 0.4801 | 0.4626 |
| specificity (down) | 0.4896 | 0.5607 | 0.5709 |
| F1 (up) | 0.5266 | 0.5021 | 0.4900 |
| MCC | 0.0299 | 0.0408 | 0.0337 |
| AUC | 0.5205 | 0.5332 | 0.5318 |
| AUC unmasked (every bar that moved, no deadband) | 0.5223 | 0.5238 | 0.5267 |
| Brier | 0.2495 | 0.2491 | 0.2489 |
| ECE (positive class) | 0.0043 | 0.0040 | 0.0060 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2980 / 2822 / 2707 / 2536 | 2828 / 2546 / 3249 / 3063 | 2849 / 2620 / 3486 / 3310 |
| Gaussian readout: calls up | 0.5238 | 0.3456 | 0.3338 |
| Gaussian readout: MCC | 0.0330 | 0.0468 | 0.0664 |
| Gaussian readout: AUC | 0.5276 | 0.5292 | 0.5395 |
| Gaussian readout: Brier | 0.2497 | 0.2498 | 0.2498 |
| Gaussian readout: ECE | 0.0088 | 0.0172 | 0.0269 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.29 | 188.82 | 216.68 |
| RMSE ($), raw heads | 157.36 | 192.70 | 221.80 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.69 | 132.34 | 153.09 |
| MAE ($), raw heads | 109.89 | 135.17 | 157.42 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0006 | 0.0004 | 0.0008 |
| skill vs zero, raw heads | -0.0262 | -0.0411 | -0.0470 |
| EV, served | 0.0006 | 0.0004 | 0.0008 |
| EV, raw heads | -0.0250 | -0.0405 | -0.0432 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0251 | 0.0255 | 0.0497 |
| corr, Spearman, raw heads | 0.0413 | 0.0334 | 0.0618 |
| mean predicted ($), served | 0.61 | -0.28 | -0.49 |
| mean predicted ($), raw heads | 4.57 | -5.92 | -15.41 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.5173 | 0.3355 | 0.3216 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.1339 | 0.0466 | 0.0320 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.07 | 97.99 | 112.05 |
| CRPSS vs constant variance | 0.0157 | 0.0106 | 0.0156 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0291 | 0.0260 | 0.0251 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0246 | 0.0212 | 0.0205 |
| NLL | 6.3881 | 6.6065 | 6.7354 |
| PIT KS | 0.0532 | 0.0533 | 0.0410 |
| var / err^2 Spearman | 0.3087 | 0.2678 | 0.2693 |
| coverage of the 90% interval | 0.9019 | 0.9038 | 0.9063 |
| width of the 90% interval ($) | 474.06 | 586.86 | 686.27 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0107 | [-0.0202, 0.0457] | NOISE |
| h1 | 0.0408 | [0.0019, 0.0805] | WORKS |
| h2 | 0.0373 | [-0.0009, 0.0785] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.134 / h1 0.047 / h2 0.032) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7907 | 0.3244 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.8059 | 0.5417 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.6332 | 0.2029 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6760 | 0.7210 | 0.7437 | 0.5229 |
| expected if the two signs were independent | 0.5005 | 0.5160 | 0.5219 | 0.3155 |

- P(up) unanimity (all three horizons call the same side): 0.8255

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0299 vs 0.0272 (+0.0027): beats, noise (boot z +0.62) | 0.0408 vs 0.0519 (-0.0111): does not beat, noise (boot z -1.11) | 0.0337 vs 0.0380 (-0.0044): does not beat, noise (boot z -0.31) |
| logreg_lags | direction/auc | 0.5205 vs 0.5190 (+0.0015): beats, noise (boot z +0.94) | 0.5332 vs 0.5338 (-0.0007): does not beat, noise (boot z -0.22) | 0.5318 vs 0.5302 (+0.0016): beats, noise (boot z +0.44) |
| logreg_lags | direction/brier | 0.2495 vs 0.2503 (+0.0007): beats, noise (DM z +1.60) | 0.2491 vs 0.2496 (+0.0006): beats, noise (DM z +0.90) | 0.2489 vs 0.2501 (+0.0012): beats, noise (DM z +1.19) |
| logreg_lags | direction/ece_pos | 0.0043 vs 0.0205 (+0.0163): beats (boot z +2.44) | 0.0040 vs 0.0132 (+0.0092): beats, noise (boot z +1.15) | 0.0060 vs 0.0240 (+0.0179): beats, noise (boot z +1.69) |
| logreg_lags | direction/acc | 0.5149 vs 0.5135 (+0.0014): beats, noise (DM z +0.63) | 0.5200 vs 0.5263 (-0.0062): does not beat, noise (DM z -0.99) | 0.5165 vs 0.5190 (-0.0025): does not beat, noise (DM z -0.28) |
| logreg_lags | direction/bal_acc | 0.5149 vs 0.5136 (+0.0014): beats, noise (boot z +0.63) | 0.5204 vs 0.5257 (-0.0054): does not beat, noise (boot z -1.08) | 0.5167 vs 0.5186 (-0.0018): does not beat, noise (boot z -0.26) |
| contrarian | direction/mcc | 0.0299 vs 0.0360 (-0.0061): does not beat, noise (boot z -0.27) | 0.0408 vs 0.0239 (+0.0170): beats, noise (boot z +0.72) | 0.0337 vs 0.0288 (+0.0048): beats, noise (boot z +0.24) |
| contrarian | direction/auc | 0.5205 vs 0.5233 (-0.0028): does not beat, noise (boot z -0.21) | 0.5332 vs 0.5236 (+0.0096): beats, noise (boot z +0.73) | 0.5318 vs 0.5263 (+0.0056): beats, noise (boot z +0.54) |
| contrarian | direction/brier | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.09) | 0.2491 vs 0.2493 (+0.0003): beats, noise (DM z +0.39) | 0.2489 vs 0.2496 (+0.0007): beats, noise (DM z +1.00) |
| contrarian | direction/ece_pos | 0.0043 vs 0.0036 (-0.0006): does not beat, noise (boot z -0.10) | 0.0040 vs 0.0103 (+0.0063): beats, noise (boot z +0.87) | 0.0060 vs 0.0181 (+0.0121): beats, noise (boot z +1.47) |
| contrarian | direction/acc | 0.5149 vs 0.5180 (-0.0031): does not beat, noise (DM z -0.26) | 0.5200 vs 0.5122 (+0.0078): beats, noise (DM z +0.65) | 0.5165 vs 0.5146 (+0.0020): beats, noise (DM z +0.17) |
| contrarian | direction/bal_acc | 0.5149 vs 0.5180 (-0.0031): does not beat, noise (boot z -0.27) | 0.5204 vs 0.5119 (+0.0085): beats, noise (boot z +0.72) | 0.5167 vs 0.5144 (+0.0024): beats, noise (boot z +0.24) |
| class_prior | direction/mcc | 0.0299 vs 0.0000 (+0.0299): beats, noise (boot z +1.57) | 0.0408 vs 0.0000 (+0.0408): beats, noise (boot z +1.73) | 0.0337 vs 0.0000 (+0.0337): beats, noise (boot z +1.32) |
| class_prior | direction/auc | 0.5205 vs 0.5000 (+0.0205): beats, noise (boot z +1.82) | 0.5332 vs 0.5000 (+0.0332): beats (boot z +2.31) | 0.5318 vs 0.5000 (+0.0318): beats (boot z +1.97) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.90) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.29) | 0.2489 vs 0.2500 (+0.0011): beats, noise (DM z +1.49) |
| class_prior | direction/ece_pos | 0.0043 vs 0.0015 (-0.0028): does not beat, noise (boot z -0.57) | 0.0040 vs 0.0014 (-0.0026): does not beat, noise (boot z -0.46) | 0.0060 vs 0.0022 (-0.0038): does not beat, noise (boot z -0.55) |
| class_prior | direction/acc | 0.5149 vs 0.4994 (+0.0155): beats, noise (DM z +1.02) | 0.5200 vs 0.5041 (+0.0159): beats, noise (DM z +0.81) | 0.5165 vs 0.5022 (+0.0143): beats, noise (DM z +0.65) |
| class_prior | direction/bal_acc | 0.5149 vs 0.5000 (+0.0149): beats, noise (boot z +1.57) | 0.5204 vs 0.5000 (+0.0204): beats, noise (boot z +1.73) | 0.5167 vs 0.5000 (+0.0167): beats, noise (boot z +1.32) |
| zero_delta | delta/rmse | 155.29 vs 155.33 (+0.04, +0.03%): beats, noise (DM z +0.40) | 188.82 vs 188.86 (+0.04, +0.02%): beats, noise (DM z +0.70) | 216.68 vs 216.76 (+0.09, +0.04%): beats, noise (DM z +1.47) |
| zero_delta | delta/mae | 108.69 vs 108.76 (+0.08, +0.07%): beats, noise (DM z +1.05) | 132.34 vs 132.39 (+0.06, +0.04%): beats, noise (DM z +1.26) | 153.09 vs 153.19 (+0.09, +0.06%): beats, noise (DM z +1.92) |
| mean_delta | delta/rmse | 155.29 vs 155.33 (+0.04, +0.03%): beats, noise (DM z +0.40) | 188.82 vs 188.86 (+0.04, +0.02%): beats, noise (DM z +0.70) | 216.68 vs 216.76 (+0.09, +0.04%): beats, noise (DM z +1.48) |
| mean_delta | delta/mae | 108.69 vs 108.76 (+0.08, +0.07%): beats, noise (DM z +1.05) | 132.34 vs 132.39 (+0.06, +0.04%): beats, noise (DM z +1.25) | 153.09 vs 153.19 (+0.09, +0.06%): beats, noise (DM z +1.90) |
| const_var | variance/crps | 80.07 vs 81.35 (+1.28, +1.57%): beats (DM z +5.65) | 97.99 vs 99.04 (+1.05, +1.06%): beats (DM z +3.14) | 112.05 vs 113.83 (+1.78, +1.56%): beats (DM z +4.30) |
| const_var | variance/nll | 6.3881 vs 6.4797 (+0.0917): beats (DM z +5.39) | 6.6065 vs 6.6737 (+0.0672): beats (DM z +3.28) | 6.7354 vs 6.8097 (+0.0743): beats (DM z +3.01) |
| const_var | variance/pit_ks | 0.0532 vs 0.0395 (-0.0137): does not beat, significantly worse (boot z -2.84) | 0.0533 vs 0.0423 (-0.0110): does not beat, significantly worse (boot z -2.04) | 0.0410 vs 0.0396 (-0.0015): does not beat, noise (boot z -0.23) |
| const_var | variance/corr_var_err2_spearman | 0.3087 vs 0.0000 (+0.3087): beats (boot z +11.74) | 0.2678 vs 0.0000 (+0.2678): beats (boot z +9.93) | 0.2693 vs 0.0000 (+0.2693): beats (boot z +9.19) |
| rv_gauss | variance/crps | 80.07 vs 79.35 (-0.72, -0.91%): does not beat, significantly worse (DM z -3.59) | 97.99 vs 96.94 (-1.05, -1.08%): does not beat, significantly worse (DM z -3.54) | 112.05 vs 111.50 (-0.56, -0.50%): does not beat, noise (DM z -1.76) |
| rv_gauss | variance/nll | 6.3881 vs 6.4555 (+0.0675): beats (DM z +2.46) | 6.6065 vs 6.6668 (+0.0603): beats, noise (DM z +1.94) | 6.7354 vs 6.8028 (+0.0674): beats (DM z +2.16) |
| rv_gauss | variance/pit_ks | 0.0532 vs 0.0231 (-0.0301): does not beat, significantly worse (boot z -3.88) | 0.0533 vs 0.0246 (-0.0287): does not beat, significantly worse (boot z -3.32) | 0.0410 vs 0.0249 (-0.0162): does not beat, noise (boot z -1.62) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3087 vs 0.3149 (-0.0062): does not beat, noise (boot z -0.63) | 0.2678 vs 0.2873 (-0.0195): does not beat, noise (boot z -1.48) | 0.2693 vs 0.2917 (-0.0225): does not beat, noise (boot z -1.71) |
| har | variance/crps | 80.07 vs 78.99 (-1.09, -1.37%): does not beat, significantly worse (DM z -5.89) | 97.99 vs 96.47 (-1.52, -1.58%): does not beat, significantly worse (DM z -5.61) | 112.05 vs 110.97 (-1.08, -0.98%): does not beat, significantly worse (DM z -3.71) |
| har | variance/nll | 6.3881 vs 6.4020 (+0.0139): beats, noise (DM z +0.67) | 6.6065 vs 6.6089 (+0.0024): beats, noise (DM z +0.10) | 6.7354 vs 6.7439 (+0.0086): beats, noise (DM z +0.41) |
| har | variance/pit_ks | 0.0532 vs 0.0172 (-0.0360): does not beat, significantly worse (boot z -5.67) | 0.0533 vs 0.0158 (-0.0375): does not beat, significantly worse (boot z -5.56) | 0.0410 vs 0.0166 (-0.0244): does not beat, significantly worse (boot z -3.08) |
| har | variance/corr_var_err2_spearman | 0.3087 vs 0.3264 (-0.0176): does not beat, noise (boot z -1.93) | 0.2678 vs 0.2969 (-0.0291): does not beat, significantly worse (boot z -2.25) | 0.2693 vs 0.2963 (-0.0271): does not beat, significantly worse (boot z -1.99) |

## Backtest (costs included)

- n_trades: 416
- total_return: 0.0453
- sharpe_net: 4.5419
- sharpe_gross: 4.5419
- sortino: 6.3714
- max_drawdown: 0.0353
- hit_rate: 0.5721
- hit_rate_gross: 0.5721
- profit_factor: 1.1070
- avg_hold_bars: 12.1659
- exposure: 0.3408
- turnover: 848.0550
- fees_paid: 0.0000
- traded_notional: 8480280.5841
- breakeven_cost_bps: 1.0677
- gross_edge_per_trade_bps: 1.1030
- costs_paid: 0.0000
- gross_pnl: 452.7331
- net_pnl: 452.7331

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 30.9061, indicator 101.9627 (clip 20).
Clipped steps over the run: main 8.0000, indicator 21.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9061 / 9.2882 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.8439 / 2.8893 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.5351 / 19.1412 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.5097 / 101.7692 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.1472 / 28.3943 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.8346 / 84.5269 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 12.9244 / 27.4332 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 28.3435 / 92.0042 | 2.0000 / 7.0000 | 4.7% / 16.3% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 26.2139 / 101.9627 | 4.0000 / 5.0000 | 9.3% / 11.6% | 0.0000 | 3000.0000 / 3343.0000 / 3575.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.941 (corr skip/tower=0.495), h1=0.883 (corr skip/tower=0.335), h2=0.868 (corr skip/tower=0.434).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.232, long_above 0.5342, short_below 0.4759, median 0.4992. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.53% | +4.54 | +3.53% | 416 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.64% .. +7.02%) | +0.04% | +0.08 | | |

The random null enters at the strategy's rate (0.0425 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 83% of its seeds on net return, 80% on net Sharpe and 83% on gross return.
