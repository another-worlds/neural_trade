# Evaluation report - dev split - run `20261208T202318Z-1ba20f8e-d7c6e0eb-compact__f-8__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.4693 | 0.5107 | 0.5445 |
| accuracy | 0.5137 | 0.5257 | 0.5182 |
| balanced accuracy | 0.5137 | 0.5256 | 0.5180 |
| precision (up) | 0.5140 | 0.5292 | 0.5187 |
| recall / sensitivity (up) | 0.4830 | 0.5361 | 0.5624 |
| specificity (down) | 0.5444 | 0.5151 | 0.4736 |
| F1 (up) | 0.4980 | 0.5326 | 0.5397 |
| MCC | 0.0274 | 0.0512 | 0.0362 |
| AUC | 0.5172 | 0.5336 | 0.5284 |
| AUC unmasked (every bar that moved, no deadband) | 0.5195 | 0.5243 | 0.5238 |
| Brier | 0.2497 | 0.2491 | 0.2492 |
| ECE (positive class) | 0.0057 | 0.0057 | 0.0046 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2664 / 2519 / 3010 / 2852 | 3158 / 2810 / 2985 / 2733 | 3464 / 3214 / 2892 / 2695 |
| Gaussian readout: calls up | 0.3743 | 0.2791 | 0.4681 |
| Gaussian readout: MCC | 0.0346 | 0.0695 | 0.0631 |
| Gaussian readout: AUC | 0.5239 | 0.5395 | 0.5374 |
| Gaussian readout: Brier | 0.2499 | 0.2497 | 0.2496 |
| Gaussian readout: ECE | 0.0059 | 0.0222 | 0.0222 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.37 | 188.86 | 216.83 |
| RMSE ($), raw heads | 156.57 | 191.95 | 222.13 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.79 | 132.34 | 153.05 |
| MAE ($), raw heads | 109.53 | 134.55 | 156.03 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0005 | 0.0000 | -0.0006 |
| skill vs zero, raw heads | -0.0160 | -0.0329 | -0.0501 |
| EV, served | -0.0005 | -0.0000 | -0.0005 |
| EV, raw heads | -0.0160 | -0.0320 | -0.0495 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0155 | 0.0116 | 0.0084 |
| corr, Spearman, raw heads | 0.0390 | 0.0513 | 0.0577 |
| mean predicted ($), served | -0.04 | -0.93 | 0.50 |
| mean predicted ($), raw heads | -0.13 | -7.32 | 3.48 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.3714 | 0.2757 | 0.4685 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.2982 | 0.1277 | 0.1430 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 79.81 | 97.97 | 111.94 |
| CRPSS vs constant variance | 0.0190 | 0.0109 | 0.0165 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0291 | 0.0260 | 0.0251 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0246 | 0.0212 | 0.0205 |
| NLL | 6.3816 | 6.5999 | 6.7280 |
| PIT KS | 0.0446 | 0.0506 | 0.0440 |
| var / err^2 Spearman | 0.3181 | 0.2775 | 0.2820 |
| coverage of the 90% interval | 0.9018 | 0.9040 | 0.9061 |
| width of the 90% interval ($) | 474.11 | 587.12 | 684.54 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0068 | [-0.0217, 0.0435] | NOISE |
| h1 | 0.0292 | [-0.0116, 0.0696] | NOISE |
| h2 | 0.0302 | [-0.0072, 0.0705] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.298 / h1 0.128 / h2 0.143) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7949 | 0.4423 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.5909 | 0.6527 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.4112 | 0.2367 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6074 | 0.6017 | 0.6531 | 0.4049 |
| expected if the two signs were independent | 0.5121 | 0.4985 | 0.4975 | 0.2943 |

- P(up) unanimity (all three horizons call the same side): 0.8376

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0274 vs 0.0272 (+0.0002): beats, noise (boot z +0.04) | 0.0512 vs 0.0519 (-0.0007): does not beat, noise (boot z -0.10) | 0.0362 vs 0.0380 (-0.0018): does not beat, noise (boot z -0.23) |
| logreg_lags | direction/auc | 0.5172 vs 0.5190 (-0.0019): does not beat, noise (boot z -1.31) | 0.5336 vs 0.5338 (-0.0003): does not beat, noise (boot z -0.09) | 0.5284 vs 0.5302 (-0.0018): does not beat, noise (boot z -0.48) |
| logreg_lags | direction/brier | 0.2497 vs 0.2503 (+0.0006): beats, noise (DM z +1.32) | 0.2491 vs 0.2496 (+0.0006): beats, noise (DM z +0.81) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +0.87) |
| logreg_lags | direction/ece_pos | 0.0057 vs 0.0205 (+0.0149): beats (boot z +2.35) | 0.0057 vs 0.0132 (+0.0074): beats, noise (boot z +0.87) | 0.0046 vs 0.0240 (+0.0194): beats (boot z +2.00) |
| logreg_lags | direction/acc | 0.5137 vs 0.5135 (+0.0002): beats, noise (DM z +0.05) | 0.5257 vs 0.5263 (-0.0006): does not beat, noise (DM z -0.15) | 0.5182 vs 0.5190 (-0.0008): does not beat, noise (DM z -0.17) |
| logreg_lags | direction/bal_acc | 0.5137 vs 0.5136 (+0.0001): beats, noise (boot z +0.04) | 0.5256 vs 0.5257 (-0.0002): does not beat, noise (boot z -0.04) | 0.5180 vs 0.5186 (-0.0005): does not beat, noise (boot z -0.14) |
| contrarian | direction/mcc | 0.0274 vs 0.0360 (-0.0086): does not beat, noise (boot z -0.38) | 0.0512 vs 0.0239 (+0.0273): beats, noise (boot z +1.27) | 0.0362 vs 0.0288 (+0.0074): beats, noise (boot z +0.42) |
| contrarian | direction/auc | 0.5172 vs 0.5233 (-0.0061): does not beat, noise (boot z -0.46) | 0.5336 vs 0.5236 (+0.0100): beats, noise (boot z +0.79) | 0.5284 vs 0.5263 (+0.0022): beats, noise (boot z +0.22) |
| contrarian | direction/brier | 0.2497 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.32) | 0.2491 vs 0.2493 (+0.0002): beats, noise (DM z +0.37) | 0.2492 vs 0.2496 (+0.0004): beats, noise (DM z +0.58) |
| contrarian | direction/ece_pos | 0.0057 vs 0.0036 (-0.0020): does not beat, noise (boot z -0.30) | 0.0057 vs 0.0103 (+0.0045): beats, noise (boot z +0.56) | 0.0046 vs 0.0181 (+0.0135): beats, noise (boot z +1.51) |
| contrarian | direction/acc | 0.5137 vs 0.5180 (-0.0043): does not beat, noise (DM z -0.36) | 0.5257 vs 0.5122 (+0.0134): beats, noise (DM z +1.21) | 0.5182 vs 0.5146 (+0.0037): beats, noise (DM z +0.39) |
| contrarian | direction/bal_acc | 0.5137 vs 0.5180 (-0.0043): does not beat, noise (boot z -0.38) | 0.5256 vs 0.5119 (+0.0137): beats, noise (boot z +1.28) | 0.5180 vs 0.5144 (+0.0037): beats, noise (boot z +0.42) |
| class_prior | direction/mcc | 0.0274 vs 0.0000 (+0.0274): beats, noise (boot z +1.43) | 0.0512 vs 0.0000 (+0.0512): beats (boot z +2.20) | 0.0362 vs 0.0000 (+0.0362): beats, noise (boot z +1.50) |
| class_prior | direction/auc | 0.5172 vs 0.5000 (+0.0172): beats, noise (boot z +1.54) | 0.5336 vs 0.5000 (+0.0336): beats (boot z +2.34) | 0.5284 vs 0.5000 (+0.0284): beats, noise (boot z +1.84) |
| class_prior | direction/brier | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.66) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.36) | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.34) |
| class_prior | direction/ece_pos | 0.0057 vs 0.0015 (-0.0042): does not beat, noise (boot z -0.79) | 0.0057 vs 0.0014 (-0.0043): does not beat, noise (boot z -0.70) | 0.0046 vs 0.0022 (-0.0023): does not beat, noise (boot z -0.40) |
| class_prior | direction/acc | 0.5137 vs 0.4994 (+0.0143): beats, noise (DM z +0.88) | 0.5257 vs 0.5041 (+0.0216): beats, noise (DM z +1.17) | 0.5182 vs 0.5022 (+0.0161): beats, noise (DM z +0.84) |
| class_prior | direction/bal_acc | 0.5137 vs 0.5000 (+0.0137): beats, noise (boot z +1.43) | 0.5256 vs 0.5000 (+0.0256): beats (boot z +2.20) | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.49) |
| zero_delta | delta/rmse | 155.37 vs 155.33 (-0.04, -0.02%): does not beat, noise (DM z -0.19) | 188.86 vs 188.86 (+0.00, +0.00%): beats, noise (DM z +0.01) | 216.83 vs 216.76 (-0.06, -0.03%): does not beat, noise (DM z -0.23) |
| zero_delta | delta/mae | 108.79 vs 108.76 (-0.03, -0.03%): does not beat, noise (DM z -0.22) | 132.34 vs 132.39 (+0.05, +0.04%): beats, noise (DM z +0.47) | 153.05 vs 153.19 (+0.14, +0.09%): beats, noise (DM z +0.77) |
| mean_delta | delta/rmse | 155.37 vs 155.33 (-0.04, -0.02%): does not beat, noise (DM z -0.19) | 188.86 vs 188.86 (+0.00, +0.00%): beats, noise (DM z +0.01) | 216.83 vs 216.76 (-0.06, -0.03%): does not beat, noise (DM z -0.23) |
| mean_delta | delta/mae | 108.79 vs 108.76 (-0.03, -0.03%): does not beat, noise (DM z -0.22) | 132.34 vs 132.39 (+0.05, +0.04%): beats, noise (DM z +0.46) | 153.05 vs 153.19 (+0.14, +0.09%): beats, noise (DM z +0.77) |
| const_var | variance/crps | 79.81 vs 81.35 (+1.55, +1.90%): beats (DM z +5.49) | 97.97 vs 99.04 (+1.08, +1.09%): beats (DM z +2.60) | 111.94 vs 113.83 (+1.88, +1.65%): beats (DM z +4.43) |
| const_var | variance/nll | 6.3816 vs 6.4797 (+0.0981): beats (DM z +4.82) | 6.5999 vs 6.6737 (+0.0738): beats (DM z +2.89) | 6.7280 vs 6.8097 (+0.0817): beats (DM z +3.07) |
| const_var | variance/pit_ks | 0.0446 vs 0.0395 (-0.0051): does not beat, noise (boot z -0.99) | 0.0506 vs 0.0423 (-0.0082): does not beat, noise (boot z -1.69) | 0.0440 vs 0.0396 (-0.0044): does not beat, noise (boot z -0.77) |
| const_var | variance/corr_var_err2_spearman | 0.3181 vs 0.0000 (+0.3181): beats (boot z +12.06) | 0.2775 vs 0.0000 (+0.2775): beats (boot z +10.10) | 0.2820 vs 0.0000 (+0.2820): beats (boot z +9.73) |
| rv_gauss | variance/crps | 79.81 vs 79.35 (-0.46, -0.58%): does not beat, significantly worse (DM z -2.36) | 97.97 vs 96.94 (-1.02, -1.06%): does not beat, significantly worse (DM z -3.61) | 111.94 vs 111.50 (-0.45, -0.40%): does not beat, noise (DM z -1.36) |
| rv_gauss | variance/nll | 6.3816 vs 6.4555 (+0.0739): beats (DM z +3.09) | 6.5999 vs 6.6668 (+0.0669): beats (DM z +2.31) | 6.7280 vs 6.8028 (+0.0748): beats (DM z +2.43) |
| rv_gauss | variance/pit_ks | 0.0446 vs 0.0231 (-0.0215): does not beat, significantly worse (boot z -2.79) | 0.0506 vs 0.0246 (-0.0260): does not beat, significantly worse (boot z -3.03) | 0.0440 vs 0.0249 (-0.0192): does not beat, noise (boot z -1.95) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3181 vs 0.3149 (+0.0032): beats, noise (boot z +0.36) | 0.2775 vs 0.2873 (-0.0098): does not beat, noise (boot z -1.00) | 0.2820 vs 0.2917 (-0.0098): does not beat, noise (boot z -0.90) |
| har | variance/crps | 79.81 vs 78.99 (-0.82, -1.04%): does not beat, significantly worse (DM z -4.54) | 97.97 vs 96.47 (-1.50, -1.55%): does not beat, significantly worse (DM z -5.63) | 111.94 vs 110.97 (-0.98, -0.88%): does not beat, significantly worse (DM z -3.16) |
| har | variance/nll | 6.3816 vs 6.4020 (+0.0204): beats, noise (DM z +1.20) | 6.5999 vs 6.6089 (+0.0090): beats, noise (DM z +0.47) | 6.7280 vs 6.7439 (+0.0160): beats, noise (DM z +0.81) |
| har | variance/pit_ks | 0.0446 vs 0.0172 (-0.0274): does not beat, significantly worse (boot z -4.64) | 0.0506 vs 0.0158 (-0.0347): does not beat, significantly worse (boot z -6.14) | 0.0440 vs 0.0166 (-0.0274): does not beat, significantly worse (boot z -3.56) |
| har | variance/corr_var_err2_spearman | 0.3181 vs 0.3264 (-0.0082): does not beat, noise (boot z -0.92) | 0.2775 vs 0.2969 (-0.0194): does not beat, noise (boot z -1.81) | 0.2820 vs 0.2963 (-0.0143): does not beat, noise (boot z -1.21) |

## Backtest (costs included)

- n_trades: 420
- total_return: 0.0098
- sharpe_net: 1.1337
- sharpe_gross: 1.1337
- sortino: 1.5819
- max_drawdown: 0.0401
- hit_rate: 0.5762
- hit_rate_gross: 0.5762
- profit_factor: 1.0239
- avg_hold_bars: 12.0833
- exposure: 0.3417
- turnover: 842.7728
- fees_paid: 0.0000
- traded_notional: 8427629.7246
- breakeven_cost_bps: 0.2314
- gross_edge_per_trade_bps: 0.2641
- costs_paid: 0.0000
- gross_pnl: 97.5055
- net_pnl: 97.5055

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 12.7823, indicator 51.3732 (clip 20).
Clipped steps over the run: main 0.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 9.6256 / 1.9240 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.8709 / 4.3410 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.0915 / 1.0554 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 3.0917 / 1.9055 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.4445 / 29.8996 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 5.6550 / 24.7653 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 11.2765 / 51.3732 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 12.7823 / 28.7587 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.956 (corr skip/tower=0.243), h1=0.915 (corr skip/tower=0.223), h2=0.944 (corr skip/tower=-0.030).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.243, long_above 0.5325, short_below 0.4767, median 0.5004. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.98% | +1.13 | +4.01% | 420 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.12% .. +8.09%) | +0.05% | +0.09 | | |

The random null enters at the strategy's rate (0.0430 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 55% of its seeds on net return, 52% on net Sharpe and 55% on gross return.
