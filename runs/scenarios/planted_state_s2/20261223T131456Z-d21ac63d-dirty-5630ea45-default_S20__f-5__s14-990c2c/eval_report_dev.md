# Evaluation report - dev split - run `20261223T131456Z-d21ac63d-dirty-5630ea45-default_S20__f-5__s14-990c2c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9341 | 10273 | 10921 |
| n_eff of the scored moves (n scored // bars ahead) | 934 | 684 | 546 |
| true up-rate | 0.5028 | 0.5047 | 0.5007 |
| calls up (predicted up-rate) | 0.4838 | 0.5262 | 0.6140 |
| accuracy | 0.5082 | 0.5204 | 0.5146 |
| balanced accuracy | 0.5083 | 0.5201 | 0.5144 |
| precision (up) | 0.5114 | 0.5239 | 0.5125 |
| recall / sensitivity (up) | 0.4920 | 0.5462 | 0.6284 |
| specificity (down) | 0.5245 | 0.4941 | 0.4005 |
| F1 (up) | 0.5015 | 0.5348 | 0.5645 |
| MCC | 0.0166 | 0.0403 | 0.0297 |
| AUC | 0.5208 | 0.5320 | 0.5206 |
| AUC unmasked (every bar that moved, no deadband) | 0.5109 | 0.5265 | 0.5147 |
| Brier | 0.2495 | 0.2489 | 0.2496 |
| ECE (positive class) | 0.0185 | 0.0041 | 0.0063 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0028 | 0.0047 | 0.0007 |
| TP / FP / TN / FN | 2311 / 2208 / 2436 / 2386 | 2832 / 2574 / 2514 / 2353 | 3436 / 3269 / 2184 / 2032 |
| Gaussian readout: calls up | 0.5943 | 0.5212 | 0.5977 |
| Gaussian readout: MCC | 0.0199 | 0.0459 | 0.0310 |
| Gaussian readout: AUC | 0.5187 | 0.5284 | 0.5140 |
| Gaussian readout: Brier | 0.2496 | 0.2494 | 0.2500 |
| Gaussian readout: ECE | 0.0045 | 0.0062 | 0.0046 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 219.12 | 276.53 | 324.51 |
| RMSE ($), raw heads | 219.75 | 278.57 | 331.45 |
| RMSE ($), zero prediction | 219.79 | 277.56 | 325.05 |
| MAE ($), served | 136.51 | 170.97 | 200.82 |
| MAE ($), raw heads | 139.25 | 176.68 | 213.21 |
| MAE ($), zero prediction | 136.68 | 171.32 | 200.84 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0061 | 0.0074 | 0.0033 |
| skill vs zero, raw heads | 0.0003 | -0.0072 | -0.0398 |
| EV, served | 0.0061 | 0.0074 | 0.0036 |
| EV, raw heads | 0.0007 | -0.0071 | -0.0341 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0948 | 0.0985 | 0.0645 |
| corr, Spearman, raw heads | 0.0423 | 0.0626 | 0.0394 |
| mean predicted ($), served | 0.72 | 0.50 | 3.43 |
| mean predicted ($), raw heads | 3.24 | 2.24 | 21.91 |
| mean realised ($) | -1.33 | -2.04 | -2.73 |
| share predicted up, raw heads | 0.6062 | 0.5324 | 0.6077 |
| share realised up | 0.5035 | 0.4995 | 0.5027 |
| shrink beta (served = beta x raw, fit on cal) | 0.2220 | 0.2233 | 0.1565 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.08 | 134.53 | 159.35 |
| CRPSS vs constant variance | 0.0783 | 0.0732 | 0.0639 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1052 | 0.1045 | 0.1031 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0989 | 0.0987 | 0.0970 |
| NLL | 6.7363 | 6.9821 | 7.1615 |
| PIT KS | 0.1011 | 0.1098 | 0.1222 |
| var / err^2 Spearman | 0.2837 | 0.2490 | 0.2417 |
| coverage of the 90% interval | 0.9167 | 0.9201 | 0.9214 |
| width of the 90% interval ($) | 690.16 | 893.50 | 1069.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0407 | [0.0081, 0.0741] | WORKS |
| h1 | 0.0374 | [0.0016, 0.0709] | WORKS |
| h2 | 0.0197 | [-0.0135, 0.0507] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.222 / h1 0.223 / h2 0.156) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7742 | 0.7766 | 0.6031 |
| abs(d h1) <= abs(d h2) | 0.7669 | 0.5470 | 0.5808 |
| full chain h0 <= h1 <= h2 | 0.5708 | 0.3726 | 0.3174 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6714 | 0.7896 | 0.7735 | 0.5499 |
| expected if the two signs were independent | 0.4972 | 0.5013 | 0.5233 | 0.3199 |

- P(up) unanimity (all three horizons call the same side): 0.7502

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0166 vs 0.0171 (-0.0005): does not beat, noise (boot z -0.04) | 0.0403 vs 0.0208 (+0.0195): beats, noise (boot z +0.92) | 0.0297 vs -0.0005 (+0.0302): beats, noise (boot z +1.27) |
| logreg_lags | direction/auc | 0.5208 vs 0.5092 (+0.0116): beats, noise (boot z +1.80) | 0.5320 vs 0.5066 (+0.0254): beats, noise (boot z +1.92) | 0.5206 vs 0.4944 (+0.0261): beats, noise (boot z +1.81) |
| logreg_lags | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.15) | 0.2489 vs 0.2503 (+0.0014): beats (DM z +1.96) | 0.2496 vs 0.2503 (+0.0008): beats, noise (DM z +1.23) |
| logreg_lags | direction/ece_pos | 0.0185 vs 0.0106 (-0.0080): does not beat, noise (boot z -1.24) | 0.0041 vs 0.0146 (+0.0105): beats, noise (boot z +1.03) | 0.0063 vs 0.0135 (+0.0072): beats, noise (boot z +0.61) |
| logreg_lags | direction/acc | 0.5082 vs 0.5078 (+0.0004): beats, noise (DM z +0.06) | 0.5204 vs 0.5067 (+0.0137): beats, noise (DM z +1.06) | 0.5146 vs 0.4995 (+0.0151): beats, noise (DM z +1.00) |
| logreg_lags | direction/bal_acc | 0.5083 vs 0.5083 (-0.0001): does not beat, noise (boot z -0.01) | 0.5201 vs 0.5090 (+0.0111): beats, noise (boot z +1.10) | 0.5144 vs 0.4998 (+0.0147): beats, noise (boot z +1.29) |
| contrarian | direction/mcc | 0.0166 vs -0.0258 (+0.0424): beats, noise (boot z +1.73) | 0.0403 vs -0.0118 (+0.0521): beats, noise (boot z +1.71) | 0.0297 vs 0.0480 (-0.0183): does not beat, noise (boot z -0.65) |
| contrarian | direction/auc | 0.5208 vs 0.4742 (+0.0467): beats (boot z +3.37) | 0.5320 vs 0.5424 (-0.0103): does not beat, noise (boot z -0.56) | 0.5206 vs 0.5486 (-0.0280): does not beat, noise (boot z -1.58) |
| contrarian | direction/brier | 0.2495 vs 0.2501 (+0.0005): beats, noise (DM z +0.76) | 0.2489 vs 0.2501 (+0.0013): beats, noise (DM z +1.53) | 0.2496 vs 0.2498 (+0.0003): beats, noise (DM z +0.39) |
| contrarian | direction/ece_pos | 0.0185 vs 0.0231 (+0.0046): beats, noise (boot z +0.42) | 0.0041 vs 0.0158 (+0.0117): beats, noise (boot z +1.01) | 0.0063 vs 0.0076 (+0.0012): beats, noise (boot z +0.13) |
| contrarian | direction/acc | 0.5082 vs 0.4875 (+0.0207): beats, noise (DM z +1.53) | 0.5204 vs 0.4943 (+0.0261): beats, noise (DM z +1.37) | 0.5146 vs 0.5073 (+0.0073): beats, noise (DM z +0.32) |
| contrarian | direction/bal_acc | 0.5083 vs 0.4890 (+0.0193): beats, noise (boot z +1.71) | 0.5201 vs 0.4990 (+0.0212): beats, noise (boot z +1.87) | 0.5144 vs 0.5079 (+0.0065): beats, noise (boot z +0.56) |
| class_prior | direction/mcc | 0.0166 vs 0.0000 (+0.0166): beats, noise (boot z +0.87) | 0.0403 vs 0.0000 (+0.0403): beats, noise (boot z +1.75) | 0.0297 vs 0.0000 (+0.0297): beats, noise (boot z +1.20) |
| class_prior | direction/auc | 0.5208 vs 0.5000 (+0.0208): beats, noise (boot z +1.72) | 0.5320 vs 0.5000 (+0.0320): beats (boot z +2.24) | 0.5206 vs 0.5000 (+0.0206): beats, noise (boot z +1.36) |
| class_prior | direction/brier | 0.2495 vs 0.2501 (+0.0005): beats, noise (DM z +0.69) | 0.2489 vs 0.2502 (+0.0013): beats, noise (DM z +1.61) | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +0.72) |
| class_prior | direction/ece_pos | 0.0185 vs 0.0080 (-0.0105): does not beat, noise (boot z -1.11) | 0.0041 vs 0.0147 (+0.0106): beats, noise (boot z +0.93) | 0.0063 vs 0.0076 (+0.0013): beats, noise (boot z +0.11) |
| class_prior | direction/acc | 0.5082 vs 0.4972 (+0.0110): beats, noise (DM z +0.68) | 0.5204 vs 0.4953 (+0.0251): beats, noise (DM z +1.31) | 0.5146 vs 0.4993 (+0.0153): beats, noise (DM z +0.66) |
| class_prior | direction/bal_acc | 0.5083 vs 0.5000 (+0.0083): beats, noise (boot z +0.87) | 0.5201 vs 0.5000 (+0.0201): beats, noise (boot z +1.75) | 0.5144 vs 0.5000 (+0.0144): beats, noise (boot z +1.20) |
| zero_delta | delta/rmse | 219.12 vs 219.79 (+0.67, +0.30%): beats (DM z +2.47) | 276.53 vs 277.56 (+1.03, +0.37%): beats (DM z +2.65) | 324.51 vs 325.05 (+0.54, +0.17%): beats, noise (DM z +1.46) |
| zero_delta | delta/mae | 136.51 vs 136.68 (+0.17, +0.12%): beats, noise (DM z +1.09) | 170.97 vs 171.32 (+0.35, +0.20%): beats, noise (DM z +1.28) | 200.82 vs 200.84 (+0.02, +0.01%): beats, noise (DM z +0.08) |
| mean_delta | delta/rmse | 219.12 vs 219.78 (+0.66, +0.30%): beats (DM z +2.47) | 276.53 vs 277.56 (+1.02, +0.37%): beats (DM z +2.65) | 324.51 vs 325.04 (+0.53, +0.16%): beats, noise (DM z +1.40) |
| mean_delta | delta/mae | 136.51 vs 136.69 (+0.18, +0.13%): beats, noise (DM z +1.13) | 170.97 vs 171.33 (+0.35, +0.21%): beats, noise (DM z +1.28) | 200.82 vs 200.85 (+0.04, +0.02%): beats, noise (DM z +0.11) |
| const_var | variance/crps | 106.08 vs 115.09 (+9.01, +7.83%): beats (DM z +18.26) | 134.53 vs 145.16 (+10.63, +7.32%): beats (DM z +15.19) | 159.35 vs 170.22 (+10.87, +6.39%): beats (DM z +11.81) |
| const_var | variance/nll | 6.7363 vs 6.8693 (+0.1330): beats (DM z +2.48) | 6.9821 vs 7.1031 (+0.1210): beats (DM z +2.55) | 7.1615 vs 7.2617 (+0.1002): beats (DM z +2.05) |
| const_var | variance/pit_ks | 0.1011 vs 0.1528 (+0.0517): beats (boot z +10.64) | 0.1098 vs 0.1571 (+0.0473): beats (boot z +10.44) | 0.1222 vs 0.1603 (+0.0382): beats (boot z +6.59) |
| const_var | variance/corr_var_err2_spearman | 0.2837 vs 0.0000 (+0.2837): beats (boot z +11.84) | 0.2490 vs 0.0000 (+0.2490): beats (boot z +9.16) | 0.2417 vs 0.0000 (+0.2417): beats (boot z +7.85) |
| rv_gauss | variance/crps | 106.08 vs 103.71 (-2.37, -2.29%): does not beat, significantly worse (DM z -5.86) | 134.53 vs 130.84 (-3.70, -2.82%): does not beat, significantly worse (DM z -5.92) | 159.35 vs 153.71 (-5.64, -3.67%): does not beat, significantly worse (DM z -6.84) |
| rv_gauss | variance/nll | 6.7363 vs 6.8544 (+0.1181): beats (DM z +2.83) | 6.9821 vs 7.1382 (+0.1561): beats (DM z +2.44) | 7.1615 vs 7.3246 (+0.1631): beats (DM z +2.08) |
| rv_gauss | variance/pit_ks | 0.1011 vs 0.0351 (-0.0660): does not beat, significantly worse (boot z -17.04) | 0.1098 vs 0.0360 (-0.0738): does not beat, significantly worse (boot z -13.97) | 0.1222 vs 0.0403 (-0.0819): does not beat, significantly worse (boot z -14.64) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2837 vs 0.2633 (+0.0204): beats (boot z +2.10) | 0.2490 vs 0.2452 (+0.0038): beats, noise (boot z +0.34) | 0.2417 vs 0.2405 (+0.0012): beats, noise (boot z +0.11) |
| har | variance/crps | 106.08 vs 102.98 (-3.10, -3.01%): does not beat, significantly worse (DM z -9.01) | 134.53 vs 129.99 (-4.54, -3.50%): does not beat, significantly worse (DM z -8.64) | 159.35 vs 152.67 (-6.68, -4.38%): does not beat, significantly worse (DM z -9.70) |
| har | variance/nll | 6.7363 vs 6.7783 (+0.0420): beats, noise (DM z +1.29) | 6.9821 vs 7.0418 (+0.0596): beats, noise (DM z +1.25) | 7.1615 vs 7.2187 (+0.0573): beats, noise (DM z +1.00) |
| har | variance/pit_ks | 0.1011 vs 0.0426 (-0.0585): does not beat, significantly worse (boot z -18.01) | 0.1098 vs 0.0447 (-0.0651): does not beat, significantly worse (boot z -15.71) | 0.1222 vs 0.0503 (-0.0719): does not beat, significantly worse (boot z -15.71) |
| har | variance/corr_var_err2_spearman | 0.2837 vs 0.2960 (-0.0123): does not beat, noise (boot z -1.43) | 0.2490 vs 0.2686 (-0.0197): does not beat, significantly worse (boot z -1.98) | 0.2417 vs 0.2608 (-0.0191): does not beat, noise (boot z -1.83) |

## Backtest (costs included)

- n_trades: 447
- total_return: 0.1634
- sharpe_net: 20.5127
- sharpe_gross: 20.5127
- sortino: 31.1642
- max_drawdown: 0.0209
- hit_rate: 0.5168
- hit_rate_gross: 0.5168
- profit_factor: 1.5548
- avg_hold_bars: 8.9620
- exposure: 0.2697
- turnover: 958.5413
- fees_paid: 0.0000
- traded_notional: 9585305.1610
- breakeven_cost_bps: 3.4099
- gross_edge_per_trade_bps: 3.4173
- costs_paid: 0.0000
- gross_pnl: 1634.2357
- net_pnl: 1634.2357

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 141.8171, indicator 367.0841 (clip 20).
Clipped steps over the run: main 4.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 18.4685 / 2.5223 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3269.0000 / 3579.0000 / 3758.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3072 / 2.2243 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3306.0000 / 3530.0000 / 3798.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.9414 / 2.4096 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3278.0000 / 3529.0000 / 3757.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.0522 / 7.9205 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3903.0000 / 4287.0000 / 4563.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.1401 / 14.3707 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3267.0000 / 3530.0000 / 3805.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.8692 / 43.9940 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3259.0000 / 3532.0000 / 3744.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 141.8171 / 367.0841 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 3394.0000 / 3706.0000 / 3922.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 79.5545 / 155.2437 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3302.0000 / 3631.0000 / 3833.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 34.9590 / 133.9058 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3283.0000 / 3569.0000 / 3752.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.735 (corr skip/tower=0.214), h1=0.256 (corr skip/tower=0.131), h2=0.260 (corr skip/tower=0.158).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8292, long_above 0.5412, short_below 0.4629, median 0.5028. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +16.34% | +20.51 | +2.09% | 447 |
| buy and hold | -1.76% | -1.42 | +9.65% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.86% .. +5.83%) | -0.18% | -0.35 | | |

The random null enters at the strategy's rate (0.0412 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 100% on net Sharpe and 100% on gross return.
