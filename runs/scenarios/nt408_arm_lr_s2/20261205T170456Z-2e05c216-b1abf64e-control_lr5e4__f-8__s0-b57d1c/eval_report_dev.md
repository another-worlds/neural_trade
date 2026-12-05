# Evaluation report - dev split - run `20261205T170456Z-2e05c216-b1abf64e-control_lr5e4__f-8__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.5268 | 0.4588 | 0.4466 |
| accuracy | 0.5150 | 0.5207 | 0.5174 |
| balanced accuracy | 0.5150 | 0.5210 | 0.5176 |
| precision (up) | 0.5137 | 0.5270 | 0.5219 |
| recall / sensitivity (up) | 0.5419 | 0.4797 | 0.4642 |
| specificity (down) | 0.4882 | 0.5624 | 0.5711 |
| F1 (up) | 0.5274 | 0.5023 | 0.4914 |
| MCC | 0.0301 | 0.0422 | 0.0355 |
| AUC | 0.5203 | 0.5339 | 0.5322 |
| AUC unmasked (every bar that moved, no deadband) | 0.5221 | 0.5244 | 0.5269 |
| Brier | 0.2495 | 0.2490 | 0.2489 |
| ECE (positive class) | 0.0041 | 0.0040 | 0.0050 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2989 / 2830 / 2699 / 2527 | 2826 / 2536 / 3259 / 3065 | 2859 / 2619 / 3487 / 3300 |
| Gaussian readout: calls up | 0.5224 | 0.3524 | 0.3380 |
| Gaussian readout: MCC | 0.0386 | 0.0534 | 0.0676 |
| Gaussian readout: AUC | 0.5264 | 0.5304 | 0.5397 |
| Gaussian readout: Brier | 0.2497 | 0.2498 | 0.2499 |
| Gaussian readout: ECE | 0.0124 | 0.0212 | 0.0298 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.29 | 188.82 | 216.73 |
| RMSE ($), raw heads | 157.33 | 192.46 | 221.55 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.69 | 132.34 | 153.14 |
| MAE ($), raw heads | 109.90 | 134.96 | 157.12 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0006 | 0.0005 | 0.0003 |
| skill vs zero, raw heads | -0.0258 | -0.0384 | -0.0447 |
| EV, served | 0.0006 | 0.0005 | 0.0003 |
| EV, raw heads | -0.0247 | -0.0380 | -0.0412 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0249 | 0.0300 | 0.0502 |
| corr, Spearman, raw heads | 0.0407 | 0.0381 | 0.0640 |
| mean predicted ($), served | 0.53 | -0.22 | -0.20 |
| mean predicted ($), raw heads | 4.32 | -5.59 | -14.68 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.5171 | 0.3439 | 0.3270 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.1226 | 0.0397 | 0.0133 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.06 | 97.99 | 112.06 |
| CRPSS vs constant variance | 0.0159 | 0.0107 | 0.0156 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0291 | 0.0260 | 0.0251 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0246 | 0.0212 | 0.0205 |
| NLL | 6.3872 | 6.6052 | 6.7335 |
| PIT KS | 0.0523 | 0.0540 | 0.0424 |
| var / err^2 Spearman | 0.3110 | 0.2702 | 0.2712 |
| coverage of the 90% interval | 0.9020 | 0.9038 | 0.9060 |
| width of the 90% interval ($) | 473.98 | 586.92 | 685.79 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0075 | [-0.0236, 0.0402] | NOISE |
| h1 | 0.0447 | [0.0067, 0.0847] | WORKS |
| h2 | 0.0352 | [-0.0021, 0.0761] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.123 / h1 0.040 / h2 0.013) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7902 | 0.2980 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.7976 | 0.1755 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.6239 | 0.0467 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6657 | 0.7208 | 0.7485 | 0.5196 |
| expected if the two signs were independent | 0.5005 | 0.5155 | 0.5208 | 0.3157 |

- P(up) unanimity (all three horizons call the same side): 0.8269

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0301 vs 0.0272 (+0.0029): beats, noise (boot z +0.67) | 0.0422 vs 0.0519 (-0.0097): does not beat, noise (boot z -0.97) | 0.0355 vs 0.0380 (-0.0026): does not beat, noise (boot z -0.18) |
| logreg_lags | direction/auc | 0.5203 vs 0.5190 (+0.0013): beats, noise (boot z +0.82) | 0.5339 vs 0.5338 (+0.0001): beats, noise (boot z +0.02) | 0.5322 vs 0.5302 (+0.0019): beats, noise (boot z +0.54) |
| logreg_lags | direction/brier | 0.2495 vs 0.2503 (+0.0007): beats, noise (DM z +1.59) | 0.2490 vs 0.2496 (+0.0006): beats, noise (DM z +0.96) | 0.2489 vs 0.2501 (+0.0012): beats, noise (DM z +1.22) |
| logreg_lags | direction/ece_pos | 0.0041 vs 0.0205 (+0.0165): beats (boot z +2.45) | 0.0040 vs 0.0132 (+0.0092): beats, noise (boot z +1.14) | 0.0050 vs 0.0240 (+0.0189): beats, noise (boot z +1.77) |
| logreg_lags | direction/acc | 0.5150 vs 0.5135 (+0.0014): beats, noise (DM z +0.68) | 0.5207 vs 0.5263 (-0.0056): does not beat, noise (DM z -0.89) | 0.5174 vs 0.5190 (-0.0016): does not beat, noise (DM z -0.18) |
| logreg_lags | direction/bal_acc | 0.5150 vs 0.5136 (+0.0014): beats, noise (boot z +0.67) | 0.5210 vs 0.5257 (-0.0047): does not beat, noise (boot z -0.94) | 0.5176 vs 0.5186 (-0.0009): does not beat, noise (boot z -0.14) |
| contrarian | direction/mcc | 0.0301 vs 0.0360 (-0.0059): does not beat, noise (boot z -0.26) | 0.0422 vs 0.0239 (+0.0184): beats, noise (boot z +0.78) | 0.0355 vs 0.0288 (+0.0066): beats, noise (boot z +0.33) |
| contrarian | direction/auc | 0.5203 vs 0.5233 (-0.0030): does not beat, noise (boot z -0.22) | 0.5339 vs 0.5236 (+0.0103): beats, noise (boot z +0.79) | 0.5322 vs 0.5263 (+0.0059): beats, noise (boot z +0.57) |
| contrarian | direction/brier | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.10) | 0.2490 vs 0.2493 (+0.0003): beats, noise (DM z +0.44) | 0.2489 vs 0.2496 (+0.0007): beats, noise (DM z +1.03) |
| contrarian | direction/ece_pos | 0.0041 vs 0.0036 (-0.0004): does not beat, noise (boot z -0.07) | 0.0040 vs 0.0103 (+0.0062): beats, noise (boot z +0.86) | 0.0050 vs 0.0181 (+0.0131): beats, noise (boot z +1.56) |
| contrarian | direction/acc | 0.5150 vs 0.5180 (-0.0030): does not beat, noise (DM z -0.26) | 0.5207 vs 0.5122 (+0.0085): beats, noise (DM z +0.71) | 0.5174 vs 0.5146 (+0.0029): beats, noise (DM z +0.25) |
| contrarian | direction/bal_acc | 0.5150 vs 0.5180 (-0.0030): does not beat, noise (boot z -0.26) | 0.5210 vs 0.5119 (+0.0092): beats, noise (boot z +0.78) | 0.5176 vs 0.5144 (+0.0033): beats, noise (boot z +0.33) |
| class_prior | direction/mcc | 0.0301 vs 0.0000 (+0.0301): beats, noise (boot z +1.58) | 0.0422 vs 0.0000 (+0.0422): beats, noise (boot z +1.78) | 0.0355 vs 0.0000 (+0.0355): beats, noise (boot z +1.38) |
| class_prior | direction/auc | 0.5203 vs 0.5000 (+0.0203): beats, noise (boot z +1.80) | 0.5339 vs 0.5000 (+0.0339): beats (boot z +2.35) | 0.5322 vs 0.5000 (+0.0322): beats (boot z +1.99) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.89) | 0.2490 vs 0.2500 (+0.0010): beats, noise (DM z +1.32) | 0.2489 vs 0.2500 (+0.0011): beats, noise (DM z +1.50) |
| class_prior | direction/ece_pos | 0.0041 vs 0.0015 (-0.0026): does not beat, noise (boot z -0.52) | 0.0040 vs 0.0014 (-0.0026): does not beat, noise (boot z -0.46) | 0.0050 vs 0.0022 (-0.0028): does not beat, noise (boot z -0.41) |
| class_prior | direction/acc | 0.5150 vs 0.4994 (+0.0156): beats, noise (DM z +1.02) | 0.5207 vs 0.5041 (+0.0166): beats, noise (DM z +0.84) | 0.5174 vs 0.5022 (+0.0152): beats, noise (DM z +0.69) |
| class_prior | direction/bal_acc | 0.5150 vs 0.5000 (+0.0150): beats, noise (boot z +1.58) | 0.5210 vs 0.5000 (+0.0210): beats, noise (boot z +1.78) | 0.5176 vs 0.5000 (+0.0176): beats, noise (boot z +1.38) |
| zero_delta | delta/rmse | 155.29 vs 155.33 (+0.04, +0.03%): beats, noise (DM z +0.43) | 188.82 vs 188.86 (+0.04, +0.02%): beats, noise (DM z +0.87) | 216.73 vs 216.76 (+0.04, +0.02%): beats, noise (DM z +1.58) |
| zero_delta | delta/mae | 108.69 vs 108.76 (+0.07, +0.06%): beats, noise (DM z +1.04) | 132.34 vs 132.39 (+0.06, +0.04%): beats, noise (DM z +1.50) | 153.14 vs 153.19 (+0.04, +0.03%): beats (DM z +2.10) |
| mean_delta | delta/rmse | 155.29 vs 155.33 (+0.04, +0.03%): beats, noise (DM z +0.43) | 188.82 vs 188.86 (+0.05, +0.02%): beats, noise (DM z +0.87) | 216.73 vs 216.76 (+0.04, +0.02%): beats, noise (DM z +1.59) |
| mean_delta | delta/mae | 108.69 vs 108.76 (+0.07, +0.06%): beats, noise (DM z +1.04) | 132.34 vs 132.39 (+0.06, +0.04%): beats, noise (DM z +1.49) | 153.14 vs 153.19 (+0.04, +0.03%): beats (DM z +2.05) |
| const_var | variance/crps | 80.06 vs 81.35 (+1.29, +1.59%): beats (DM z +5.75) | 97.99 vs 99.04 (+1.06, +1.07%): beats (DM z +3.12) | 112.06 vs 113.83 (+1.77, +1.56%): beats (DM z +4.29) |
| const_var | variance/nll | 6.3872 vs 6.4797 (+0.0925): beats (DM z +5.50) | 6.6052 vs 6.6737 (+0.0685): beats (DM z +3.32) | 6.7335 vs 6.8097 (+0.0761): beats (DM z +3.09) |
| const_var | variance/pit_ks | 0.0523 vs 0.0395 (-0.0128): does not beat, significantly worse (boot z -2.73) | 0.0540 vs 0.0423 (-0.0117): does not beat, significantly worse (boot z -2.18) | 0.0424 vs 0.0396 (-0.0028): does not beat, noise (boot z -0.42) |
| const_var | variance/corr_var_err2_spearman | 0.3110 vs 0.0000 (+0.3110): beats (boot z +11.89) | 0.2702 vs 0.0000 (+0.2702): beats (boot z +10.07) | 0.2712 vs 0.0000 (+0.2712): beats (boot z +9.31) |
| rv_gauss | variance/crps | 80.06 vs 79.35 (-0.71, -0.89%): does not beat, significantly worse (DM z -3.55) | 97.99 vs 96.94 (-1.05, -1.08%): does not beat, significantly worse (DM z -3.54) | 112.06 vs 111.50 (-0.56, -0.50%): does not beat, noise (DM z -1.78) |
| rv_gauss | variance/nll | 6.3872 vs 6.4555 (+0.0683): beats (DM z +2.47) | 6.6052 vs 6.6668 (+0.0616): beats, noise (DM z +1.96) | 6.7335 vs 6.8028 (+0.0692): beats (DM z +2.19) |
| rv_gauss | variance/pit_ks | 0.0523 vs 0.0231 (-0.0292): does not beat, significantly worse (boot z -3.78) | 0.0540 vs 0.0246 (-0.0294): does not beat, significantly worse (boot z -3.39) | 0.0424 vs 0.0249 (-0.0175): does not beat, noise (boot z -1.74) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3110 vs 0.3149 (-0.0039): does not beat, noise (boot z -0.41) | 0.2702 vs 0.2873 (-0.0171): does not beat, noise (boot z -1.31) | 0.2712 vs 0.2917 (-0.0205): does not beat, noise (boot z -1.57) |
| har | variance/crps | 80.06 vs 78.99 (-1.07, -1.36%): does not beat, significantly worse (DM z -5.87) | 97.99 vs 96.47 (-1.52, -1.58%): does not beat, significantly worse (DM z -5.61) | 112.06 vs 110.97 (-1.09, -0.98%): does not beat, significantly worse (DM z -3.74) |
| har | variance/nll | 6.3872 vs 6.4020 (+0.0147): beats, noise (DM z +0.71) | 6.6052 vs 6.6089 (+0.0037): beats, noise (DM z +0.16) | 6.7335 vs 6.7439 (+0.0104): beats, noise (DM z +0.49) |
| har | variance/pit_ks | 0.0523 vs 0.0172 (-0.0351): does not beat, significantly worse (boot z -5.57) | 0.0540 vs 0.0158 (-0.0382): does not beat, significantly worse (boot z -5.63) | 0.0424 vs 0.0166 (-0.0258): does not beat, significantly worse (boot z -3.14) |
| har | variance/corr_var_err2_spearman | 0.3110 vs 0.3264 (-0.0154): does not beat, noise (boot z -1.69) | 0.2702 vs 0.2969 (-0.0266): does not beat, significantly worse (boot z -2.07) | 0.2712 vs 0.2963 (-0.0251): does not beat, noise (boot z -1.86) |

## Backtest (costs included)

- n_trades: 420
- total_return: 0.0413
- sharpe_net: 4.1632
- sharpe_gross: 4.1632
- sortino: 5.8438
- max_drawdown: 0.0331
- hit_rate: 0.5690
- hit_rate_gross: 0.5690
- profit_factor: 1.0983
- avg_hold_bars: 12.2643
- exposure: 0.3468
- turnover: 856.4649
- fees_paid: 0.0000
- traded_notional: 8564621.1638
- breakeven_cost_bps: 0.9653
- gross_edge_per_trade_bps: 1.0025
- costs_paid: 0.0000
- gross_pnl: 413.3874
- net_pnl: 413.3874

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 50.2020, indicator 134.6765 (clip 20).
Clipped steps over the run: main 5.0000, indicator 20.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9061 / 9.2882 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7509 / 4.8031 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.2666 / 80.8684 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.1674 / 37.6110 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 19.8899 / 47.0069 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 50.2020 / 134.6765 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 11.2135 / 30.2444 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.4660 / 35.0501 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 20.2410 / 54.8158 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 3000.0000 / 3343.0000 / 3575.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.943 (corr skip/tower=0.485), h1=0.887 (corr skip/tower=0.332), h2=0.870 (corr skip/tower=0.431).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.233, long_above 0.5343, short_below 0.4760, median 0.4992. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.13% | +4.16 | +3.31% | 420 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.26% .. +7.54%) | +0.07% | +0.12 | | |

The random null enters at the strategy's rate (0.0433 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 78% of its seeds on net return, 73% on net Sharpe and 78% on gross return.
