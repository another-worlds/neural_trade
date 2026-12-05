# Evaluation report - dev split - run `20261205T171835Z-2e05c216-49c96461-window_sigma_lr5e4__f-8__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.5603 | 0.5726 | 0.6298 |
| accuracy | 0.5244 | 0.5252 | 0.5208 |
| balanced accuracy | 0.5245 | 0.5246 | 0.5203 |
| precision (up) | 0.5212 | 0.5256 | 0.5183 |
| recall / sensitivity (up) | 0.5848 | 0.5970 | 0.6499 |
| specificity (down) | 0.4641 | 0.4523 | 0.3906 |
| F1 (up) | 0.5512 | 0.5591 | 0.5767 |
| MCC | 0.0493 | 0.0498 | 0.0420 |
| AUC | 0.5361 | 0.5432 | 0.5381 |
| AUC unmasked (every bar that moved, no deadband) | 0.5349 | 0.5329 | 0.5317 |
| Brier | 0.2489 | 0.2484 | 0.2487 |
| ECE (positive class) | 0.0061 | 0.0037 | 0.0075 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 3226 / 2963 / 2566 / 2290 | 3517 / 3174 / 2621 / 2374 | 4003 / 3721 / 2385 / 2156 |
| Gaussian readout: calls up | 0.6225 | 0.5178 | 0.5157 |
| Gaussian readout: MCC | 0.0583 | 0.0235 | 0.0473 |
| Gaussian readout: AUC | 0.5340 | 0.5260 | 0.5328 |
| Gaussian readout: Brier | 0.2494 | 0.2496 | 0.2494 |
| Gaussian readout: ECE | 0.0127 | 0.0032 | 0.0143 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.13 | 188.71 | 216.44 |
| RMSE ($), raw heads | 155.23 | 189.44 | 217.28 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.53 | 132.23 | 152.86 |
| MAE ($), raw heads | 108.52 | 132.65 | 153.36 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0026 | 0.0016 | 0.0030 |
| skill vs zero, raw heads | 0.0013 | -0.0061 | -0.0047 |
| EV, served | 0.0029 | 0.0017 | 0.0031 |
| EV, raw heads | 0.0023 | -0.0056 | -0.0039 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0566 | 0.0461 | 0.0711 |
| corr, Spearman, raw heads | 0.0581 | 0.0425 | 0.0630 |
| mean predicted ($), served | 1.95 | 0.54 | 0.75 |
| mean predicted ($), raw heads | 4.16 | 2.88 | 4.68 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.6076 | 0.5144 | 0.5093 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.4690 | 0.1881 | 0.1609 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 79.26 | 96.99 | 111.49 |
| CRPSS vs constant variance | 0.0258 | 0.0208 | 0.0206 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0291 | 0.0260 | 0.0251 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0246 | 0.0212 | 0.0205 |
| NLL | 6.3924 | 6.6079 | 6.7449 |
| PIT KS | 0.0310 | 0.0304 | 0.0315 |
| var / err^2 Spearman | 0.3103 | 0.2840 | 0.2872 |
| coverage of the 90% interval | 0.9022 | 0.9034 | 0.9063 |
| width of the 90% interval ($) | 473.94 | 587.01 | 686.13 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0416 | [0.0085, 0.0722] | WORKS |
| h1 | 0.0587 | [0.0214, 0.0949] | WORKS |
| h2 | 0.0510 | [0.0138, 0.0873] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.469 / h1 0.188 / h2 0.161) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8494 | 0.3601 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.7756 | 0.6708 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.6561 | 0.2202 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6635 | 0.7292 | 0.7573 | 0.5614 |
| expected if the two signs were independent | 0.5106 | 0.5018 | 0.5023 | 0.3525 |

- P(up) unanimity (all three horizons call the same side): 0.8717

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0493 vs 0.0272 (+0.0221): beats, noise (boot z +1.74) | 0.0498 vs 0.0519 (-0.0021): does not beat, noise (boot z -0.19) | 0.0420 vs 0.0380 (+0.0039): beats, noise (boot z +0.37) |
| logreg_lags | direction/auc | 0.5361 vs 0.5190 (+0.0171): beats (boot z +2.90) | 0.5432 vs 0.5338 (+0.0094): beats, noise (boot z +1.72) | 0.5381 vs 0.5302 (+0.0079): beats, noise (boot z +1.39) |
| logreg_lags | direction/brier | 0.2489 vs 0.2503 (+0.0014): beats (DM z +2.67) | 0.2484 vs 0.2496 (+0.0013): beats, noise (DM z +1.93) | 0.2487 vs 0.2501 (+0.0014): beats, noise (DM z +1.48) |
| logreg_lags | direction/ece_pos | 0.0061 vs 0.0205 (+0.0145): beats, noise (boot z +1.54) | 0.0037 vs 0.0132 (+0.0094): beats, noise (boot z +1.62) | 0.0075 vs 0.0240 (+0.0165): beats, noise (boot z +1.89) |
| logreg_lags | direction/acc | 0.5244 vs 0.5135 (+0.0109): beats, noise (DM z +1.81) | 0.5252 vs 0.5263 (-0.0010): does not beat, noise (DM z -0.20) | 0.5208 vs 0.5190 (+0.0018): beats, noise (DM z +0.34) |
| logreg_lags | direction/bal_acc | 0.5245 vs 0.5136 (+0.0109): beats, noise (boot z +1.72) | 0.5246 vs 0.5257 (-0.0011): does not beat, noise (boot z -0.20) | 0.5203 vs 0.5186 (+0.0017): beats, noise (boot z +0.33) |
| contrarian | direction/mcc | 0.0493 vs 0.0360 (+0.0133): beats, noise (boot z +0.61) | 0.0498 vs 0.0239 (+0.0259): beats, noise (boot z +1.23) | 0.0420 vs 0.0288 (+0.0131): beats, noise (boot z +0.78) |
| contrarian | direction/auc | 0.5361 vs 0.5233 (+0.0128): beats, noise (boot z +1.03) | 0.5432 vs 0.5236 (+0.0197): beats, noise (boot z +1.66) | 0.5381 vs 0.5263 (+0.0119): beats, noise (boot z +1.40) |
| contrarian | direction/brier | 0.2489 vs 0.2495 (+0.0006): beats, noise (DM z +1.12) | 0.2484 vs 0.2493 (+0.0010): beats, noise (DM z +1.45) | 0.2487 vs 0.2496 (+0.0009): beats, noise (DM z +1.45) |
| contrarian | direction/ece_pos | 0.0061 vs 0.0036 (-0.0024): does not beat, noise (boot z -0.36) | 0.0037 vs 0.0103 (+0.0065): beats, noise (boot z +0.93) | 0.0075 vs 0.0181 (+0.0106): beats, noise (boot z +1.21) |
| contrarian | direction/acc | 0.5244 vs 0.5180 (+0.0064): beats, noise (DM z +0.60) | 0.5252 vs 0.5122 (+0.0130): beats, noise (DM z +1.25) | 0.5208 vs 0.5146 (+0.0063): beats, noise (DM z +0.69) |
| contrarian | direction/bal_acc | 0.5245 vs 0.5180 (+0.0065): beats, noise (boot z +0.60) | 0.5246 vs 0.5119 (+0.0128): beats, noise (boot z +1.22) | 0.5203 vs 0.5144 (+0.0059): beats, noise (boot z +0.72) |
| class_prior | direction/mcc | 0.0493 vs 0.0000 (+0.0493): beats (boot z +2.32) | 0.0498 vs 0.0000 (+0.0498): beats (boot z +2.06) | 0.0420 vs 0.0000 (+0.0420): beats, noise (boot z +1.68) |
| class_prior | direction/auc | 0.5361 vs 0.5000 (+0.0361): beats (boot z +2.98) | 0.5432 vs 0.5000 (+0.0432): beats (boot z +2.91) | 0.5381 vs 0.5000 (+0.0381): beats (boot z +2.36) |
| class_prior | direction/brier | 0.2489 vs 0.2500 (+0.0011): beats, noise (DM z +1.77) | 0.2484 vs 0.2500 (+0.0016): beats (DM z +1.97) | 0.2487 vs 0.2500 (+0.0013): beats, noise (DM z +1.71) |
| class_prior | direction/ece_pos | 0.0061 vs 0.0015 (-0.0046): does not beat, noise (boot z -0.79) | 0.0037 vs 0.0014 (-0.0023): does not beat, noise (boot z -0.35) | 0.0075 vs 0.0022 (-0.0052): does not beat, noise (boot z -0.81) |
| class_prior | direction/acc | 0.5244 vs 0.4994 (+0.0250): beats, noise (DM z +1.71) | 0.5252 vs 0.5041 (+0.0211): beats, noise (DM z +1.27) | 0.5208 vs 0.5022 (+0.0187): beats, noise (DM z +1.14) |
| class_prior | direction/bal_acc | 0.5245 vs 0.5000 (+0.0245): beats (boot z +2.32) | 0.5246 vs 0.5000 (+0.0246): beats (boot z +2.06) | 0.5203 vs 0.5000 (+0.0203): beats, noise (boot z +1.68) |
| zero_delta | delta/rmse | 155.13 vs 155.33 (+0.21, +0.13%): beats, noise (DM z +1.16) | 188.71 vs 188.86 (+0.15, +0.08%): beats, noise (DM z +1.15) | 216.44 vs 216.76 (+0.33, +0.15%): beats, noise (DM z +1.83) |
| zero_delta | delta/mae | 108.53 vs 108.76 (+0.23, +0.21%): beats (DM z +1.97) | 132.23 vs 132.39 (+0.16, +0.12%): beats, noise (DM z +1.63) | 152.86 vs 153.19 (+0.33, +0.21%): beats (DM z +2.40) |
| mean_delta | delta/rmse | 155.13 vs 155.33 (+0.21, +0.13%): beats, noise (DM z +1.16) | 188.71 vs 188.86 (+0.16, +0.08%): beats, noise (DM z +1.16) | 216.44 vs 216.76 (+0.33, +0.15%): beats, noise (DM z +1.83) |
| mean_delta | delta/mae | 108.53 vs 108.76 (+0.23, +0.21%): beats (DM z +1.97) | 132.23 vs 132.39 (+0.16, +0.12%): beats, noise (DM z +1.63) | 152.86 vs 153.19 (+0.32, +0.21%): beats (DM z +2.40) |
| const_var | variance/crps | 79.26 vs 81.35 (+2.10, +2.58%): beats (DM z +6.97) | 96.99 vs 99.04 (+2.06, +2.08%): beats (DM z +4.68) | 111.49 vs 113.83 (+2.34, +2.06%): beats (DM z +4.06) |
| const_var | variance/nll | 6.3924 vs 6.4797 (+0.0873): beats (DM z +3.82) | 6.6079 vs 6.6737 (+0.0659): beats (DM z +2.09) | 6.7449 vs 6.8097 (+0.0648): beats, noise (DM z +1.75) |
| const_var | variance/pit_ks | 0.0310 vs 0.0395 (+0.0085): beats, noise (boot z +1.30) | 0.0304 vs 0.0423 (+0.0119): beats (boot z +2.09) | 0.0315 vs 0.0396 (+0.0081): beats, noise (boot z +1.14) |
| const_var | variance/corr_var_err2_spearman | 0.3103 vs 0.0000 (+0.3103): beats (boot z +11.61) | 0.2840 vs 0.0000 (+0.2840): beats (boot z +9.93) | 0.2872 vs 0.0000 (+0.2872): beats (boot z +9.74) |
| rv_gauss | variance/crps | 79.26 vs 79.35 (+0.09, +0.12%): beats, noise (DM z +0.88) | 96.99 vs 96.94 (-0.05, -0.05%): does not beat, noise (DM z -0.38) | 111.49 vs 111.50 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| rv_gauss | variance/nll | 6.3924 vs 6.4555 (+0.0631): beats (DM z +3.86) | 6.6079 vs 6.6668 (+0.0590): beats (DM z +3.63) | 6.7449 vs 6.8028 (+0.0579): beats (DM z +3.26) |
| rv_gauss | variance/pit_ks | 0.0310 vs 0.0231 (-0.0079): does not beat, noise (boot z -1.09) | 0.0304 vs 0.0246 (-0.0058): does not beat, noise (boot z -0.70) | 0.0315 vs 0.0249 (-0.0066): does not beat, noise (boot z -0.67) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3103 vs 0.3149 (-0.0046): does not beat, noise (boot z -1.52) | 0.2840 vs 0.2873 (-0.0034): does not beat, noise (boot z -1.67) | 0.2872 vs 0.2917 (-0.0046): does not beat, significantly worse (boot z -2.17) |
| har | variance/crps | 79.26 vs 78.99 (-0.27, -0.34%): does not beat, significantly worse (DM z -2.27) | 96.99 vs 96.47 (-0.52, -0.54%): does not beat, significantly worse (DM z -3.30) | 111.49 vs 110.97 (-0.52, -0.47%): does not beat, significantly worse (DM z -2.36) |
| har | variance/nll | 6.3924 vs 6.4020 (+0.0096): beats, noise (DM z +0.70) | 6.6079 vs 6.6089 (+0.0011): beats, noise (DM z +0.09) | 6.7449 vs 6.7439 (-0.0010): does not beat, noise (DM z -0.08) |
| har | variance/pit_ks | 0.0310 vs 0.0172 (-0.0138): does not beat, significantly worse (boot z -2.38) | 0.0304 vs 0.0158 (-0.0146): does not beat, significantly worse (boot z -2.76) | 0.0315 vs 0.0166 (-0.0148): does not beat, significantly worse (boot z -1.99) |
| har | variance/corr_var_err2_spearman | 0.3103 vs 0.3264 (-0.0161): does not beat, significantly worse (boot z -2.32) | 0.2840 vs 0.2969 (-0.0129): does not beat, noise (boot z -1.64) | 0.2872 vs 0.2963 (-0.0091): does not beat, noise (boot z -0.99) |

## Backtest (costs included)

- n_trades: 440
- total_return: 0.0688
- sharpe_net: 6.9842
- sharpe_gross: 6.9842
- sortino: 9.7291
- max_drawdown: 0.0481
- hit_rate: 0.5795
- hit_rate_gross: 0.5795
- profit_factor: 1.1741
- avg_hold_bars: 13.0205
- exposure: 0.3858
- turnover: 886.1897
- fees_paid: 0.0000
- traded_notional: 8861426.8959
- breakeven_cost_bps: 1.5536
- gross_edge_per_trade_bps: 1.5486
- costs_paid: 0.0000
- gross_pnl: 688.3701
- net_pnl: 688.3701

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 50.5548, indicator 99.5980 (clip 20).
Clipped steps over the run: main 4.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 27.3815 / 8.4114 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.9316 / 3.2265 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.8901 / 9.6448 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.0408 / 13.0011 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.0079 / 26.3690 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 50.5548 / 99.5980 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 15.1258 / 42.1700 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.3141 / 26.1819 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.977 (corr skip/tower=0.525), h1=0.974 (corr skip/tower=0.502), h2=0.979 (corr skip/tower=0.556).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9281, long_above 0.5435, short_below 0.4699, median 0.5064. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +6.88% | +6.98 | +4.81% | 440 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.96% .. +7.50%) | -0.27% | -0.28 | | |

The random null enters at the strategy's rate (0.0482 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 93% of its seeds on net return, 92% on net Sharpe and 93% on gross return.
