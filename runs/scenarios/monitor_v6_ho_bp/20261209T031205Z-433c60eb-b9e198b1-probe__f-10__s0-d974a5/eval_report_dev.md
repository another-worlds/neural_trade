# Evaluation report - dev split - run `20261209T031205Z-433c60eb-b9e198b1-probe__f-10__s0-d974a5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8764 | 9725 | 10263 |
| n_eff of the scored moves (n scored // bars ahead) | 876 | 648 | 513 |
| true up-rate | 0.4932 | 0.4929 | 0.4967 |
| calls up (predicted up-rate) | 0.2485 | 0.2823 | 0.2509 |
| accuracy | 0.5260 | 0.5297 | 0.5234 |
| balanced accuracy | 0.5226 | 0.5266 | 0.5218 |
| precision (up) | 0.5386 | 0.5399 | 0.5402 |
| recall / sensitivity (up) | 0.2714 | 0.3092 | 0.2729 |
| specificity (down) | 0.7738 | 0.7439 | 0.7708 |
| F1 (up) | 0.3609 | 0.3932 | 0.3626 |
| MCC | 0.0522 | 0.0590 | 0.0503 |
| AUC | 0.5440 | 0.5481 | 0.5486 |
| AUC unmasked (every bar that moved, no deadband) | 0.5384 | 0.5383 | 0.5338 |
| Brier | 0.2492 | 0.2489 | 0.2489 |
| ECE (positive class) | 0.0104 | 0.0144 | 0.0072 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0068 | 0.0071 | 0.0033 |
| TP / FP / TN / FN | 1173 / 1005 / 3437 / 3149 | 1482 / 1263 / 3669 / 3311 | 1391 / 1184 / 3981 / 3707 |
| Gaussian readout: calls up | 0.3204 | 0.3464 | 0.3449 |
| Gaussian readout: MCC | 0.0656 | 0.0543 | 0.0482 |
| Gaussian readout: AUC | 0.5456 | 0.5428 | 0.5386 |
| Gaussian readout: Brier | 0.2491 | 0.2487 | 0.2491 |
| Gaussian readout: ECE | 0.0180 | 0.0036 | 0.0102 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.18 | 178.21 | 208.37 |
| RMSE ($), raw heads | 147.50 | 182.16 | 215.44 |
| RMSE ($), zero prediction | 145.26 | 178.52 | 208.51 |
| MAE ($), served | 92.46 | 114.01 | 131.83 |
| MAE ($), raw heads | 94.34 | 119.29 | 140.82 |
| MAE ($), zero prediction | 92.57 | 114.19 | 131.70 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0011 | 0.0035 | 0.0014 |
| skill vs zero, raw heads | -0.0310 | -0.0412 | -0.0676 |
| EV, served | 0.0006 | 0.0026 | 0.0002 |
| EV, raw heads | -0.0316 | -0.0408 | -0.0668 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0283 | 0.0514 | 0.0345 |
| corr, Spearman, raw heads | 0.0592 | 0.0581 | 0.0516 |
| mean predicted ($), served | -1.28 | -2.95 | -4.22 |
| mean predicted ($), raw heads | -6.43 | -13.55 | -18.73 |
| mean realised ($) | -4.15 | -6.23 | -8.31 |
| share predicted up, raw heads | 0.2883 | 0.3141 | 0.3120 |
| share realised up | 0.4918 | 0.4938 | 0.5012 |
| shrink beta (served = beta x raw, fit on cal) | 0.1984 | 0.2175 | 0.2254 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.25 | 85.05 | 99.00 |
| CRPSS vs constant variance | 0.1291 | 0.1304 | 0.1278 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1442 | 0.1436 | 0.1437 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1404 | 0.1383 | 0.1372 |
| NLL | 6.2035 | 6.4047 | 6.5538 |
| PIT KS | 0.0784 | 0.0748 | 0.0813 |
| var / err^2 Spearman | 0.4568 | 0.4546 | 0.4435 |
| coverage of the 90% interval | 0.9023 | 0.9028 | 0.9030 |
| width of the 90% interval ($) | 422.91 | 519.47 | 597.89 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0183 | [-0.0174, 0.0527] | NOISE |
| h1 | 0.0332 | [-0.0035, 0.0679] | NOISE |
| h2 | 0.0442 | [0.0038, 0.0877] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.198 / h1 0.218 / h2 0.225) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8501 | 0.8717 | 0.5993 |
| abs(d h1) <= abs(d h2) | 0.8078 | 0.8284 | 0.5729 |
| full chain h0 <= h1 <= h2 | 0.6843 | 0.7205 | 0.3116 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8219 | 0.8399 | 0.8750 | 0.7338 |
| expected if the two signs were independent | 0.6274 | 0.5942 | 0.6067 | 0.4945 |

- P(up) unanimity (all three horizons call the same side): 0.8766

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0522 vs 0.0269 (+0.0254): beats, noise (boot z +1.24) | 0.0590 vs 0.0330 (+0.0260): beats, noise (boot z +1.30) | 0.0503 vs 0.0472 (+0.0031): beats, noise (boot z +0.13) |
| logreg_lags | direction/auc | 0.5440 vs 0.5109 (+0.0331): beats (boot z +2.69) | 0.5481 vs 0.5167 (+0.0314): beats (boot z +2.30) | 0.5486 vs 0.5366 (+0.0120): beats, noise (boot z +0.75) |
| logreg_lags | direction/brier | 0.2492 vs 0.2499 (+0.0007): beats, noise (DM z +1.89) | 0.2489 vs 0.2499 (+0.0010): beats (DM z +2.23) | 0.2489 vs 0.2496 (+0.0007): beats, noise (DM z +1.30) |
| logreg_lags | direction/ece_pos | 0.0104 vs 0.0054 (-0.0049): does not beat, noise (boot z -0.81) | 0.0144 vs 0.0102 (-0.0042): does not beat, noise (boot z -0.62) | 0.0072 vs 0.0146 (+0.0074): beats, noise (boot z +0.77) |
| logreg_lags | direction/acc | 0.5260 vs 0.5149 (+0.0111): beats, noise (DM z +1.35) | 0.5297 vs 0.5177 (+0.0119): beats, noise (DM z +1.28) | 0.5234 vs 0.5226 (+0.0009): beats, noise (DM z +0.08) |
| logreg_lags | direction/bal_acc | 0.5226 vs 0.5111 (+0.0115): beats, noise (boot z +1.31) | 0.5266 vs 0.5139 (+0.0127): beats, noise (boot z +1.41) | 0.5218 vs 0.5211 (+0.0007): beats, noise (boot z +0.07) |
| contrarian | direction/mcc | 0.0522 vs -0.0028 (+0.0550): beats (boot z +2.39) | 0.0590 vs 0.0240 (+0.0350): beats, noise (boot z +1.44) | 0.0503 vs 0.0664 (-0.0161): does not beat, noise (boot z -0.68) |
| contrarian | direction/auc | 0.5440 vs 0.5328 (+0.0113): beats, noise (boot z +0.85) | 0.5481 vs 0.5440 (+0.0041): beats, noise (boot z +0.32) | 0.5486 vs 0.5471 (+0.0015): beats, noise (boot z +0.09) |
| contrarian | direction/brier | 0.2492 vs 0.2499 (+0.0007): beats, noise (DM z +1.72) | 0.2489 vs 0.2497 (+0.0008): beats, noise (DM z +1.96) | 0.2489 vs 0.2497 (+0.0008): beats, noise (DM z +1.53) |
| contrarian | direction/ece_pos | 0.0104 vs 0.0012 (-0.0091): does not beat, noise (boot z -1.29) | 0.0144 vs 0.0063 (-0.0081): does not beat, noise (boot z -1.16) | 0.0072 vs 0.0236 (+0.0164): beats, noise (boot z +1.31) |
| contrarian | direction/acc | 0.5260 vs 0.5060 (+0.0200): beats, noise (DM z +1.87) | 0.5297 vs 0.5133 (+0.0163): beats, noise (DM z +1.56) | 0.5234 vs 0.5297 (-0.0062): does not beat, noise (DM z -0.62) |
| contrarian | direction/bal_acc | 0.5226 vs 0.4996 (+0.0230): beats (boot z +2.65) | 0.5266 vs 0.5080 (+0.0186): beats, noise (boot z +1.91) | 0.5218 vs 0.5279 (-0.0061): does not beat, noise (boot z -0.60) |
| class_prior | direction/mcc | 0.0522 vs 0.0000 (+0.0522): beats (boot z +2.43) | 0.0590 vs 0.0000 (+0.0590): beats (boot z +2.31) | 0.0503 vs 0.0000 (+0.0503): beats, noise (boot z +1.75) |
| class_prior | direction/auc | 0.5440 vs 0.5000 (+0.0440): beats (boot z +3.23) | 0.5481 vs 0.5000 (+0.0481): beats (boot z +2.94) | 0.5486 vs 0.5000 (+0.0486): beats (boot z +2.72) |
| class_prior | direction/brier | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.82) | 0.2489 vs 0.2500 (+0.0010): beats (DM z +1.99) | 0.2489 vs 0.2500 (+0.0011): beats, noise (DM z +1.75) |
| class_prior | direction/ece_pos | 0.0104 vs 0.0004 (-0.0100): does not beat, noise (boot z -1.45) | 0.0144 vs 0.0015 (-0.0129): does not beat, noise (boot z -1.50) | 0.0072 vs 0.0002 (-0.0070): does not beat, noise (boot z -0.89) |
| class_prior | direction/acc | 0.5260 vs 0.5068 (+0.0192): beats, noise (DM z +1.69) | 0.5297 vs 0.5071 (+0.0225): beats, noise (DM z +1.59) | 0.5234 vs 0.5033 (+0.0202): beats, noise (DM z +1.41) |
| class_prior | direction/bal_acc | 0.5226 vs 0.5000 (+0.0226): beats (boot z +2.43) | 0.5266 vs 0.5000 (+0.0266): beats (boot z +2.30) | 0.5218 vs 0.5000 (+0.0218): beats, noise (boot z +1.75) |
| zero_delta | delta/rmse | 145.18 vs 145.26 (+0.08, +0.05%): beats, noise (DM z +0.39) | 178.21 vs 178.52 (+0.31, +0.17%): beats, noise (DM z +0.96) | 208.37 vs 208.51 (+0.14, +0.07%): beats, noise (DM z +0.25) |
| zero_delta | delta/mae | 92.46 vs 92.57 (+0.11, +0.12%): beats, noise (DM z +1.03) | 114.01 vs 114.19 (+0.18, +0.16%): beats, noise (DM z +0.83) | 131.83 vs 131.70 (-0.12, -0.09%): does not beat, noise (DM z -0.36) |
| mean_delta | delta/rmse | 145.18 vs 145.21 (+0.02, +0.02%): beats, noise (DM z +0.12) | 178.21 vs 178.42 (+0.22, +0.12%): beats, noise (DM z +0.61) | 208.37 vs 208.37 (-0.00, -0.00%): does not beat, noise (DM z -0.00) |
| mean_delta | delta/mae | 92.46 vs 92.59 (+0.14, +0.15%): beats, noise (DM z +1.24) | 114.01 vs 114.24 (+0.23, +0.20%): beats, noise (DM z +1.11) | 131.83 vs 131.85 (+0.02, +0.02%): beats, noise (DM z +0.07) |
| const_var | variance/crps | 69.25 vs 79.52 (+10.27, +12.91%): beats (DM z +24.78) | 85.05 vs 97.80 (+12.75, +13.04%): beats (DM z +20.21) | 99.00 vs 113.51 (+14.51, +12.78%): beats (DM z +17.28) |
| const_var | variance/nll | 6.2035 vs 6.4984 (+0.2949): beats (DM z +14.44) | 6.4047 vs 6.7001 (+0.2955): beats (DM z +11.18) | 6.5538 vs 6.8498 (+0.2960): beats (DM z +10.87) |
| const_var | variance/pit_ks | 0.0784 vs 0.1629 (+0.0844): beats (boot z +17.04) | 0.0748 vs 0.1616 (+0.0868): beats (boot z +16.05) | 0.0813 vs 0.1644 (+0.0831): beats (boot z +13.25) |
| const_var | variance/corr_var_err2_spearman | 0.4568 vs 0.0000 (+0.4568): beats (boot z +20.41) | 0.4546 vs 0.0000 (+0.4546): beats (boot z +19.11) | 0.4435 vs 0.0000 (+0.4435): beats (boot z +18.28) |
| rv_gauss | variance/crps | 69.25 vs 68.35 (-0.90, -1.31%): does not beat, significantly worse (DM z -4.25) | 85.05 vs 84.27 (-0.77, -0.92%): does not beat, significantly worse (DM z -2.43) | 99.00 vs 97.93 (-1.07, -1.09%): does not beat, significantly worse (DM z -2.41) |
| rv_gauss | variance/nll | 6.2035 vs 6.4299 (+0.2264): beats, noise (DM z +1.35) | 6.4047 vs 6.5686 (+0.1639): beats, noise (DM z +1.53) | 6.5538 vs 6.6910 (+0.1372): beats, noise (DM z +1.65) |
| rv_gauss | variance/pit_ks | 0.0784 vs 0.0260 (-0.0525): does not beat, significantly worse (boot z -6.39) | 0.0748 vs 0.0290 (-0.0458): does not beat, significantly worse (boot z -4.48) | 0.0813 vs 0.0305 (-0.0508): does not beat, significantly worse (boot z -5.46) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4568 vs 0.4597 (-0.0029): does not beat, noise (boot z -0.48) | 0.4546 vs 0.4643 (-0.0097): does not beat, noise (boot z -1.23) | 0.4435 vs 0.4479 (-0.0044): does not beat, noise (boot z -0.51) |
| har | variance/crps | 69.25 vs 68.05 (-1.20, -1.76%): does not beat, significantly worse (DM z -6.34) | 85.05 vs 83.75 (-1.30, -1.55%): does not beat, significantly worse (DM z -4.83) | 99.00 vs 97.20 (-1.80, -1.86%): does not beat, significantly worse (DM z -5.02) |
| har | variance/nll | 6.2035 vs 6.4680 (+0.2645): beats, noise (DM z +1.08) | 6.4047 vs 6.4394 (+0.0347): beats, noise (DM z +0.66) | 6.5538 vs 6.5604 (+0.0066): beats, noise (DM z +0.18) |
| har | variance/pit_ks | 0.0784 vs 0.0218 (-0.0567): does not beat, significantly worse (boot z -8.06) | 0.0748 vs 0.0227 (-0.0521): does not beat, significantly worse (boot z -6.17) | 0.0813 vs 0.0268 (-0.0545): does not beat, significantly worse (boot z -7.62) |
| har | variance/corr_var_err2_spearman | 0.4568 vs 0.4725 (-0.0157): does not beat, significantly worse (boot z -2.58) | 0.4546 vs 0.4794 (-0.0248): does not beat, significantly worse (boot z -3.14) | 0.4435 vs 0.4679 (-0.0244): does not beat, significantly worse (boot z -2.61) |

## Backtest (costs included)

- n_trades: 548
- total_return: 0.0308
- sharpe_net: 3.8205
- sharpe_gross: 3.8205
- sortino: 5.3949
- max_drawdown: 0.0405
- hit_rate: 0.5912
- hit_rate_gross: 0.5912
- profit_factor: 1.0815
- avg_hold_bars: 9.4726
- exposure: 0.3495
- turnover: 1129.0444
- fees_paid: 0.0000
- traded_notional: 11289924.7483
- breakeven_cost_bps: 0.5448
- gross_edge_per_trade_bps: 0.5717
- costs_paid: 0.0000
- gross_pnl: 307.5283
- net_pnl: 307.5283

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 60.5662, indicator 128.1419 (clip 20).
Clipped steps over the run: main 11.0000, indicator 22.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.2803 / 12.9583 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3842.0000 / 4076.0000 / 4183.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.4679 / 2.5146 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3860.0000 / 4077.0000 / 4216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.4184 / 15.3691 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3810.0000 / 4021.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 14.9636 / 13.2034 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4602.0000 / 4884.0000 / 5077.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.8020 / 57.6153 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3869.0000 / 4102.0000 / 4208.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 27.2992 / 50.4303 | 4.0000 / 8.0000 | 9.3% / 18.6% | 0.0000 | 3867.0000 / 4091.0000 / 4211.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 15.3520 / 46.8590 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3947.0000 / 4253.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.0873 / 45.7922 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3795.0000 / 4079.0000 / 4226.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 60.5662 / 128.1419 | 5.0000 / 5.0000 | 11.6% / 11.6% | 0.0000 | 3849.0000 / 4076.0000 / 4218.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.431 (corr skip/tower=0.071), h1=0.329 (corr skip/tower=-0.047), h2=0.325 (corr skip/tower=0.062).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-17T20:14:00 .. 2026-01-28T03:44:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3177, long_above 0.5109, short_below 0.4703, median 0.4882. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.08% | +3.82 | +4.05% | 548 |
| buy and hold | -6.52% | -5.89 | +9.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.80% .. +6.55%) | +0.63% | +0.98 | | |

The random null enters at the strategy's rate (0.0567 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 79% of its seeds on net return, 68% on net Sharpe and 79% on gross return.
