# Evaluation report - dev split - run `20261205T175029Z-2e05c216-5b38f86b-window_sigma_lr2p5e4__f-4__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.4953 | 0.4714 | 0.4538 |
| accuracy | 0.5214 | 0.5250 | 0.5240 |
| balanced accuracy | 0.5214 | 0.5251 | 0.5241 |
| precision (up) | 0.5141 | 0.5275 | 0.5278 |
| recall / sensitivity (up) | 0.5169 | 0.4964 | 0.4778 |
| specificity (down) | 0.5258 | 0.5538 | 0.5704 |
| F1 (up) | 0.5155 | 0.5115 | 0.5016 |
| MCC | 0.0427 | 0.0503 | 0.0484 |
| AUC | 0.5281 | 0.5350 | 0.5350 |
| AUC unmasked (every bar that moved, no deadband) | 0.5234 | 0.5334 | 0.5353 |
| Brier | 0.2493 | 0.2492 | 0.2490 |
| ECE (positive class) | 0.0072 | 0.0076 | 0.0040 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2258 / 2134 / 2366 / 2110 | 2433 / 2179 / 2704 / 2468 | 2476 / 2215 / 2941 / 2706 |
| Gaussian readout: calls up | 0.4312 | 0.3319 | 0.3462 |
| Gaussian readout: MCC | -0.0002 | 0.0267 | 0.0220 |
| Gaussian readout: AUC | 0.4986 | 0.5171 | 0.5073 |
| Gaussian readout: Brier | 0.2501 | 0.2500 | 0.2500 |
| Gaussian readout: ECE | 0.0065 | 0.0116 | 0.0058 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.90 | 107.46 | 123.54 |
| RMSE ($), raw heads | 87.88 | 107.70 | 124.22 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.63 | 74.30 | 85.75 |
| MAE ($), raw heads | 60.72 | 74.59 | 86.49 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0009 | 0.0001 | -0.0000 |
| skill vs zero, raw heads | 0.0013 | -0.0043 | -0.0112 |
| EV, served | 0.0009 | 0.0001 | 0.0003 |
| EV, raw heads | 0.0015 | -0.0023 | -0.0091 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0426 | 0.0316 | 0.0194 |
| corr, Spearman, raw heads | 0.0041 | 0.0223 | 0.0085 |
| mean predicted ($), served | -0.08 | -0.05 | -0.86 |
| mean predicted ($), raw heads | -0.39 | -3.25 | -3.64 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.3887 | 0.3133 | 0.3284 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.2010 | 0.0169 | 0.2353 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.79 | 54.99 | 63.42 |
| CRPSS vs constant variance | 0.0545 | 0.0502 | 0.0487 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.8024 | 6.0122 | 6.1648 |
| PIT KS | 0.0410 | 0.0360 | 0.0356 |
| var / err^2 Spearman | 0.3341 | 0.3175 | 0.3222 |
| coverage of the 90% interval | 0.8927 | 0.8933 | 0.8964 |
| width of the 90% interval ($) | 264.08 | 329.77 | 382.04 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0211 | [-0.0086, 0.0481] | NOISE |
| h1 | 0.0367 | [0.0065, 0.0667] | WORKS |
| h2 | 0.0344 | [0.0002, 0.0674] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.201 / h1 0.017 / h2 0.235) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7710 | 0.0782 | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7200 | 0.9846 | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.5367 | 0.0772 | 0.3090 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5162 | 0.5639 | 0.6210 | 0.3237 |
| expected if the two signs were independent | 0.4995 | 0.5074 | 0.5142 | 0.2777 |

- P(up) unanimity (all three horizons call the same side): 0.7546

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0427 vs 0.0405 (+0.0023): beats, noise (boot z +0.40) | 0.0503 vs 0.0507 (-0.0004): does not beat, noise (boot z -0.05) | 0.0484 vs 0.0409 (+0.0075): beats, noise (boot z +0.81) |
| logreg_lags | direction/auc | 0.5281 vs 0.5252 (+0.0029): beats, noise (boot z +0.82) | 0.5350 vs 0.5308 (+0.0042): beats, noise (boot z +0.96) | 0.5350 vs 0.5261 (+0.0089): beats, noise (boot z +1.58) |
| logreg_lags | direction/brier | 0.2493 vs 0.2495 (+0.0002): beats, noise (DM z +0.59) | 0.2492 vs 0.2493 (+0.0001): beats, noise (DM z +0.37) | 0.2490 vs 0.2494 (+0.0004): beats, noise (DM z +1.06) |
| logreg_lags | direction/ece_pos | 0.0072 vs 0.0108 (+0.0035): beats, noise (boot z +0.99) | 0.0076 vs 0.0098 (+0.0021): beats, noise (boot z +0.54) | 0.0040 vs 0.0047 (+0.0007): beats, noise (boot z +0.20) |
| logreg_lags | direction/acc | 0.5214 vs 0.5201 (+0.0014): beats, noise (DM z +0.52) | 0.5250 vs 0.5253 (-0.0003): does not beat, noise (DM z -0.07) | 0.5240 vs 0.5204 (+0.0036): beats, noise (DM z +0.73) |
| logreg_lags | direction/bal_acc | 0.5214 vs 0.5202 (+0.0011): beats, noise (boot z +0.40) | 0.5251 vs 0.5253 (-0.0002): does not beat, noise (boot z -0.05) | 0.5241 vs 0.5204 (+0.0037): beats, noise (boot z +0.79) |
| contrarian | direction/mcc | 0.0427 vs 0.0385 (+0.0042): beats, noise (boot z +0.31) | 0.0503 vs 0.0359 (+0.0143): beats, noise (boot z +0.95) | 0.0484 vs 0.0339 (+0.0146): beats, noise (boot z +0.97) |
| contrarian | direction/auc | 0.5281 vs 0.5223 (+0.0059): beats, noise (boot z +0.83) | 0.5350 vs 0.5263 (+0.0088): beats, noise (boot z +1.14) | 0.5350 vs 0.5240 (+0.0110): beats, noise (boot z +1.34) |
| contrarian | direction/brier | 0.2493 vs 0.2498 (+0.0004): beats, noise (DM z +1.31) | 0.2492 vs 0.2494 (+0.0003): beats, noise (DM z +0.73) | 0.2490 vs 0.2495 (+0.0005): beats, noise (DM z +1.24) |
| contrarian | direction/ece_pos | 0.0072 vs 0.0104 (+0.0032): beats, noise (boot z +0.68) | 0.0076 vs 0.0039 (-0.0037): does not beat, noise (boot z -0.68) | 0.0040 vs 0.0028 (-0.0013): does not beat, noise (boot z -0.27) |
| contrarian | direction/acc | 0.5214 vs 0.5192 (+0.0023): beats, noise (DM z +0.32) | 0.5250 vs 0.5180 (+0.0071): beats, noise (DM z +0.92) | 0.5240 vs 0.5168 (+0.0072): beats, noise (DM z +0.95) |
| contrarian | direction/bal_acc | 0.5214 vs 0.5193 (+0.0021): beats, noise (boot z +0.31) | 0.5251 vs 0.5180 (+0.0071): beats, noise (boot z +0.95) | 0.5241 vs 0.5169 (+0.0072): beats, noise (boot z +0.97) |
| class_prior | direction/mcc | 0.0427 vs 0.0000 (+0.0427): beats, noise (boot z +1.91) | 0.0503 vs 0.0000 (+0.0503): beats (boot z +2.18) | 0.0484 vs 0.0000 (+0.0484): beats, noise (boot z +1.96) |
| class_prior | direction/auc | 0.5281 vs 0.5000 (+0.0281): beats (boot z +2.02) | 0.5350 vs 0.5000 (+0.0350): beats (boot z +2.42) | 0.5350 vs 0.5000 (+0.0350): beats (boot z +2.19) |
| class_prior | direction/brier | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +1.33) | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.46) | 0.2490 vs 0.2500 (+0.0010): beats, noise (DM z +1.36) |
| class_prior | direction/ece_pos | 0.0072 vs 0.0078 (+0.0006): beats, noise (boot z +0.11) | 0.0076 vs 0.0001 (-0.0075): does not beat, noise (boot z -1.09) | 0.0040 vs 0.0019 (-0.0021): does not beat, noise (boot z -0.35) |
| class_prior | direction/acc | 0.5214 vs 0.4926 (+0.0289): beats, noise (DM z +1.63) | 0.5250 vs 0.5009 (+0.0241): beats, noise (DM z +1.20) | 0.5240 vs 0.4987 (+0.0252): beats, noise (DM z +1.23) |
| class_prior | direction/bal_acc | 0.5214 vs 0.5000 (+0.0214): beats, noise (boot z +1.91) | 0.5251 vs 0.5000 (+0.0251): beats (boot z +2.18) | 0.5241 vs 0.5000 (+0.0241): beats (boot z +1.96) |
| zero_delta | delta/rmse | 87.90 vs 87.94 (+0.04, +0.04%): beats, noise (DM z +1.29) | 107.46 vs 107.47 (+0.00, +0.00%): beats, noise (DM z +0.96) | 123.54 vs 123.54 (-0.00, -0.00%): does not beat, noise (DM z -0.01) |
| zero_delta | delta/mae | 60.63 vs 60.64 (+0.01, +0.01%): beats, noise (DM z +0.33) | 74.30 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.94) | 85.75 vs 85.71 (-0.04, -0.05%): does not beat, noise (DM z -0.50) |
| mean_delta | delta/rmse | 87.90 vs 87.95 (+0.05, +0.06%): beats, noise (DM z +1.44) | 107.46 vs 107.49 (+0.03, +0.03%): beats, noise (DM z +0.93) | 123.54 vs 123.58 (+0.04, +0.03%): beats, noise (DM z +0.34) |
| mean_delta | delta/mae | 60.63 vs 60.64 (+0.01, +0.01%): beats, noise (DM z +0.39) | 74.30 vs 74.31 (+0.01, +0.01%): beats, noise (DM z +0.22) | 85.75 vs 85.74 (-0.02, -0.02%): does not beat, noise (DM z -0.22) |
| const_var | variance/crps | 44.79 vs 47.37 (+2.58, +5.45%): beats (DM z +12.25) | 54.99 vs 57.89 (+2.90, +5.02%): beats (DM z +9.53) | 63.42 vs 66.66 (+3.25, +4.87%): beats (DM z +7.92) |
| const_var | variance/nll | 5.8024 vs 5.9261 (+0.1237): beats (DM z +4.74) | 6.0122 vs 6.1233 (+0.1111): beats (DM z +3.53) | 6.1648 vs 6.2611 (+0.0962): beats (DM z +2.64) |
| const_var | variance/pit_ks | 0.0410 vs 0.1063 (+0.0652): beats (boot z +9.65) | 0.0360 vs 0.1055 (+0.0695): beats (boot z +10.12) | 0.0356 vs 0.1009 (+0.0653): beats (boot z +8.90) |
| const_var | variance/corr_var_err2_spearman | 0.3341 vs 0.0000 (+0.3341): beats (boot z +12.37) | 0.3175 vs 0.0000 (+0.3175): beats (boot z +11.16) | 0.3222 vs 0.0000 (+0.3222): beats (boot z +10.58) |
| rv_gauss | variance/crps | 44.79 vs 44.59 (-0.20, -0.45%): does not beat, significantly worse (DM z -2.72) | 54.99 vs 54.83 (-0.15, -0.28%): does not beat, noise (DM z -1.67) | 63.42 vs 63.32 (-0.10, -0.15%): does not beat, noise (DM z -0.96) |
| rv_gauss | variance/nll | 5.8024 vs 5.8784 (+0.0761): beats (DM z +3.39) | 6.0122 vs 6.0907 (+0.0785): beats (DM z +3.36) | 6.1648 vs 6.2328 (+0.0680): beats (DM z +3.22) |
| rv_gauss | variance/pit_ks | 0.0410 vs 0.0261 (-0.0150): does not beat, noise (boot z -1.78) | 0.0360 vs 0.0267 (-0.0093): does not beat, noise (boot z -1.06) | 0.0356 vs 0.0246 (-0.0110): does not beat, noise (boot z -1.20) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3341 vs 0.3373 (-0.0032): does not beat, noise (boot z -1.60) | 0.3175 vs 0.3188 (-0.0012): does not beat, noise (boot z -0.82) | 0.3222 vs 0.3207 (+0.0015): beats, noise (boot z +0.79) |
| har | variance/crps | 44.79 vs 44.28 (-0.51, -1.15%): does not beat, significantly worse (DM z -6.06) | 54.99 vs 54.40 (-0.58, -1.07%): does not beat, significantly worse (DM z -5.13) | 63.42 vs 62.77 (-0.65, -1.04%): does not beat, significantly worse (DM z -4.65) |
| har | variance/nll | 5.8024 vs 5.7795 (-0.0229): does not beat, noise (DM z -1.95) | 6.0122 vs 5.9815 (-0.0308): does not beat, noise (DM z -1.93) | 6.1648 vs 6.1226 (-0.0423): does not beat, significantly worse (DM z -2.39) |
| har | variance/pit_ks | 0.0410 vs 0.0172 (-0.0239): does not beat, significantly worse (boot z -5.12) | 0.0360 vs 0.0166 (-0.0194): does not beat, significantly worse (boot z -5.11) | 0.0356 vs 0.0214 (-0.0142): does not beat, significantly worse (boot z -3.57) |
| har | variance/corr_var_err2_spearman | 0.3341 vs 0.3574 (-0.0233): does not beat, significantly worse (boot z -3.63) | 0.3175 vs 0.3401 (-0.0225): does not beat, significantly worse (boot z -3.00) | 0.3222 vs 0.3431 (-0.0209): does not beat, significantly worse (boot z -2.23) |

## Backtest (costs included)

- n_trades: 619
- total_return: 0.0017
- sharpe_net: 0.3823
- sharpe_gross: 0.3823
- sortino: 0.5181
- max_drawdown: 0.0274
- hit_rate: 0.6252
- hit_rate_gross: 0.6252
- profit_factor: 1.0052
- avg_hold_bars: 9.5945
- exposure: 0.3999
- turnover: 1230.5235
- fees_paid: 0.0000
- traded_notional: 12305292.1678
- breakeven_cost_bps: 0.0276
- gross_edge_per_trade_bps: 0.0381
- costs_paid: 0.0000
- gross_pnl: 16.9930
- net_pnl: 16.9930

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 48.0708, indicator 68.8278 (clip 20).
Clipped steps over the run: main 5.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.4451 / 31.4553 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.1604 / 3.1654 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.6329 / 4.8804 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.4485 / 14.1625 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 5.9541 / 39.7921 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 25.6362 / 29.8500 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 10.5374 / 18.3370 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 48.0708 / 68.8278 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 26.1047 / 63.0439 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 2967.0000 / 3353.0000 / 3591.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.990 (corr skip/tower=0.351), h1=0.999 (corr skip/tower=-0.016), h2=0.983 (corr skip/tower=0.323).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7425, long_above 0.5234, short_below 0.4721, median 0.4976. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.17% | +0.38 | +2.74% | 619 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.88% .. +5.47%) | -0.04% | -0.05 | | |

The random null enters at the strategy's rate (0.0695 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 50% of its seeds on net return, 50% on net Sharpe and 50% on gross return.
