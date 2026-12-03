# Evaluation report - dev split - run `20261203T211640Z-1211d6bd-89aca59e-noprobe__f-10__s0-2e40da`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5876 | 0.7038 | 0.6749 |
| accuracy | 0.5197 | 0.5287 | 0.5331 |
| balanced accuracy | 0.5181 | 0.5239 | 0.5288 |
| precision (up) | 0.5246 | 0.5287 | 0.5338 |
| recall / sensitivity (up) | 0.6054 | 0.7272 | 0.7029 |
| specificity (down) | 0.4308 | 0.3207 | 0.3546 |
| F1 (up) | 0.5621 | 0.6123 | 0.6068 |
| MCC | 0.0367 | 0.0524 | 0.0614 |
| AUC | 0.5210 | 0.5287 | 0.5400 |
| AUC unmasked (every bar that moved, no deadband) | 0.5193 | 0.5198 | 0.5285 |
| Brier | 0.2496 | 0.2495 | 0.2492 |
| ECE (positive class) | 0.0102 | 0.0179 | 0.0215 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2669 / 2419 / 1831 / 1740 | 3612 / 3220 / 1520 / 1355 | 3708 / 3238 / 1779 / 1567 |
| Gaussian readout: calls up | 0.8085 | 0.7889 | 0.7627 |
| Gaussian readout: MCC | 0.0271 | 0.0265 | 0.0387 |
| Gaussian readout: AUC | 0.5248 | 0.5277 | 0.5181 |
| Gaussian readout: Brier | 0.2499 | 0.2495 | 0.2498 |
| Gaussian readout: ECE | 0.0144 | 0.0090 | 0.0177 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.29 | 154.35 | 178.53 |
| RMSE ($), raw heads | 126.87 | 155.70 | 182.92 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.30 | 101.66 | 118.16 |
| MAE ($), raw heads | 84.79 | 104.01 | 124.34 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0002 | 0.0010 | 0.0005 |
| skill vs zero, raw heads | -0.0252 | -0.0166 | -0.0493 |
| EV, served | 0.0001 | 0.0005 | -0.0000 |
| EV, raw heads | -0.0146 | -0.0116 | -0.0350 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0144 | 0.0236 | 0.0039 |
| corr, Spearman, raw heads | 0.0246 | 0.0205 | 0.0105 |
| mean predicted ($), served | 0.40 | 1.87 | 1.55 |
| mean predicted ($), raw heads | 16.18 | 16.16 | 28.09 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.8508 | 0.8201 | 0.7905 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0249 | 0.1159 | 0.0553 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.25 | 76.46 | 89.81 |
| CRPSS vs constant variance | 0.1474 | 0.1440 | 0.1312 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1463 | 6.3413 | 6.5179 |
| PIT KS | 0.0979 | 0.0861 | 0.1042 |
| var / err^2 Spearman | 0.3495 | 0.3343 | 0.3350 |
| coverage of the 90% interval | 0.8923 | 0.8845 | 0.8787 |
| width of the 90% interval ($) | 346.32 | 418.74 | 477.99 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0079 | [-0.0260, 0.0426] | NOISE |
| h1 | -0.0099 | [-0.0517, 0.0241] | NOISE |
| h2 | 0.0100 | [-0.0372, 0.0491] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.025 / h1 0.116 / h2 0.055) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5908 | 0.9707 | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.8041 | 0.3434 | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.4656 | 0.3176 | 0.3277 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6606 | 0.7671 | 0.7697 | 0.5870 |
| expected if the two signs were independent | 0.5872 | 0.6491 | 0.6145 | 0.4722 |

- P(up) unanimity (all three horizons call the same side): 0.8106

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0367 vs 0.0008 (+0.0360): beats (boot z +2.29) | 0.0524 vs 0.0176 (+0.0348): beats, noise (boot z +1.46) | 0.0614 vs 0.0411 (+0.0203): beats, noise (boot z +0.77) |
| logreg_lags | direction/auc | 0.5210 vs 0.5127 (+0.0083): beats, noise (boot z +1.86) | 0.5287 vs 0.5147 (+0.0140): beats (boot z +2.01) | 0.5400 vs 0.5271 (+0.0129): beats, noise (boot z +1.39) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.97) | 0.2495 vs 0.2498 (+0.0004): beats, noise (DM z +1.11) | 0.2492 vs 0.2495 (+0.0003): beats, noise (DM z +1.02) |
| logreg_lags | direction/ece_pos | 0.0102 vs 0.0173 (+0.0072): beats, noise (boot z +0.64) | 0.0179 vs 0.0174 (-0.0005): does not beat, noise (boot z -0.05) | 0.0215 vs 0.0170 (-0.0045): does not beat, noise (boot z -0.45) |
| logreg_lags | direction/acc | 0.5197 vs 0.4986 (+0.0211): beats (DM z +2.25) | 0.5287 vs 0.5060 (+0.0227): beats, noise (DM z +1.51) | 0.5331 vs 0.5179 (+0.0153): beats, noise (DM z +0.99) |
| logreg_lags | direction/bal_acc | 0.5181 vs 0.5004 (+0.0177): beats (boot z +2.30) | 0.5239 vs 0.5086 (+0.0153): beats, noise (boot z +1.36) | 0.5288 vs 0.5202 (+0.0086): beats, noise (boot z +0.69) |
| contrarian | direction/mcc | 0.0367 vs 0.0009 (+0.0358): beats, noise (boot z +1.72) | 0.0524 vs 0.0099 (+0.0425): beats, noise (boot z +1.59) | 0.0614 vs 0.0239 (+0.0375): beats, noise (boot z +1.29) |
| contrarian | direction/auc | 0.5210 vs 0.5048 (+0.0162): beats, noise (boot z +1.89) | 0.5287 vs 0.5139 (+0.0148): beats, noise (boot z +1.63) | 0.5400 vs 0.5316 (+0.0084): beats, noise (boot z +0.78) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.43) | 0.2495 vs 0.2499 (+0.0004): beats, noise (DM z +1.30) | 0.2492 vs 0.2494 (+0.0002): beats, noise (DM z +0.59) |
| contrarian | direction/ece_pos | 0.0102 vs 0.0150 (+0.0048): beats, noise (boot z +0.47) | 0.0179 vs 0.0169 (-0.0010): does not beat, noise (boot z -0.10) | 0.0215 vs 0.0167 (-0.0048): does not beat, noise (boot z -0.43) |
| contrarian | direction/acc | 0.5197 vs 0.4976 (+0.0221): beats, noise (DM z +1.80) | 0.5287 vs 0.5015 (+0.0272): beats, noise (DM z +1.63) | 0.5331 vs 0.5075 (+0.0257): beats, noise (DM z +1.41) |
| contrarian | direction/bal_acc | 0.5181 vs 0.5004 (+0.0177): beats, noise (boot z +1.75) | 0.5239 vs 0.5048 (+0.0192): beats, noise (boot z +1.54) | 0.5288 vs 0.5114 (+0.0174): beats, noise (boot z +1.27) |
| class_prior | direction/mcc | 0.0367 vs 0.0000 (+0.0367): beats, noise (boot z +1.59) | 0.0524 vs 0.0000 (+0.0524): beats (boot z +2.22) | 0.0614 vs 0.0000 (+0.0614): beats (boot z +2.20) |
| class_prior | direction/auc | 0.5210 vs 0.5000 (+0.0210): beats, noise (boot z +1.48) | 0.5287 vs 0.5000 (+0.0287): beats, noise (boot z +1.90) | 0.5400 vs 0.5000 (+0.0400): beats (boot z +2.37) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.42) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.49) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +1.86) |
| class_prior | direction/ece_pos | 0.0102 vs 0.0131 (+0.0029): beats, noise (boot z +0.38) | 0.0179 vs 0.0150 (-0.0029): does not beat, noise (boot z -0.31) | 0.0215 vs 0.0157 (-0.0058): does not beat, noise (boot z -0.52) |
| class_prior | direction/acc | 0.5197 vs 0.4908 (+0.0289): beats, noise (DM z +1.42) | 0.5287 vs 0.4883 (+0.0404): beats, noise (DM z +1.56) | 0.5331 vs 0.4875 (+0.0457): beats, noise (DM z +1.65) |
| class_prior | direction/bal_acc | 0.5181 vs 0.5000 (+0.0181): beats, noise (boot z +1.59) | 0.5239 vs 0.5000 (+0.0239): beats (boot z +2.23) | 0.5288 vs 0.5000 (+0.0288): beats (boot z +2.20) |
| zero_delta | delta/rmse | 125.29 vs 125.30 (+0.01, +0.01%): beats, noise (DM z +1.28) | 154.35 vs 154.43 (+0.08, +0.05%): beats, noise (DM z +1.05) | 178.53 vs 178.57 (+0.04, +0.02%): beats, noise (DM z +0.65) |
| zero_delta | delta/mae | 82.30 vs 82.32 (+0.02, +0.02%): beats, noise (DM z +1.60) | 101.66 vs 101.69 (+0.03, +0.03%): beats, noise (DM z +0.37) | 118.16 vs 118.17 (+0.02, +0.01%): beats, noise (DM z +0.25) |
| mean_delta | delta/rmse | 125.29 vs 125.37 (+0.08, +0.07%): beats, noise (DM z +1.47) | 154.35 vs 154.55 (+0.20, +0.13%): beats, noise (DM z +1.44) | 178.53 vs 178.76 (+0.23, +0.13%): beats, noise (DM z +1.31) |
| mean_delta | delta/mae | 82.30 vs 82.39 (+0.09, +0.11%): beats, noise (DM z +1.70) | 101.66 vs 101.77 (+0.11, +0.11%): beats, noise (DM z +0.80) | 118.16 vs 118.30 (+0.15, +0.12%): beats, noise (DM z +0.88) |
| const_var | variance/crps | 62.25 vs 73.01 (+10.76, +14.74%): beats (DM z +32.61) | 76.46 vs 89.33 (+12.86, +14.40%): beats (DM z +23.59) | 89.81 vs 103.37 (+13.56, +13.12%): beats (DM z +22.02) |
| const_var | variance/nll | 6.1463 vs 6.4391 (+0.2928): beats (DM z +15.85) | 6.3413 vs 6.6337 (+0.2924): beats (DM z +12.43) | 6.5179 vs 6.7746 (+0.2566): beats (DM z +12.80) |
| const_var | variance/pit_ks | 0.0979 vs 0.1872 (+0.0893): beats (boot z +22.44) | 0.0861 vs 0.1888 (+0.1027): beats (boot z +14.94) | 0.1042 vs 0.1889 (+0.0847): beats (boot z +17.92) |
| const_var | variance/corr_var_err2_spearman | 0.3495 vs 0.0000 (+0.3495): beats (boot z +12.93) | 0.3343 vs 0.0000 (+0.3343): beats (boot z +11.43) | 0.3350 vs 0.0000 (+0.3350): beats (boot z +11.07) |
| rv_gauss | variance/crps | 62.25 vs 60.31 (-1.94, -3.21%): does not beat, significantly worse (DM z -8.87) | 76.46 vs 74.73 (-1.74, -2.33%): does not beat, significantly worse (DM z -5.49) | 89.81 vs 87.11 (-2.70, -3.10%): does not beat, significantly worse (DM z -5.99) |
| rv_gauss | variance/nll | 6.1463 vs 6.1853 (+0.0390): beats, noise (DM z +0.99) | 6.3413 vs 6.4271 (+0.0858): beats, noise (DM z +1.87) | 6.5179 vs 6.5912 (+0.0732): beats, noise (DM z +1.38) |
| rv_gauss | variance/pit_ks | 0.0979 vs 0.0285 (-0.0694): does not beat, significantly worse (boot z -8.26) | 0.0861 vs 0.0362 (-0.0499): does not beat, significantly worse (boot z -4.76) | 0.1042 vs 0.0405 (-0.0637): does not beat, significantly worse (boot z -5.62) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3495 vs 0.3612 (-0.0116): does not beat, noise (boot z -1.45) | 0.3343 vs 0.3506 (-0.0163): does not beat, noise (boot z -1.70) | 0.3350 vs 0.3413 (-0.0063): does not beat, noise (boot z -0.68) |
| har | variance/crps | 62.25 vs 60.06 (-2.19, -3.65%): does not beat, significantly worse (DM z -10.08) | 76.46 vs 74.29 (-2.17, -2.93%): does not beat, significantly worse (DM z -6.96) | 89.81 vs 86.52 (-3.29, -3.80%): does not beat, significantly worse (DM z -7.83) |
| har | variance/nll | 6.1463 vs 6.1874 (+0.0411): beats, noise (DM z +0.78) | 6.3413 vs 6.3925 (+0.0512): beats, noise (DM z +1.00) | 6.5179 vs 6.5343 (+0.0164): beats, noise (DM z +0.31) |
| har | variance/pit_ks | 0.0979 vs 0.0277 (-0.0702): does not beat, significantly worse (boot z -8.29) | 0.0861 vs 0.0310 (-0.0550): does not beat, significantly worse (boot z -5.31) | 0.1042 vs 0.0331 (-0.0711): does not beat, significantly worse (boot z -6.38) |
| har | variance/corr_var_err2_spearman | 0.3495 vs 0.3674 (-0.0179): does not beat, significantly worse (boot z -2.60) | 0.3343 vs 0.3568 (-0.0225): does not beat, significantly worse (boot z -2.43) | 0.3350 vs 0.3464 (-0.0114): does not beat, noise (boot z -1.21) |

## Backtest (costs included)

- n_trades: 404
- total_return: 0.0045
- sharpe_net: 0.8119
- sharpe_gross: 0.8119
- sortino: 1.1221
- max_drawdown: 0.0300
- hit_rate: 0.5990
- hit_rate_gross: 0.5990
- profit_factor: 1.0164
- avg_hold_bars: 10.3614
- exposure: 0.2819
- turnover: 816.9340
- fees_paid: 0.0000
- traded_notional: 8169402.7556
- breakeven_cost_bps: 0.1091
- gross_edge_per_trade_bps: 0.1281
- costs_paid: 0.0000
- gross_pnl: 44.5833
- net_pnl: 44.5833

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 169.1890, indicator 567.9785 (clip 20).
Clipped steps over the run: main 4.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9597 / 25.2200 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.6223 / 2.1661 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.1454 / 8.8611 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.0621 / 7.4320 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.2189 / 17.2963 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3556.0000 / 3857.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 12.9638 / 11.9892 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3642.0000 / 3841.0000 / 4029.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 169.1890 / 567.9785 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3744.0000 / 4002.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 33.6566 / 42.2726 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 3617.0000 / 3836.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.981 (corr skip/tower=0.393), h1=0.961 (corr skip/tower=0.260), h2=0.947 (corr skip/tower=0.368).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4714, long_above 0.5160, short_below 0.4829, median 0.5036. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.45% | +0.81 | +3.00% | 404 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.48% .. +3.92%) | +0.03% | +0.04 | | |

The random null enters at the strategy's rate (0.0379 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 52% of its seeds on net return, 49% on net Sharpe and 52% on gross return.
