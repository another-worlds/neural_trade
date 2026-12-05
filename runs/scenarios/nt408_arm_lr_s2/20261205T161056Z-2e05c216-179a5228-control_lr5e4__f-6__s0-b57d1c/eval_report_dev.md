# Evaluation report - dev split - run `20261205T161056Z-2e05c216-179a5228-control_lr5e4__f-6__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.2866 | 0.2434 | 0.2111 |
| accuracy | 0.5224 | 0.5240 | 0.5204 |
| balanced accuracy | 0.5192 | 0.5223 | 0.5169 |
| precision (up) | 0.5260 | 0.5424 | 0.5339 |
| recall / sensitivity (up) | 0.3061 | 0.2659 | 0.2281 |
| specificity (down) | 0.7324 | 0.7788 | 0.8056 |
| F1 (up) | 0.3870 | 0.3568 | 0.3197 |
| MCC | 0.0425 | 0.0520 | 0.0414 |
| AUC | 0.5183 | 0.5179 | 0.5155 |
| AUC unmasked (every bar that moved, no deadband) | 0.5133 | 0.5145 | 0.5132 |
| Brier | 0.2495 | 0.2496 | 0.2498 |
| ECE (positive class) | 0.0088 | 0.0119 | 0.0096 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1334 / 1202 / 3289 / 3024 | 1304 / 1100 / 3872 / 3601 | 1190 / 1039 / 4306 / 4026 |
| Gaussian readout: calls up | 0.5820 | 0.4017 | 0.4015 |
| Gaussian readout: MCC | 0.0539 | -0.0064 | 0.0204 |
| Gaussian readout: AUC | 0.5278 | 0.5104 | 0.5144 |
| Gaussian readout: Brier | 0.2497 | 0.2499 | 0.2498 |
| Gaussian readout: ECE | 0.0162 | 0.0114 | 0.0039 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.65 | 125.47 | 142.35 |
| RMSE ($), raw heads | 105.40 | 127.12 | 145.40 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.78 | 88.48 | 101.71 |
| MAE ($), raw heads | 73.30 | 89.99 | 104.72 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0005 | 0.0004 | 0.0006 |
| skill vs zero, raw heads | -0.0150 | -0.0260 | -0.0425 |
| EV, served | -0.0002 | 0.0001 | 0.0003 |
| EV, raw heads | -0.0128 | -0.0269 | -0.0437 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0105 | 0.0160 | 0.0189 |
| corr, Spearman, raw heads | 0.0348 | 0.0202 | 0.0205 |
| mean predicted ($), served | 0.67 | -0.63 | -0.85 |
| mean predicted ($), raw heads | 3.02 | -4.15 | -6.71 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.5952 | 0.4044 | 0.3938 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.2228 | 0.1510 | 0.1268 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.30 | 66.80 | 77.42 |
| CRPSS vs constant variance | 0.0863 | 0.0884 | 0.0747 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 6.0445 | 6.2296 | 6.3938 |
| PIT KS | 0.1002 | 0.0969 | 0.1095 |
| var / err^2 Spearman | 0.2692 | 0.2704 | 0.2801 |
| coverage of the 90% interval | 0.8982 | 0.9002 | 0.9060 |
| width of the 90% interval ($) | 325.43 | 400.79 | 462.78 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0025 | [-0.0448, 0.0471] | NOISE |
| h1 | -0.0112 | [-0.0653, 0.0391] | NOISE |
| h2 | -0.0157 | [-0.0660, 0.0376] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.223 / h1 0.151 / h2 0.127) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7438 | 0.6118 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.7804 | 0.6787 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.5855 | 0.4092 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4854 | 0.6088 | 0.6338 | 0.3854 |
| expected if the two signs were independent | 0.4510 | 0.5545 | 0.5660 | 0.3385 |

- P(up) unanimity (all three horizons call the same side): 0.9263

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0425 vs 0.0439 (-0.0014): does not beat, noise (boot z -0.13) | 0.0520 vs 0.0607 (-0.0087): does not beat, noise (boot z -1.15) | 0.0414 vs 0.0425 (-0.0012): does not beat, noise (boot z -0.15) |
| logreg_lags | direction/auc | 0.5183 vs 0.5174 (+0.0009): beats, noise (boot z +0.36) | 0.5179 vs 0.5211 (-0.0032): does not beat, noise (boot z -0.97) | 0.5155 vs 0.5162 (-0.0006): does not beat, noise (boot z -0.16) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.49) | 0.2496 vs 0.2501 (+0.0004): beats, noise (DM z +0.60) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.80) |
| logreg_lags | direction/ece_pos | 0.0088 vs 0.0087 (-0.0001): does not beat, noise (boot z -0.01) | 0.0119 vs 0.0184 (+0.0065): beats, noise (boot z +0.59) | 0.0096 vs 0.0215 (+0.0120): beats, noise (boot z +0.82) |
| logreg_lags | direction/acc | 0.5224 vs 0.5223 (+0.0001): beats, noise (DM z +0.02) | 0.5240 vs 0.5269 (-0.0028): does not beat, noise (DM z -0.94) | 0.5204 vs 0.5205 (-0.0001): does not beat, noise (DM z -0.03) |
| logreg_lags | direction/bal_acc | 0.5192 vs 0.5180 (+0.0012): beats, noise (boot z +0.25) | 0.5223 vs 0.5250 (-0.0026): does not beat, noise (boot z -0.85) | 0.5169 vs 0.5167 (+0.0001): beats, noise (boot z +0.05) |
| contrarian | direction/mcc | 0.0425 vs 0.0393 (+0.0032): beats, noise (boot z +0.13) | 0.0520 vs 0.0507 (+0.0013): beats, noise (boot z +0.04) | 0.0414 vs 0.0357 (+0.0056): beats, noise (boot z +0.20) |
| contrarian | direction/auc | 0.5183 vs 0.5289 (-0.0105): does not beat, noise (boot z -0.73) | 0.5179 vs 0.5290 (-0.0111): does not beat, noise (boot z -0.75) | 0.5155 vs 0.5191 (-0.0035): does not beat, noise (boot z -0.23) |
| contrarian | direction/brier | 0.2495 vs 0.2491 (-0.0003): does not beat, noise (DM z -0.89) | 0.2496 vs 0.2491 (-0.0005): does not beat, noise (DM z -1.31) | 0.2498 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.58) |
| contrarian | direction/ece_pos | 0.0088 vs 0.0101 (+0.0013): beats, noise (boot z +0.18) | 0.0119 vs 0.0128 (+0.0010): beats, noise (boot z +0.11) | 0.0096 vs 0.0056 (-0.0039): does not beat, noise (boot z -0.52) |
| contrarian | direction/acc | 0.5224 vs 0.5210 (+0.0015): beats, noise (DM z +0.12) | 0.5240 vs 0.5256 (-0.0015): does not beat, noise (DM z -0.11) | 0.5204 vs 0.5187 (+0.0017): beats, noise (DM z +0.12) |
| contrarian | direction/bal_acc | 0.5192 vs 0.5189 (+0.0003): beats, noise (boot z +0.03) | 0.5223 vs 0.5250 (-0.0027): does not beat, noise (boot z -0.21) | 0.5169 vs 0.5175 (-0.0007): does not beat, noise (boot z -0.05) |
| class_prior | direction/mcc | 0.0425 vs 0.0000 (+0.0425): beats, noise (boot z +1.76) | 0.0520 vs 0.0000 (+0.0520): beats, noise (boot z +1.91) | 0.0414 vs 0.0000 (+0.0414): beats, noise (boot z +1.40) |
| class_prior | direction/auc | 0.5183 vs 0.5000 (+0.0183): beats, noise (boot z +1.22) | 0.5179 vs 0.5000 (+0.0179): beats, noise (boot z +1.04) | 0.5155 vs 0.5000 (+0.0155): beats, noise (boot z +0.82) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.15) | 0.2496 vs 0.2500 (+0.0003): beats, noise (DM z +0.84) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.49) |
| class_prior | direction/ece_pos | 0.0088 vs 0.0035 (-0.0054): does not beat, noise (boot z -0.84) | 0.0119 vs 0.0002 (-0.0117): does not beat, noise (boot z -1.48) | 0.0096 vs 0.0021 (-0.0074): does not beat, noise (boot z -1.02) |
| class_prior | direction/acc | 0.5224 vs 0.5075 (+0.0149): beats, noise (DM z +1.11) | 0.5240 vs 0.5034 (+0.0207): beats, noise (DM z +1.49) | 0.5204 vs 0.5061 (+0.0143): beats, noise (DM z +1.03) |
| class_prior | direction/bal_acc | 0.5192 vs 0.5000 (+0.0192): beats, noise (boot z +1.78) | 0.5223 vs 0.5000 (+0.0223): beats, noise (boot z +1.95) | 0.5169 vs 0.5000 (+0.0169): beats, noise (boot z +1.42) |
| zero_delta | delta/rmse | 104.65 vs 104.62 (-0.03, -0.03%): does not beat, noise (DM z -0.30) | 125.47 vs 125.50 (+0.03, +0.02%): beats, noise (DM z +0.22) | 142.35 vs 142.40 (+0.05, +0.03%): beats, noise (DM z +0.32) |
| zero_delta | delta/mae | 72.78 vs 72.82 (+0.04, +0.06%): beats, noise (DM z +0.80) | 88.48 vs 88.53 (+0.05, +0.05%): beats, noise (DM z +0.62) | 101.71 vs 101.73 (+0.02, +0.02%): beats, noise (DM z +0.25) |
| mean_delta | delta/rmse | 104.65 vs 104.64 (-0.01, -0.01%): does not beat, noise (DM z -0.06) | 125.47 vs 125.54 (+0.07, +0.05%): beats, noise (DM z +0.54) | 142.35 vs 142.47 (+0.11, +0.08%): beats, noise (DM z +0.69) |
| mean_delta | delta/mae | 72.78 vs 72.83 (+0.05, +0.07%): beats, noise (DM z +0.94) | 88.48 vs 88.54 (+0.06, +0.07%): beats, noise (DM z +0.71) | 101.71 vs 101.75 (+0.04, +0.04%): beats, noise (DM z +0.32) |
| const_var | variance/crps | 55.30 vs 60.52 (+5.23, +8.63%): beats (DM z +27.75) | 66.80 vs 73.28 (+6.48, +8.84%): beats (DM z +23.05) | 77.42 vs 83.67 (+6.25, +7.47%): beats (DM z +20.97) |
| const_var | variance/nll | 6.0445 vs 6.2182 (+0.1738): beats (DM z +19.49) | 6.2296 vs 6.4110 (+0.1813): beats (DM z +18.44) | 6.3938 vs 6.5428 (+0.1490): beats (DM z +18.22) |
| const_var | variance/pit_ks | 0.1002 vs 0.1580 (+0.0577): beats (boot z +25.22) | 0.0969 vs 0.1594 (+0.0625): beats (boot z +20.43) | 0.1095 vs 0.1590 (+0.0495): beats (boot z +18.77) |
| const_var | variance/corr_var_err2_spearman | 0.2692 vs 0.0000 (+0.2692): beats (boot z +10.58) | 0.2704 vs 0.0000 (+0.2704): beats (boot z +10.07) | 0.2801 vs 0.0000 (+0.2801): beats (boot z +9.78) |
| rv_gauss | variance/crps | 55.30 vs 53.56 (-1.74, -3.25%): does not beat, significantly worse (DM z -8.51) | 66.80 vs 64.99 (-1.81, -2.79%): does not beat, significantly worse (DM z -6.22) | 77.42 vs 74.54 (-2.89, -3.87%): does not beat, significantly worse (DM z -6.53) |
| rv_gauss | variance/nll | 6.0445 vs 6.0292 (-0.0152): does not beat, noise (DM z -0.63) | 6.2296 vs 6.2250 (-0.0046): does not beat, noise (DM z -0.17) | 6.3938 vs 6.3620 (-0.0319): does not beat, noise (DM z -0.99) |
| rv_gauss | variance/pit_ks | 0.1002 vs 0.0283 (-0.0720): does not beat, significantly worse (boot z -8.52) | 0.0969 vs 0.0281 (-0.0687): does not beat, significantly worse (boot z -7.67) | 0.1095 vs 0.0272 (-0.0823): does not beat, significantly worse (boot z -7.62) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2692 vs 0.2814 (-0.0122): does not beat, noise (boot z -1.36) | 0.2704 vs 0.2695 (+0.0009): beats, noise (boot z +0.09) | 0.2801 vs 0.2566 (+0.0235): beats (boot z +2.01) |
| har | variance/crps | 55.30 vs 53.30 (-2.00, -3.75%): does not beat, significantly worse (DM z -11.17) | 66.80 vs 64.58 (-2.22, -3.44%): does not beat, significantly worse (DM z -8.77) | 77.42 vs 73.98 (-3.44, -4.65%): does not beat, significantly worse (DM z -8.95) |
| har | variance/nll | 6.0445 vs 5.9896 (-0.0549): does not beat, significantly worse (DM z -2.90) | 6.2296 vs 6.1769 (-0.0527): does not beat, significantly worse (DM z -2.71) | 6.3938 vs 6.3060 (-0.0879): does not beat, significantly worse (DM z -3.89) |
| har | variance/pit_ks | 0.1002 vs 0.0229 (-0.0773): does not beat, significantly worse (boot z -10.51) | 0.0969 vs 0.0220 (-0.0748): does not beat, significantly worse (boot z -12.74) | 0.1095 vs 0.0213 (-0.0883): does not beat, significantly worse (boot z -11.33) |
| har | variance/corr_var_err2_spearman | 0.2692 vs 0.3020 (-0.0328): does not beat, significantly worse (boot z -3.63) | 0.2704 vs 0.2984 (-0.0280): does not beat, significantly worse (boot z -2.71) | 0.2801 vs 0.2894 (-0.0093): does not beat, noise (boot z -0.83) |

## Backtest (costs included)

- n_trades: 288
- total_return: 0.0216
- sharpe_net: 3.6307
- sharpe_gross: 3.6307
- sortino: 5.1566
- max_drawdown: 0.0331
- hit_rate: 0.5278
- hit_rate_gross: 0.5278
- profit_factor: 1.1021
- avg_hold_bars: 13.7396
- exposure: 0.2665
- turnover: 584.2519
- fees_paid: 0.0000
- traded_notional: 5842657.3235
- breakeven_cost_bps: 0.7407
- gross_edge_per_trade_bps: 0.7658
- costs_paid: 0.0000
- gross_pnl: 216.3772
- net_pnl: 216.3772

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 52.3453, indicator 124.6140 (clip 20).
Clipped steps over the run: main 12.0000, indicator 18.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.6710 / 13.9661 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.9813 / 3.4302 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.2127 / 8.0378 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.4589 / 9.2988 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.8859 / 77.7023 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 52.3453 / 124.6140 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 15.5334 / 51.0492 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 31.4707 / 63.8951 | 3.0000 / 2.0000 | 7.0% / 4.7% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 25.1675 / 69.7892 | 7.0000 / 10.0000 | 16.3% / 23.3% | 0.0000 | 3762.0000 / 4066.0000 / 4220.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.945 (corr skip/tower=0.450), h1=0.955 (corr skip/tower=0.332), h2=0.926 (corr skip/tower=0.342).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5623, long_above 0.5088, short_below 0.4771, median 0.4893. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.16% | +3.63 | +3.31% | 288 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.56% .. +4.31%) | -0.25% | -0.51 | | |

The random null enters at the strategy's rate (0.0264 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 84% of its seeds on net return, 79% on net Sharpe and 84% on gross return.
