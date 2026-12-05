# Evaluation report - dev split - run `20261205T161724Z-2e05c216-2cb7bd2f-control_lr2p5e4__f-6__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.3249 | 0.2726 | 0.2571 |
| accuracy | 0.5187 | 0.5238 | 0.5223 |
| balanced accuracy | 0.5161 | 0.5223 | 0.5193 |
| precision (up) | 0.5172 | 0.5375 | 0.5315 |
| recall / sensitivity (up) | 0.3412 | 0.2950 | 0.2766 |
| specificity (down) | 0.6909 | 0.7496 | 0.7620 |
| F1 (up) | 0.4112 | 0.3809 | 0.3639 |
| MCC | 0.0343 | 0.0501 | 0.0442 |
| AUC | 0.5189 | 0.5180 | 0.5159 |
| AUC unmasked (every bar that moved, no deadband) | 0.5137 | 0.5149 | 0.5138 |
| Brier | 0.2495 | 0.2496 | 0.2498 |
| ECE (positive class) | 0.0051 | 0.0114 | 0.0098 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1487 / 1388 / 3103 / 2871 | 1447 / 1245 / 3727 / 3458 | 1443 / 1272 / 4073 / 3773 |
| Gaussian readout: calls up | 0.6843 | 0.5852 | 0.5526 |
| Gaussian readout: MCC | 0.0379 | 0.0150 | 0.0181 |
| Gaussian readout: AUC | 0.5356 | 0.5190 | 0.5226 |
| Gaussian readout: Brier | 0.2497 | 0.2498 | 0.2497 |
| Gaussian readout: ECE | 0.0116 | 0.0060 | 0.0089 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.65 | 125.54 | 142.43 |
| RMSE ($), raw heads | 106.25 | 128.52 | 147.30 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.77 | 88.46 | 101.66 |
| MAE ($), raw heads | 73.55 | 90.39 | 105.48 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0006 | -0.0007 | -0.0004 |
| skill vs zero, raw heads | -0.0314 | -0.0488 | -0.0700 |
| EV, served | -0.0002 | -0.0003 | 0.0002 |
| EV, raw heads | -0.0235 | -0.0428 | -0.0634 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0056 | 0.0072 | 0.0213 |
| corr, Spearman, raw heads | 0.0456 | 0.0341 | 0.0324 |
| mean predicted ($), served | 0.87 | 0.78 | 1.07 |
| mean predicted ($), raw heads | 7.11 | 6.69 | 7.66 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.6853 | 0.5843 | 0.5431 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.1223 | 0.1168 | 0.1403 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.13 | 66.76 | 77.33 |
| CRPSS vs constant variance | 0.0891 | 0.0890 | 0.0758 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 6.0344 | 6.2245 | 6.3881 |
| PIT KS | 0.0998 | 0.1023 | 0.1147 |
| var / err^2 Spearman | 0.2688 | 0.2739 | 0.2700 |
| coverage of the 90% interval | 0.8981 | 0.9005 | 0.9052 |
| width of the 90% interval ($) | 325.29 | 400.94 | 463.01 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0113 | [-0.0355, 0.0536] | NOISE |
| h1 | -0.0057 | [-0.0571, 0.0453] | NOISE |
| h2 | -0.0150 | [-0.0672, 0.0387] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.122 / h1 0.117 / h2 0.140) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7445 | 0.7296 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.7385 | 0.8036 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.5400 | 0.5833 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4920 | 0.5451 | 0.5950 | 0.3553 |
| expected if the two signs were independent | 0.4188 | 0.4567 | 0.4770 | 0.2701 |

- P(up) unanimity (all three horizons call the same side): 0.9247

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0343 vs 0.0439 (-0.0096): does not beat, noise (boot z -0.73) | 0.0501 vs 0.0607 (-0.0106): does not beat, noise (boot z -0.99) | 0.0442 vs 0.0425 (+0.0017): beats, noise (boot z +0.14) |
| logreg_lags | direction/auc | 0.5189 vs 0.5174 (+0.0015): beats, noise (boot z +0.55) | 0.5180 vs 0.5211 (-0.0030): does not beat, noise (boot z -1.00) | 0.5159 vs 0.5162 (-0.0003): does not beat, noise (boot z -0.07) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.45) | 0.2496 vs 0.2501 (+0.0004): beats, noise (DM z +0.61) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.88) |
| logreg_lags | direction/ece_pos | 0.0051 vs 0.0087 (+0.0037): beats, noise (boot z +0.38) | 0.0114 vs 0.0184 (+0.0071): beats, noise (boot z +0.63) | 0.0098 vs 0.0215 (+0.0117): beats, noise (boot z +0.79) |
| logreg_lags | direction/acc | 0.5187 vs 0.5223 (-0.0036): does not beat, noise (DM z -0.55) | 0.5238 vs 0.5269 (-0.0030): does not beat, noise (DM z -0.66) | 0.5223 vs 0.5205 (+0.0018): beats, noise (DM z +0.32) |
| logreg_lags | direction/bal_acc | 0.5161 vs 0.5180 (-0.0020): does not beat, noise (boot z -0.33) | 0.5223 vs 0.5250 (-0.0027): does not beat, noise (boot z -0.58) | 0.5193 vs 0.5167 (+0.0026): beats, noise (boot z +0.50) |
| contrarian | direction/mcc | 0.0343 vs 0.0393 (-0.0050): does not beat, noise (boot z -0.20) | 0.0501 vs 0.0507 (-0.0006): does not beat, noise (boot z -0.02) | 0.0442 vs 0.0357 (+0.0085): beats, noise (boot z +0.29) |
| contrarian | direction/auc | 0.5189 vs 0.5289 (-0.0100): does not beat, noise (boot z -0.68) | 0.5180 vs 0.5290 (-0.0110): does not beat, noise (boot z -0.73) | 0.5159 vs 0.5191 (-0.0031): does not beat, noise (boot z -0.20) |
| contrarian | direction/brier | 0.2495 vs 0.2491 (-0.0003): does not beat, noise (DM z -0.90) | 0.2496 vs 0.2491 (-0.0005): does not beat, noise (DM z -1.29) | 0.2498 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.50) |
| contrarian | direction/ece_pos | 0.0051 vs 0.0101 (+0.0051): beats, noise (boot z +0.71) | 0.0114 vs 0.0128 (+0.0015): beats, noise (boot z +0.17) | 0.0098 vs 0.0056 (-0.0042): does not beat, noise (boot z -0.53) |
| contrarian | direction/acc | 0.5187 vs 0.5210 (-0.0023): does not beat, noise (DM z -0.19) | 0.5238 vs 0.5256 (-0.0017): does not beat, noise (DM z -0.13) | 0.5223 vs 0.5187 (+0.0036): beats, noise (DM z +0.26) |
| contrarian | direction/bal_acc | 0.5161 vs 0.5189 (-0.0028): does not beat, noise (boot z -0.24) | 0.5223 vs 0.5250 (-0.0027): does not beat, noise (boot z -0.21) | 0.5193 vs 0.5175 (+0.0018): beats, noise (boot z +0.14) |
| class_prior | direction/mcc | 0.0343 vs 0.0000 (+0.0343): beats, noise (boot z +1.44) | 0.0501 vs 0.0000 (+0.0501): beats, noise (boot z +1.84) | 0.0442 vs 0.0000 (+0.0442): beats, noise (boot z +1.47) |
| class_prior | direction/auc | 0.5189 vs 0.5000 (+0.0189): beats, noise (boot z +1.25) | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.04) | 0.5159 vs 0.5000 (+0.0159): beats, noise (boot z +0.83) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.08) | 0.2496 vs 0.2500 (+0.0003): beats, noise (DM z +0.81) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.46) |
| class_prior | direction/ece_pos | 0.0051 vs 0.0035 (-0.0016): does not beat, noise (boot z -0.30) | 0.0114 vs 0.0002 (-0.0112): does not beat, noise (boot z -1.40) | 0.0098 vs 0.0021 (-0.0077): does not beat, noise (boot z -0.96) |
| class_prior | direction/acc | 0.5187 vs 0.5075 (+0.0112): beats, noise (DM z +0.78) | 0.5238 vs 0.5034 (+0.0205): beats, noise (DM z +1.40) | 0.5223 vs 0.5061 (+0.0162): beats, noise (DM z +1.04) |
| class_prior | direction/bal_acc | 0.5161 vs 0.5000 (+0.0161): beats, noise (boot z +1.46) | 0.5223 vs 0.5000 (+0.0223): beats, noise (boot z +1.87) | 0.5193 vs 0.5000 (+0.0193): beats, noise (boot z +1.49) |
| zero_delta | delta/rmse | 104.65 vs 104.62 (-0.03, -0.03%): does not beat, noise (DM z -0.42) | 125.54 vs 125.50 (-0.04, -0.03%): does not beat, noise (DM z -0.36) | 142.43 vs 142.40 (-0.03, -0.02%): does not beat, noise (DM z -0.15) |
| zero_delta | delta/mae | 72.77 vs 72.82 (+0.05, +0.07%): beats, noise (DM z +1.18) | 88.46 vs 88.53 (+0.07, +0.08%): beats, noise (DM z +0.99) | 101.66 vs 101.73 (+0.07, +0.07%): beats, noise (DM z +0.55) |
| mean_delta | delta/rmse | 104.65 vs 104.64 (-0.01, -0.01%): does not beat, noise (DM z -0.15) | 125.54 vs 125.54 (-0.00, -0.00%): does not beat, noise (DM z -0.01) | 142.43 vs 142.47 (+0.03, +0.02%): beats, noise (DM z +0.18) |
| mean_delta | delta/mae | 72.77 vs 72.83 (+0.06, +0.08%): beats, noise (DM z +1.45) | 88.46 vs 88.54 (+0.08, +0.10%): beats, noise (DM z +1.23) | 101.66 vs 101.75 (+0.08, +0.08%): beats, noise (DM z +0.65) |
| const_var | variance/crps | 55.13 vs 60.52 (+5.39, +8.91%): beats (DM z +27.30) | 66.76 vs 73.28 (+6.52, +8.90%): beats (DM z +22.82) | 77.33 vs 83.67 (+6.34, +7.58%): beats (DM z +20.38) |
| const_var | variance/nll | 6.0344 vs 6.2182 (+0.1838): beats (DM z +20.46) | 6.2245 vs 6.4110 (+0.1864): beats (DM z +19.96) | 6.3881 vs 6.5428 (+0.1547): beats (DM z +19.81) |
| const_var | variance/pit_ks | 0.0998 vs 0.1580 (+0.0581): beats (boot z +21.42) | 0.1023 vs 0.1594 (+0.0571): beats (boot z +18.77) | 0.1147 vs 0.1590 (+0.0443): beats (boot z +16.74) |
| const_var | variance/corr_var_err2_spearman | 0.2688 vs 0.0000 (+0.2688): beats (boot z +10.48) | 0.2739 vs 0.0000 (+0.2739): beats (boot z +10.16) | 0.2700 vs 0.0000 (+0.2700): beats (boot z +9.20) |
| rv_gauss | variance/crps | 55.13 vs 53.56 (-1.57, -2.93%): does not beat, significantly worse (DM z -8.07) | 66.76 vs 64.99 (-1.77, -2.73%): does not beat, significantly worse (DM z -6.24) | 77.33 vs 74.54 (-2.80, -3.75%): does not beat, significantly worse (DM z -6.55) |
| rv_gauss | variance/nll | 6.0344 vs 6.0292 (-0.0052): does not beat, noise (DM z -0.22) | 6.2245 vs 6.2250 (+0.0005): beats, noise (DM z +0.02) | 6.3881 vs 6.3620 (-0.0262): does not beat, noise (DM z -0.81) |
| rv_gauss | variance/pit_ks | 0.0998 vs 0.0283 (-0.0716): does not beat, significantly worse (boot z -8.82) | 0.1023 vs 0.0281 (-0.0741): does not beat, significantly worse (boot z -8.27) | 0.1147 vs 0.0272 (-0.0874): does not beat, significantly worse (boot z -8.03) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2688 vs 0.2814 (-0.0126): does not beat, noise (boot z -1.33) | 0.2739 vs 0.2695 (+0.0043): beats, noise (boot z +0.48) | 0.2700 vs 0.2566 (+0.0134): beats, noise (boot z +1.10) |
| har | variance/crps | 55.13 vs 53.30 (-1.83, -3.44%): does not beat, significantly worse (DM z -10.71) | 66.76 vs 64.58 (-2.18, -3.38%): does not beat, significantly worse (DM z -8.74) | 77.33 vs 73.98 (-3.35, -4.53%): does not beat, significantly worse (DM z -8.96) |
| har | variance/nll | 6.0344 vs 5.9896 (-0.0448): does not beat, significantly worse (DM z -2.41) | 6.2245 vs 6.1769 (-0.0476): does not beat, significantly worse (DM z -2.41) | 6.3881 vs 6.3060 (-0.0821): does not beat, significantly worse (DM z -3.63) |
| har | variance/pit_ks | 0.0998 vs 0.0229 (-0.0769): does not beat, significantly worse (boot z -10.90) | 0.1023 vs 0.0220 (-0.0802): does not beat, significantly worse (boot z -13.20) | 0.1147 vs 0.0213 (-0.0934): does not beat, significantly worse (boot z -11.32) |
| har | variance/corr_var_err2_spearman | 0.2688 vs 0.3020 (-0.0332): does not beat, significantly worse (boot z -3.42) | 0.2739 vs 0.2984 (-0.0245): does not beat, significantly worse (boot z -2.39) | 0.2700 vs 0.2894 (-0.0194): does not beat, noise (boot z -1.48) |

## Backtest (costs included)

- n_trades: 285
- total_return: 0.0178
- sharpe_net: 3.0376
- sharpe_gross: 3.0376
- sortino: 4.2963
- max_drawdown: 0.0328
- hit_rate: 0.5404
- hit_rate_gross: 0.5404
- profit_factor: 1.0863
- avg_hold_bars: 13.8877
- exposure: 0.2666
- turnover: 573.7542
- fees_paid: 0.0000
- traded_notional: 5737690.3491
- breakeven_cost_bps: 0.6205
- gross_edge_per_trade_bps: 0.6417
- costs_paid: 0.0000
- gross_pnl: 178.0191
- net_pnl: 178.0191

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 31.6710, indicator 77.1869 (clip 20).
Clipped steps over the run: main 4.0000, indicator 13.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.6710 / 35.8366 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7222 / 23.6688 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.2776 / 18.0216 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 1.9765 / 2.9901 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 3.1912 / 4.6671 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 7.7837 / 12.3225 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 10.1891 / 77.1869 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 13.8295 / 15.9131 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 31.0229 / 60.5052 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3762.0000 / 4066.0000 / 4220.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 17.2277 / 24.3362 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3752.0000 / 4050.0000 / 4208.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 18.7142 / 41.8016 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3766.0000 / 4046.0000 / 4246.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.926 (corr skip/tower=0.329), h1=0.980 (corr skip/tower=0.104), h2=0.940 (corr skip/tower=0.250).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5721, long_above 0.5113, short_below 0.4764, median 0.4898. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.78% | +3.04 | +3.28% | 285 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.33% .. +4.28%) | -0.27% | -0.57 | | |

The random null enters at the strategy's rate (0.0262 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 78% of its seeds on net return, 74% on net Sharpe and 78% on gross return.
