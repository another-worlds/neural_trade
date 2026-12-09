# Evaluation report - dev split - run `20261208T211018Z-1ba20f8e-98582d4c-compact__f-2__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.3273 | 0.3590 | 0.4232 |
| accuracy | 0.5086 | 0.4946 | 0.4944 |
| balanced accuracy | 0.5115 | 0.4989 | 0.4967 |
| precision (up) | 0.5258 | 0.5138 | 0.5113 |
| recall / sensitivity (up) | 0.3386 | 0.3580 | 0.4200 |
| specificity (down) | 0.6844 | 0.6399 | 0.5734 |
| F1 (up) | 0.4120 | 0.4220 | 0.4612 |
| MCC | 0.0245 | -0.0022 | -0.0067 |
| AUC | 0.5217 | 0.5092 | 0.5058 |
| AUC unmasked (every bar that moved, no deadband) | 0.5157 | 0.5004 | 0.4981 |
| Brier | 0.2504 | 0.2509 | 0.2512 |
| ECE (positive class) | 0.0218 | 0.0263 | 0.0299 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 1537 / 1386 / 3005 / 3002 | 1810 / 1713 / 3044 / 3246 | 2226 / 2128 / 2860 / 3074 |
| Gaussian readout: calls up | 0.6392 | 0.5347 | 0.5243 |
| Gaussian readout: MCC | 0.0022 | 0.0472 | 0.0036 |
| Gaussian readout: AUC | 0.5063 | 0.5230 | 0.4973 |
| Gaussian readout: Brier | 0.2499 | 0.2497 | 0.2509 |
| Gaussian readout: ECE | 0.0049 | 0.0168 | 0.0171 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.18 | 156.42 | 181.59 |
| RMSE ($), raw heads | 128.78 | 158.31 | 184.11 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.60 | 98.53 | 114.24 |
| MAE ($), raw heads | 82.09 | 100.23 | 117.02 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0005 | 0.0007 | -0.0002 |
| skill vs zero, raw heads | -0.0089 | -0.0236 | -0.0282 |
| EV, served | 0.0002 | 0.0009 | -0.0004 |
| EV, raw heads | -0.0107 | -0.0210 | -0.0293 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0136 | 0.0374 | 0.0102 |
| corr, Spearman, raw heads | 0.0117 | 0.0394 | -0.0014 |
| mean predicted ($), served | 0.41 | -0.27 | 0.27 |
| mean predicted ($), raw heads | 3.43 | -3.11 | 1.48 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.6812 | 0.5766 | 0.5668 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.1189 | 0.0861 | 0.1844 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.11 | 73.05 | 84.81 |
| CRPSS vs constant variance | 0.0374 | 0.0329 | 0.0319 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0430 | 0.0395 | 0.0384 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0381 | 0.0340 | 0.0311 |
| NLL | 6.1271 | 6.3589 | 6.5816 |
| PIT KS | 0.0253 | 0.0253 | 0.0326 |
| var / err^2 Spearman | 0.4112 | 0.3970 | 0.4012 |
| coverage of the 90% interval | 0.8971 | 0.8991 | 0.8974 |
| width of the 90% interval ($) | 358.76 | 438.93 | 509.18 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0292 | [-0.0130, 0.0643] | NOISE |
| h1 | 0.0289 | [-0.0140, 0.0723] | NOISE |
| h2 | 0.0127 | [-0.0267, 0.0574] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.119 / h1 0.086 / h2 0.184) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7618 | 0.5856 | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.7657 | 0.9242 | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.5828 | 0.5456 | 0.3133 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6444 | 0.7255 | 0.7200 | 0.5386 |
| expected if the two signs were independent | 0.4681 | 0.4895 | 0.4982 | 0.3311 |

- P(up) unanimity (all three horizons call the same side): 0.8467

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0245 vs 0.0716 (-0.0471): does not beat, significantly worse (boot z -2.61) | -0.0022 vs 0.0301 (-0.0323): does not beat, noise (boot z -1.84) | -0.0067 vs 0.0353 (-0.0420): does not beat, significantly worse (boot z -2.41) |
| logreg_lags | direction/auc | 0.5217 vs 0.5394 (-0.0177): does not beat, significantly worse (boot z -2.28) | 0.5092 vs 0.5258 (-0.0166): does not beat, noise (boot z -1.81) | 0.5058 vs 0.5259 (-0.0201): does not beat, noise (boot z -1.91) |
| logreg_lags | direction/brier | 0.2504 vs 0.2496 (-0.0007): does not beat, noise (DM z -1.89) | 0.2509 vs 0.2506 (-0.0003): does not beat, noise (DM z -0.52) | 0.2512 vs 0.2503 (-0.0009): does not beat, noise (DM z -1.62) |
| logreg_lags | direction/ece_pos | 0.0218 vs 0.0195 (-0.0023): does not beat, noise (boot z -0.20) | 0.0263 vs 0.0182 (-0.0081): does not beat, noise (boot z -0.95) | 0.0299 vs 0.0182 (-0.0117): does not beat, noise (boot z -0.97) |
| logreg_lags | direction/acc | 0.5086 vs 0.5352 (-0.0265): does not beat, significantly worse (DM z -3.04) | 0.4946 vs 0.5161 (-0.0214): does not beat, significantly worse (DM z -2.26) | 0.4944 vs 0.5183 (-0.0239): does not beat, significantly worse (DM z -2.59) |
| logreg_lags | direction/bal_acc | 0.5115 vs 0.5357 (-0.0242): does not beat, significantly worse (boot z -2.77) | 0.4989 vs 0.5150 (-0.0161): does not beat, noise (boot z -1.88) | 0.4967 vs 0.5176 (-0.0209): does not beat, significantly worse (boot z -2.43) |
| contrarian | direction/mcc | 0.0245 vs 0.0670 (-0.0426): does not beat, noise (boot z -1.79) | -0.0022 vs 0.0384 (-0.0406): does not beat, noise (boot z -1.44) | -0.0067 vs 0.0385 (-0.0452): does not beat, noise (boot z -1.66) |
| contrarian | direction/auc | 0.5217 vs 0.5329 (-0.0112): does not beat, noise (boot z -0.87) | 0.5092 vs 0.5211 (-0.0120): does not beat, noise (boot z -0.74) | 0.5058 vs 0.5267 (-0.0208): does not beat, noise (boot z -1.39) |
| contrarian | direction/brier | 0.2504 vs 0.2495 (-0.0009): does not beat, noise (DM z -1.45) | 0.2509 vs 0.2500 (-0.0009): does not beat, noise (DM z -1.42) | 0.2512 vs 0.2497 (-0.0014): does not beat, significantly worse (DM z -2.13) |
| contrarian | direction/ece_pos | 0.0218 vs 0.0171 (-0.0046): does not beat, noise (boot z -0.40) | 0.0263 vs 0.0158 (-0.0105): does not beat, noise (boot z -0.96) | 0.0299 vs 0.0170 (-0.0129): does not beat, noise (boot z -1.04) |
| contrarian | direction/acc | 0.5086 vs 0.5324 (-0.0237): does not beat, significantly worse (DM z -2.05) | 0.4946 vs 0.5197 (-0.0251): does not beat, noise (DM z -1.88) | 0.4944 vs 0.5191 (-0.0247): does not beat, noise (DM z -1.86) |
| contrarian | direction/bal_acc | 0.5115 vs 0.5333 (-0.0218): does not beat, noise (boot z -1.92) | 0.4989 vs 0.5192 (-0.0202): does not beat, noise (boot z -1.47) | 0.4967 vs 0.5193 (-0.0226): does not beat, noise (boot z -1.67) |
| class_prior | direction/mcc | 0.0245 vs 0.0000 (+0.0245): beats, noise (boot z +0.98) | -0.0022 vs 0.0000 (-0.0022): does not beat, noise (boot z -0.08) | -0.0067 vs 0.0000 (-0.0067): does not beat, noise (boot z -0.21) |
| class_prior | direction/auc | 0.5217 vs 0.5000 (+0.0217): beats, noise (boot z +1.36) | 0.5092 vs 0.5000 (+0.0092): beats, noise (boot z +0.48) | 0.5058 vs 0.5000 (+0.0058): beats, noise (boot z +0.29) |
| class_prior | direction/brier | 0.2504 vs 0.2500 (-0.0003): does not beat, noise (DM z -0.42) | 0.2509 vs 0.2500 (-0.0009): does not beat, noise (DM z -1.02) | 0.2512 vs 0.2500 (-0.0012): does not beat, noise (DM z -1.05) |
| class_prior | direction/ece_pos | 0.0218 vs 0.0100 (-0.0118): does not beat, noise (boot z -1.75) | 0.0263 vs 0.0146 (-0.0117): does not beat, noise (boot z -1.28) | 0.0299 vs 0.0152 (-0.0147): does not beat, noise (boot z -1.23) |
| class_prior | direction/acc | 0.5086 vs 0.4917 (+0.0169): beats, noise (DM z +1.22) | 0.4946 vs 0.5152 (-0.0206): does not beat, noise (DM z -0.86) | 0.4944 vs 0.4848 (+0.0095): beats, noise (DM z +0.47) |
| class_prior | direction/bal_acc | 0.5115 vs 0.5000 (+0.0115): beats, noise (boot z +0.98) | 0.4989 vs 0.5000 (-0.0011): does not beat, noise (boot z -0.08) | 0.4967 vs 0.5000 (-0.0033): does not beat, noise (boot z -0.21) |
| zero_delta | delta/rmse | 128.18 vs 128.21 (+0.03, +0.02%): beats, noise (DM z +0.55) | 156.42 vs 156.48 (+0.06, +0.04%): beats, noise (DM z +0.82) | 181.59 vs 181.57 (-0.02, -0.01%): does not beat, noise (DM z -0.11) |
| zero_delta | delta/mae | 81.60 vs 81.64 (+0.03, +0.04%): beats, noise (DM z +0.92) | 98.53 vs 98.60 (+0.07, +0.07%): beats, noise (DM z +1.31) | 114.24 vs 114.19 (-0.05, -0.04%): does not beat, noise (DM z -0.32) |
| mean_delta | delta/rmse | 128.18 vs 128.19 (+0.01, +0.01%): beats, noise (DM z +0.14) | 156.42 vs 156.44 (+0.02, +0.01%): beats, noise (DM z +0.20) | 181.59 vs 181.51 (-0.09, -0.05%): does not beat, noise (DM z -0.42) |
| mean_delta | delta/mae | 81.60 vs 81.63 (+0.03, +0.03%): beats, noise (DM z +0.80) | 98.53 vs 98.60 (+0.07, +0.07%): beats, noise (DM z +1.16) | 114.24 vs 114.18 (-0.06, -0.05%): does not beat, noise (DM z -0.35) |
| const_var | variance/crps | 60.11 vs 62.45 (+2.34, +3.74%): beats (DM z +10.60) | 73.05 vs 75.54 (+2.49, +3.29%): beats (DM z +9.01) | 84.81 vs 87.60 (+2.79, +3.19%): beats (DM z +7.47) |
| const_var | variance/nll | 6.1271 vs 6.4307 (+0.3036): beats (DM z +4.72) | 6.3589 vs 6.6279 (+0.2690): beats (DM z +4.07) | 6.5816 vs 6.7843 (+0.2027): beats (DM z +3.02) |
| const_var | variance/pit_ks | 0.0253 vs 0.0348 (+0.0095): beats, noise (boot z +1.30) | 0.0253 vs 0.0428 (+0.0175): beats (boot z +2.56) | 0.0326 vs 0.0450 (+0.0124): beats, noise (boot z +1.15) |
| const_var | variance/corr_var_err2_spearman | 0.4112 vs 0.0000 (+0.4112): beats (boot z +14.76) | 0.3970 vs 0.0000 (+0.3970): beats (boot z +13.51) | 0.4012 vs 0.0000 (+0.4012): beats (boot z +12.62) |
| rv_gauss | variance/crps | 60.11 vs 60.07 (-0.04, -0.07%): does not beat, noise (DM z -0.25) | 73.05 vs 72.97 (-0.08, -0.11%): does not beat, noise (DM z -0.32) | 84.81 vs 84.88 (+0.07, +0.09%): beats, noise (DM z +0.23) |
| rv_gauss | variance/nll | 6.1271 vs 6.1424 (+0.0153): beats, noise (DM z +0.78) | 6.3589 vs 6.4108 (+0.0519): beats, noise (DM z +1.47) | 6.5816 vs 6.6172 (+0.0356): beats, noise (DM z +1.14) |
| rv_gauss | variance/pit_ks | 0.0253 vs 0.0244 (-0.0010): does not beat, noise (boot z -0.36) | 0.0253 vs 0.0235 (-0.0018): does not beat, noise (boot z -0.41) | 0.0326 vs 0.0245 (-0.0081): does not beat, noise (boot z -1.36) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4112 vs 0.4047 (+0.0065): beats, noise (boot z +1.09) | 0.3970 vs 0.3970 (+0.0000): beats, noise (boot z +0.00) | 0.4012 vs 0.3902 (+0.0110): beats, noise (boot z +1.31) |
| har | variance/crps | 60.11 vs 59.77 (-0.34, -0.58%): does not beat, significantly worse (DM z -2.83) | 73.05 vs 72.56 (-0.50, -0.68%): does not beat, significantly worse (DM z -2.55) | 84.81 vs 84.24 (-0.57, -0.68%): does not beat, significantly worse (DM z -2.23) |
| har | variance/nll | 6.1271 vs 6.0691 (-0.0580): does not beat, significantly worse (DM z -2.39) | 6.3589 vs 6.2998 (-0.0591): does not beat, noise (DM z -1.47) | 6.5816 vs 6.4803 (-0.1013): does not beat, noise (DM z -1.52) |
| har | variance/pit_ks | 0.0253 vs 0.0182 (-0.0071): does not beat, noise (boot z -1.62) | 0.0253 vs 0.0266 (+0.0013): beats, noise (boot z +0.25) | 0.0326 vs 0.0296 (-0.0030): does not beat, noise (boot z -0.29) |
| har | variance/corr_var_err2_spearman | 0.4112 vs 0.4177 (-0.0065): does not beat, noise (boot z -1.02) | 0.3970 vs 0.4129 (-0.0159): does not beat, noise (boot z -1.75) | 0.4012 vs 0.4135 (-0.0124): does not beat, noise (boot z -1.30) |

## Backtest (costs included)

- n_trades: 587
- total_return: -0.0239
- sharpe_net: -2.9147
- sharpe_gross: -2.9147
- sortino: -3.9589
- max_drawdown: 0.0598
- hit_rate: 0.5503
- hit_rate_gross: 0.5503
- profit_factor: 0.9434
- avg_hold_bars: 11.1124
- exposure: 0.4393
- turnover: 1148.4341
- fees_paid: 0.0000
- traded_notional: 11484467.5134
- breakeven_cost_bps: -0.4153
- gross_edge_per_trade_bps: -0.3924
- costs_paid: 0.0000
- gross_pnl: -238.5003
- net_pnl: -238.5003

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 35.8937, indicator 68.2134 (clip 20).
Clipped steps over the run: main 2.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 8.6954 / 1.9592 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.9801 / 1.3494 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.9705 / 12.4060 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 3.5932 / 3.3104 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 6.3078 / 12.1409 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 8.7804 / 49.5329 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.6322 / 42.3012 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 19.0017 / 34.6910 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 35.8937 / 68.2134 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3087.0000 / 3358.0000 / 3613.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.878 (corr skip/tower=0.456), h1=0.781 (corr skip/tower=0.464), h2=0.884 (corr skip/tower=0.108).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.09, long_above 0.5177, short_below 0.4618, median 0.4931. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -2.39% | -2.91 | +5.98% | 587 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.46% .. +6.85%) | -0.53% | -0.78 | | |

The random null enters at the strategy's rate (0.0705 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 35% of its seeds on net return, 38% on net Sharpe and 35% on gross return.
