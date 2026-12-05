# Evaluation report - dev split - run `20261205T165827Z-2e05c216-d7993d46-window_sigma_lr2p5e4__f-2__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4468 | 0.4568 | 0.4689 |
| accuracy | 0.5235 | 0.5108 | 0.5187 |
| balanced accuracy | 0.5244 | 0.5121 | 0.5196 |
| precision (up) | 0.5356 | 0.5284 | 0.5361 |
| recall / sensitivity (up) | 0.4708 | 0.4686 | 0.4879 |
| specificity (down) | 0.5780 | 0.5556 | 0.5513 |
| F1 (up) | 0.5011 | 0.4967 | 0.5109 |
| MCC | 0.0491 | 0.0242 | 0.0393 |
| AUC | 0.5293 | 0.5141 | 0.5161 |
| AUC unmasked (every bar that moved, no deadband) | 0.5233 | 0.5076 | 0.5091 |
| Brier | 0.2498 | 0.2510 | 0.2511 |
| ECE (positive class) | 0.0131 | 0.0194 | 0.0193 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 2137 / 1853 / 2538 / 2402 | 2369 / 2114 / 2643 / 2687 | 2586 / 2238 / 2750 / 2714 |
| Gaussian readout: calls up | 0.5675 | 0.4656 | 0.5228 |
| Gaussian readout: MCC | 0.0213 | 0.0269 | 0.0331 |
| Gaussian readout: AUC | 0.5067 | 0.5241 | 0.5231 |
| Gaussian readout: Brier | 0.2500 | 0.2499 | 0.2499 |
| Gaussian readout: ECE | 0.0072 | 0.0153 | 0.0160 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.19 | 156.45 | 181.54 |
| RMSE ($), raw heads | 128.48 | 156.89 | 182.00 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.62 | 98.56 | 114.16 |
| MAE ($), raw heads | 81.86 | 98.75 | 114.59 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0004 | 0.0004 | 0.0003 |
| skill vs zero, raw heads | -0.0042 | -0.0053 | -0.0047 |
| EV, served | 0.0001 | 0.0004 | 0.0003 |
| EV, raw heads | -0.0058 | -0.0057 | -0.0067 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0100 | 0.0359 | 0.0482 |
| corr, Spearman, raw heads | 0.0204 | 0.0307 | 0.0388 |
| mean predicted ($), served | 0.36 | 0.03 | 0.07 |
| mean predicted ($), raw heads | 2.91 | 0.57 | 3.13 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.5674 | 0.4645 | 0.5198 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.1254 | 0.0509 | 0.0214 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.11 | 73.18 | 85.04 |
| CRPSS vs constant variance | 0.0375 | 0.0313 | 0.0293 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0430 | 0.0395 | 0.0384 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0381 | 0.0340 | 0.0311 |
| NLL | 6.0739 | 6.3223 | 6.5252 |
| PIT KS | 0.0264 | 0.0450 | 0.0409 |
| var / err^2 Spearman | 0.4016 | 0.3941 | 0.3874 |
| coverage of the 90% interval | 0.8972 | 0.8995 | 0.8970 |
| width of the 90% interval ($) | 358.38 | 439.25 | 508.76 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0148 | [-0.0247, 0.0508] | NOISE |
| h1 | 0.0147 | [-0.0271, 0.0609] | NOISE |
| h2 | -0.0098 | [-0.0504, 0.0306] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.125 / h1 0.051 / h2 0.021) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7797 | 0.3710 | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.7179 | 0.1994 | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.5354 | 0.0315 | 0.3133 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5560 | 0.6006 | 0.6381 | 0.4137 |
| expected if the two signs were independent | 0.5006 | 0.4992 | 0.5005 | 0.3188 |

- P(up) unanimity (all three horizons call the same side): 0.8387

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0491 vs 0.0716 (-0.0225): does not beat, significantly worse (boot z -2.24) | 0.0242 vs 0.0301 (-0.0058): does not beat, noise (boot z -0.61) | 0.0393 vs 0.0353 (+0.0040): beats, noise (boot z +0.39) |
| logreg_lags | direction/auc | 0.5293 vs 0.5394 (-0.0101): does not beat, noise (boot z -1.92) | 0.5141 vs 0.5258 (-0.0116): does not beat, significantly worse (boot z -2.49) | 0.5161 vs 0.5259 (-0.0098): does not beat, noise (boot z -1.50) |
| logreg_lags | direction/brier | 0.2498 vs 0.2496 (-0.0002): does not beat, noise (DM z -0.31) | 0.2510 vs 0.2506 (-0.0004): does not beat, noise (DM z -0.63) | 0.2511 vs 0.2503 (-0.0008): does not beat, noise (DM z -1.13) |
| logreg_lags | direction/ece_pos | 0.0131 vs 0.0195 (+0.0064): beats, noise (boot z +0.65) | 0.0194 vs 0.0182 (-0.0012): does not beat, noise (boot z -0.18) | 0.0193 vs 0.0182 (-0.0010): does not beat, noise (boot z -0.17) |
| logreg_lags | direction/acc | 0.5235 vs 0.5352 (-0.0116): does not beat, significantly worse (DM z -2.40) | 0.5108 vs 0.5161 (-0.0053): does not beat, noise (DM z -1.05) | 0.5187 vs 0.5183 (+0.0004): beats, noise (DM z +0.07) |
| logreg_lags | direction/bal_acc | 0.5244 vs 0.5357 (-0.0113): does not beat, significantly worse (boot z -2.26) | 0.5121 vs 0.5150 (-0.0029): does not beat, noise (boot z -0.62) | 0.5196 vs 0.5176 (+0.0020): beats, noise (boot z +0.38) |
| contrarian | direction/mcc | 0.0491 vs 0.0670 (-0.0180): does not beat, noise (boot z -0.88) | 0.0242 vs 0.0384 (-0.0141): does not beat, noise (boot z -0.64) | 0.0393 vs 0.0385 (+0.0008): beats, noise (boot z +0.03) |
| contrarian | direction/auc | 0.5293 vs 0.5329 (-0.0035): does not beat, noise (boot z -0.30) | 0.5141 vs 0.5211 (-0.0070): does not beat, noise (boot z -0.52) | 0.5161 vs 0.5267 (-0.0106): does not beat, noise (boot z -0.79) |
| contrarian | direction/brier | 0.2498 vs 0.2495 (-0.0003): does not beat, noise (DM z -0.47) | 0.2510 vs 0.2500 (-0.0010): does not beat, noise (DM z -1.29) | 0.2511 vs 0.2497 (-0.0013): does not beat, noise (DM z -1.55) |
| contrarian | direction/ece_pos | 0.0131 vs 0.0171 (+0.0040): beats, noise (boot z +0.43) | 0.0194 vs 0.0158 (-0.0036): does not beat, noise (boot z -0.35) | 0.0193 vs 0.0170 (-0.0022): does not beat, noise (boot z -0.29) |
| contrarian | direction/acc | 0.5235 vs 0.5324 (-0.0088): does not beat, noise (DM z -0.88) | 0.5108 vs 0.5197 (-0.0090): does not beat, noise (DM z -0.86) | 0.5187 vs 0.5191 (-0.0004): does not beat, noise (DM z -0.03) |
| contrarian | direction/bal_acc | 0.5244 vs 0.5333 (-0.0089): does not beat, noise (boot z -0.87) | 0.5121 vs 0.5192 (-0.0071): does not beat, noise (boot z -0.64) | 0.5196 vs 0.5193 (+0.0003): beats, noise (boot z +0.03) |
| class_prior | direction/mcc | 0.0491 vs 0.0000 (+0.0491): beats, noise (boot z +1.93) | 0.0242 vs 0.0000 (+0.0242): beats, noise (boot z +0.86) | 0.0393 vs 0.0000 (+0.0393): beats, noise (boot z +1.28) |
| class_prior | direction/auc | 0.5293 vs 0.5000 (+0.0293): beats, noise (boot z +1.75) | 0.5141 vs 0.5000 (+0.0141): beats, noise (boot z +0.73) | 0.5161 vs 0.5000 (+0.0161): beats, noise (boot z +0.75) |
| class_prior | direction/brier | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.25) | 0.2510 vs 0.2500 (-0.0010): does not beat, noise (DM z -0.87) | 0.2511 vs 0.2500 (-0.0011): does not beat, noise (DM z -0.80) |
| class_prior | direction/ece_pos | 0.0131 vs 0.0100 (-0.0031): does not beat, noise (boot z -0.56) | 0.0194 vs 0.0146 (-0.0048): does not beat, noise (boot z -0.55) | 0.0193 vs 0.0152 (-0.0041): does not beat, noise (boot z -0.53) |
| class_prior | direction/acc | 0.5235 vs 0.4917 (+0.0318): beats, noise (DM z +1.90) | 0.5108 vs 0.5152 (-0.0045): does not beat, noise (DM z -0.21) | 0.5187 vs 0.4848 (+0.0338): beats, noise (DM z +1.55) |
| class_prior | direction/bal_acc | 0.5244 vs 0.5000 (+0.0244): beats, noise (boot z +1.93) | 0.5121 vs 0.5000 (+0.0121): beats, noise (boot z +0.86) | 0.5196 vs 0.5000 (+0.0196): beats, noise (boot z +1.28) |
| zero_delta | delta/rmse | 128.19 vs 128.21 (+0.02, +0.02%): beats, noise (DM z +0.44) | 156.45 vs 156.48 (+0.03, +0.02%): beats, noise (DM z +0.92) | 181.54 vs 181.57 (+0.03, +0.02%): beats, noise (DM z +1.22) |
| zero_delta | delta/mae | 81.62 vs 81.64 (+0.02, +0.02%): beats, noise (DM z +0.62) | 98.56 vs 98.60 (+0.04, +0.04%): beats, noise (DM z +1.72) | 114.16 vs 114.19 (+0.02, +0.02%): beats, noise (DM z +1.69) |
| mean_delta | delta/rmse | 128.19 vs 128.19 (-0.00, -0.00%): does not beat, noise (DM z -0.01) | 156.45 vs 156.44 (-0.01, -0.01%): does not beat, noise (DM z -0.23) | 181.54 vs 181.51 (-0.04, -0.02%): does not beat, noise (DM z -0.84) |
| mean_delta | delta/mae | 81.62 vs 81.63 (+0.01, +0.01%): beats, noise (DM z +0.45) | 98.56 vs 98.60 (+0.03, +0.03%): beats, noise (DM z +1.22) | 114.16 vs 114.18 (+0.02, +0.01%): beats, noise (DM z +0.55) |
| const_var | variance/crps | 60.11 vs 62.45 (+2.34, +3.75%): beats (DM z +6.98) | 73.18 vs 75.54 (+2.36, +3.13%): beats (DM z +5.13) | 85.04 vs 87.60 (+2.57, +2.93%): beats (DM z +4.42) |
| const_var | variance/nll | 6.0739 vs 6.4307 (+0.3569): beats (DM z +4.59) | 6.3223 vs 6.6279 (+0.3056): beats (DM z +4.01) | 6.5252 vs 6.7843 (+0.2591): beats (DM z +3.64) |
| const_var | variance/pit_ks | 0.0264 vs 0.0348 (+0.0085): beats, noise (boot z +1.42) | 0.0450 vs 0.0428 (-0.0022): does not beat, noise (boot z -0.31) | 0.0409 vs 0.0450 (+0.0041): beats, noise (boot z +0.57) |
| const_var | variance/corr_var_err2_spearman | 0.4016 vs 0.0000 (+0.4016): beats (boot z +14.29) | 0.3941 vs 0.0000 (+0.3941): beats (boot z +12.93) | 0.3874 vs 0.0000 (+0.3874): beats (boot z +11.78) |
| rv_gauss | variance/crps | 60.11 vs 60.07 (-0.04, -0.07%): does not beat, noise (DM z -0.69) | 73.18 vs 72.97 (-0.21, -0.28%): does not beat, significantly worse (DM z -2.07) | 85.04 vs 84.88 (-0.15, -0.18%): does not beat, noise (DM z -1.39) |
| rv_gauss | variance/nll | 6.0739 vs 6.1424 (+0.0686): beats (DM z +3.16) | 6.3223 vs 6.4108 (+0.0885): beats (DM z +2.84) | 6.5252 vs 6.6172 (+0.0921): beats (DM z +2.65) |
| rv_gauss | variance/pit_ks | 0.0264 vs 0.0244 (-0.0020): does not beat, noise (boot z -0.28) | 0.0450 vs 0.0235 (-0.0215): does not beat, significantly worse (boot z -2.60) | 0.0409 vs 0.0245 (-0.0165): does not beat, significantly worse (boot z -2.16) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4016 vs 0.4047 (-0.0031): does not beat, noise (boot z -1.55) | 0.3941 vs 0.3970 (-0.0029): does not beat, significantly worse (boot z -2.01) | 0.3874 vs 0.3902 (-0.0027): does not beat, significantly worse (boot z -2.27) |
| har | variance/crps | 60.11 vs 59.77 (-0.34, -0.57%): does not beat, significantly worse (DM z -2.94) | 73.18 vs 72.56 (-0.62, -0.86%): does not beat, significantly worse (DM z -3.36) | 85.04 vs 84.24 (-0.80, -0.95%): does not beat, significantly worse (DM z -3.41) |
| har | variance/nll | 6.0739 vs 6.0691 (-0.0048): does not beat, noise (DM z -0.23) | 6.3223 vs 6.2998 (-0.0225): does not beat, noise (DM z -0.58) | 6.5252 vs 6.4803 (-0.0449): does not beat, noise (DM z -0.94) |
| har | variance/pit_ks | 0.0264 vs 0.0182 (-0.0081): does not beat, noise (boot z -1.65) | 0.0450 vs 0.0266 (-0.0184): does not beat, significantly worse (boot z -5.56) | 0.0409 vs 0.0296 (-0.0113): does not beat, significantly worse (boot z -3.51) |
| har | variance/corr_var_err2_spearman | 0.4016 vs 0.4177 (-0.0161): does not beat, significantly worse (boot z -2.42) | 0.3941 vs 0.4129 (-0.0188): does not beat, significantly worse (boot z -2.41) | 0.3874 vs 0.4135 (-0.0261): does not beat, significantly worse (boot z -2.94) |

## Backtest (costs included)

- n_trades: 532
- total_return: 0.0247
- sharpe_net: 3.3700
- sharpe_gross: 3.3700
- sortino: 4.6863
- max_drawdown: 0.0411
- hit_rate: 0.5602
- hit_rate_gross: 0.5602
- profit_factor: 1.0708
- avg_hold_bars: 11.5169
- exposure: 0.4126
- turnover: 1079.5509
- fees_paid: 0.0000
- traded_notional: 10795853.7365
- breakeven_cost_bps: 0.4580
- gross_edge_per_trade_bps: 0.4761
- costs_paid: 0.0000
- gross_pnl: 247.2303
- net_pnl: 247.2303

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 29.1914, indicator 51.3312 (clip 20).
Clipped steps over the run: main 4.0000, indicator 6.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.6965 / 7.1339 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.6205 / 19.6862 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.1200 / 14.6410 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 2.7024 / 8.7295 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 5.6397 / 9.2316 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 10.9030 / 13.6844 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 29.1914 / 43.4120 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 26.2860 / 46.0669 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 27.7486 / 51.3312 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3087.0000 / 3358.0000 / 3613.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.996 (corr skip/tower=0.216), h1=0.999 (corr skip/tower=-0.007), h2=0.989 (corr skip/tower=0.224).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.222, long_above 0.5413, short_below 0.4576, median 0.4990. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.47% | +3.37 | +4.11% | 532 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.11% .. +6.80%) | -0.39% | -0.54 | | |

The random null enters at the strategy's rate (0.0610 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 73% of its seeds on net return, 70% on net Sharpe and 73% on gross return.
