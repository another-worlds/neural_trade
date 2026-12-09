# Evaluation report - dev split - run `20261208T211720Z-1ba20f8e-d0862184-train90__f-2__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4854 | 0.4431 | 0.2894 |
| accuracy | 0.5109 | 0.5062 | 0.5020 |
| balanced accuracy | 0.5111 | 0.5079 | 0.5084 |
| precision (up) | 0.5197 | 0.5241 | 0.5297 |
| recall / sensitivity (up) | 0.4964 | 0.4508 | 0.2975 |
| specificity (down) | 0.5258 | 0.5651 | 0.7193 |
| F1 (up) | 0.5078 | 0.4847 | 0.3811 |
| MCC | 0.0222 | 0.0159 | 0.0186 |
| AUC | 0.5176 | 0.5188 | 0.5234 |
| AUC unmasked (every bar that moved, no deadband) | 0.5112 | 0.5075 | 0.5120 |
| Brier | 0.2509 | 0.2519 | 0.2514 |
| ECE (positive class) | 0.0233 | 0.0367 | 0.0387 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 2253 / 2082 / 2309 / 2286 | 2279 / 2069 / 2688 / 2777 | 1577 / 1400 / 3588 / 3723 |
| Gaussian readout: calls up | 0.3998 | 0.3892 | 0.3622 |
| Gaussian readout: MCC | 0.0135 | 0.0332 | 0.0520 |
| Gaussian readout: AUC | 0.5151 | 0.5199 | 0.5285 |
| Gaussian readout: Brier | 0.2499 | 0.2498 | 0.2496 |
| Gaussian readout: ECE | 0.0099 | 0.0198 | 0.0182 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.30 | 156.60 | 181.58 |
| RMSE ($), raw heads | 128.83 | 157.93 | 183.64 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.58 | 114.11 |
| MAE ($), raw heads | 82.03 | 99.44 | 115.56 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0013 | -0.0016 | -0.0000 |
| skill vs zero, raw heads | -0.0097 | -0.0187 | -0.0229 |
| EV, served | -0.0010 | -0.0008 | 0.0005 |
| EV, raw heads | -0.0088 | -0.0147 | -0.0160 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0062 | -0.0004 | 0.0247 |
| corr, Spearman, raw heads | 0.0112 | 0.0254 | 0.0434 |
| mean predicted ($), served | -0.36 | -1.01 | -0.79 |
| mean predicted ($), raw heads | -1.18 | -4.45 | -7.36 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.4185 | 0.3989 | 0.3842 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.3046 | 0.2278 | 0.1076 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.06 | 72.87 | 84.58 |
| CRPSS vs constant variance | 0.0477 | 0.0460 | 0.0448 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0524 | 0.0501 | 0.0487 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0476 | 0.0447 | 0.0414 |
| NLL | 6.1095 | 6.3708 | 6.5835 |
| PIT KS | 0.0209 | 0.0282 | 0.0309 |
| var / err^2 Spearman | 0.4097 | 0.4026 | 0.3983 |
| coverage of the 90% interval | 0.8974 | 0.8993 | 0.8974 |
| width of the 90% interval ($) | 358.34 | 438.68 | 508.26 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0113 | [-0.0247, 0.0495] | NOISE |
| h1 | 0.0297 | [-0.0086, 0.0679] | NOISE |
| h2 | 0.0326 | [-0.0152, 0.0827] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.305 / h1 0.228 / h2 0.108) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7870 | 0.6757 | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.8413 | 0.2501 | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.6517 | 0.0795 | 0.3133 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6878 | 0.6878 | 0.7872 | 0.5519 |
| expected if the two signs were independent | 0.4903 | 0.4996 | 0.5379 | 0.3333 |

- P(up) unanimity (all three horizons call the same side): 0.7545

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0222 vs 0.0525 (-0.0303): does not beat, noise (boot z -1.20) | 0.0159 vs 0.0569 (-0.0410): does not beat, noise (boot z -1.52) | 0.0186 vs 0.0426 (-0.0240): does not beat, noise (boot z -0.79) |
| logreg_lags | direction/auc | 0.5176 vs 0.5349 (-0.0173): does not beat, noise (boot z -1.31) | 0.5188 vs 0.5301 (-0.0112): does not beat, noise (boot z -0.79) | 0.5234 vs 0.5344 (-0.0109): does not beat, noise (boot z -0.60) |
| logreg_lags | direction/brier | 0.2509 vs 0.2500 (-0.0009): does not beat, noise (DM z -1.11) | 0.2519 vs 0.2504 (-0.0015): does not beat, noise (DM z -1.25) | 0.2514 vs 0.2505 (-0.0009): does not beat, noise (DM z -0.78) |
| logreg_lags | direction/ece_pos | 0.0233 vs 0.0189 (-0.0044): does not beat, noise (boot z -0.35) | 0.0367 vs 0.0254 (-0.0114): does not beat, noise (boot z -0.79) | 0.0387 vs 0.0267 (-0.0120): does not beat, noise (boot z -1.07) |
| logreg_lags | direction/acc | 0.5109 vs 0.5196 (-0.0087): does not beat, noise (DM z -0.70) | 0.5062 vs 0.5179 (-0.0117): does not beat, noise (DM z -0.87) | 0.5020 vs 0.5105 (-0.0085): does not beat, noise (DM z -0.66) |
| logreg_lags | direction/bal_acc | 0.5111 vs 0.5234 (-0.0123): does not beat, noise (boot z -1.00) | 0.5079 vs 0.5251 (-0.0172): does not beat, noise (boot z -1.33) | 0.5084 vs 0.5183 (-0.0098): does not beat, noise (boot z -0.73) |
| contrarian | direction/mcc | 0.0222 vs 0.0463 (-0.0240): does not beat, noise (boot z -0.79) | 0.0159 vs 0.0377 (-0.0218): does not beat, noise (boot z -0.64) | 0.0186 vs 0.0571 (-0.0385): does not beat, noise (boot z -1.17) |
| contrarian | direction/auc | 0.5176 vs 0.5329 (-0.0153): does not beat, noise (boot z -0.96) | 0.5188 vs 0.5211 (-0.0023): does not beat, noise (boot z -0.13) | 0.5234 vs 0.5267 (-0.0032): does not beat, noise (boot z -0.16) |
| contrarian | direction/brier | 0.2509 vs 0.2497 (-0.0012): does not beat, noise (DM z -1.17) | 0.2519 vs 0.2502 (-0.0017): does not beat, noise (DM z -1.16) | 0.2514 vs 0.2500 (-0.0013): does not beat, noise (DM z -1.02) |
| contrarian | direction/ece_pos | 0.0233 vs 0.0174 (-0.0059): does not beat, noise (boot z -0.50) | 0.0367 vs 0.0239 (-0.0128): does not beat, noise (boot z -0.94) | 0.0387 vs 0.0252 (-0.0135): does not beat, noise (boot z -1.15) |
| contrarian | direction/acc | 0.5109 vs 0.5140 (-0.0031): does not beat, noise (DM z -0.21) | 0.5062 vs 0.5058 (+0.0004): beats, noise (DM z +0.02) | 0.5020 vs 0.5127 (-0.0107): does not beat, noise (DM z -0.75) |
| contrarian | direction/bal_acc | 0.5111 vs 0.5188 (-0.0077): does not beat, noise (boot z -0.54) | 0.5079 vs 0.5150 (-0.0071): does not beat, noise (boot z -0.46) | 0.5084 vs 0.5223 (-0.0138): does not beat, noise (boot z -0.98) |
| class_prior | direction/mcc | 0.0222 vs 0.0000 (+0.0222): beats, noise (boot z +0.85) | 0.0159 vs 0.0000 (+0.0159): beats, noise (boot z +0.56) | 0.0186 vs 0.0000 (+0.0186): beats, noise (boot z +0.62) |
| class_prior | direction/auc | 0.5176 vs 0.5000 (+0.0176): beats, noise (boot z +1.11) | 0.5188 vs 0.5000 (+0.0188): beats, noise (boot z +1.02) | 0.5234 vs 0.5000 (+0.0234): beats, noise (boot z +1.13) |
| class_prior | direction/brier | 0.2509 vs 0.2502 (-0.0007): does not beat, noise (DM z -0.61) | 0.2519 vs 0.2503 (-0.0016): does not beat, noise (DM z -0.95) | 0.2514 vs 0.2503 (-0.0010): does not beat, noise (DM z -0.67) |
| class_prior | direction/ece_pos | 0.0233 vs 0.0163 (-0.0070): does not beat, noise (boot z -0.55) | 0.0367 vs 0.0227 (-0.0140): does not beat, noise (boot z -0.99) | 0.0387 vs 0.0238 (-0.0149): does not beat, noise (boot z -1.63) |
| class_prior | direction/acc | 0.5109 vs 0.4917 (+0.0191): beats, noise (DM z +1.11) | 0.5062 vs 0.4848 (+0.0214): beats, noise (DM z +1.15) | 0.5020 vs 0.4848 (+0.0172): beats, noise (DM z +1.08) |
| class_prior | direction/bal_acc | 0.5111 vs 0.5000 (+0.0111): beats, noise (boot z +0.85) | 0.5079 vs 0.5000 (+0.0079): beats, noise (boot z +0.56) | 0.5084 vs 0.5000 (+0.0084): beats, noise (boot z +0.62) |
| zero_delta | delta/rmse | 128.30 vs 128.21 (-0.08, -0.07%): does not beat, noise (DM z -0.79) | 156.60 vs 156.48 (-0.12, -0.08%): does not beat, noise (DM z -0.80) | 181.58 vs 181.57 (-0.00, -0.00%): does not beat, noise (DM z -0.03) |
| zero_delta | delta/mae | 81.64 vs 81.64 (-0.00, -0.00%): does not beat, noise (DM z -0.05) | 98.58 vs 98.60 (+0.02, +0.02%): beats, noise (DM z +0.19) | 114.11 vs 114.19 (+0.08, +0.07%): beats, noise (DM z +1.02) |
| mean_delta | delta/rmse | 128.30 vs 128.27 (-0.02, -0.02%): does not beat, noise (DM z -0.24) | 156.60 vs 156.59 (-0.01, -0.01%): does not beat, noise (DM z -0.09) | 181.58 vs 181.74 (+0.16, +0.09%): beats, noise (DM z +1.33) |
| mean_delta | delta/mae | 81.64 vs 81.66 (+0.02, +0.03%): beats, noise (DM z +0.33) | 98.58 vs 98.63 (+0.05, +0.05%): beats, noise (DM z +0.52) | 114.11 vs 114.23 (+0.12, +0.10%): beats, noise (DM z +1.42) |
| const_var | variance/crps | 60.06 vs 63.07 (+3.01, +4.77%): beats (DM z +11.48) | 72.87 vs 76.39 (+3.51, +4.60%): beats (DM z +9.37) | 84.58 vs 88.55 (+3.97, +4.48%): beats (DM z +8.31) |
| const_var | variance/nll | 6.1095 vs 6.2868 (+0.1773): beats (DM z +4.41) | 6.3708 vs 6.4864 (+0.1156): beats, noise (DM z +1.90) | 6.5835 vs 6.6374 (+0.0540): beats, noise (DM z +0.63) |
| const_var | variance/pit_ks | 0.0209 vs 0.0805 (+0.0596): beats (boot z +7.18) | 0.0282 vs 0.0903 (+0.0621): beats (boot z +8.39) | 0.0309 vs 0.0909 (+0.0600): beats (boot z +7.81) |
| const_var | variance/corr_var_err2_spearman | 0.4097 vs 0.0000 (+0.4097): beats (boot z +14.70) | 0.4026 vs 0.0000 (+0.4026): beats (boot z +13.26) | 0.3983 vs 0.0000 (+0.3983): beats (boot z +12.15) |
| rv_gauss | variance/crps | 60.06 vs 60.07 (+0.01, +0.02%): beats, noise (DM z +0.07) | 72.87 vs 72.97 (+0.10, +0.14%): beats, noise (DM z +0.49) | 84.58 vs 84.88 (+0.30, +0.36%): beats, noise (DM z +1.20) |
| rv_gauss | variance/nll | 6.1095 vs 6.1424 (+0.0329): beats, noise (DM z +1.75) | 6.3708 vs 6.4108 (+0.0400): beats, noise (DM z +1.43) | 6.5835 vs 6.6172 (+0.0338): beats, noise (DM z +1.01) |
| rv_gauss | variance/pit_ks | 0.0209 vs 0.0244 (+0.0035): beats, noise (boot z +0.81) | 0.0282 vs 0.0235 (-0.0047): does not beat, noise (boot z -0.70) | 0.0309 vs 0.0245 (-0.0064): does not beat, noise (boot z -1.17) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4097 vs 0.4047 (+0.0050): beats, noise (boot z +0.77) | 0.4026 vs 0.3970 (+0.0056): beats, noise (boot z +0.66) | 0.3983 vs 0.3902 (+0.0082): beats, noise (boot z +0.83) |
| har | variance/crps | 60.06 vs 59.77 (-0.29, -0.49%): does not beat, significantly worse (DM z -2.94) | 72.87 vs 72.56 (-0.32, -0.44%): does not beat, significantly worse (DM z -2.06) | 84.58 vs 84.24 (-0.34, -0.41%): does not beat, noise (DM z -1.69) |
| har | variance/nll | 6.1095 vs 6.0691 (-0.0405): does not beat, noise (DM z -1.42) | 6.3708 vs 6.2998 (-0.0710): does not beat, noise (DM z -1.15) | 6.5835 vs 6.4803 (-0.1032): does not beat, noise (DM z -1.15) |
| har | variance/pit_ks | 0.0209 vs 0.0182 (-0.0027): does not beat, noise (boot z -1.27) | 0.0282 vs 0.0266 (-0.0016): does not beat, noise (boot z -0.55) | 0.0309 vs 0.0296 (-0.0013): does not beat, noise (boot z -0.33) |
| har | variance/corr_var_err2_spearman | 0.4097 vs 0.4177 (-0.0081): does not beat, noise (boot z -1.17) | 0.4026 vs 0.4129 (-0.0103): does not beat, noise (boot z -1.08) | 0.3983 vs 0.4135 (-0.0152): does not beat, noise (boot z -1.38) |

## Backtest (costs included)

- n_trades: 586
- total_return: 0.0128
- sharpe_net: 1.8279
- sharpe_gross: 1.8279
- sortino: 2.5453
- max_drawdown: 0.0525
- hit_rate: 0.5614
- hit_rate_gross: 0.5614
- profit_factor: 1.0320
- avg_hold_bars: 10.8618
- exposure: 0.4287
- turnover: 1196.6630
- fees_paid: 0.0000
- traded_notional: 11966721.5341
- breakeven_cost_bps: 0.2140
- gross_edge_per_trade_bps: 0.2342
- costs_paid: 0.0000
- gross_pnl: 128.0520
- net_pnl: 128.0520

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 172.5542, indicator 926.6912 (clip 20).
Clipped steps over the run: main 17.0000, indicator 75.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.4786 / 5.8702 | 1.0000 / 0.0000 | 0.8% / 0.0% | 0.0000 | 8420.0000 / 9297.0000 / 9745.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.6957 / 7.6949 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 9103.0000 / 9998.0000 / 10592.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 28.1000 / 75.7972 | 1.0000 / 4.0000 | 0.8% / 3.1% | 0.0000 | 8886.0000 / 9698.0000 / 10121.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 18.5203 / 72.7534 | 0.0000 / 7.0000 | 0.0% / 5.5% | 0.0000 | 8535.0000 / 9245.0000 / 9723.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 172.5542 / 841.7188 | 4.0000 / 14.0000 | 3.1% / 11.0% | 0.0000 | 9083.0000 / 10079.0000 / 10616.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 157.0356 / 926.6912 | 6.0000 / 18.0000 | 4.7% / 14.2% | 0.0000 | 9079.0000 / 9941.0000 / 10556.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 25.0797 / 83.9705 | 1.0000 / 19.0000 | 0.8% / 15.0% | 0.0000 | 8389.0000 / 9255.0000 / 9818.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 147.5340 / 252.8473 | 4.0000 / 13.0000 | 3.1% / 10.2% | 0.0000 | 9031.0000 / 9971.0000 / 10613.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.615 (corr skip/tower=0.240), h1=0.403 (corr skip/tower=0.197), h2=0.505 (corr skip/tower=0.094).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6325, long_above 0.5479, short_below 0.4438, median 0.4945. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.28% | +1.83 | +5.25% | 586 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.79% .. +6.83%) | -0.43% | -0.64 | | |

The random null enters at the strategy's rate (0.0691 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 66% of its seeds on net return, 66% on net Sharpe and 66% on gross return.
