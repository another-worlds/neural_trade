# Evaluation report - dev split - run `20261208T235151Z-1ba20f8e-d94618d1-train90__f-3__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.5118 | 0.4964 | 0.5225 |
| accuracy | 0.5119 | 0.5066 | 0.5115 |
| balanced accuracy | 0.5114 | 0.5068 | 0.5101 |
| precision (up) | 0.5345 | 0.5349 | 0.5403 |
| recall / sensitivity (up) | 0.5227 | 0.5028 | 0.5320 |
| specificity (down) | 0.5001 | 0.5107 | 0.4882 |
| F1 (up) | 0.5285 | 0.5184 | 0.5361 |
| MCC | 0.0228 | 0.0136 | 0.0202 |
| AUC | 0.5179 | 0.5142 | 0.5124 |
| AUC unmasked (every bar that moved, no deadband) | 0.5167 | 0.5083 | 0.5069 |
| Brier | 0.2500 | 0.2512 | 0.2510 |
| ECE (positive class) | 0.0252 | 0.0315 | 0.0307 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 2108 / 1836 / 1837 / 1925 | 2306 / 2005 / 2093 / 2280 | 2659 / 2262 / 2158 / 2339 |
| Gaussian readout: calls up | 0.4194 | 0.3945 | 0.3813 |
| Gaussian readout: MCC | 0.0413 | 0.0315 | 0.0080 |
| Gaussian readout: AUC | 0.5322 | 0.5223 | 0.5024 |
| Gaussian readout: Brier | 0.2496 | 0.2500 | 0.2507 |
| Gaussian readout: ECE | 0.0268 | 0.0330 | 0.0358 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.32 | 160.04 | 185.44 |
| RMSE ($), raw heads | 132.03 | 160.25 | 186.22 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.41 | 86.10 | 100.11 |
| MAE ($), raw heads | 70.76 | 87.06 | 101.84 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0045 | 0.0035 | 0.0032 |
| skill vs zero, raw heads | 0.0089 | 0.0008 | -0.0052 |
| EV, served | 0.0046 | 0.0040 | 0.0039 |
| EV, raw heads | 0.0090 | 0.0027 | -0.0021 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0953 | 0.0742 | 0.0730 |
| corr, Spearman, raw heads | 0.0352 | 0.0277 | 0.0094 |
| mean predicted ($), served | -0.01 | -0.47 | -0.62 |
| mean predicted ($), raw heads | -0.03 | -1.68 | -2.82 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.4134 | 0.3876 | 0.3792 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.3329 | 0.2798 | 0.2178 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.61 | 64.41 | 74.86 |
| CRPSS vs constant variance | 0.1310 | 0.1262 | 0.1231 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1328 | 0.1312 | 0.1290 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1286 | 0.1233 | 0.1190 |
| NLL | 5.7899 | 6.0106 | 6.1598 |
| PIT KS | 0.0735 | 0.0818 | 0.0891 |
| var / err^2 Spearman | 0.5849 | 0.5809 | 0.5924 |
| coverage of the 90% interval | 0.8967 | 0.9002 | 0.9021 |
| width of the 90% interval ($) | 331.42 | 415.09 | 485.90 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0012 | [-0.0437, 0.0408] | NOISE |
| h1 | 0.0198 | [-0.0197, 0.0580] | NOISE |
| h2 | 0.0107 | [-0.0309, 0.0495] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.333 / h1 0.280 / h2 0.218) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7752 | 0.7144 | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.7590 | 0.5631 | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.5680 | 0.3456 | 0.3343 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5420 | 0.5484 | 0.5638 | 0.4027 |
| expected if the two signs were independent | 0.4760 | 0.4827 | 0.4764 | 0.3354 |

- P(up) unanimity (all three horizons call the same side): 0.8541

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0228 vs 0.0243 (-0.0015): does not beat, noise (boot z -0.06) | 0.0136 vs 0.0357 (-0.0221): does not beat, noise (boot z -0.76) | 0.0202 vs 0.0352 (-0.0149): does not beat, noise (boot z -0.47) |
| logreg_lags | direction/auc | 0.5179 vs 0.5175 (+0.0004): beats, noise (boot z +0.03) | 0.5142 vs 0.5163 (-0.0021): does not beat, noise (boot z -0.16) | 0.5124 vs 0.5149 (-0.0025): does not beat, noise (boot z -0.16) |
| logreg_lags | direction/brier | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +0.65) | 0.2512 vs 0.2507 (-0.0005): does not beat, noise (DM z -0.49) | 0.2510 vs 0.2510 (-0.0000): does not beat, noise (DM z -0.02) |
| logreg_lags | direction/ece_pos | 0.0252 vs 0.0331 (+0.0079): beats, noise (boot z +0.82) | 0.0315 vs 0.0375 (+0.0060): beats, noise (boot z +0.54) | 0.0307 vs 0.0405 (+0.0098): beats, noise (boot z +0.98) |
| logreg_lags | direction/acc | 0.5119 vs 0.5036 (+0.0083): beats, noise (DM z +0.63) | 0.5066 vs 0.5055 (+0.0010): beats, noise (DM z +0.07) | 0.5115 vs 0.5041 (+0.0073): beats, noise (DM z +0.41) |
| logreg_lags | direction/bal_acc | 0.5114 vs 0.5115 (-0.0001): does not beat, noise (boot z -0.00) | 0.5068 vs 0.5165 (-0.0097): does not beat, noise (boot z -0.68) | 0.5101 vs 0.5162 (-0.0061): does not beat, noise (boot z -0.40) |
| contrarian | direction/mcc | 0.0228 vs 0.0445 (-0.0217): does not beat, noise (boot z -0.65) | 0.0136 vs 0.0458 (-0.0323): does not beat, noise (boot z -1.00) | 0.0202 vs 0.0434 (-0.0232): does not beat, noise (boot z -0.64) |
| contrarian | direction/auc | 0.5179 vs 0.5238 (-0.0059): does not beat, noise (boot z -0.37) | 0.5142 vs 0.5226 (-0.0084): does not beat, noise (boot z -0.50) | 0.5124 vs 0.5171 (-0.0047): does not beat, noise (boot z -0.25) |
| contrarian | direction/brier | 0.2500 vs 0.2498 (-0.0003): does not beat, noise (DM z -0.28) | 0.2512 vs 0.2501 (-0.0011): does not beat, noise (DM z -0.89) | 0.2510 vs 0.2502 (-0.0009): does not beat, noise (DM z -0.66) |
| contrarian | direction/ece_pos | 0.0252 vs 0.0297 (+0.0045): beats, noise (boot z +0.46) | 0.0315 vs 0.0346 (+0.0031): beats, noise (boot z +0.27) | 0.0307 vs 0.0380 (+0.0073): beats, noise (boot z +0.71) |
| contrarian | direction/acc | 0.5119 vs 0.5121 (-0.0001): does not beat, noise (DM z -0.01) | 0.5066 vs 0.5116 (-0.0051): does not beat, noise (DM z -0.32) | 0.5115 vs 0.5090 (+0.0024): beats, noise (DM z +0.13) |
| contrarian | direction/bal_acc | 0.5114 vs 0.5207 (-0.0093): does not beat, noise (boot z -0.58) | 0.5068 vs 0.5215 (-0.0147): does not beat, noise (boot z -0.94) | 0.5101 vs 0.5203 (-0.0101): does not beat, noise (boot z -0.58) |
| class_prior | direction/mcc | 0.0228 vs 0.0000 (+0.0228): beats, noise (boot z +0.86) | 0.0136 vs 0.0000 (+0.0136): beats, noise (boot z +0.49) | 0.0202 vs 0.0000 (+0.0202): beats, noise (boot z +0.68) |
| class_prior | direction/auc | 0.5179 vs 0.5000 (+0.0179): beats, noise (boot z +1.08) | 0.5142 vs 0.5000 (+0.0142): beats, noise (boot z +0.78) | 0.5124 vs 0.5000 (+0.0124): beats, noise (boot z +0.65) |
| class_prior | direction/brier | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.14) | 0.2512 vs 0.2502 (-0.0010): does not beat, noise (DM z -0.63) | 0.2510 vs 0.2503 (-0.0008): does not beat, noise (DM z -0.50) |
| class_prior | direction/ece_pos | 0.0252 vs 0.0270 (+0.0018): beats, noise (boot z +0.18) | 0.0315 vs 0.0318 (+0.0002): beats, noise (boot z +0.02) | 0.0307 vs 0.0346 (+0.0039): beats, noise (boot z +0.35) |
| class_prior | direction/acc | 0.5119 vs 0.4766 (+0.0353): beats, noise (DM z +1.84) | 0.5066 vs 0.4719 (+0.0347): beats, noise (DM z +1.63) | 0.5115 vs 0.4693 (+0.0422): beats, noise (DM z +1.74) |
| class_prior | direction/bal_acc | 0.5114 vs 0.5000 (+0.0114): beats, noise (boot z +0.86) | 0.5068 vs 0.5000 (+0.0068): beats, noise (boot z +0.49) | 0.5101 vs 0.5000 (+0.0101): beats, noise (boot z +0.68) |
| zero_delta | delta/rmse | 132.32 vs 132.62 (+0.30, +0.23%): beats, noise (DM z +1.85) | 160.04 vs 160.32 (+0.28, +0.18%): beats, noise (DM z +1.04) | 185.44 vs 185.74 (+0.30, +0.16%): beats, noise (DM z +0.83) |
| zero_delta | delta/mae | 70.41 vs 70.44 (+0.02, +0.04%): beats, noise (DM z +0.35) | 86.10 vs 86.07 (-0.03, -0.03%): does not beat, noise (DM z -0.21) | 100.11 vs 100.08 (-0.03, -0.03%): does not beat, noise (DM z -0.20) |
| mean_delta | delta/rmse | 132.32 vs 132.66 (+0.34, +0.26%): beats (DM z +2.04) | 160.04 vs 160.39 (+0.36, +0.22%): beats, noise (DM z +1.29) | 185.44 vs 185.86 (+0.42, +0.22%): beats, noise (DM z +1.12) |
| mean_delta | delta/mae | 70.41 vs 70.47 (+0.06, +0.08%): beats, noise (DM z +0.77) | 86.10 vs 86.11 (+0.01, +0.01%): beats, noise (DM z +0.06) | 100.11 vs 100.13 (+0.02, +0.02%): beats, noise (DM z +0.12) |
| const_var | variance/crps | 52.61 vs 60.53 (+7.93, +13.10%): beats (DM z +24.76) | 64.41 vs 73.71 (+9.30, +12.62%): beats (DM z +20.20) | 74.86 vs 85.37 (+10.51, +12.31%): beats (DM z +17.59) |
| const_var | variance/nll | 5.7899 vs 6.3134 (+0.5236): beats (DM z +10.56) | 6.0106 vs 6.5016 (+0.4910): beats (DM z +9.61) | 6.1598 vs 6.6501 (+0.4903): beats (DM z +8.51) |
| const_var | variance/pit_ks | 0.0735 vs 0.1652 (+0.0917): beats (boot z +12.52) | 0.0818 vs 0.1668 (+0.0849): beats (boot z +11.79) | 0.0891 vs 0.1704 (+0.0813): beats (boot z +11.92) |
| const_var | variance/corr_var_err2_spearman | 0.5849 vs 0.0000 (+0.5849): beats (boot z +24.93) | 0.5809 vs 0.0000 (+0.5809): beats (boot z +24.28) | 0.5924 vs 0.0000 (+0.5924): beats (boot z +24.99) |
| rv_gauss | variance/crps | 52.61 vs 52.75 (+0.14, +0.27%): beats, noise (DM z +0.60) | 64.41 vs 64.62 (+0.21, +0.33%): beats, noise (DM z +0.55) | 74.86 vs 75.21 (+0.35, +0.46%): beats, noise (DM z +0.63) |
| rv_gauss | variance/nll | 5.7899 vs 562.1159 (+556.3260): beats, noise (DM z +1.02) | 6.0106 vs 1417.4171 (+1411.4064): beats, noise (DM z +1.02) | 6.1598 vs 563.1772 (+557.0175): beats, noise (DM z +1.02) |
| rv_gauss | variance/pit_ks | 0.0735 vs 0.0341 (-0.0394): does not beat, significantly worse (boot z -6.05) | 0.0818 vs 0.0351 (-0.0468): does not beat, significantly worse (boot z -5.60) | 0.0891 vs 0.0392 (-0.0499): does not beat, significantly worse (boot z -5.07) |
| rv_gauss | variance/corr_var_err2_spearman | 0.5849 vs 0.5974 (-0.0125): does not beat, significantly worse (boot z -2.54) | 0.5809 vs 0.5836 (-0.0027): does not beat, noise (boot z -0.46) | 0.5924 vs 0.5916 (+0.0009): beats, noise (boot z +0.15) |
| har | variance/crps | 52.61 vs 52.50 (-0.11, -0.21%): does not beat, noise (DM z -0.59) | 64.41 vs 64.04 (-0.37, -0.58%): does not beat, noise (DM z -1.47) | 74.86 vs 74.36 (-0.50, -0.68%): does not beat, noise (DM z -1.55) |
| har | variance/nll | 5.7899 vs 6.7119 (+0.9220): beats, noise (DM z +1.31) | 6.0106 vs 6.8866 (+0.8759): beats, noise (DM z +1.17) | 6.1598 vs 6.5496 (+0.3898): beats, noise (DM z +1.37) |
| har | variance/pit_ks | 0.0735 vs 0.0336 (-0.0399): does not beat, significantly worse (boot z -6.27) | 0.0818 vs 0.0334 (-0.0484): does not beat, significantly worse (boot z -6.20) | 0.0891 vs 0.0365 (-0.0526): does not beat, significantly worse (boot z -5.89) |
| har | variance/corr_var_err2_spearman | 0.5849 vs 0.6033 (-0.0184): does not beat, significantly worse (boot z -3.72) | 0.5809 vs 0.5876 (-0.0067): does not beat, noise (boot z -1.17) | 0.5924 vs 0.5966 (-0.0042): does not beat, noise (boot z -0.79) |

## Backtest (costs included)

- n_trades: 624
- total_return: -0.0524
- sharpe_net: -5.3007
- sharpe_gross: -5.3007
- sortino: -7.2337
- max_drawdown: 0.1219
- hit_rate: 0.5353
- hit_rate_gross: 0.5353
- profit_factor: 0.8906
- avg_hold_bars: 10.7917
- exposure: 0.4535
- turnover: 1220.9541
- fees_paid: 0.0000
- traded_notional: 12210961.5562
- breakeven_cost_bps: -0.8582
- gross_edge_per_trade_bps: -0.8370
- costs_paid: 0.0000
- gross_pnl: -523.9889
- net_pnl: -523.9889

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 142.3916, indicator 261.1331 (clip 20).
Clipped steps over the run: main 10.0000, indicator 47.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.0221 / 44.8386 | 1.0000 / 1.0000 | 0.8% / 0.8% | 0.0000 | 8573.0000 / 9424.0000 / 9918.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7720 / 5.4125 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 9426.0000 / 10204.0000 / 10768.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.4103 / 33.1391 | 0.0000 / 1.0000 | 0.0% / 0.8% | 0.0000 | 8974.0000 / 9834.0000 / 10385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 29.9390 / 121.6197 | 2.0000 / 5.0000 | 1.6% / 3.9% | 0.0000 | 8593.0000 / 9355.0000 / 9888.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 55.9158 / 261.1331 | 1.0000 / 9.0000 | 0.8% / 7.1% | 0.0000 | 9352.0000 / 10117.0000 / 10675.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 23.9968 / 59.8200 | 2.0000 / 7.0000 | 1.6% / 5.5% | 0.0000 | 9295.0000 / 10059.0000 / 10715.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 117.4274 / 257.6552 | 1.0000 / 11.0000 | 0.8% / 8.7% | 0.0000 | 8617.0000 / 9425.0000 / 9952.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 142.3916 / 237.8764 | 3.0000 / 13.0000 | 2.4% / 10.2% | 0.0000 | 9247.0000 / 10222.0000 / 10661.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.737 (corr skip/tower=-0.061), h1=0.674 (corr skip/tower=-0.086), h2=0.725 (corr skip/tower=-0.113).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2963, long_above 0.5405, short_below 0.4711, median 0.5096. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -5.24% | -5.30 | +12.19% | 624 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.21% .. +7.82%) | +0.06% | -0.01 | | |

The random null enters at the strategy's rate (0.0769 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 17% of its seeds on net return, 22% on net Sharpe and 17% on gross return.
