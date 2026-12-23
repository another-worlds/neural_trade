# Evaluation report - dev split - run `20261223T010658Z-3dd249f3-dirty-37607ace-ind_skip_B__f-8__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10177 | 11016 | 11567 |
| n_eff of the scored moves (n scored // bars ahead) | 1017 | 734 | 578 |
| true up-rate | 0.4884 | 0.4898 | 0.4923 |
| calls up (predicted up-rate) | 0.4242 | 0.4503 | 0.4509 |
| accuracy | 0.5609 | 0.5558 | 0.5520 |
| balanced accuracy | 0.5591 | 0.5548 | 0.5513 |
| precision (up) | 0.5580 | 0.5507 | 0.5491 |
| recall / sensitivity (up) | 0.4847 | 0.5063 | 0.5030 |
| specificity (down) | 0.6336 | 0.6034 | 0.5995 |
| F1 (up) | 0.5188 | 0.5276 | 0.5250 |
| MCC | 0.1196 | 0.1102 | 0.1030 |
| AUC | 0.5690 | 0.5687 | 0.5705 |
| AUC unmasked (every bar that moved, no deadband) | 0.5601 | 0.5575 | 0.5624 |
| Brier | 0.2473 | 0.2468 | 0.2467 |
| ECE (positive class) | 0.0361 | 0.0243 | 0.0215 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0116 | 0.0102 | 0.0077 |
| TP / FP / TN / FN | 2409 / 1908 / 3299 / 2561 | 2732 / 2229 / 3391 / 2664 | 2864 / 2352 / 3521 / 2830 |
| Gaussian readout: calls up | 0.4494 | 0.4651 | 0.4906 |
| Gaussian readout: MCC | 0.0578 | 0.1007 | 0.1005 |
| Gaussian readout: AUC | 0.5429 | 0.5641 | 0.5700 |
| Gaussian readout: Brier | 0.2497 | 0.2495 | 0.2500 |
| Gaussian readout: ECE | 0.0272 | 0.0470 | 0.0502 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 146.83 | 178.57 | 203.27 |
| RMSE ($), raw heads | 147.04 | 179.64 | 204.18 |
| RMSE ($), zero prediction | 146.86 | 178.61 | 203.27 |
| MAE ($), served | 91.05 | 111.69 | 129.03 |
| MAE ($), raw heads | 91.03 | 111.63 | 128.84 |
| MAE ($), zero prediction | 91.11 | 111.83 | 129.04 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0004 | 0.0005 | 0.0000 |
| skill vs zero, raw heads | -0.0024 | -0.0115 | -0.0089 |
| EV, served | 0.0004 | 0.0005 | 0.0000 |
| EV, raw heads | -0.0026 | -0.0109 | -0.0089 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0338 | 0.0302 | 0.0471 |
| corr, Spearman, raw heads | 0.0591 | 0.0898 | 0.0923 |
| mean predicted ($), served | -0.13 | 0.19 | 0.00 |
| mean predicted ($), raw heads | -2.04 | 2.45 | 0.23 |
| mean realised ($) | -1.74 | -2.55 | -3.36 |
| share predicted up, raw heads | 0.4412 | 0.4478 | 0.4942 |
| share realised up | 0.4942 | 0.4905 | 0.4920 |
| shrink beta (served = beta x raw, fit on cal) | 0.0638 | 0.0794 | 0.0018 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 68.72 | 85.30 | 97.32 |
| CRPSS vs constant variance | 0.1074 | 0.0943 | 0.1001 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1221 | 0.1170 | 0.1136 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1150 | 0.1093 | 0.1054 |
| NLL | 6.3481 | 6.5681 | 6.7574 |
| PIT KS | 0.0768 | 0.0802 | 0.0677 |
| var / err^2 Spearman | 0.3279 | 0.3090 | 0.3014 |
| coverage of the 90% interval | 0.8983 | 0.8978 | 0.8965 |
| width of the 90% interval ($) | 398.64 | 494.28 | 571.77 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0110 | [-0.0186, 0.0436] | NOISE |
| h1 | 0.0217 | [-0.0089, 0.0533] | NOISE |
| h2 | 0.0360 | [0.0051, 0.0684] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.064 / h1 0.079 / h2 0.002) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6686 | 0.7498 | 0.5916 |
| abs(d h1) <= abs(d h2) | 0.6542 | 0.0116 | 0.5686 |
| full chain h0 <= h1 <= h2 | 0.3829 | 0.0004 | 0.3030 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7261 | 0.7558 | 0.7701 | 0.5381 |
| expected if the two signs were independent | 0.5101 | 0.5057 | 0.5007 | 0.3000 |

- P(up) unanimity (all three horizons call the same side): 0.8772

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.1196 vs 0.0858 (+0.0338): beats, noise (boot z +1.74) | 0.1102 vs 0.0813 (+0.0289): beats, noise (boot z +1.45) | 0.1030 vs 0.0696 (+0.0334): beats, noise (boot z +1.53) |
| logreg_lags | direction/auc | 0.5690 vs 0.5660 (+0.0031): beats, noise (boot z +0.42) | 0.5687 vs 0.5574 (+0.0114): beats, noise (boot z +1.44) | 0.5705 vs 0.5612 (+0.0093): beats, noise (boot z +1.19) |
| logreg_lags | direction/brier | 0.2473 vs 0.2481 (+0.0008): beats, noise (DM z +1.79) | 0.2468 vs 0.2481 (+0.0013): beats (DM z +1.98) | 0.2467 vs 0.2483 (+0.0015): beats (DM z +2.34) |
| logreg_lags | direction/ece_pos | 0.0361 vs 0.0234 (-0.0127): does not beat, noise (boot z -1.18) | 0.0243 vs 0.0198 (-0.0045): does not beat, noise (boot z -0.46) | 0.0215 vs 0.0159 (-0.0057): does not beat, noise (boot z -0.57) |
| logreg_lags | direction/acc | 0.5609 vs 0.5401 (+0.0207): beats, noise (DM z +1.88) | 0.5558 vs 0.5389 (+0.0169): beats, noise (DM z +1.39) | 0.5520 vs 0.5330 (+0.0190): beats, noise (DM z +1.42) |
| logreg_lags | direction/bal_acc | 0.5591 vs 0.5326 (+0.0266): beats (boot z +2.95) | 0.5548 vs 0.5330 (+0.0218): beats (boot z +2.32) | 0.5513 vs 0.5286 (+0.0227): beats (boot z +2.20) |
| contrarian | direction/mcc | 0.1196 vs 0.0565 (+0.0631): beats (boot z +2.86) | 0.1102 vs 0.0644 (+0.0458): beats (boot z +2.21) | 0.1030 vs 0.0685 (+0.0345): beats, noise (boot z +1.67) |
| contrarian | direction/auc | 0.5690 vs 0.5454 (+0.0236): beats (boot z +2.08) | 0.5687 vs 0.5580 (+0.0107): beats, noise (boot z +1.16) | 0.5705 vs 0.5676 (+0.0028): beats, noise (boot z +0.33) |
| contrarian | direction/brier | 0.2473 vs 0.2489 (+0.0016): beats (DM z +2.97) | 0.2468 vs 0.2483 (+0.0015): beats (DM z +2.20) | 0.2467 vs 0.2483 (+0.0016): beats (DM z +2.34) |
| contrarian | direction/ece_pos | 0.0361 vs 0.0145 (-0.0215): does not beat, noise (boot z -1.86) | 0.0243 vs 0.0145 (-0.0097): does not beat, noise (boot z -0.98) | 0.0215 vs 0.0195 (-0.0020): does not beat, noise (boot z -0.21) |
| contrarian | direction/acc | 0.5609 vs 0.5285 (+0.0323): beats (DM z +2.69) | 0.5558 vs 0.5322 (+0.0236): beats, noise (DM z +1.95) | 0.5520 vs 0.5330 (+0.0190): beats, noise (DM z +1.49) |
| contrarian | direction/bal_acc | 0.5591 vs 0.5206 (+0.0386): beats (boot z +3.82) | 0.5548 vs 0.5264 (+0.0284): beats (boot z +2.90) | 0.5513 vs 0.5288 (+0.0225): beats (boot z +2.32) |
| class_prior | direction/mcc | 0.1196 vs 0.0000 (+0.1196): beats (boot z +5.50) | 0.1102 vs 0.0000 (+0.1102): beats (boot z +4.70) | 0.1030 vs 0.0000 (+0.1030): beats (boot z +4.20) |
| class_prior | direction/auc | 0.5690 vs 0.5000 (+0.0690): beats (boot z +5.34) | 0.5687 vs 0.5000 (+0.0687): beats (boot z +5.09) | 0.5705 vs 0.5000 (+0.0705): beats (boot z +4.93) |
| class_prior | direction/brier | 0.2473 vs 0.2499 (+0.0026): beats (DM z +3.94) | 0.2468 vs 0.2499 (+0.0031): beats (DM z +3.44) | 0.2467 vs 0.2499 (+0.0032): beats (DM z +3.56) |
| class_prior | direction/ece_pos | 0.0361 vs 0.0013 (-0.0348): does not beat, significantly worse (boot z -2.68) | 0.0243 vs 0.0006 (-0.0236): does not beat, noise (boot z -1.94) | 0.0215 vs 0.0003 (-0.0212): does not beat, noise (boot z -1.81) |
| class_prior | direction/acc | 0.5609 vs 0.5116 (+0.0492): beats (DM z +3.30) | 0.5558 vs 0.5102 (+0.0457): beats (DM z +2.64) | 0.5520 vs 0.5077 (+0.0443): beats (DM z +2.31) |
| class_prior | direction/bal_acc | 0.5591 vs 0.5000 (+0.0591): beats (boot z +5.51) | 0.5548 vs 0.5000 (+0.0548): beats (boot z +4.70) | 0.5513 vs 0.5000 (+0.0513): beats (boot z +4.20) |
| zero_delta | delta/rmse | 146.83 vs 146.86 (+0.03, +0.02%): beats, noise (DM z +1.62) | 178.57 vs 178.61 (+0.05, +0.03%): beats, noise (DM z +0.83) | 203.27 vs 203.27 (+0.00, +0.00%): beats, noise (DM z +1.74) |
| zero_delta | delta/mae | 91.05 vs 91.11 (+0.06, +0.06%): beats (DM z +3.60) | 111.69 vs 111.83 (+0.14, +0.13%): beats (DM z +3.34) | 129.03 vs 129.04 (+0.01, +0.00%): beats (DM z +4.35) |
| mean_delta | delta/rmse | 146.83 vs 146.88 (+0.05, +0.03%): beats, noise (DM z +0.46) | 178.57 vs 178.66 (+0.09, +0.05%): beats, noise (DM z +0.40) | 203.27 vs 203.34 (+0.07, +0.04%): beats, noise (DM z +0.24) |
| mean_delta | delta/mae | 91.05 vs 91.16 (+0.11, +0.13%): beats, noise (DM z +1.26) | 111.69 vs 111.89 (+0.20, +0.18%): beats, noise (DM z +1.14) | 129.03 vs 129.17 (+0.14, +0.11%): beats, noise (DM z +0.54) |
| const_var | variance/crps | 68.72 vs 76.99 (+8.27, +10.74%): beats (DM z +19.78) | 85.30 vs 94.18 (+8.88, +9.43%): beats (DM z +13.69) | 97.32 vs 108.15 (+10.83, +10.01%): beats (DM z +12.76) |
| const_var | variance/nll | 6.3481 vs 6.4903 (+0.1423): beats (DM z +2.14) | 6.5681 vs 6.6867 (+0.1186): beats, noise (DM z +1.94) | 6.7574 vs 6.8194 (+0.0620): beats, noise (DM z +0.62) |
| const_var | variance/pit_ks | 0.0768 vs 0.1575 (+0.0807): beats (boot z +9.58) | 0.0802 vs 0.1581 (+0.0778): beats (boot z +7.78) | 0.0677 vs 0.1590 (+0.0913): beats (boot z +7.61) |
| const_var | variance/corr_var_err2_spearman | 0.3279 vs 0.0000 (+0.3279): beats (boot z +13.20) | 0.3090 vs 0.0000 (+0.3090): beats (boot z +11.85) | 0.3014 vs 0.0000 (+0.3014): beats (boot z +10.95) |
| rv_gauss | variance/crps | 68.72 vs 68.14 (-0.58, -0.85%): does not beat, significantly worse (DM z -2.96) | 85.30 vs 83.89 (-1.42, -1.69%): does not beat, significantly worse (DM z -4.62) | 97.32 vs 96.75 (-0.57, -0.59%): does not beat, noise (DM z -1.80) |
| rv_gauss | variance/nll | 6.3481 vs 6.4915 (+0.1434): beats (DM z +2.64) | 6.5681 vs 6.7392 (+0.1711): beats (DM z +2.09) | 6.7574 vs 6.9117 (+0.1543): beats, noise (DM z +1.71) |
| rv_gauss | variance/pit_ks | 0.0768 vs 0.0217 (-0.0551): does not beat, significantly worse (boot z -9.93) | 0.0802 vs 0.0247 (-0.0556): does not beat, significantly worse (boot z -8.74) | 0.0677 vs 0.0252 (-0.0425): does not beat, significantly worse (boot z -5.31) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3279 vs 0.3175 (+0.0105): beats, noise (boot z +1.47) | 0.3090 vs 0.3058 (+0.0033): beats, noise (boot z +0.39) | 0.3014 vs 0.2937 (+0.0077): beats, noise (boot z +0.79) |
| har | variance/crps | 68.72 vs 67.59 (-1.13, -1.67%): does not beat, significantly worse (DM z -6.33) | 85.30 vs 83.16 (-2.14, -2.57%): does not beat, significantly worse (DM z -7.29) | 97.32 vs 95.87 (-1.46, -1.52%): does not beat, significantly worse (DM z -5.00) |
| har | variance/nll | 6.3481 vs 6.4443 (+0.0963): beats, noise (DM z +1.65) | 6.5681 vs 6.6880 (+0.1199): beats, noise (DM z +1.39) | 6.7574 vs 6.8485 (+0.0911): beats, noise (DM z +1.05) |
| har | variance/pit_ks | 0.0768 vs 0.0300 (-0.0468): does not beat, significantly worse (boot z -13.88) | 0.0802 vs 0.0284 (-0.0518): does not beat, significantly worse (boot z -11.93) | 0.0677 vs 0.0321 (-0.0356): does not beat, significantly worse (boot z -7.88) |
| har | variance/corr_var_err2_spearman | 0.3279 vs 0.3328 (-0.0048): does not beat, noise (boot z -0.66) | 0.3090 vs 0.3171 (-0.0080): does not beat, noise (boot z -0.91) | 0.3014 vs 0.3062 (-0.0048): does not beat, noise (boot z -0.48) |

## Backtest (costs included)

- n_trades: 474
- total_return: 0.0271
- sharpe_net: 3.1592
- sharpe_gross: 3.1592
- sortino: 4.2825
- max_drawdown: 0.0477
- hit_rate: 0.5844
- hit_rate_gross: 0.5844
- profit_factor: 1.0684
- avg_hold_bars: 12.3122
- exposure: 0.3930
- turnover: 942.2124
- fees_paid: 0.0000
- traded_notional: 9421394.3309
- breakeven_cost_bps: 0.5756
- gross_edge_per_trade_bps: 0.5957
- costs_paid: 0.0000
- gross_pnl: 271.1462
- net_pnl: 271.1462

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 30.8033, indicator 60.2236 (clip 20).
Clipped steps over the run: main 4.0000, indicator 6.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8033 / 4.2259 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3398.0000 / 3649.0000 / 3879.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.2396 / 19.4480 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3382.0000 / 3632.0000 / 3821.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.3720 / 4.5202 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3359.0000 / 3696.0000 / 3819.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.2600 / 26.2355 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4043.0000 / 4389.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.7982 / 7.2797 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3382.0000 / 3620.0000 / 3803.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 10.5351 / 24.8009 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3324.0000 / 3640.0000 / 3803.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 25.0505 / 60.2236 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3544.0000 / 3802.0000 / 3966.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.5994 / 49.4214 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3377.0000 / 3634.0000 / 3780.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.973 (corr skip/tower=0.269), h1=0.999 (corr skip/tower=-0.039), h2=0.956 (corr skip/tower=0.334).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-20T17:20:00 .. 2026-03-31T00:50:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5859, long_above 0.5342, short_below 0.4498, median 0.4929. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.71% | +3.16 | +4.77% | 474 |
| buy and hold | -3.74% | -2.66 | +9.63% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.20% .. +8.10%) | +0.99% | +1.19 | | |

The random null enters at the strategy's rate (0.0526 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 64% of its seeds on net return, 62% on net Sharpe and 64% on gross return.
