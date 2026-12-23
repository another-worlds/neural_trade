# Evaluation report - dev split - run `20261223T070735Z-269d7802-dirty-e57de0cb-ind_skip_A__f-10__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.3188 | 0.2779 | 0.2458 |
| accuracy | 0.5172 | 0.5238 | 0.5202 |
| balanced accuracy | 0.5194 | 0.5284 | 0.5260 |
| precision (up) | 0.5364 | 0.5613 | 0.5642 |
| recall / sensitivity (up) | 0.3380 | 0.3057 | 0.2713 |
| specificity (down) | 0.7009 | 0.7511 | 0.7807 |
| F1 (up) | 0.4147 | 0.3958 | 0.3664 |
| MCC | 0.0416 | 0.0633 | 0.0604 |
| AUC | 0.5274 | 0.5422 | 0.5535 |
| AUC unmasked (every bar that moved, no deadband) | 0.5274 | 0.5345 | 0.5399 |
| Brier | 0.2495 | 0.2494 | 0.2493 |
| ECE (positive class) | 0.0134 | 0.0172 | 0.0188 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 1488 / 1286 / 3013 / 2915 | 1510 / 1180 / 3560 / 3430 | 1445 / 1116 / 3974 / 3882 |
| Gaussian readout: calls up | 0.5445 | 0.5657 | 0.5679 |
| Gaussian readout: MCC | -0.0001 | 0.0010 | 0.0003 |
| Gaussian readout: AUC | 0.4923 | 0.4933 | 0.4977 |
| Gaussian readout: Brier | 0.2504 | 0.2504 | 0.2500 |
| Gaussian readout: ECE | 0.0064 | 0.0074 | 0.0111 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.78 | 172.80 | 197.36 |
| RMSE ($), raw heads | 144.87 | 175.55 | 200.81 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.94 | 113.97 | 131.31 |
| MAE ($), raw heads | 95.13 | 116.48 | 134.02 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0022 | -0.0033 | -0.0002 |
| skill vs zero, raw heads | -0.0317 | -0.0354 | -0.0355 |
| EV, served | -0.0023 | -0.0034 | -0.0002 |
| EV, raw heads | -0.0319 | -0.0358 | -0.0359 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0478 | -0.0561 | -0.0371 |
| corr, Spearman, raw heads | -0.0206 | -0.0141 | 0.0056 |
| mean predicted ($), served | 0.54 | 0.75 | 0.11 |
| mean predicted ($), raw heads | 3.69 | 4.25 | 5.83 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.6266 | 0.6257 | 0.5912 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.1461 | 0.1766 | 0.0189 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.87 | 85.46 | 98.66 |
| CRPSS vs constant variance | 0.1389 | 0.1332 | 0.1308 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1666 | 0.1631 | 0.1661 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1616 | 0.1579 | 0.1606 |
| NLL | 6.2201 | 6.4225 | 6.5857 |
| PIT KS | 0.0958 | 0.0997 | 0.0976 |
| var / err^2 Spearman | 0.4716 | 0.4752 | 0.4928 |
| coverage of the 90% interval | 0.8805 | 0.8828 | 0.8933 |
| width of the 90% interval ($) | 390.64 | 480.74 | 560.09 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0236 | [-0.0139, 0.0584] | NOISE |
| h1 | 0.0222 | [-0.0143, 0.0609] | NOISE |
| h2 | 0.0596 | [0.0223, 0.1004] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.146 / h1 0.177 / h2 0.019) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6635 | 0.7630 | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.6079 | 0.0692 | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.3579 | 0.0156 | 0.3260 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5247 | 0.5301 | 0.5561 | 0.3289 |
| expected if the two signs were independent | 0.4568 | 0.4459 | 0.4535 | 0.2489 |

- P(up) unanimity (all three horizons call the same side): 0.8084

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0416 vs 0.0327 (+0.0089): beats, noise (boot z +0.35) | 0.0633 vs 0.0296 (+0.0337): beats, noise (boot z +1.23) | 0.0604 vs 0.0107 (+0.0497): beats, noise (boot z +1.70) |
| logreg_lags | direction/auc | 0.5274 vs 0.5254 (+0.0020): beats, noise (boot z +0.13) | 0.5422 vs 0.5321 (+0.0101): beats, noise (boot z +0.65) | 0.5535 vs 0.5523 (+0.0012): beats, noise (boot z +0.07) |
| logreg_lags | direction/brier | 0.2495 vs 0.2501 (+0.0005): beats, noise (DM z +1.12) | 0.2494 vs 0.2503 (+0.0009): beats, noise (DM z +1.92) | 0.2493 vs 0.2502 (+0.0009): beats, noise (DM z +1.93) |
| logreg_lags | direction/ece_pos | 0.0134 vs 0.0225 (+0.0091): beats, noise (boot z +1.18) | 0.0172 vs 0.0291 (+0.0120): beats, noise (boot z +1.02) | 0.0188 vs 0.0299 (+0.0111): beats, noise (boot z +0.91) |
| logreg_lags | direction/acc | 0.5172 vs 0.5040 (+0.0132): beats, noise (DM z +1.08) | 0.5238 vs 0.4961 (+0.0277): beats (DM z +2.14) | 0.5202 vs 0.4912 (+0.0290): beats (DM z +2.26) |
| logreg_lags | direction/bal_acc | 0.5194 vs 0.5090 (+0.0104): beats, noise (boot z +1.00) | 0.5284 vs 0.5056 (+0.0227): beats (boot z +1.99) | 0.5260 vs 0.5019 (+0.0241): beats (boot z +2.14) |
| contrarian | direction/mcc | 0.0416 vs 0.0307 (+0.0109): beats, noise (boot z +0.42) | 0.0633 vs 0.0375 (+0.0258): beats, noise (boot z +0.86) | 0.0604 vs 0.0584 (+0.0019): beats, noise (boot z +0.07) |
| contrarian | direction/auc | 0.5274 vs 0.5223 (+0.0052): beats, noise (boot z +0.32) | 0.5422 vs 0.5451 (-0.0029): does not beat, noise (boot z -0.18) | 0.5535 vs 0.5628 (-0.0093): does not beat, noise (boot z -0.57) |
| contrarian | direction/brier | 0.2495 vs 0.2502 (+0.0007): beats, noise (DM z +1.53) | 0.2494 vs 0.2503 (+0.0009): beats (DM z +1.98) | 0.2493 vs 0.2501 (+0.0008): beats, noise (DM z +1.91) |
| contrarian | direction/ece_pos | 0.0134 vs 0.0223 (+0.0088): beats, noise (boot z +1.11) | 0.0172 vs 0.0277 (+0.0105): beats, noise (boot z +0.90) | 0.0188 vs 0.0277 (+0.0089): beats, noise (boot z +0.79) |
| contrarian | direction/acc | 0.5172 vs 0.4964 (+0.0208): beats, noise (DM z +1.59) | 0.5238 vs 0.4923 (+0.0315): beats (DM z +2.36) | 0.5202 vs 0.4949 (+0.0253): beats, noise (DM z +1.91) |
| contrarian | direction/bal_acc | 0.5194 vs 0.5023 (+0.0171): beats, noise (boot z +1.65) | 0.5284 vs 0.5025 (+0.0259): beats (boot z +2.23) | 0.5260 vs 0.5060 (+0.0200): beats, noise (boot z +1.71) |
| class_prior | direction/mcc | 0.0416 vs 0.0000 (+0.0416): beats, noise (boot z +1.86) | 0.0633 vs 0.0000 (+0.0633): beats (boot z +2.44) | 0.0604 vs 0.0000 (+0.0604): beats (boot z +2.26) |
| class_prior | direction/auc | 0.5274 vs 0.5000 (+0.0274): beats, noise (boot z +1.87) | 0.5422 vs 0.5000 (+0.0422): beats (boot z +2.66) | 0.5535 vs 0.5000 (+0.0535): beats (boot z +3.23) |
| class_prior | direction/brier | 0.2495 vs 0.2504 (+0.0009): beats, noise (DM z +1.94) | 0.2494 vs 0.2506 (+0.0013): beats (DM z +2.75) | 0.2493 vs 0.2506 (+0.0014): beats (DM z +3.19) |
| class_prior | direction/ece_pos | 0.0134 vs 0.0220 (+0.0086): beats, noise (boot z +1.06) | 0.0172 vs 0.0274 (+0.0102): beats, noise (boot z +0.87) | 0.0188 vs 0.0272 (+0.0085): beats, noise (boot z +0.72) |
| class_prior | direction/acc | 0.5172 vs 0.4940 (+0.0232): beats, noise (DM z +1.77) | 0.5238 vs 0.4897 (+0.0341): beats (DM z +2.55) | 0.5202 vs 0.4886 (+0.0316): beats (DM z +2.39) |
| class_prior | direction/bal_acc | 0.5194 vs 0.5000 (+0.0194): beats, noise (boot z +1.86) | 0.5284 vs 0.5000 (+0.0284): beats (boot z +2.44) | 0.5260 vs 0.5000 (+0.0260): beats (boot z +2.26) |
| zero_delta | delta/rmse | 142.78 vs 142.63 (-0.16, -0.11%): does not beat, noise (DM z -1.89) | 172.80 vs 172.52 (-0.28, -0.16%): does not beat, noise (DM z -1.91) | 197.36 vs 197.34 (-0.02, -0.01%): does not beat, noise (DM z -0.90) |
| zero_delta | delta/mae | 92.94 vs 92.83 (-0.11, -0.12%): does not beat, significantly worse (DM z -1.99) | 113.97 vs 113.81 (-0.16, -0.14%): does not beat, noise (DM z -1.68) | 131.31 vs 131.31 (-0.01, -0.00%): does not beat, noise (DM z -0.37) |
| mean_delta | delta/rmse | 142.78 vs 142.87 (+0.09, +0.06%): beats, noise (DM z +0.63) | 172.80 vs 172.98 (+0.17, +0.10%): beats, noise (DM z +0.69) | 197.36 vs 198.05 (+0.69, +0.35%): beats, noise (DM z +1.73) |
| mean_delta | delta/mae | 92.94 vs 93.12 (+0.19, +0.20%): beats, noise (DM z +1.22) | 113.97 vs 114.38 (+0.40, +0.35%): beats, noise (DM z +1.53) | 131.31 vs 132.08 (+0.77, +0.58%): beats (DM z +2.22) |
| const_var | variance/crps | 69.87 vs 81.14 (+11.27, +13.89%): beats (DM z +27.29) | 85.46 vs 98.59 (+13.13, +13.32%): beats (DM z +21.11) | 98.66 vs 113.51 (+14.85, +13.08%): beats (DM z +19.72) |
| const_var | variance/nll | 6.2201 vs 6.5293 (+0.3092): beats (DM z +18.76) | 6.4225 vs 6.7201 (+0.2976): beats (DM z +16.25) | 6.5857 vs 6.8607 (+0.2750): beats (DM z +14.41) |
| const_var | variance/pit_ks | 0.0958 vs 0.1771 (+0.0812): beats (boot z +8.93) | 0.0997 vs 0.1768 (+0.0771): beats (boot z +6.69) | 0.0976 vs 0.1837 (+0.0861): beats (boot z +9.10) |
| const_var | variance/corr_var_err2_spearman | 0.4716 vs 0.0000 (+0.4716): beats (boot z +20.68) | 0.4752 vs 0.0000 (+0.4752): beats (boot z +19.67) | 0.4928 vs 0.0000 (+0.4928): beats (boot z +19.30) |
| rv_gauss | variance/crps | 69.87 vs 68.03 (-1.84, -2.71%): does not beat, significantly worse (DM z -7.98) | 85.46 vs 83.02 (-2.44, -2.94%): does not beat, significantly worse (DM z -7.16) | 98.66 vs 95.28 (-3.38, -3.55%): does not beat, significantly worse (DM z -7.03) |
| rv_gauss | variance/nll | 6.2201 vs 6.2109 (-0.0092): does not beat, noise (DM z -0.24) | 6.4225 vs 6.4079 (-0.0146): does not beat, noise (DM z -0.35) | 6.5857 vs 6.5370 (-0.0487): does not beat, noise (DM z -1.11) |
| rv_gauss | variance/pit_ks | 0.0958 vs 0.0317 (-0.0641): does not beat, significantly worse (boot z -7.06) | 0.0997 vs 0.0352 (-0.0645): does not beat, significantly worse (boot z -6.38) | 0.0976 vs 0.0321 (-0.0656): does not beat, significantly worse (boot z -5.63) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4716 vs 0.4709 (+0.0007): beats, noise (boot z +0.14) | 0.4752 vs 0.4708 (+0.0043): beats, noise (boot z +0.67) | 0.4928 vs 0.4833 (+0.0095): beats, noise (boot z +1.36) |
| har | variance/crps | 69.87 vs 67.62 (-2.25, -3.33%): does not beat, significantly worse (DM z -10.52) | 85.46 vs 82.51 (-2.95, -3.58%): does not beat, significantly worse (DM z -9.53) | 98.66 vs 94.65 (-4.01, -4.24%): does not beat, significantly worse (DM z -9.38) |
| har | variance/nll | 6.2201 vs 6.1640 (-0.0561): does not beat, significantly worse (DM z -2.07) | 6.4225 vs 6.3525 (-0.0700): does not beat, significantly worse (DM z -1.98) | 6.5857 vs 6.4776 (-0.1081): does not beat, significantly worse (DM z -3.01) |
| har | variance/pit_ks | 0.0958 vs 0.0251 (-0.0707): does not beat, significantly worse (boot z -7.84) | 0.0997 vs 0.0237 (-0.0760): does not beat, significantly worse (boot z -7.15) | 0.0976 vs 0.0211 (-0.0765): does not beat, significantly worse (boot z -6.63) |
| har | variance/corr_var_err2_spearman | 0.4716 vs 0.4888 (-0.0172): does not beat, significantly worse (boot z -3.06) | 0.4752 vs 0.4863 (-0.0111): does not beat, noise (boot z -1.70) | 0.4928 vs 0.4975 (-0.0046): does not beat, noise (boot z -0.73) |

## Backtest (costs included)

- n_trades: 551
- total_return: 0.0449
- sharpe_net: 6.8738
- sharpe_gross: 6.8738
- sortino: 9.8873
- max_drawdown: 0.0356
- hit_rate: 0.5771
- hit_rate_gross: 0.5771
- profit_factor: 1.1852
- avg_hold_bars: 11.4120
- exposure: 0.4234
- turnover: 1112.2203
- fees_paid: 0.0000
- traded_notional: 11122343.2418
- breakeven_cost_bps: 0.8075
- gross_edge_per_trade_bps: 0.8083
- costs_paid: 0.0000
- gross_pnl: 449.0897
- net_pnl: 449.0897

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 127.9734, indicator 303.1633 (clip 20).
Clipped steps over the run: main 18.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8013 / 5.9193 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.8231 / 1.4241 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.7210 / 3.5358 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.5149 / 21.5784 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.0928 / 20.0850 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 127.9734 / 303.1633 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 28.0557 / 39.8970 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 26.6857 / 41.1432 | 13.0000 / 3.0000 | 30.2% / 7.0% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.985 (corr skip/tower=0.010), h1=1.000 (corr skip/tower=-0.079), h2=0.990 (corr skip/tower=-0.036).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3782, long_above 0.5089, short_below 0.4753, median 0.4920. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.49% | +6.87 | +3.56% | 551 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.07% .. +7.56%) | +0.56% | +0.84 | | |

The random null enters at the strategy's rate (0.0643 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 83% of its seeds on net return, 81% on net Sharpe and 83% on gross return.
