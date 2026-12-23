# Evaluation report - dev split - run `20261223T102111Z-e4d192ca-dirty-e7a41a74-default_X20__f-9__s1-44ab47`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11923 | 12491 | 12698 |
| n_eff of the scored moves (n scored // bars ahead) | 1192 | 832 | 634 |
| true up-rate | 0.4484 | 0.4341 | 0.4215 |
| calls up (predicted up-rate) | 0.1618 | 0.1075 | 0.1099 |
| accuracy | 0.5797 | 0.5875 | 0.5922 |
| balanced accuracy | 0.5453 | 0.5363 | 0.5317 |
| precision (up) | 0.5868 | 0.6001 | 0.5623 |
| recall / sensitivity (up) | 0.2117 | 0.1487 | 0.1467 |
| specificity (down) | 0.8788 | 0.9240 | 0.9168 |
| F1 (up) | 0.3112 | 0.2383 | 0.2327 |
| MCC | 0.1223 | 0.1163 | 0.1002 |
| AUC | 0.5386 | 0.5369 | 0.5332 |
| AUC unmasked (every bar that moved, no deadband) | 0.5303 | 0.5310 | 0.5316 |
| Brier | 0.2461 | 0.2447 | 0.2435 |
| ECE (positive class) | 0.0451 | 0.0475 | 0.0442 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0516 | 0.0659 | 0.0785 |
| TP / FP / TN / FN | 1132 / 797 / 5780 / 4214 | 806 / 537 / 6532 / 4616 | 785 / 611 / 6735 / 4567 |
| Gaussian readout: calls up | 0.5009 | 0.4910 | 0.4613 |
| Gaussian readout: MCC | 0.0730 | 0.0542 | 0.0500 |
| Gaussian readout: AUC | 0.5563 | 0.5418 | 0.5323 |
| Gaussian readout: Brier | 0.2478 | 0.2490 | 0.2492 |
| Gaussian readout: ECE | 0.0526 | 0.0659 | 0.0765 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 331.84 | 414.49 | 486.86 |
| RMSE ($), raw heads | 338.82 | 434.09 | 505.87 |
| RMSE ($), zero prediction | 333.19 | 415.15 | 487.54 |
| MAE ($), served | 234.60 | 293.93 | 344.66 |
| MAE ($), raw heads | 237.66 | 304.43 | 357.42 |
| MAE ($), zero prediction | 235.81 | 294.56 | 345.23 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0081 | 0.0032 | 0.0028 |
| skill vs zero, raw heads | -0.0341 | -0.0933 | -0.0766 |
| EV, served | 0.0086 | 0.0034 | 0.0027 |
| EV, raw heads | -0.0320 | -0.0905 | -0.0771 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0928 | 0.0601 | 0.0602 |
| corr, Spearman, raw heads | 0.0903 | 0.0647 | 0.0562 |
| mean predicted ($), served | 2.90 | 1.84 | -0.50 |
| mean predicted ($), raw heads | 10.04 | 14.73 | -5.60 |
| mean realised ($) | -6.46 | -9.70 | -12.91 |
| share predicted up, raw heads | 0.4882 | 0.4786 | 0.4526 |
| share realised up | 0.4553 | 0.4377 | 0.4285 |
| shrink beta (served = beta x raw, fit on cal) | 0.2892 | 0.1247 | 0.0887 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 169.30 | 211.59 | 247.89 |
| CRPSS vs constant variance | 0.0340 | 0.0323 | 0.0343 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0309 | 0.0297 | 0.0285 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0270 | 0.0254 | 0.0236 |
| NLL | 7.1025 | 7.3149 | 7.4840 |
| PIT KS | 0.0461 | 0.0637 | 0.0727 |
| var / err^2 Spearman | 0.3554 | 0.3686 | 0.3592 |
| coverage of the 90% interval | 0.8996 | 0.9028 | 0.8989 |
| width of the 90% interval ($) | 1012.98 | 1284.53 | 1506.65 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0030 | [-0.0356, 0.0277] | NOISE |
| h1 | 0.0169 | [-0.0226, 0.0587] | NOISE |
| h2 | 0.0070 | [-0.0418, 0.0474] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.289 / h1 0.125 / h2 0.089) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7993 | 0.2349 | 0.6177 |
| abs(d h1) <= abs(d h2) | 0.7165 | 0.3982 | 0.5958 |
| full chain h0 <= h1 <= h2 | 0.5599 | 0.0729 | 0.3429 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6537 | 0.6113 | 0.6507 | 0.5396 |
| expected if the two signs were independent | 0.5082 | 0.5171 | 0.5376 | 0.4197 |

- P(up) unanimity (all three horizons call the same side): 0.9347

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.1223 vs 0.1291 (-0.0068): does not beat, noise (boot z -0.48) | 0.1163 vs 0.1000 (+0.0163): beats, noise (boot z +0.87) | 0.1002 vs 0.0518 (+0.0484): beats, noise (boot z +1.47) |
| logreg_lags | direction/auc | 0.5386 vs 0.5318 (+0.0067): beats, noise (boot z +0.77) | 0.5369 vs 0.5400 (-0.0031): does not beat, noise (boot z -0.34) | 0.5332 vs 0.5426 (-0.0094): does not beat, noise (boot z -0.72) |
| logreg_lags | direction/brier | 0.2461 vs 0.2465 (+0.0004): beats, noise (DM z +0.76) | 0.2447 vs 0.2447 (-0.0000): does not beat, noise (DM z -0.03) | 0.2435 vs 0.2431 (-0.0004): does not beat, noise (DM z -0.38) |
| logreg_lags | direction/ece_pos | 0.0451 vs 0.0460 (+0.0009): beats, noise (boot z +0.15) | 0.0475 vs 0.0426 (-0.0050): does not beat, noise (boot z -0.54) | 0.0442 vs 0.0243 (-0.0199): does not beat, noise (boot z -1.70) |
| logreg_lags | direction/acc | 0.5797 vs 0.5806 (-0.0009): does not beat, noise (DM z -0.19) | 0.5875 vs 0.5805 (+0.0070): beats, noise (DM z +1.11) | 0.5922 vs 0.5821 (+0.0101): beats, noise (DM z +1.07) |
| logreg_lags | direction/bal_acc | 0.5453 vs 0.5412 (+0.0041): beats, noise (boot z +0.79) | 0.5363 vs 0.5208 (+0.0155): beats (boot z +2.36) | 0.5317 vs 0.5055 (+0.0262): beats (boot z +2.37) |
| contrarian | direction/mcc | 0.1223 vs 0.0715 (+0.0508): beats, noise (boot z +1.93) | 0.1163 vs 0.0496 (+0.0667): beats (boot z +1.98) | 0.1002 vs 0.0103 (+0.0899): beats (boot z +2.52) |
| contrarian | direction/auc | 0.5386 vs 0.5266 (+0.0119): beats, noise (boot z +0.94) | 0.5369 vs 0.5408 (-0.0039): does not beat, noise (boot z -0.27) | 0.5332 vs 0.5371 (-0.0040): does not beat, noise (boot z -0.23) |
| contrarian | direction/brier | 0.2461 vs 0.2472 (+0.0011): beats, noise (DM z +1.57) | 0.2447 vs 0.2449 (+0.0001): beats, noise (DM z +0.15) | 0.2435 vs 0.2434 (-0.0001): does not beat, noise (DM z -0.06) |
| contrarian | direction/ece_pos | 0.0451 vs 0.0315 (-0.0136): does not beat, noise (boot z -1.38) | 0.0475 vs 0.0232 (-0.0243): does not beat, significantly worse (boot z -2.22) | 0.0442 vs 0.0261 (-0.0181): does not beat, noise (boot z -1.65) |
| contrarian | direction/acc | 0.5797 vs 0.5627 (+0.0170): beats (DM z +2.05) | 0.5875 vs 0.5702 (+0.0173): beats (DM z +1.96) | 0.5922 vs 0.5765 (+0.0158): beats, noise (DM z +1.63) |
| contrarian | direction/bal_acc | 0.5453 vs 0.5205 (+0.0248): beats (boot z +2.39) | 0.5363 vs 0.5105 (+0.0259): beats (boot z +2.34) | 0.5317 vs 0.5016 (+0.0302): beats (boot z +2.62) |
| class_prior | direction/mcc | 0.1223 vs 0.0000 (+0.1223): beats (boot z +4.20) | 0.1163 vs 0.0000 (+0.1163): beats (boot z +3.56) | 0.1002 vs 0.0000 (+0.1002): beats (boot z +2.87) |
| class_prior | direction/auc | 0.5386 vs 0.5000 (+0.0386): beats (boot z +2.43) | 0.5369 vs 0.5000 (+0.0369): beats (boot z +1.99) | 0.5332 vs 0.5000 (+0.0332): beats, noise (boot z +1.70) |
| class_prior | direction/brier | 0.2461 vs 0.2479 (+0.0017): beats (DM z +2.00) | 0.2447 vs 0.2461 (+0.0014): beats, noise (DM z +1.34) | 0.2435 vs 0.2444 (+0.0009): beats, noise (DM z +0.71) |
| class_prior | direction/ece_pos | 0.0451 vs 0.0233 (-0.0218): does not beat, noise (boot z -1.80) | 0.0475 vs 0.0215 (-0.0260): does not beat, significantly worse (boot z -2.19) | 0.0442 vs 0.0240 (-0.0202): does not beat, noise (boot z -1.79) |
| class_prior | direction/acc | 0.5797 vs 0.5516 (+0.0281): beats (DM z +2.67) | 0.5875 vs 0.5659 (+0.0215): beats (DM z +2.17) | 0.5922 vs 0.5785 (+0.0137): beats, noise (DM z +1.32) |
| class_prior | direction/bal_acc | 0.5453 vs 0.5000 (+0.0453): beats (boot z +3.82) | 0.5363 vs 0.5000 (+0.0363): beats (boot z +3.15) | 0.5317 vs 0.5000 (+0.0317): beats (boot z +2.64) |
| zero_delta | delta/rmse | 331.84 vs 333.19 (+1.36, +0.41%): beats, noise (DM z +1.23) | 414.49 vs 415.15 (+0.66, +0.16%): beats, noise (DM z +0.85) | 486.86 vs 487.54 (+0.68, +0.14%): beats, noise (DM z +1.12) |
| zero_delta | delta/mae | 234.60 vs 235.81 (+1.21, +0.51%): beats (DM z +2.01) | 293.93 vs 294.56 (+0.63, +0.21%): beats, noise (DM z +1.40) | 344.66 vs 345.23 (+0.57, +0.16%): beats, noise (DM z +1.49) |
| mean_delta | delta/rmse | 331.84 vs 333.20 (+1.36, +0.41%): beats, noise (DM z +1.23) | 414.49 vs 415.15 (+0.66, +0.16%): beats, noise (DM z +0.85) | 486.86 vs 487.55 (+0.68, +0.14%): beats, noise (DM z +1.12) |
| mean_delta | delta/mae | 234.60 vs 235.81 (+1.21, +0.51%): beats (DM z +2.02) | 293.93 vs 294.57 (+0.63, +0.22%): beats, noise (DM z +1.42) | 344.66 vs 345.24 (+0.58, +0.17%): beats, noise (DM z +1.51) |
| const_var | variance/crps | 169.30 vs 175.26 (+5.96, +3.40%): beats (DM z +8.12) | 211.59 vs 218.65 (+7.06, +3.23%): beats (DM z +6.83) | 247.89 vs 256.69 (+8.80, +3.43%): beats (DM z +6.03) |
| const_var | variance/nll | 7.1025 vs 7.2941 (+0.1916): beats (DM z +6.51) | 7.3149 vs 7.5138 (+0.1989): beats (DM z +4.92) | 7.4840 vs 7.6781 (+0.1941): beats (DM z +3.94) |
| const_var | variance/pit_ks | 0.0461 vs 0.0492 (+0.0031): beats, noise (boot z +0.70) | 0.0637 vs 0.0640 (+0.0003): beats, noise (boot z +0.09) | 0.0727 vs 0.0776 (+0.0048): beats, noise (boot z +1.35) |
| const_var | variance/corr_var_err2_spearman | 0.3554 vs 0.0000 (+0.3554): beats (boot z +14.63) | 0.3686 vs 0.0000 (+0.3686): beats (boot z +13.89) | 0.3592 vs 0.0000 (+0.3592): beats (boot z +12.34) |
| rv_gauss | variance/crps | 169.30 vs 170.54 (+1.24, +0.73%): beats (DM z +2.12) | 211.59 vs 213.11 (+1.52, +0.71%): beats, noise (DM z +1.92) | 247.89 vs 250.63 (+2.74, +1.09%): beats (DM z +2.91) |
| rv_gauss | variance/nll | 7.1025 vs 7.1742 (+0.0717): beats (DM z +2.41) | 7.3149 vs 7.4180 (+0.1031): beats (DM z +2.29) | 7.4840 vs 7.6045 (+0.1205): beats (DM z +2.22) |
| rv_gauss | variance/pit_ks | 0.0461 vs 0.0476 (+0.0014): beats, noise (boot z +0.33) | 0.0637 vs 0.0636 (-0.0002): does not beat, noise (boot z -0.04) | 0.0727 vs 0.0728 (+0.0001): beats, noise (boot z +0.02) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3554 vs 0.3154 (+0.0401): beats (boot z +3.96) | 0.3686 vs 0.3113 (+0.0573): beats (boot z +3.80) | 0.3592 vs 0.3071 (+0.0521): beats (boot z +2.98) |
| har | variance/crps | 169.30 vs 169.84 (+0.54, +0.32%): beats, noise (DM z +0.93) | 211.59 vs 212.16 (+0.57, +0.27%): beats, noise (DM z +0.73) | 247.89 vs 249.38 (+1.49, +0.60%): beats, noise (DM z +1.65) |
| har | variance/nll | 7.1025 vs 7.1257 (+0.0232): beats, noise (DM z +1.27) | 7.3149 vs 7.3510 (+0.0361): beats, noise (DM z +1.35) | 7.4840 vs 7.5210 (+0.0370): beats, noise (DM z +1.19) |
| har | variance/pit_ks | 0.0461 vs 0.0471 (+0.0010): beats, noise (boot z +0.28) | 0.0637 vs 0.0634 (-0.0003): does not beat, noise (boot z -0.10) | 0.0727 vs 0.0732 (+0.0005): beats, noise (boot z +0.14) |
| har | variance/corr_var_err2_spearman | 0.3554 vs 0.3293 (+0.0262): beats (boot z +2.78) | 0.3686 vs 0.3261 (+0.0425): beats (boot z +2.96) | 0.3592 vs 0.3253 (+0.0339): beats (boot z +2.01) |

## Backtest (costs included)

- n_trades: 234
- total_return: 0.2089
- sharpe_net: 18.7158
- sharpe_gross: 18.7158
- sortino: 27.5322
- max_drawdown: 0.0407
- hit_rate: 0.5342
- hit_rate_gross: 0.5342
- profit_factor: 1.6767
- avg_hold_bars: 13.1111
- exposure: 0.2066
- turnover: 512.9595
- fees_paid: 0.0000
- traded_notional: 5130976.1203
- breakeven_cost_bps: 8.1415
- gross_edge_per_trade_bps: 8.1934
- costs_paid: 0.0000
- gross_pnl: 2088.6866
- net_pnl: 2088.6866

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 160.1996, indicator 478.8438 (clip 20).
Clipped steps over the run: main 3.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 14.6423 / 6.3834 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3433.0000 / 3759.0000 / 4001.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.6155 / 4.2490 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3463.0000 / 3811.0000 / 3993.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.9537 / 3.9034 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3447.0000 / 3816.0000 / 3963.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.0513 / 3.5337 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4156.0000 / 4577.0000 / 4765.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.4439 / 18.7955 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3452.0000 / 3762.0000 / 3955.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 160.1996 / 478.8438 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3438.0000 / 3774.0000 / 3979.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 11.0007 / 27.6467 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3619.0000 / 3928.0000 / 4128.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.1330 / 39.5840 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3542.0000 / 3845.0000 / 4036.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 21.2105 / 89.3084 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3408.0000 / 3797.0000 / 3980.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.728 (corr skip/tower=-0.073), h1=0.810 (corr skip/tower=-0.160), h2=0.691 (corr skip/tower=-0.216).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7873, long_above 0.5184, short_below 0.4195, median 0.4683. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +20.89% | +18.72 | +4.07% | 234 |
| buy and hold | -7.71% | -4.40 | +17.76% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.42% .. +7.79%) | -0.38% | -0.47 | | |

The random null enters at the strategy's rate (0.0199 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 100% on net Sharpe and 100% on gross return.
