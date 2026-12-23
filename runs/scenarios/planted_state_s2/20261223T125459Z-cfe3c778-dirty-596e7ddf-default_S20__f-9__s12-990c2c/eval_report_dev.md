# Evaluation report - dev split - run `20261223T125459Z-cfe3c778-dirty-596e7ddf-default_S20__f-9__s12-990c2c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11572 | 12049 | 12456 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 803 | 622 |
| true up-rate | 0.4884 | 0.4840 | 0.4780 |
| calls up (predicted up-rate) | 0.5497 | 0.6110 | 0.4818 |
| accuracy | 0.5080 | 0.4778 | 0.4957 |
| balanced accuracy | 0.5092 | 0.4813 | 0.4949 |
| precision (up) | 0.4968 | 0.4688 | 0.4728 |
| recall / sensitivity (up) | 0.5591 | 0.5917 | 0.4765 |
| specificity (down) | 0.4593 | 0.3709 | 0.5134 |
| F1 (up) | 0.5261 | 0.5231 | 0.4746 |
| MCC | 0.0185 | -0.0383 | -0.0101 |
| AUC | 0.5132 | 0.4930 | 0.4981 |
| AUC unmasked (every bar that moved, no deadband) | 0.5119 | 0.4949 | 0.5005 |
| Brier | 0.2499 | 0.2501 | 0.2500 |
| ECE (positive class) | 0.0134 | 0.0315 | 0.0215 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0116 | 0.0160 | 0.0220 |
| TP / FP / TN / FN | 3160 / 3201 / 2719 / 2492 | 3451 / 3911 / 2306 / 2381 | 2837 / 3164 / 3338 / 3117 |
| Gaussian readout: calls up | 0.4033 | 0.4529 | 0.4479 |
| Gaussian readout: MCC | 0.0273 | -0.0001 | -0.0054 |
| Gaussian readout: AUC | 0.5211 | 0.5063 | 0.5002 |
| Gaussian readout: Brier | 0.2496 | 0.2503 | 0.2513 |
| Gaussian readout: ECE | 0.0135 | 0.0275 | 0.0378 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 349.35 | 443.23 | 522.81 |
| RMSE ($), raw heads | 351.10 | 445.10 | 526.87 |
| RMSE ($), zero prediction | 349.43 | 442.51 | 520.14 |
| MAE ($), served | 230.27 | 286.12 | 338.45 |
| MAE ($), raw heads | 232.25 | 287.93 | 342.28 |
| MAE ($), zero prediction | 230.47 | 285.68 | 336.50 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0005 | -0.0033 | -0.0103 |
| skill vs zero, raw heads | -0.0096 | -0.0117 | -0.0260 |
| EV, served | 0.0003 | -0.0035 | -0.0106 |
| EV, raw heads | -0.0096 | -0.0120 | -0.0264 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0391 | 0.0046 | -0.0087 |
| corr, Spearman, raw heads | 0.0363 | 0.0126 | -0.0016 |
| mean predicted ($), served | -4.18 | -4.31 | -6.25 |
| mean predicted ($), raw heads | -8.14 | -7.72 | -10.17 |
| mean realised ($) | -4.56 | -6.86 | -9.24 |
| share predicted up, raw heads | 0.4051 | 0.4577 | 0.4536 |
| share realised up | 0.4880 | 0.4857 | 0.4793 |
| shrink beta (served = beta x raw, fit on cal) | 0.5132 | 0.5585 | 0.6151 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 172.58 | 216.18 | 256.51 |
| CRPSS vs constant variance | 0.0136 | 0.0137 | 0.0049 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0224 | 0.0180 | 0.0156 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0163 | 0.0116 | 0.0087 |
| NLL | 7.1892 | 7.4556 | 7.6681 |
| PIT KS | 0.0517 | 0.0492 | 0.0511 |
| var / err^2 Spearman | 0.2640 | 0.2444 | 0.2022 |
| coverage of the 90% interval | 0.9131 | 0.9150 | 0.9118 |
| width of the 90% interval ($) | 1116.76 | 1448.12 | 1716.20 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0099 | [-0.0172, 0.0399] | NOISE |
| h1 | 0.0236 | [-0.0114, 0.0609] | NOISE |
| h2 | 0.0056 | [-0.0310, 0.0409] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.513 / h1 0.558 / h2 0.615) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5357 | 0.5861 | 0.5964 |
| abs(d h1) <= abs(d h2) | 0.6974 | 0.7330 | 0.5845 |
| full chain h0 <= h1 <= h2 | 0.3379 | 0.3955 | 0.3210 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6253 | 0.6278 | 0.6934 | 0.4317 |
| expected if the two signs were independent | 0.4913 | 0.4900 | 0.5020 | 0.2844 |

- P(up) unanimity (all three horizons call the same side): 0.7698

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0185 vs -0.0108 (+0.0292): beats (boot z +2.59) | -0.0383 vs -0.0321 (-0.0062): does not beat, noise (boot z -0.63) | -0.0101 vs -0.0315 (+0.0214): beats, noise (boot z +1.38) |
| logreg_lags | direction/auc | 0.5132 vs 0.5019 (+0.0113): beats (boot z +2.31) | 0.4930 vs 0.4911 (+0.0019): beats, noise (boot z +0.62) | 0.4981 vs 0.4882 (+0.0098): beats, noise (boot z +1.46) |
| logreg_lags | direction/brier | 0.2499 vs 0.2510 (+0.0011): beats (DM z +2.43) | 0.2501 vs 0.2516 (+0.0016): beats, noise (DM z +1.92) | 0.2500 vs 0.2518 (+0.0019): beats (DM z +2.25) |
| logreg_lags | direction/ece_pos | 0.0134 vs 0.0322 (+0.0189): beats, noise (boot z +1.81) | 0.0315 vs 0.0477 (+0.0161): beats (boot z +2.15) | 0.0215 vs 0.0471 (+0.0256): beats (boot z +2.11) |
| logreg_lags | direction/acc | 0.5080 vs 0.4940 (+0.0140): beats (DM z +2.48) | 0.4778 vs 0.4839 (-0.0061): does not beat, noise (DM z -1.05) | 0.4957 vs 0.4835 (+0.0122): beats, noise (DM z +1.56) |
| logreg_lags | direction/bal_acc | 0.5092 vs 0.4946 (+0.0146): beats (boot z +2.58) | 0.4813 vs 0.4840 (-0.0026): does not beat, noise (boot z -0.54) | 0.4949 vs 0.4842 (+0.0107): beats, noise (boot z +1.38) |
| contrarian | direction/mcc | 0.0185 vs -0.0080 (+0.0265): beats, noise (boot z +1.16) | -0.0383 vs -0.0016 (-0.0367): does not beat, noise (boot z -1.44) | -0.0101 vs -0.0451 (+0.0350): beats, noise (boot z +1.52) |
| contrarian | direction/auc | 0.5132 vs 0.5128 (+0.0004): beats, noise (boot z +0.03) | 0.4930 vs 0.4992 (-0.0062): does not beat, noise (boot z -0.41) | 0.4981 vs 0.4842 (+0.0138): beats, noise (boot z +1.07) |
| contrarian | direction/brier | 0.2499 vs 0.2500 (+0.0001): beats, noise (DM z +0.30) | 0.2501 vs 0.2503 (+0.0003): beats, noise (DM z +0.79) | 0.2500 vs 0.2510 (+0.0010): beats (DM z +2.38) |
| contrarian | direction/ece_pos | 0.0134 vs 0.0134 (+0.0000): beats, noise (boot z +0.01) | 0.0315 vs 0.0164 (-0.0151): does not beat, noise (boot z -1.46) | 0.0215 vs 0.0401 (+0.0186): beats, noise (boot z +1.78) |
| contrarian | direction/acc | 0.5080 vs 0.4882 (+0.0199): beats, noise (DM z +1.37) | 0.4778 vs 0.4985 (-0.0207): does not beat, noise (DM z -1.64) | 0.4957 vs 0.4742 (+0.0215): beats, noise (DM z +1.85) |
| contrarian | direction/bal_acc | 0.5092 vs 0.4997 (+0.0095): beats, noise (boot z +0.96) | 0.4813 vs 0.4992 (-0.0179): does not beat, noise (boot z -1.43) | 0.4949 vs 0.4777 (+0.0172): beats, noise (boot z +1.51) |
| class_prior | direction/mcc | 0.0185 vs 0.0000 (+0.0185): beats, noise (boot z +0.93) | -0.0383 vs 0.0000 (-0.0383): does not beat, noise (boot z -1.55) | -0.0101 vs 0.0000 (-0.0101): does not beat, noise (boot z -0.40) |
| class_prior | direction/auc | 0.5132 vs 0.5000 (+0.0132): beats, noise (boot z +1.07) | 0.4930 vs 0.5000 (-0.0070): does not beat, noise (boot z -0.47) | 0.4981 vs 0.5000 (-0.0019): does not beat, noise (boot z -0.12) |
| class_prior | direction/brier | 0.2499 vs 0.2500 (+0.0001): beats, noise (DM z +0.29) | 0.2501 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.18) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.33) |
| class_prior | direction/ece_pos | 0.0134 vs 0.0132 (-0.0002): does not beat, noise (boot z -0.04) | 0.0315 vs 0.0162 (-0.0153): does not beat, noise (boot z -1.27) | 0.0215 vs 0.0238 (+0.0023): beats, noise (boot z +0.32) |
| class_prior | direction/acc | 0.5080 vs 0.4884 (+0.0196): beats, noise (DM z +1.35) | 0.4778 vs 0.4840 (-0.0062): does not beat, noise (DM z -0.38) | 0.4957 vs 0.4780 (+0.0177): beats, noise (DM z +0.84) |
| class_prior | direction/bal_acc | 0.5092 vs 0.5000 (+0.0092): beats, noise (boot z +0.93) | 0.4813 vs 0.5000 (-0.0187): does not beat, noise (boot z -1.55) | 0.4949 vs 0.5000 (-0.0051): does not beat, noise (boot z -0.40) |
| zero_delta | delta/rmse | 349.35 vs 349.43 (+0.08, +0.02%): beats, noise (DM z +0.13) | 443.23 vs 442.51 (-0.72, -0.16%): does not beat, noise (DM z -0.71) | 522.81 vs 520.14 (-2.68, -0.51%): does not beat, noise (DM z -1.40) |
| zero_delta | delta/mae | 230.27 vs 230.47 (+0.20, +0.09%): beats, noise (DM z +0.46) | 286.12 vs 285.68 (-0.44, -0.15%): does not beat, noise (DM z -0.76) | 338.45 vs 336.50 (-1.96, -0.58%): does not beat, noise (DM z -1.82) |
| mean_delta | delta/rmse | 349.35 vs 349.43 (+0.08, +0.02%): beats, noise (DM z +0.13) | 443.23 vs 442.51 (-0.72, -0.16%): does not beat, noise (DM z -0.71) | 522.81 vs 520.13 (-2.68, -0.52%): does not beat, noise (DM z -1.40) |
| mean_delta | delta/mae | 230.27 vs 230.47 (+0.20, +0.09%): beats, noise (DM z +0.46) | 286.12 vs 285.68 (-0.44, -0.16%): does not beat, noise (DM z -0.77) | 338.45 vs 336.49 (-1.96, -0.58%): does not beat, noise (DM z -1.83) |
| const_var | variance/crps | 172.58 vs 174.96 (+2.38, +1.36%): beats (DM z +3.91) | 216.18 vs 219.18 (+3.00, +1.37%): beats (DM z +4.06) | 256.51 vs 257.78 (+1.27, +0.49%): beats, noise (DM z +1.23) |
| const_var | variance/nll | 7.1892 vs 7.3849 (+0.1957): beats (DM z +4.85) | 7.4556 vs 7.6345 (+0.1789): beats (DM z +3.68) | 7.6681 vs 7.8088 (+0.1407): beats (DM z +3.59) |
| const_var | variance/pit_ks | 0.0517 vs 0.0366 (-0.0151): does not beat, significantly worse (boot z -3.80) | 0.0492 vs 0.0517 (+0.0025): beats, noise (boot z +0.64) | 0.0511 vs 0.0491 (-0.0019): does not beat, noise (boot z -0.40) |
| const_var | variance/corr_var_err2_spearman | 0.2640 vs 0.0000 (+0.2640): beats (boot z +9.99) | 0.2444 vs 0.0000 (+0.2444): beats (boot z +8.57) | 0.2022 vs 0.0000 (+0.2022): beats (boot z +6.13) |
| rv_gauss | variance/crps | 172.58 vs 172.10 (-0.47, -0.28%): does not beat, noise (DM z -0.93) | 216.18 vs 216.65 (+0.47, +0.22%): beats, noise (DM z +0.69) | 256.51 vs 255.52 (-0.98, -0.38%): does not beat, noise (DM z -0.91) |
| rv_gauss | variance/nll | 7.1892 vs 7.2530 (+0.0638): beats (DM z +2.55) | 7.4556 vs 7.5450 (+0.0894): beats (DM z +3.12) | 7.6681 vs 7.7629 (+0.0949): beats (DM z +2.32) |
| rv_gauss | variance/pit_ks | 0.0517 vs 0.0301 (-0.0216): does not beat, significantly worse (boot z -3.18) | 0.0492 vs 0.0365 (-0.0127): does not beat, significantly worse (boot z -2.21) | 0.0511 vs 0.0386 (-0.0125): does not beat, noise (boot z -1.67) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2640 vs 0.2631 (+0.0009): beats, noise (boot z +0.09) | 0.2444 vs 0.2345 (+0.0098): beats, noise (boot z +0.83) | 0.2022 vs 0.2197 (-0.0175): does not beat, noise (boot z -1.18) |
| har | variance/crps | 172.58 vs 171.03 (-1.54, -0.90%): does not beat, significantly worse (DM z -3.05) | 216.18 vs 215.23 (-0.95, -0.44%): does not beat, noise (DM z -1.37) | 256.51 vs 253.75 (-2.75, -1.08%): does not beat, significantly worse (DM z -2.44) |
| har | variance/nll | 7.1892 vs 7.1888 (-0.0004): does not beat, noise (DM z -0.02) | 7.4556 vs 7.4561 (+0.0005): beats, noise (DM z +0.02) | 7.6681 vs 7.6453 (-0.0228): does not beat, noise (DM z -0.71) |
| har | variance/pit_ks | 0.0517 vs 0.0252 (-0.0265): does not beat, significantly worse (boot z -5.83) | 0.0492 vs 0.0408 (-0.0084): does not beat, significantly worse (boot z -2.48) | 0.0511 vs 0.0437 (-0.0074): does not beat, noise (boot z -1.52) |
| har | variance/corr_var_err2_spearman | 0.2640 vs 0.2906 (-0.0266): does not beat, significantly worse (boot z -2.57) | 0.2444 vs 0.2634 (-0.0191): does not beat, noise (boot z -1.67) | 0.2022 vs 0.2446 (-0.0424): does not beat, significantly worse (boot z -2.65) |

## Backtest (costs included)

- n_trades: 379
- total_return: 0.0159
- sharpe_net: 1.5725
- sharpe_gross: 1.5725
- sortino: 2.2129
- max_drawdown: 0.0916
- hit_rate: 0.5119
- hit_rate_gross: 0.5119
- profit_factor: 1.0318
- avg_hold_bars: 12.5409
- exposure: 0.3200
- turnover: 749.6872
- fees_paid: 0.0000
- traded_notional: 7496467.0406
- breakeven_cost_bps: 0.4250
- gross_edge_per_trade_bps: 0.4893
- costs_paid: 0.0000
- gross_pnl: 159.2877
- net_pnl: 159.2877

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 120.4998, indicator 214.5295 (clip 20).
Clipped steps over the run: main 10.0000, indicator 21.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 80.6085 / 29.2759 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3395.0000 / 3650.0000 / 3859.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.6702 / 1.4742 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3366.0000 / 3644.0000 / 3892.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.4244 / 7.9848 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3342.0000 / 3653.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 66.4374 / 52.4651 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 4100.0000 / 4407.0000 / 4611.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.3876 / 16.6783 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3320.0000 / 3623.0000 / 3847.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 120.4998 / 214.5295 | 5.0000 / 5.0000 | 11.6% / 11.6% | 0.0000 | 3320.0000 / 3626.0000 / 3832.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 27.3323 / 123.0295 | 2.0000 / 8.0000 | 4.7% / 18.6% | 0.0000 | 3459.0000 / 3795.0000 / 4003.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 20.0674 / 31.0292 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3373.0000 / 3621.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.841 (corr skip/tower=0.015), h1=0.967 (corr skip/tower=0.076), h2=0.870 (corr skip/tower=0.094).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8598, long_above 0.5143, short_below 0.4850, median 0.4993. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.59% | +1.57 | +9.16% | 379 |
| buy and hold | -5.47% | -2.99 | +13.53% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.85% .. +9.30%) | -0.82% | -0.87 | | |

The random null enters at the strategy's rate (0.0375 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 67% of its seeds on net return, 67% on net Sharpe and 67% on gross return.
