# Evaluation report - dev split - run `20261223T115000Z-420a2c59-dirty-407c256e-b246__f-2__s13-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9650 | 10488 | 11033 |
| n_eff of the scored moves (n scored // bars ahead) | 965 | 699 | 551 |
| true up-rate | 0.4969 | 0.4983 | 0.4943 |
| calls up (predicted up-rate) | 0.4653 | 0.5311 | 0.8007 |
| accuracy | 0.5259 | 0.5229 | 0.5086 |
| balanced accuracy | 0.5257 | 0.5230 | 0.5120 |
| precision (up) | 0.5245 | 0.5199 | 0.5018 |
| recall / sensitivity (up) | 0.4911 | 0.5542 | 0.8128 |
| specificity (down) | 0.5602 | 0.4918 | 0.2111 |
| F1 (up) | 0.5073 | 0.5365 | 0.6205 |
| MCC | 0.0515 | 0.0461 | 0.0300 |
| AUC | 0.5307 | 0.5335 | 0.5235 |
| AUC unmasked (every bar that moved, no deadband) | 0.5220 | 0.5239 | 0.5217 |
| Brier | 0.2496 | 0.2496 | 0.2498 |
| ECE (positive class) | 0.0183 | 0.0177 | 0.0120 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0031 | 0.0017 | 0.0057 |
| TP / FP / TN / FN | 2355 / 2135 / 2720 / 2440 | 2896 / 2674 / 2588 / 2330 | 4433 / 4401 / 1178 / 1021 |
| Gaussian readout: calls up | 0.2239 | 0.4782 | 0.7264 |
| Gaussian readout: MCC | -0.0148 | 0.0210 | 0.0099 |
| Gaussian readout: AUC | 0.4908 | 0.5185 | 0.5012 |
| Gaussian readout: Brier | 0.2507 | 0.2499 | 0.2501 |
| Gaussian readout: ECE | 0.0234 | 0.0075 | 0.0097 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.34 | 188.28 | 213.85 |
| RMSE ($), raw heads | 155.46 | 188.34 | 214.58 |
| RMSE ($), zero prediction | 155.03 | 188.35 | 213.92 |
| MAE ($), served | 104.66 | 126.63 | 145.06 |
| MAE ($), raw heads | 104.74 | 126.68 | 145.79 |
| MAE ($), zero prediction | 104.52 | 126.71 | 145.13 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0040 | 0.0008 | 0.0007 |
| skill vs zero, raw heads | -0.0056 | 0.0001 | -0.0062 |
| EV, served | -0.0032 | 0.0008 | 0.0008 |
| EV, raw heads | -0.0044 | 0.0002 | -0.0027 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0146 | 0.0472 | 0.0371 |
| corr, Spearman, raw heads | -0.0176 | 0.0326 | 0.0122 |
| mean predicted ($), served | -4.85 | 0.07 | 1.57 |
| mean predicted ($), raw heads | -5.88 | 0.73 | 11.28 |
| mean realised ($) | -0.63 | -0.97 | -1.33 |
| share predicted up, raw heads | 0.2111 | 0.4790 | 0.7383 |
| share realised up | 0.4924 | 0.4982 | 0.4926 |
| shrink beta (served = beta x raw, fit on cal) | 0.8249 | 0.0980 | 0.1394 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 77.30 | 94.73 | 107.68 |
| CRPSS vs constant variance | 0.1068 | 0.1004 | 0.1098 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1220 | 0.1240 | 0.1261 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1173 | 0.1193 | 0.1219 |
| NLL | 6.3282 | 6.5510 | 6.6660 |
| PIT KS | 0.0809 | 0.0941 | 0.0758 |
| var / err^2 Spearman | 0.3623 | 0.3583 | 0.3307 |
| coverage of the 90% interval | 0.8824 | 0.8879 | 0.8902 |
| width of the 90% interval ($) | 436.56 | 538.74 | 620.31 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0182 | [-0.0180, 0.0548] | NOISE |
| h1 | 0.0246 | [-0.0237, 0.0746] | NOISE |
| h2 | 0.0145 | [-0.0320, 0.0581] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.825 / h1 0.098 / h2 0.139) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6929 | 0.1446 | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.6763 | 0.7690 | 0.5847 |
| full chain h0 <= h1 <= h2 | 0.4411 | 0.1217 | 0.3207 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6363 | 0.6511 | 0.8106 | 0.3673 |
| expected if the two signs were independent | 0.5263 | 0.4998 | 0.6500 | 0.1917 |

- P(up) unanimity (all three horizons call the same side): 0.5002

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0515 vs 0.0467 (+0.0048): beats, noise (boot z +0.41) | 0.0461 vs 0.0461 (-0.0001): does not beat, noise (boot z -0.00) | 0.0300 vs 0.0272 (+0.0028): beats, noise (boot z +0.15) |
| logreg_lags | direction/auc | 0.5307 vs 0.5315 (-0.0009): does not beat, noise (boot z -0.23) | 0.5335 vs 0.5341 (-0.0006): does not beat, noise (boot z -0.07) | 0.5235 vs 0.5251 (-0.0016): does not beat, noise (boot z -0.18) |
| logreg_lags | direction/brier | 0.2496 vs 0.2496 (-0.0000): does not beat, noise (DM z -0.16) | 0.2496 vs 0.2495 (-0.0001): does not beat, noise (DM z -0.83) | 0.2498 vs 0.2497 (-0.0001): does not beat, noise (DM z -0.47) |
| logreg_lags | direction/ece_pos | 0.0183 vs 0.0140 (-0.0043): does not beat, noise (boot z -0.78) | 0.0177 vs 0.0122 (-0.0055): does not beat, noise (boot z -0.63) | 0.0120 vs 0.0094 (-0.0026): does not beat, noise (boot z -0.57) |
| logreg_lags | direction/acc | 0.5259 vs 0.5219 (+0.0040): beats, noise (DM z +0.54) | 0.5229 vs 0.5207 (+0.0022): beats, noise (DM z +0.20) | 0.5086 vs 0.5110 (-0.0024): does not beat, noise (DM z -0.26) |
| logreg_lags | direction/bal_acc | 0.5257 vs 0.5226 (+0.0031): beats, noise (boot z +0.53) | 0.5230 vs 0.5213 (+0.0016): beats, noise (boot z +0.15) | 0.5120 vs 0.5129 (-0.0009): does not beat, noise (boot z -0.11) |
| contrarian | direction/mcc | 0.0515 vs 0.0446 (+0.0069): beats, noise (boot z +0.36) | 0.0461 vs 0.0372 (+0.0089): beats, noise (boot z +0.28) | 0.0300 vs 0.0404 (-0.0104): does not beat, noise (boot z -0.32) |
| contrarian | direction/auc | 0.5307 vs 0.5376 (-0.0069): does not beat, noise (boot z -0.73) | 0.5335 vs 0.5396 (-0.0061): does not beat, noise (boot z -0.36) | 0.5235 vs 0.5300 (-0.0065): does not beat, noise (boot z -0.32) |
| contrarian | direction/brier | 0.2496 vs 0.2496 (-0.0000): does not beat, noise (DM z -0.18) | 0.2496 vs 0.2497 (+0.0001): beats, noise (DM z +0.43) | 0.2498 vs 0.2499 (+0.0001): beats, noise (DM z +0.32) |
| contrarian | direction/ece_pos | 0.0183 vs 0.0143 (-0.0040): does not beat, noise (boot z -0.50) | 0.0177 vs 0.0069 (-0.0108): does not beat, noise (boot z -1.02) | 0.0120 vs 0.0097 (-0.0023): does not beat, noise (boot z -0.39) |
| contrarian | direction/acc | 0.5259 vs 0.5202 (+0.0057): beats, noise (DM z +0.52) | 0.5229 vs 0.5100 (+0.0129): beats, noise (DM z +0.73) | 0.5086 vs 0.5017 (+0.0069): beats, noise (DM z +0.59) |
| contrarian | direction/bal_acc | 0.5257 vs 0.5212 (+0.0045): beats, noise (boot z +0.48) | 0.5230 vs 0.5114 (+0.0116): beats, noise (boot z +0.86) | 0.5120 vs 0.5070 (+0.0050): beats, noise (boot z +0.43) |
| class_prior | direction/mcc | 0.0515 vs 0.0000 (+0.0515): beats (boot z +2.34) | 0.0461 vs 0.0000 (+0.0461): beats, noise (boot z +1.80) | 0.0300 vs 0.0000 (+0.0300): beats, noise (boot z +1.04) |
| class_prior | direction/auc | 0.5307 vs 0.5000 (+0.0307): beats (boot z +2.18) | 0.5335 vs 0.5000 (+0.0335): beats (boot z +2.10) | 0.5235 vs 0.5000 (+0.0235): beats, noise (boot z +1.30) |
| class_prior | direction/brier | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +1.69) | 0.2496 vs 0.2500 (+0.0004): beats (DM z +2.08) | 0.2498 vs 0.2501 (+0.0002): beats, noise (DM z +0.76) |
| class_prior | direction/ece_pos | 0.0183 vs 0.0054 (-0.0129): does not beat, noise (boot z -1.24) | 0.0177 vs 0.0070 (-0.0107): does not beat, noise (boot z -0.94) | 0.0120 vs 0.0097 (-0.0023): does not beat, noise (boot z -0.40) |
| class_prior | direction/acc | 0.5259 vs 0.4969 (+0.0290): beats, noise (DM z +1.69) | 0.5229 vs 0.4983 (+0.0246): beats, noise (DM z +1.33) | 0.5086 vs 0.4943 (+0.0142): beats, noise (DM z +1.18) |
| class_prior | direction/bal_acc | 0.5257 vs 0.5000 (+0.0257): beats (boot z +2.34) | 0.5230 vs 0.5000 (+0.0230): beats, noise (boot z +1.80) | 0.5120 vs 0.5000 (+0.0120): beats, noise (boot z +1.04) |
| zero_delta | delta/rmse | 155.34 vs 155.03 (-0.31, -0.20%): does not beat, noise (DM z -1.18) | 188.28 vs 188.35 (+0.07, +0.04%): beats, noise (DM z +1.40) | 213.85 vs 213.92 (+0.08, +0.04%): beats, noise (DM z +0.62) |
| zero_delta | delta/mae | 104.66 vs 104.52 (-0.14, -0.13%): does not beat, noise (DM z -0.88) | 126.63 vs 126.71 (+0.07, +0.06%): beats (DM z +2.05) | 145.06 vs 145.13 (+0.07, +0.05%): beats, noise (DM z +0.87) |
| mean_delta | delta/rmse | 155.34 vs 155.03 (-0.31, -0.20%): does not beat, noise (DM z -1.20) | 188.28 vs 188.35 (+0.07, +0.04%): beats, noise (DM z +1.33) | 213.85 vs 213.92 (+0.07, +0.03%): beats, noise (DM z +0.56) |
| mean_delta | delta/mae | 104.66 vs 104.52 (-0.14, -0.13%): does not beat, noise (DM z -0.91) | 126.63 vs 126.71 (+0.08, +0.06%): beats, noise (DM z +1.94) | 145.06 vs 145.12 (+0.07, +0.05%): beats, noise (DM z +0.70) |
| const_var | variance/crps | 77.30 vs 86.55 (+9.25, +10.68%): beats (DM z +23.21) | 94.73 vs 105.31 (+10.58, +10.04%): beats (DM z +20.55) | 107.68 vs 120.96 (+13.28, +10.98%): beats (DM z +15.93) |
| const_var | variance/nll | 6.3282 vs 6.5833 (+0.2551): beats (DM z +21.21) | 6.5510 vs 6.7792 (+0.2282): beats (DM z +17.21) | 6.6660 vs 6.9155 (+0.2495): beats (DM z +10.82) |
| const_var | variance/pit_ks | 0.0809 vs 0.1526 (+0.0717): beats (boot z +9.06) | 0.0941 vs 0.1572 (+0.0631): beats (boot z +12.71) | 0.0758 vs 0.1583 (+0.0825): beats (boot z +11.04) |
| const_var | variance/corr_var_err2_spearman | 0.3623 vs 0.0000 (+0.3623): beats (boot z +17.37) | 0.3583 vs 0.0000 (+0.3583): beats (boot z +16.09) | 0.3307 vs 0.0000 (+0.3307): beats (boot z +13.54) |
| rv_gauss | variance/crps | 77.30 vs 76.39 (-0.91, -1.19%): does not beat, significantly worse (DM z -3.78) | 94.73 vs 92.74 (-1.99, -2.15%): does not beat, significantly worse (DM z -5.35) | 107.68 vs 106.22 (-1.46, -1.38%): does not beat, significantly worse (DM z -3.66) |
| rv_gauss | variance/nll | 6.3282 vs 6.3768 (+0.0486): beats, noise (DM z +1.56) | 6.5510 vs 6.5670 (+0.0160): beats, noise (DM z +0.42) | 6.6660 vs 6.6929 (+0.0269): beats, noise (DM z +0.87) |
| rv_gauss | variance/pit_ks | 0.0809 vs 0.0301 (-0.0508): does not beat, significantly worse (boot z -4.53) | 0.0941 vs 0.0306 (-0.0635): does not beat, significantly worse (boot z -6.62) | 0.0758 vs 0.0265 (-0.0492): does not beat, significantly worse (boot z -4.93) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3623 vs 0.3432 (+0.0191): beats (boot z +2.70) | 0.3583 vs 0.3369 (+0.0214): beats (boot z +2.83) | 0.3307 vs 0.3378 (-0.0071): does not beat, noise (boot z -0.77) |
| har | variance/crps | 77.30 vs 75.99 (-1.31, -1.73%): does not beat, significantly worse (DM z -6.11) | 94.73 vs 92.25 (-2.49, -2.70%): does not beat, significantly worse (DM z -7.65) | 107.68 vs 105.70 (-1.98, -1.87%): does not beat, significantly worse (DM z -5.49) |
| har | variance/nll | 6.3282 vs 6.3196 (-0.0086): does not beat, noise (DM z -0.49) | 6.5510 vs 6.5025 (-0.0485): does not beat, significantly worse (DM z -2.32) | 6.6660 vs 6.6294 (-0.0366): does not beat, significantly worse (DM z -2.28) |
| har | variance/pit_ks | 0.0809 vs 0.0199 (-0.0610): does not beat, significantly worse (boot z -5.76) | 0.0941 vs 0.0162 (-0.0779): does not beat, significantly worse (boot z -10.75) | 0.0758 vs 0.0164 (-0.0594): does not beat, significantly worse (boot z -10.00) |
| har | variance/corr_var_err2_spearman | 0.3623 vs 0.3611 (+0.0011): beats, noise (boot z +0.16) | 0.3583 vs 0.3549 (+0.0034): beats, noise (boot z +0.49) | 0.3307 vs 0.3553 (-0.0246): does not beat, significantly worse (boot z -2.71) |

## Backtest (costs included)

- n_trades: 241
- total_return: 0.0139
- sharpe_net: 2.2496
- sharpe_gross: 2.2496
- sortino: 3.1370
- max_drawdown: 0.0264
- hit_rate: 0.5643
- hit_rate_gross: 0.5643
- profit_factor: 1.0669
- avg_hold_bars: 11.6473
- exposure: 0.1890
- turnover: 484.9722
- fees_paid: 0.0000
- traded_notional: 4849941.6062
- breakeven_cost_bps: 0.5731
- gross_edge_per_trade_bps: 0.6003
- costs_paid: 0.0000
- gross_pnl: 138.9637
- net_pnl: 138.9637

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 78.1488, indicator 111.5156 (clip 20).
Clipped steps over the run: main 3.0000, indicator 5.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 14.8240 / 9.6046 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3834.0000 / 4058.0000 / 4199.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.7713 / 13.7944 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3836.0000 / 4034.0000 / 4142.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.8276 / 0.8142 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3830.0000 / 4010.0000 / 4135.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 3.8982 / 8.8192 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4590.0000 / 4799.0000 / 4991.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 5.4695 / 19.6780 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3836.0000 / 3991.0000 / 4176.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 8.8100 / 25.0271 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3792.0000 / 4020.0000 / 4149.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 78.1488 / 111.5156 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3885.0000 / 4170.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.7911 / 53.4760 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3875.0000 / 4037.0000 / 4152.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.976 (corr skip/tower=0.008), h1=0.792 (corr skip/tower=0.219), h2=0.676 (corr skip/tower=0.168).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-02-09T01:06:00 .. 2025-02-19T08:36:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8656, long_above 0.5163, short_below 0.4900, median 0.5028. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.39% | +2.25 | +2.64% | 241 |
| buy and hold | -0.88% | -0.68 | +5.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.38% .. +4.41%) | +0.28% | +0.63 | | |

The random null enters at the strategy's rate (0.0200 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 68% of its seeds on net return, 62% on net Sharpe and 68% on gross return.
