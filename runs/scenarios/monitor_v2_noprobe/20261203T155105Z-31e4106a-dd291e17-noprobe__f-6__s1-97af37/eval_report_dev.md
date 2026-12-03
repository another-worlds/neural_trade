# Evaluation report - dev split - run `20261203T155105Z-31e4106a-dd291e17-noprobe__f-6__s1-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8505 | 9569 | 10243 |
| n_eff of the scored moves (n scored // bars ahead) | 850 | 637 | 512 |
| true up-rate | 0.5153 | 0.5144 | 0.5139 |
| calls up (predicted up-rate) | 0.3639 | 0.2669 | 0.3037 |
| accuracy | 0.4869 | 0.4886 | 0.4817 |
| balanced accuracy | 0.4911 | 0.4953 | 0.4871 |
| precision (up) | 0.5031 | 0.5055 | 0.4928 |
| recall / sensitivity (up) | 0.3552 | 0.2623 | 0.2912 |
| specificity (down) | 0.6269 | 0.7282 | 0.6831 |
| F1 (up) | 0.4164 | 0.3454 | 0.3661 |
| MCC | -0.0186 | -0.0107 | -0.0279 |
| AUC | 0.4932 | 0.4932 | 0.4856 |
| AUC unmasked (every bar that moved, no deadband) | 0.5026 | 0.4939 | 0.4893 |
| Brier | 0.2505 | 0.2507 | 0.2516 |
| ECE (positive class) | 0.0392 | 0.0362 | 0.0500 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0144 | 0.0139 |
| TP / FP / TN / FN | 1557 / 1538 / 2584 / 2826 | 1291 / 1263 / 3384 / 3631 | 1533 / 1578 / 3401 / 3731 |
| Gaussian readout: calls up | 0.3782 | 0.2384 | 0.2677 |
| Gaussian readout: MCC | 0.0200 | 0.0298 | 0.0330 |
| Gaussian readout: AUC | 0.5083 | 0.4948 | 0.5119 |
| Gaussian readout: Brier | 0.2500 | 0.2502 | 0.2500 |
| Gaussian readout: ECE | 0.0168 | 0.0175 | 0.0152 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 108.27 | 131.31 | 151.61 |
| RMSE ($), raw heads | 108.58 | 132.77 | 153.06 |
| RMSE ($), zero prediction | 108.31 | 131.35 | 151.65 |
| MAE ($), served | 72.26 | 88.13 | 101.69 |
| MAE ($), raw heads | 72.95 | 90.41 | 104.30 |
| MAE ($), zero prediction | 72.26 | 88.11 | 101.70 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0007 | 0.0007 | 0.0005 |
| skill vs zero, raw heads | -0.0050 | -0.0216 | -0.0187 |
| EV, served | 0.0009 | 0.0011 | 0.0007 |
| EV, raw heads | -0.0025 | -0.0066 | -0.0026 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0472 | 0.0600 | 0.0833 |
| corr, Spearman, raw heads | 0.0226 | 0.0171 | 0.0455 |
| mean predicted ($), served | -0.28 | -0.77 | -0.33 |
| mean predicted ($), raw heads | -3.13 | -12.26 | -14.14 |
| mean realised ($) | 3.02 | 4.50 | 5.99 |
| share predicted up, raw heads | 0.3897 | 0.2384 | 0.2656 |
| share realised up | 0.5035 | 0.5076 | 0.5087 |
| shrink beta (served = beta x raw, fit on cal) | 0.0900 | 0.0626 | 0.0235 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.89 | 65.39 | 75.70 |
| CRPSS vs constant variance | 0.1173 | 0.1215 | 0.1171 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1363 | 0.1361 | 0.1352 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1323 | 0.1332 | 0.1328 |
| NLL | 5.9920 | 6.1796 | 6.3455 |
| PIT KS | 0.0822 | 0.0816 | 0.0867 |
| var / err^2 Spearman | 0.3742 | 0.3684 | 0.3585 |
| coverage of the 90% interval | 0.8966 | 0.9044 | 0.9082 |
| width of the 90% interval ($) | 313.24 | 391.37 | 454.37 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0086 | [-0.0334, 0.0492] | NOISE |
| h1 | -0.0047 | [-0.0519, 0.0432] | NOISE |
| h2 | -0.0085 | [-0.0528, 0.0395] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.090 / h1 0.063 / h2 0.023) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8080 | 0.6740 | 0.5946 |
| abs(d h1) <= abs(d h2) | 0.7212 | 0.1020 | 0.5786 |
| full chain h0 <= h1 <= h2 | 0.5713 | 0.0172 | 0.3087 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5272 | 0.6956 | 0.6566 | 0.4575 |
| expected if the two signs were independent | 0.5441 | 0.6418 | 0.6107 | 0.4396 |

- P(up) unanimity (all three horizons call the same side): 0.8894

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0186 vs 0.0076 (-0.0261): does not beat, noise (boot z -1.38) | -0.0107 vs 0.0065 (-0.0172): does not beat, noise (boot z -1.30) | -0.0279 vs 0.0105 (-0.0385): does not beat, significantly worse (boot z -2.12) |
| logreg_lags | direction/auc | 0.4932 vs 0.5037 (-0.0105): does not beat, significantly worse (boot z -2.52) | 0.4932 vs 0.5056 (-0.0124): does not beat, significantly worse (boot z -2.04) | 0.4856 vs 0.4938 (-0.0082): does not beat, noise (boot z -1.26) |
| logreg_lags | direction/brier | 0.2505 vs 0.2505 (+0.0000): beats, noise (DM z +0.09) | 0.2507 vs 0.2506 (-0.0002): does not beat, noise (DM z -0.51) | 0.2516 vs 0.2510 (-0.0006): does not beat, noise (DM z -1.05) |
| logreg_lags | direction/ece_pos | 0.0392 vs 0.0307 (-0.0085): does not beat, noise (boot z -0.68) | 0.0362 vs 0.0311 (-0.0051): does not beat, noise (boot z -0.65) | 0.0500 vs 0.0333 (-0.0166): does not beat, noise (boot z -1.28) |
| logreg_lags | direction/acc | 0.4869 vs 0.4930 (-0.0061): does not beat, noise (DM z -0.59) | 0.4886 vs 0.4933 (-0.0047): does not beat, noise (DM z -0.69) | 0.4817 vs 0.4941 (-0.0124): does not beat, noise (DM z -1.20) |
| logreg_lags | direction/bal_acc | 0.4911 vs 0.5029 (-0.0118): does not beat, noise (boot z -1.36) | 0.4953 vs 0.5025 (-0.0072): does not beat, noise (boot z -1.27) | 0.4871 vs 0.5038 (-0.0166): does not beat, significantly worse (boot z -2.08) |
| contrarian | direction/mcc | -0.0186 vs 0.0399 (-0.0585): does not beat, significantly worse (boot z -2.11) | -0.0107 vs 0.0405 (-0.0512): does not beat, noise (boot z -1.79) | -0.0279 vs 0.0286 (-0.0565): does not beat, noise (boot z -1.87) |
| contrarian | direction/auc | 0.4932 vs 0.5264 (-0.0333): does not beat, significantly worse (boot z -2.22) | 0.4932 vs 0.5237 (-0.0305): does not beat, noise (boot z -1.94) | 0.4856 vs 0.5202 (-0.0346): does not beat, noise (boot z -1.94) |
| contrarian | direction/brier | 0.2505 vs 0.2497 (-0.0008): does not beat, noise (DM z -1.16) | 0.2507 vs 0.2498 (-0.0009): does not beat, noise (DM z -1.25) | 0.2516 vs 0.2495 (-0.0021): does not beat, significantly worse (DM z -2.17) |
| contrarian | direction/ece_pos | 0.0392 vs 0.0164 (-0.0229): does not beat, noise (boot z -1.64) | 0.0362 vs 0.0164 (-0.0198): does not beat, noise (boot z -1.46) | 0.0500 vs 0.0155 (-0.0344): does not beat, significantly worse (boot z -2.17) |
| contrarian | direction/acc | 0.4869 vs 0.5185 (-0.0316): does not beat, significantly worse (DM z -2.46) | 0.4886 vs 0.5196 (-0.0310): does not beat, significantly worse (DM z -2.09) | 0.4817 vs 0.5129 (-0.0312): does not beat, significantly worse (DM z -2.06) |
| contrarian | direction/bal_acc | 0.4911 vs 0.5199 (-0.0288): does not beat, significantly worse (boot z -2.13) | 0.4953 vs 0.5202 (-0.0250): does not beat, noise (boot z -1.87) | 0.4871 vs 0.5142 (-0.0271): does not beat, noise (boot z -1.88) |
| class_prior | direction/mcc | -0.0186 vs 0.0000 (-0.0186): does not beat, noise (boot z -0.74) | -0.0107 vs 0.0000 (-0.0107): does not beat, noise (boot z -0.39) | -0.0279 vs 0.0000 (-0.0279): does not beat, noise (boot z -0.91) |
| class_prior | direction/auc | 0.4932 vs 0.5000 (-0.0068): does not beat, noise (boot z -0.50) | 0.4932 vs 0.5000 (-0.0068): does not beat, noise (boot z -0.40) | 0.4856 vs 0.5000 (-0.0144): does not beat, noise (boot z -0.75) |
| class_prior | direction/brier | 0.2505 vs 0.2500 (-0.0005): does not beat, noise (DM z -0.58) | 0.2507 vs 0.2500 (-0.0007): does not beat, noise (DM z -0.81) | 0.2516 vs 0.2500 (-0.0015): does not beat, noise (DM z -1.36) |
| class_prior | direction/ece_pos | 0.0392 vs 0.0160 (-0.0232): does not beat, noise (boot z -1.77) | 0.0362 vs 0.0148 (-0.0214): does not beat, noise (boot z -1.84) | 0.0500 vs 0.0152 (-0.0348): does not beat, significantly worse (boot z -2.30) |
| class_prior | direction/acc | 0.4869 vs 0.4847 (+0.0022): beats, noise (DM z +0.14) | 0.4886 vs 0.4856 (+0.0029): beats, noise (DM z +0.20) | 0.4817 vs 0.4861 (-0.0044): does not beat, noise (DM z -0.25) |
| class_prior | direction/bal_acc | 0.4911 vs 0.5000 (-0.0089): does not beat, noise (boot z -0.74) | 0.4953 vs 0.5000 (-0.0047): does not beat, noise (boot z -0.39) | 0.4871 vs 0.5000 (-0.0129): does not beat, noise (boot z -0.91) |
| zero_delta | delta/rmse | 108.27 vs 108.31 (+0.04, +0.04%): beats, noise (DM z +1.41) | 131.31 vs 131.35 (+0.04, +0.03%): beats, noise (DM z +0.86) | 151.61 vs 151.65 (+0.04, +0.03%): beats, noise (DM z +1.33) |
| zero_delta | delta/mae | 72.26 vs 72.26 (-0.00, -0.00%): does not beat, noise (DM z -0.09) | 88.13 vs 88.11 (-0.02, -0.02%): does not beat, noise (DM z -0.62) | 101.69 vs 101.70 (+0.01, +0.01%): beats, noise (DM z +0.32) |
| mean_delta | delta/rmse | 108.27 vs 108.29 (+0.02, +0.02%): beats, noise (DM z +0.62) | 131.31 vs 131.32 (+0.01, +0.01%): beats, noise (DM z +0.17) | 151.61 vs 151.60 (-0.01, -0.01%): does not beat, noise (DM z -0.16) |
| mean_delta | delta/mae | 72.26 vs 72.25 (-0.00, -0.00%): does not beat, noise (DM z -0.11) | 88.13 vs 88.10 (-0.03, -0.04%): does not beat, noise (DM z -0.60) | 101.69 vs 101.68 (-0.01, -0.01%): does not beat, noise (DM z -0.20) |
| const_var | variance/crps | 53.89 vs 61.06 (+7.16, +11.73%): beats (DM z +27.53) | 65.39 vs 74.42 (+9.04, +12.15%): beats (DM z +21.69) | 75.70 vs 85.74 (+10.04, +11.71%): beats (DM z +17.87) |
| const_var | variance/nll | 5.9920 vs 6.2348 (+0.2428): beats (DM z +12.78) | 6.1796 vs 6.4328 (+0.2532): beats (DM z +9.18) | 6.3455 vs 6.5739 (+0.2284): beats (DM z +5.42) |
| const_var | variance/pit_ks | 0.0822 vs 0.1607 (+0.0784): beats (boot z +18.25) | 0.0816 vs 0.1645 (+0.0829): beats (boot z +14.80) | 0.0867 vs 0.1673 (+0.0806): beats (boot z +13.75) |
| const_var | variance/corr_var_err2_spearman | 0.3742 vs 0.0000 (+0.3742): beats (boot z +16.03) | 0.3684 vs 0.0000 (+0.3684): beats (boot z +13.84) | 0.3585 vs 0.0000 (+0.3585): beats (boot z +12.77) |
| rv_gauss | variance/crps | 53.89 vs 52.98 (-0.91, -1.72%): does not beat, significantly worse (DM z -5.54) | 65.39 vs 64.51 (-0.87, -1.35%): does not beat, significantly worse (DM z -4.05) | 75.70 vs 74.36 (-1.34, -1.81%): does not beat, significantly worse (DM z -4.71) |
| rv_gauss | variance/nll | 5.9920 vs 6.0849 (+0.0929): beats, noise (DM z +1.61) | 6.1796 vs 6.2702 (+0.0906): beats, noise (DM z +1.66) | 6.3455 vs 6.4115 (+0.0660): beats, noise (DM z +1.22) |
| rv_gauss | variance/pit_ks | 0.0822 vs 0.0349 (-0.0473): does not beat, significantly worse (boot z -5.34) | 0.0816 vs 0.0347 (-0.0469): does not beat, significantly worse (boot z -4.92) | 0.0867 vs 0.0352 (-0.0515): does not beat, significantly worse (boot z -4.96) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3742 vs 0.3731 (+0.0011): beats, noise (boot z +0.16) | 0.3684 vs 0.3778 (-0.0094): does not beat, noise (boot z -1.19) | 0.3585 vs 0.3873 (-0.0288): does not beat, significantly worse (boot z -2.65) |
| har | variance/crps | 53.89 vs 52.74 (-1.16, -2.19%): does not beat, significantly worse (DM z -8.19) | 65.39 vs 64.29 (-1.09, -1.70%): does not beat, significantly worse (DM z -5.67) | 75.70 vs 74.15 (-1.55, -2.09%): does not beat, significantly worse (DM z -5.95) |
| har | variance/nll | 5.9920 vs 6.0412 (+0.0492): beats, noise (DM z +1.02) | 6.1796 vs 6.2291 (+0.0495): beats, noise (DM z +1.19) | 6.3455 vs 6.3689 (+0.0234): beats, noise (DM z +0.57) |
| har | variance/pit_ks | 0.0822 vs 0.0252 (-0.0570): does not beat, significantly worse (boot z -6.72) | 0.0816 vs 0.0232 (-0.0584): does not beat, significantly worse (boot z -7.10) | 0.0867 vs 0.0228 (-0.0639): does not beat, significantly worse (boot z -8.47) |
| har | variance/corr_var_err2_spearman | 0.3742 vs 0.3785 (-0.0043): does not beat, noise (boot z -0.81) | 0.3684 vs 0.3760 (-0.0075): does not beat, noise (boot z -0.85) | 0.3585 vs 0.3805 (-0.0220): does not beat, noise (boot z -1.68) |

## Backtest (costs included)

- n_trades: 415
- total_return: 0.0294
- sharpe_net: 4.8734
- sharpe_gross: 4.8734
- sortino: 6.9038
- max_drawdown: 0.0210
- hit_rate: 0.5157
- hit_rate_gross: 0.5157
- profit_factor: 1.1178
- avg_hold_bars: 13.9133
- exposure: 0.3888
- turnover: 841.7624
- fees_paid: 0.0000
- traded_notional: 8418146.5868
- breakeven_cost_bps: 0.6975
- gross_edge_per_trade_bps: 0.7133
- costs_paid: 0.0000
- gross_pnl: 293.5647
- net_pnl: 293.5647

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 36.5271, indicator 377.9042 (clip 20).
Clipped steps over the run: main 1.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 15.1560 / 7.2751 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3808.0000 / 4041.0000 / 4272.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3225 / 3.8331 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3799.0000 / 4092.0000 / 4230.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.9595 / 13.4165 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3835.0000 / 4059.0000 / 4237.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.2936 / 3.1022 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4583.0000 / 4914.0000 / 5110.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.3210 / 25.8742 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3823.0000 / 4065.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 36.5271 / 377.9042 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3799.0000 / 4081.0000 / 4216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 16.0159 / 83.3042 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3942.0000 / 4206.0000 / 4380.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 18.0320 / 32.8052 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3799.0000 / 3992.0000 / 4210.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 17.6682 / 24.5908 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3825.0000 / 4058.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.854 (corr skip/tower=0.351), h1=0.866 (corr skip/tower=0.114), h2=0.886 (corr skip/tower=0.199).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-30T23:24:00 .. 2026-05-11T06:54:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4704, long_above 0.5293, short_below 0.4650, median 0.4913. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.94% | +4.87 | +2.10% | 415 |
| buy and hold | +5.91% | +6.71 | +4.32% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.35% .. +4.63%) | -0.46% | -0.89 | | |

The random null enters at the strategy's rate (0.0457 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 85% of its seeds on net return, 83% on net Sharpe and 85% on gross return.
