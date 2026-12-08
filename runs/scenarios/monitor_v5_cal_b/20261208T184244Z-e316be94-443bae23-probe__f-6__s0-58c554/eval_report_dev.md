# Evaluation report - dev split - run `20261208T184244Z-e316be94-443bae23-probe__f-6__s0-58c554`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8505 | 9569 | 10243 |
| n_eff of the scored moves (n scored // bars ahead) | 850 | 637 | 512 |
| true up-rate | 0.5153 | 0.5144 | 0.5139 |
| calls up (predicted up-rate) | 0.3088 | 0.2671 | 0.2121 |
| accuracy | 0.4856 | 0.4842 | 0.4848 |
| balanced accuracy | 0.4915 | 0.4909 | 0.4928 |
| precision (up) | 0.5015 | 0.4973 | 0.4970 |
| recall / sensitivity (up) | 0.3005 | 0.2582 | 0.2052 |
| specificity (down) | 0.6824 | 0.7235 | 0.7805 |
| F1 (up) | 0.3758 | 0.3399 | 0.2904 |
| MCC | -0.0185 | -0.0207 | -0.0175 |
| AUC | 0.4932 | 0.4960 | 0.4835 |
| AUC unmasked (every bar that moved, no deadband) | 0.5057 | 0.4985 | 0.4872 |
| Brier | 0.2509 | 0.2510 | 0.2516 |
| ECE (positive class) | 0.0407 | 0.0432 | 0.0431 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0144 | 0.0139 |
| TP / FP / TN / FN | 1317 / 1309 / 2813 / 3066 | 1271 / 1285 / 3362 / 3651 | 1080 / 1093 / 3886 / 4184 |
| Gaussian readout: calls up | 0.4474 | 0.5390 | 0.3889 |
| Gaussian readout: MCC | -0.0051 | 0.0155 | 0.0267 |
| Gaussian readout: AUC | 0.4876 | 0.5066 | 0.5055 |
| Gaussian readout: Brier | 0.2502 | 0.2500 | 0.2501 |
| Gaussian readout: ECE | 0.0157 | 0.0130 | 0.0155 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 108.30 | 131.28 | 151.62 |
| RMSE ($), raw heads | 109.00 | 132.20 | 154.30 |
| RMSE ($), zero prediction | 108.31 | 131.35 | 151.65 |
| MAE ($), served | 72.27 | 88.12 | 101.72 |
| MAE ($), raw heads | 73.21 | 89.37 | 104.82 |
| MAE ($), zero prediction | 72.26 | 88.11 | 101.70 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0002 | 0.0011 | 0.0005 |
| skill vs zero, raw heads | -0.0127 | -0.0129 | -0.0352 |
| EV, served | 0.0002 | 0.0008 | 0.0007 |
| EV, raw heads | -0.0126 | -0.0140 | -0.0314 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0156 | 0.0287 | 0.0284 |
| corr, Spearman, raw heads | -0.0067 | 0.0136 | 0.0164 |
| mean predicted ($), served | -0.03 | 0.55 | -0.45 |
| mean predicted ($), raw heads | -0.28 | 3.29 | -5.17 |
| mean realised ($) | 3.02 | 4.50 | 5.99 |
| share predicted up, raw heads | 0.4379 | 0.5372 | 0.3695 |
| share realised up | 0.5035 | 0.5076 | 0.5087 |
| shrink beta (served = beta x raw, fit on cal) | 0.1148 | 0.1682 | 0.0864 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.93 | 65.97 | 77.26 |
| CRPSS vs constant variance | 0.1167 | 0.1136 | 0.0989 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1363 | 0.1361 | 0.1352 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1323 | 0.1332 | 0.1328 |
| NLL | 5.9918 | 6.2002 | 6.3774 |
| PIT KS | 0.0848 | 0.0921 | 0.1135 |
| var / err^2 Spearman | 0.3661 | 0.3639 | 0.3761 |
| coverage of the 90% interval | 0.8967 | 0.9053 | 0.9071 |
| width of the 90% interval ($) | 313.28 | 391.55 | 454.37 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0099 | [-0.0316, 0.0588] | NOISE |
| h1 | 0.0067 | [-0.0447, 0.0531] | NOISE |
| h2 | -0.0190 | [-0.0651, 0.0299] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.115 / h1 0.168 / h2 0.086) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6744 | 0.8074 | 0.5946 |
| abs(d h1) <= abs(d h2) | 0.7679 | 0.4325 | 0.5786 |
| full chain h0 <= h1 <= h2 | 0.4769 | 0.2724 | 0.3087 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5826 | 0.5391 | 0.7005 | 0.4440 |
| expected if the two signs were independent | 0.5312 | 0.4797 | 0.5829 | 0.3683 |

- P(up) unanimity (all three horizons call the same side): 0.9158

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0185 vs 0.0076 (-0.0260): does not beat, noise (boot z -1.62) | -0.0207 vs 0.0065 (-0.0271): does not beat, noise (boot z -1.96) | -0.0175 vs 0.0105 (-0.0281): does not beat, significantly worse (boot z -2.32) |
| logreg_lags | direction/auc | 0.4932 vs 0.5037 (-0.0105): does not beat, significantly worse (boot z -2.57) | 0.4960 vs 0.5056 (-0.0096): does not beat, significantly worse (boot z -2.33) | 0.4835 vs 0.4938 (-0.0103): does not beat, noise (boot z -1.77) |
| logreg_lags | direction/brier | 0.2509 vs 0.2505 (-0.0004): does not beat, noise (DM z -1.14) | 0.2510 vs 0.2506 (-0.0005): does not beat, noise (DM z -1.54) | 0.2516 vs 0.2510 (-0.0006): does not beat, significantly worse (DM z -2.13) |
| logreg_lags | direction/ece_pos | 0.0407 vs 0.0307 (-0.0099): does not beat, noise (boot z -1.00) | 0.0432 vs 0.0311 (-0.0121): does not beat, noise (boot z -1.38) | 0.0431 vs 0.0333 (-0.0098): does not beat, noise (boot z -1.33) |
| logreg_lags | direction/acc | 0.4856 vs 0.4930 (-0.0074): does not beat, noise (DM z -0.92) | 0.4842 vs 0.4933 (-0.0091): does not beat, noise (DM z -1.37) | 0.4848 vs 0.4941 (-0.0093): does not beat, noise (DM z -1.74) |
| logreg_lags | direction/bal_acc | 0.4915 vs 0.5029 (-0.0114): does not beat, noise (boot z -1.58) | 0.4909 vs 0.5025 (-0.0116): does not beat, noise (boot z -1.92) | 0.4928 vs 0.5038 (-0.0110): does not beat, significantly worse (boot z -2.20) |
| contrarian | direction/mcc | -0.0185 vs 0.0399 (-0.0584): does not beat, significantly worse (boot z -2.10) | -0.0207 vs 0.0405 (-0.0612): does not beat, significantly worse (boot z -2.18) | -0.0175 vs 0.0286 (-0.0461): does not beat, noise (boot z -1.48) |
| contrarian | direction/auc | 0.4932 vs 0.5264 (-0.0332): does not beat, significantly worse (boot z -2.23) | 0.4960 vs 0.5237 (-0.0278): does not beat, noise (boot z -1.83) | 0.4835 vs 0.5202 (-0.0367): does not beat, significantly worse (boot z -2.09) |
| contrarian | direction/brier | 0.2509 vs 0.2497 (-0.0012): does not beat, noise (DM z -1.73) | 0.2510 vs 0.2498 (-0.0012): does not beat, noise (DM z -1.50) | 0.2516 vs 0.2495 (-0.0021): does not beat, significantly worse (DM z -2.32) |
| contrarian | direction/ece_pos | 0.0407 vs 0.0164 (-0.0243): does not beat, noise (boot z -1.89) | 0.0432 vs 0.0164 (-0.0269): does not beat, noise (boot z -1.89) | 0.0431 vs 0.0155 (-0.0276): does not beat, noise (boot z -1.96) |
| contrarian | direction/acc | 0.4856 vs 0.5185 (-0.0329): does not beat, significantly worse (DM z -2.54) | 0.4842 vs 0.5196 (-0.0354): does not beat, significantly worse (DM z -2.43) | 0.4848 vs 0.5129 (-0.0281): does not beat, noise (DM z -1.74) |
| contrarian | direction/bal_acc | 0.4915 vs 0.5199 (-0.0284): does not beat, significantly worse (boot z -2.13) | 0.4909 vs 0.5202 (-0.0294): does not beat, significantly worse (boot z -2.24) | 0.4928 vs 0.5142 (-0.0214): does not beat, noise (boot z -1.52) |
| class_prior | direction/mcc | -0.0185 vs 0.0000 (-0.0185): does not beat, noise (boot z -0.75) | -0.0207 vs 0.0000 (-0.0207): does not beat, noise (boot z -0.75) | -0.0175 vs 0.0000 (-0.0175): does not beat, noise (boot z -0.56) |
| class_prior | direction/auc | 0.4932 vs 0.5000 (-0.0068): does not beat, noise (boot z -0.50) | 0.4960 vs 0.5000 (-0.0040): does not beat, noise (boot z -0.24) | 0.4835 vs 0.5000 (-0.0165): does not beat, noise (boot z -0.85) |
| class_prior | direction/brier | 0.2509 vs 0.2500 (-0.0009): does not beat, noise (DM z -1.09) | 0.2510 vs 0.2500 (-0.0010): does not beat, noise (DM z -1.04) | 0.2516 vs 0.2500 (-0.0016): does not beat, noise (DM z -1.49) |
| class_prior | direction/ece_pos | 0.0407 vs 0.0160 (-0.0247): does not beat, significantly worse (boot z -2.13) | 0.0432 vs 0.0148 (-0.0284): does not beat, significantly worse (boot z -2.31) | 0.0431 vs 0.0152 (-0.0279): does not beat, significantly worse (boot z -2.19) |
| class_prior | direction/acc | 0.4856 vs 0.4847 (+0.0009): beats, noise (DM z +0.06) | 0.4842 vs 0.4856 (-0.0015): does not beat, noise (DM z -0.10) | 0.4848 vs 0.4861 (-0.0013): does not beat, noise (DM z -0.09) |
| class_prior | direction/bal_acc | 0.4915 vs 0.5000 (-0.0085): does not beat, noise (boot z -0.75) | 0.4909 vs 0.5000 (-0.0091): does not beat, noise (boot z -0.75) | 0.4928 vs 0.5000 (-0.0072): does not beat, noise (boot z -0.56) |
| zero_delta | delta/rmse | 108.30 vs 108.31 (+0.01, +0.01%): beats, noise (DM z +0.31) | 131.28 vs 131.35 (+0.07, +0.05%): beats, noise (DM z +0.62) | 151.62 vs 151.65 (+0.03, +0.02%): beats, noise (DM z +0.31) |
| zero_delta | delta/mae | 72.27 vs 72.26 (-0.02, -0.02%): does not beat, noise (DM z -0.59) | 88.12 vs 88.11 (-0.01, -0.01%): does not beat, noise (DM z -0.12) | 101.72 vs 101.70 (-0.02, -0.02%): does not beat, noise (DM z -0.34) |
| mean_delta | delta/rmse | 108.30 vs 108.29 (-0.01, -0.00%): does not beat, noise (DM z -0.13) | 131.28 vs 131.32 (+0.04, +0.03%): beats, noise (DM z +0.35) | 151.62 vs 151.60 (-0.01, -0.01%): does not beat, noise (DM z -0.12) |
| mean_delta | delta/mae | 72.27 vs 72.25 (-0.02, -0.02%): does not beat, noise (DM z -0.56) | 88.12 vs 88.10 (-0.02, -0.02%): does not beat, noise (DM z -0.27) | 101.72 vs 101.68 (-0.04, -0.04%): does not beat, noise (DM z -0.47) |
| const_var | variance/crps | 53.93 vs 61.06 (+7.12, +11.67%): beats (DM z +27.22) | 65.97 vs 74.42 (+8.45, +11.36%): beats (DM z +21.97) | 77.26 vs 85.74 (+8.48, +9.89%): beats (DM z +19.65) |
| const_var | variance/nll | 5.9918 vs 6.2348 (+0.2430): beats (DM z +12.36) | 6.2002 vs 6.4328 (+0.2326): beats (DM z +10.18) | 6.3774 vs 6.5739 (+0.1965): beats (DM z +10.29) |
| const_var | variance/pit_ks | 0.0848 vs 0.1607 (+0.0759): beats (boot z +17.04) | 0.0921 vs 0.1645 (+0.0724): beats (boot z +16.11) | 0.1135 vs 0.1673 (+0.0539): beats (boot z +12.49) |
| const_var | variance/corr_var_err2_spearman | 0.3661 vs 0.0000 (+0.3661): beats (boot z +15.69) | 0.3639 vs 0.0000 (+0.3639): beats (boot z +13.84) | 0.3761 vs 0.0000 (+0.3761): beats (boot z +13.18) |
| rv_gauss | variance/crps | 53.93 vs 52.98 (-0.95, -1.80%): does not beat, significantly worse (DM z -5.74) | 65.97 vs 64.51 (-1.46, -2.26%): does not beat, significantly worse (DM z -5.82) | 77.26 vs 74.36 (-2.90, -3.90%): does not beat, significantly worse (DM z -7.62) |
| rv_gauss | variance/nll | 5.9918 vs 6.0849 (+0.0931): beats, noise (DM z +1.64) | 6.2002 vs 6.2702 (+0.0699): beats, noise (DM z +1.19) | 6.3774 vs 6.4115 (+0.0341): beats, noise (DM z +0.50) |
| rv_gauss | variance/pit_ks | 0.0848 vs 0.0349 (-0.0499): does not beat, significantly worse (boot z -5.70) | 0.0921 vs 0.0347 (-0.0574): does not beat, significantly worse (boot z -5.78) | 0.1135 vs 0.0352 (-0.0782): does not beat, significantly worse (boot z -7.10) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3661 vs 0.3731 (-0.0070): does not beat, noise (boot z -1.07) | 0.3639 vs 0.3778 (-0.0139): does not beat, noise (boot z -1.81) | 0.3761 vs 0.3873 (-0.0112): does not beat, noise (boot z -1.33) |
| har | variance/crps | 53.93 vs 52.74 (-1.19, -2.27%): does not beat, significantly worse (DM z -7.97) | 65.97 vs 64.29 (-1.68, -2.61%): does not beat, significantly worse (DM z -7.46) | 77.26 vs 74.15 (-3.11, -4.20%): does not beat, significantly worse (DM z -9.27) |
| har | variance/nll | 5.9918 vs 6.0412 (+0.0494): beats, noise (DM z +1.03) | 6.2002 vs 6.2291 (+0.0288): beats, noise (DM z +0.63) | 6.3774 vs 6.3689 (-0.0085): does not beat, noise (DM z -0.16) |
| har | variance/pit_ks | 0.0848 vs 0.0252 (-0.0596): does not beat, significantly worse (boot z -7.14) | 0.0921 vs 0.0232 (-0.0689): does not beat, significantly worse (boot z -8.17) | 0.1135 vs 0.0228 (-0.0907): does not beat, significantly worse (boot z -10.91) |
| har | variance/corr_var_err2_spearman | 0.3661 vs 0.3785 (-0.0124): does not beat, noise (boot z -1.87) | 0.3639 vs 0.3760 (-0.0121): does not beat, noise (boot z -1.31) | 0.3761 vs 0.3805 (-0.0044): does not beat, noise (boot z -0.42) |

## Backtest (costs included)

- n_trades: 433
- total_return: -0.0054
- sharpe_net: -0.7512
- sharpe_gross: -0.7512
- sortino: -1.0357
- max_drawdown: 0.0279
- hit_rate: 0.5127
- hit_rate_gross: 0.5127
- profit_factor: 0.9804
- avg_hold_bars: 13.8961
- exposure: 0.4052
- turnover: 867.3606
- fees_paid: 0.0000
- traded_notional: 8674289.6734
- breakeven_cost_bps: -0.1239
- gross_edge_per_trade_bps: -0.1077
- costs_paid: 0.0000
- gross_pnl: -53.7213
- net_pnl: -53.7213

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 1120.0811, indicator 1255.6765 (clip 20).
Clipped steps over the run: main 14.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9747 / 6.3965 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3836.0000 / 4080.0000 / 4216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3626 / 1.4695 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3802.0000 / 4098.0000 / 4211.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 10.6870 / 8.7875 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3856.0000 / 4101.0000 / 4257.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.4429 / 16.2739 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4595.0000 / 4952.0000 / 5112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 26.6070 / 98.8711 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3773.0000 / 4068.0000 / 4238.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 23.7835 / 25.2319 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3889.0000 / 4102.0000 / 4224.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 1120.0811 / 1255.6765 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3979.0000 / 4199.0000 / 4377.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 95.9837 / 341.7306 | 9.0000 / 5.0000 | 20.9% / 11.6% | 0.0000 | 3868.0000 / 4113.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.951 (corr skip/tower=0.429), h1=0.969 (corr skip/tower=0.312), h2=0.948 (corr skip/tower=0.285).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-30T23:24:00 .. 2026-05-11T06:54:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5556, long_above 0.5250, short_below 0.4610, median 0.4863. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.54% | -0.75 | +2.79% | 433 |
| buy and hold | +5.91% | +6.71 | +4.32% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.33% .. +4.79%) | -0.53% | -0.98 | | |

The random null enters at the strategy's rate (0.0490 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 49% of its seeds on net return, 49% on net Sharpe and 49% on gross return.
