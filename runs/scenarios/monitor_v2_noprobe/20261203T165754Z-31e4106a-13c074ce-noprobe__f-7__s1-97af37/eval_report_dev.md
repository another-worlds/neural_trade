# Evaluation report - dev split - run `20261203T165754Z-31e4106a-13c074ce-noprobe__f-7__s1-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9904 | 10749 | 11190 |
| n_eff of the scored moves (n scored // bars ahead) | 990 | 716 | 559 |
| true up-rate | 0.4979 | 0.4939 | 0.5013 |
| calls up (predicted up-rate) | 0.2077 | 0.1594 | 0.1750 |
| accuracy | 0.5075 | 0.5060 | 0.5063 |
| balanced accuracy | 0.5062 | 0.5018 | 0.5071 |
| precision (up) | 0.5129 | 0.4997 | 0.5215 |
| recall / sensitivity (up) | 0.2140 | 0.1612 | 0.1820 |
| specificity (down) | 0.7985 | 0.8425 | 0.8321 |
| F1 (up) | 0.3019 | 0.2438 | 0.2699 |
| MCC | 0.0154 | 0.0051 | 0.0186 |
| AUC | 0.5307 | 0.5236 | 0.5211 |
| AUC unmasked (every bar that moved, no deadband) | 0.5265 | 0.5218 | 0.5186 |
| Brier | 0.2502 | 0.2504 | 0.2509 |
| ECE (positive class) | 0.0250 | 0.0275 | 0.0276 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0021 | 0.0061 | 0.0013 |
| TP / FP / TN / FN | 1055 / 1002 / 3971 / 3876 | 856 / 857 / 4583 / 4453 | 1021 / 937 / 4644 / 4588 |
| Gaussian readout: calls up | 0.4999 | 0.5095 | 0.4980 |
| Gaussian readout: MCC | 0.0158 | 0.0115 | 0.0106 |
| Gaussian readout: AUC | 0.5081 | 0.5078 | 0.4978 |
| Gaussian readout: Brier | 0.2500 | 0.2500 | 0.2504 |
| Gaussian readout: ECE | 0.0025 | 0.0066 | 0.0065 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.23 | 153.41 | 177.12 |
| RMSE ($), raw heads | 126.72 | 156.73 | 183.17 |
| RMSE ($), zero prediction | 125.18 | 153.33 | 176.76 |
| MAE ($), served | 84.53 | 103.92 | 119.69 |
| MAE ($), raw heads | 85.78 | 105.86 | 123.85 |
| MAE ($), zero prediction | 84.51 | 103.93 | 119.52 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0008 | -0.0010 | -0.0041 |
| skill vs zero, raw heads | -0.0247 | -0.0449 | -0.0738 |
| EV, served | -0.0009 | -0.0011 | -0.0042 |
| EV, raw heads | -0.0251 | -0.0453 | -0.0746 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0169 | -0.0145 | -0.0266 |
| corr, Spearman, raw heads | 0.0096 | 0.0129 | -0.0028 |
| mean predicted ($), served | 0.12 | 0.11 | 0.36 |
| mean predicted ($), raw heads | 1.00 | 1.03 | 2.05 |
| mean realised ($) | 3.05 | 4.55 | 6.11 |
| share predicted up, raw heads | 0.5050 | 0.5175 | 0.5041 |
| share realised up | 0.4955 | 0.4931 | 0.4966 |
| shrink beta (served = beta x raw, fit on cal) | 0.1197 | 0.1072 | 0.1761 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.04 | 77.31 | 89.69 |
| CRPSS vs constant variance | 0.1538 | 0.1542 | 0.1498 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1728 | 0.1705 | 0.1717 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1695 | 0.1675 | 0.1695 |
| NLL | 6.1271 | 6.3164 | 6.4708 |
| PIT KS | 0.0787 | 0.0724 | 0.0786 |
| var / err^2 Spearman | 0.4025 | 0.3823 | 0.3603 |
| coverage of the 90% interval | 0.8989 | 0.8990 | 0.8995 |
| width of the 90% interval ($) | 363.52 | 449.89 | 519.19 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0364 | [0.0017, 0.0779] | WORKS |
| h1 | 0.0310 | [-0.0085, 0.0741] | NOISE |
| h2 | 0.0085 | [-0.0256, 0.0480] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.120 / h1 0.107 / h2 0.176) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6667 | 0.6140 | 0.5952 |
| abs(d h1) <= abs(d h2) | 0.7074 | 0.8505 | 0.5662 |
| full chain h0 <= h1 <= h2 | 0.4419 | 0.5072 | 0.3056 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6073 | 0.5635 | 0.5882 | 0.4151 |
| expected if the two signs were independent | 0.4968 | 0.4874 | 0.4972 | 0.3290 |

- P(up) unanimity (all three horizons call the same side): 0.8894

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0154 vs 0.0362 (-0.0209): does not beat, significantly worse (boot z -2.49) | 0.0051 vs 0.0215 (-0.0164): does not beat, noise (boot z -1.05) | 0.0186 vs 0.0162 (+0.0024): beats, noise (boot z +0.20) |
| logreg_lags | direction/auc | 0.5307 vs 0.5296 (+0.0011): beats, noise (boot z +0.49) | 0.5236 vs 0.5212 (+0.0024): beats, noise (boot z +0.38) | 0.5211 vs 0.5193 (+0.0018): beats, noise (boot z +0.29) |
| logreg_lags | direction/brier | 0.2502 vs 0.2495 (-0.0007): does not beat, noise (DM z -1.22) | 0.2504 vs 0.2497 (-0.0007): does not beat, noise (DM z -1.18) | 0.2509 vs 0.2500 (-0.0010): does not beat, noise (DM z -1.50) |
| logreg_lags | direction/ece_pos | 0.0250 vs 0.0078 (-0.0172): does not beat, noise (boot z -1.59) | 0.0275 vs 0.0064 (-0.0210): does not beat, noise (boot z -1.90) | 0.0276 vs 0.0132 (-0.0144): does not beat, noise (boot z -1.89) |
| logreg_lags | direction/acc | 0.5075 vs 0.5168 (-0.0093): does not beat, significantly worse (DM z -2.66) | 0.5060 vs 0.5123 (-0.0063): does not beat, noise (DM z -1.09) | 0.5063 vs 0.5060 (+0.0003): beats, noise (DM z +0.06) |
| logreg_lags | direction/bal_acc | 0.5062 vs 0.5157 (-0.0095): does not beat, significantly worse (boot z -2.71) | 0.5018 vs 0.5090 (-0.0071): does not beat, noise (boot z -1.21) | 0.5071 vs 0.5067 (+0.0004): beats, noise (boot z +0.08) |
| contrarian | direction/mcc | 0.0154 vs 0.0237 (-0.0084): does not beat, noise (boot z -0.55) | 0.0051 vs 0.0400 (-0.0350): does not beat, noise (boot z -1.71) | 0.0186 vs 0.0176 (+0.0010): beats, noise (boot z +0.05) |
| contrarian | direction/auc | 0.5307 vs 0.5228 (+0.0079): beats, noise (boot z +0.89) | 0.5236 vs 0.5341 (-0.0105): does not beat, noise (boot z -1.25) | 0.5211 vs 0.5191 (+0.0020): beats, noise (boot z +0.18) |
| contrarian | direction/brier | 0.2502 vs 0.2497 (-0.0006): does not beat, noise (DM z -0.73) | 0.2504 vs 0.2495 (-0.0009): does not beat, noise (DM z -1.33) | 0.2509 vs 0.2498 (-0.0011): does not beat, noise (DM z -1.28) |
| contrarian | direction/ece_pos | 0.0250 vs 0.0059 (-0.0191): does not beat, noise (boot z -1.88) | 0.0275 vs 0.0056 (-0.0219): does not beat, noise (boot z -1.46) | 0.0276 vs 0.0091 (-0.0186): does not beat, noise (boot z -1.67) |
| contrarian | direction/acc | 0.5075 vs 0.5110 (-0.0035): does not beat, noise (DM z -0.54) | 0.5060 vs 0.5201 (-0.0141): does not beat, noise (DM z -1.93) | 0.5063 vs 0.5068 (-0.0005): does not beat, noise (DM z -0.06) |
| contrarian | direction/bal_acc | 0.5062 vs 0.5098 (-0.0036): does not beat, noise (boot z -0.58) | 0.5018 vs 0.5169 (-0.0150): does not beat, noise (boot z -1.89) | 0.5071 vs 0.5075 (-0.0004): does not beat, noise (boot z -0.04) |
| class_prior | direction/mcc | 0.0154 vs 0.0000 (+0.0154): beats, noise (boot z +0.66) | 0.0051 vs 0.0000 (+0.0051): beats, noise (boot z +0.18) | 0.0186 vs 0.0000 (+0.0186): beats, noise (boot z +0.68) |
| class_prior | direction/auc | 0.5307 vs 0.5000 (+0.0307): beats (boot z +2.13) | 0.5236 vs 0.5000 (+0.0236): beats, noise (boot z +1.48) | 0.5211 vs 0.5000 (+0.0211): beats, noise (boot z +1.33) |
| class_prior | direction/brier | 0.2502 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.21) | 0.2504 vs 0.2500 (-0.0004): does not beat, noise (DM z -0.45) | 0.2509 vs 0.2501 (-0.0009): does not beat, noise (DM z -0.77) |
| class_prior | direction/ece_pos | 0.0250 vs 0.0046 (-0.0204): does not beat, significantly worse (boot z -2.03) | 0.0275 vs 0.0019 (-0.0256): does not beat, noise (boot z -1.82) | 0.0276 vs 0.0076 (-0.0200): does not beat, noise (boot z -1.63) |
| class_prior | direction/acc | 0.5075 vs 0.5021 (+0.0054): beats, noise (DM z +0.52) | 0.5060 vs 0.5061 (-0.0001): does not beat, noise (DM z -0.01) | 0.5063 vs 0.4987 (+0.0075): beats, noise (DM z +0.66) |
| class_prior | direction/bal_acc | 0.5062 vs 0.5000 (+0.0062): beats, noise (boot z +0.67) | 0.5018 vs 0.5000 (+0.0018): beats, noise (boot z +0.18) | 0.5071 vs 0.5000 (+0.0071): beats, noise (boot z +0.68) |
| zero_delta | delta/rmse | 125.23 vs 125.18 (-0.05, -0.04%): does not beat, noise (DM z -0.95) | 153.41 vs 153.33 (-0.08, -0.05%): does not beat, noise (DM z -0.54) | 177.12 vs 176.76 (-0.36, -0.20%): does not beat, noise (DM z -0.91) |
| zero_delta | delta/mae | 84.53 vs 84.51 (-0.02, -0.02%): does not beat, noise (DM z -0.45) | 103.92 vs 103.93 (+0.01, +0.01%): beats, noise (DM z +0.19) | 119.69 vs 119.52 (-0.17, -0.14%): does not beat, noise (DM z -0.93) |
| mean_delta | delta/rmse | 125.23 vs 125.48 (+0.25, +0.20%): beats, noise (DM z +1.62) | 153.41 vs 153.88 (+0.47, +0.31%): beats, noise (DM z +1.61) | 177.12 vs 177.61 (+0.49, +0.28%): beats, noise (DM z +0.93) |
| mean_delta | delta/mae | 84.53 vs 84.69 (+0.16, +0.18%): beats, noise (DM z +1.18) | 103.92 vs 104.18 (+0.26, +0.25%): beats, noise (DM z +1.12) | 119.69 vs 120.03 (+0.34, +0.28%): beats, noise (DM z +0.85) |
| const_var | variance/crps | 63.04 vs 74.51 (+11.46, +15.38%): beats (DM z +26.95) | 77.31 vs 91.41 (+14.10, +15.42%): beats (DM z +20.68) | 89.69 vs 105.50 (+15.81, +14.98%): beats (DM z +17.46) |
| const_var | variance/nll | 6.1271 vs 6.4525 (+0.3254): beats (DM z +17.24) | 6.3164 vs 6.6528 (+0.3364): beats (DM z +12.87) | 6.4708 vs 6.7939 (+0.3231): beats (DM z +11.03) |
| const_var | variance/pit_ks | 0.0787 vs 0.1880 (+0.1092): beats (boot z +16.32) | 0.0724 vs 0.1936 (+0.1211): beats (boot z +15.26) | 0.0786 vs 0.1974 (+0.1188): beats (boot z +13.05) |
| const_var | variance/corr_var_err2_spearman | 0.4025 vs 0.0000 (+0.4025): beats (boot z +16.22) | 0.3823 vs 0.0000 (+0.3823): beats (boot z +13.64) | 0.3603 vs 0.0000 (+0.3603): beats (boot z +12.21) |
| rv_gauss | variance/crps | 63.04 vs 61.88 (-1.16, -1.88%): does not beat, significantly worse (DM z -6.11) | 77.31 vs 76.09 (-1.21, -1.60%): does not beat, significantly worse (DM z -4.25) | 89.69 vs 87.62 (-2.07, -2.36%): does not beat, significantly worse (DM z -5.16) |
| rv_gauss | variance/nll | 6.1271 vs 6.1562 (+0.0292): beats, noise (DM z +0.69) | 6.3164 vs 6.3579 (+0.0415): beats, noise (DM z +0.97) | 6.4708 vs 6.4922 (+0.0215): beats, noise (DM z +0.52) |
| rv_gauss | variance/pit_ks | 0.0787 vs 0.0274 (-0.0513): does not beat, significantly worse (boot z -6.02) | 0.0724 vs 0.0309 (-0.0416): does not beat, significantly worse (boot z -4.30) | 0.0786 vs 0.0309 (-0.0478): does not beat, significantly worse (boot z -4.42) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4025 vs 0.4010 (+0.0015): beats, noise (boot z +0.21) | 0.3823 vs 0.3986 (-0.0163): does not beat, noise (boot z -1.83) | 0.3603 vs 0.3986 (-0.0383): does not beat, significantly worse (boot z -3.64) |
| har | variance/crps | 63.04 vs 61.63 (-1.41, -2.29%): does not beat, significantly worse (DM z -7.54) | 77.31 vs 75.82 (-1.49, -1.96%): does not beat, significantly worse (DM z -4.89) | 89.69 vs 87.38 (-2.31, -2.65%): does not beat, significantly worse (DM z -5.36) |
| har | variance/nll | 6.1271 vs 6.1023 (-0.0247): does not beat, noise (DM z -1.05) | 6.3164 vs 6.3066 (-0.0098): does not beat, noise (DM z -0.43) | 6.4708 vs 6.4489 (-0.0218): does not beat, noise (DM z -0.87) |
| har | variance/pit_ks | 0.0787 vs 0.0201 (-0.0586): does not beat, significantly worse (boot z -9.05) | 0.0724 vs 0.0205 (-0.0519): does not beat, significantly worse (boot z -7.37) | 0.0786 vs 0.0208 (-0.0578): does not beat, significantly worse (boot z -9.87) |
| har | variance/corr_var_err2_spearman | 0.4025 vs 0.4110 (-0.0085): does not beat, noise (boot z -1.35) | 0.3823 vs 0.4091 (-0.0268): does not beat, significantly worse (boot z -3.13) | 0.3603 vs 0.4076 (-0.0474): does not beat, significantly worse (boot z -4.24) |

## Backtest (costs included)

- n_trades: 361
- total_return: -0.0718
- sharpe_net: -8.6130
- sharpe_gross: -8.6130
- sortino: -11.2859
- max_drawdown: 0.0800
- hit_rate: 0.5512
- hit_rate_gross: 0.5512
- profit_factor: 0.8163
- avg_hold_bars: 11.7673
- exposure: 0.2860
- turnover: 694.2490
- fees_paid: 0.0000
- traded_notional: 6942679.6458
- breakeven_cost_bps: -2.0686
- gross_edge_per_trade_bps: -2.0282
- costs_paid: 0.0000
- gross_pnl: -718.0742
- net_pnl: -718.0742

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 43.2273, indicator 203.3707 (clip 20).
Clipped steps over the run: main 12.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 15.7225 / 21.4675 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3769.0000 / 3985.0000 / 4092.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7959 / 4.2631 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3716.0000 / 3960.0000 / 4076.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.0911 / 4.0971 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3748.0000 / 4010.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.4015 / 6.0754 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4537.0000 / 4767.0000 / 4949.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.4418 / 7.4602 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3752.0000 / 4018.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.8231 / 11.6573 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3783.0000 / 4017.0000 / 4138.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 15.5015 / 28.0881 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3877.0000 / 4110.0000 / 4204.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 43.2273 / 203.3707 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3762.0000 / 4000.0000 / 4110.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 28.4303 / 106.1267 | 11.0000 / 5.0000 | 25.6% / 11.6% | 0.0000 | 3775.0000 / 3994.0000 / 4152.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.895 (corr skip/tower=0.380), h1=0.866 (corr skip/tower=0.300), h2=0.878 (corr skip/tower=0.373).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-31T00:51:00 .. 2026-04-10T08:21:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3359, long_above 0.5172, short_below 0.4441, median 0.4756. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -7.18% | -8.61 | +8.00% | 361 |
| buy and hold | +6.89% | +5.91 | +5.00% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.11% .. +6.95%) | +0.22% | +0.34 | | |

The random null enters at the strategy's rate (0.0340 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 4% of its seeds on net return, 7% on net Sharpe and 4% on gross return.
