# Evaluation report - dev split - run `20261203T164148Z-31e4106a-4bcf8a8a-noprobe__f-3__s0-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7013 | 7937 | 8590 |
| n_eff of the scored moves (n scored // bars ahead) | 701 | 529 | 429 |
| true up-rate | 0.4939 | 0.4989 | 0.4960 |
| calls up (predicted up-rate) | 0.4242 | 0.3675 | 0.3128 |
| accuracy | 0.5364 | 0.5476 | 0.5425 |
| balanced accuracy | 0.5355 | 0.5473 | 0.5410 |
| precision (up) | 0.5358 | 0.5632 | 0.5616 |
| recall / sensitivity (up) | 0.4602 | 0.4149 | 0.3541 |
| specificity (down) | 0.6109 | 0.6797 | 0.7279 |
| F1 (up) | 0.4951 | 0.4778 | 0.4344 |
| MCC | 0.0719 | 0.0981 | 0.0885 |
| AUC | 0.5460 | 0.5598 | 0.5560 |
| AUC unmasked (every bar that moved, no deadband) | 0.5237 | 0.5312 | 0.5325 |
| Brier | 0.2488 | 0.2484 | 0.2486 |
| ECE (positive class) | 0.0203 | 0.0313 | 0.0268 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0061 | 0.0011 | 0.0040 |
| TP / FP / TN / FN | 1594 / 1381 / 2168 / 1870 | 1643 / 1274 / 2703 / 2317 | 1509 / 1178 / 3151 / 2752 |
| Gaussian readout: calls up | 0.7195 | 0.4615 | 0.6077 |
| Gaussian readout: MCC | 0.0048 | 0.0230 | -0.0016 |
| Gaussian readout: AUC | 0.5119 | 0.5180 | 0.5007 |
| Gaussian readout: Brier | 0.2503 | 0.2499 | 0.2501 |
| Gaussian readout: ECE | 0.0134 | 0.0040 | 0.0073 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 65.34 | 79.38 | 90.99 |
| RMSE ($), raw heads | 66.05 | 80.23 | 93.99 |
| RMSE ($), zero prediction | 65.27 | 79.36 | 90.94 |
| MAE ($), served | 44.45 | 54.19 | 62.63 |
| MAE ($), raw heads | 45.41 | 55.05 | 65.78 |
| MAE ($), zero prediction | 44.35 | 54.18 | 62.58 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0020 | -0.0005 | -0.0010 |
| skill vs zero, raw heads | -0.0240 | -0.0219 | -0.0681 |
| EV, served | -0.0021 | -0.0004 | -0.0011 |
| EV, raw heads | -0.0204 | -0.0215 | -0.0666 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0253 | 0.0013 | -0.0224 |
| corr, Spearman, raw heads | 0.0092 | 0.0153 | -0.0013 |
| mean predicted ($), served | 1.08 | -0.12 | 0.42 |
| mean predicted ($), raw heads | 4.76 | -0.80 | 5.53 |
| mean realised ($) | 0.81 | 1.22 | 1.63 |
| share predicted up, raw heads | 0.7791 | 0.5006 | 0.6349 |
| share realised up | 0.4876 | 0.4843 | 0.4882 |
| shrink beta (served = beta x raw, fit on cal) | 0.2260 | 0.1500 | 0.0757 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 34.12 | 41.42 | 48.49 |
| CRPSS vs constant variance | 0.1958 | 0.1989 | 0.1840 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.2331 | 0.2296 | 0.2265 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.2277 | 0.2239 | 0.2206 |
| NLL | 5.5497 | 5.7336 | 5.9088 |
| PIT KS | 0.1084 | 0.1024 | 0.1127 |
| var / err^2 Spearman | 0.3971 | 0.3826 | 0.3837 |
| coverage of the 90% interval | 0.8873 | 0.8859 | 0.8823 |
| width of the 90% interval ($) | 200.41 | 249.88 | 290.02 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0396 | [-0.0058, 0.0818] | NOISE |
| h1 | 0.0280 | [-0.0177, 0.0687] | NOISE |
| h2 | 0.0359 | [-0.0158, 0.0846] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.226 / h1 0.150 / h2 0.076) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5198 | 0.3848 | 0.6042 |
| abs(d h1) <= abs(d h2) | 0.7694 | 0.4620 | 0.5874 |
| full chain h0 <= h1 <= h2 | 0.3522 | 0.0613 | 0.3289 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6451 | 0.6744 | 0.5964 | 0.4197 |
| expected if the two signs were independent | 0.5217 | 0.5000 | 0.4758 | 0.2736 |

- P(up) unanimity (all three horizons call the same side): 0.8298

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0719 vs 0.0427 (+0.0291): beats, noise (boot z +0.95) | 0.0981 vs 0.0643 (+0.0337): beats, noise (boot z +0.94) | 0.0885 vs 0.0604 (+0.0280): beats, noise (boot z +0.77) |
| logreg_lags | direction/auc | 0.5460 vs 0.5309 (+0.0152): beats, noise (boot z +1.13) | 0.5598 vs 0.5389 (+0.0209): beats, noise (boot z +1.06) | 0.5560 vs 0.5381 (+0.0179): beats, noise (boot z +0.89) |
| logreg_lags | direction/brier | 0.2488 vs 0.2494 (+0.0006): beats, noise (DM z +1.12) | 0.2484 vs 0.2494 (+0.0010): beats, noise (DM z +1.40) | 0.2486 vs 0.2494 (+0.0008): beats, noise (DM z +1.08) |
| logreg_lags | direction/ece_pos | 0.0203 vs 0.0078 (-0.0126): does not beat, noise (boot z -0.99) | 0.0313 vs 0.0174 (-0.0139): does not beat, noise (boot z -0.81) | 0.0268 vs 0.0148 (-0.0119): does not beat, noise (boot z -0.75) |
| logreg_lags | direction/acc | 0.5364 vs 0.5180 (+0.0184): beats, noise (DM z +1.13) | 0.5476 vs 0.5156 (+0.0320): beats, noise (DM z +1.78) | 0.5425 vs 0.5186 (+0.0239): beats, noise (DM z +1.34) |
| logreg_lags | direction/bal_acc | 0.5355 vs 0.5133 (+0.0222): beats, noise (boot z +1.61) | 0.5473 vs 0.5146 (+0.0327): beats (boot z +2.20) | 0.5410 vs 0.5152 (+0.0258): beats, noise (boot z +1.72) |
| contrarian | direction/mcc | 0.0719 vs 0.0459 (+0.0260): beats, noise (boot z +0.77) | 0.0981 vs 0.0366 (+0.0615): beats, noise (boot z +1.67) | 0.0885 vs 0.0476 (+0.0409): beats, noise (boot z +0.98) |
| contrarian | direction/auc | 0.5460 vs 0.5211 (+0.0249): beats, noise (boot z +1.36) | 0.5598 vs 0.5292 (+0.0306): beats, noise (boot z +1.41) | 0.5560 vs 0.5461 (+0.0099): beats, noise (boot z +0.40) |
| contrarian | direction/brier | 0.2488 vs 0.2498 (+0.0010): beats, noise (DM z +1.45) | 0.2484 vs 0.2498 (+0.0013): beats, noise (DM z +1.84) | 0.2486 vs 0.2495 (+0.0008): beats, noise (DM z +1.13) |
| contrarian | direction/ece_pos | 0.0203 vs 0.0099 (-0.0105): does not beat, noise (boot z -0.75) | 0.0313 vs 0.0159 (-0.0154): does not beat, noise (boot z -0.87) | 0.0268 vs 0.0138 (-0.0129): does not beat, noise (boot z -0.77) |
| contrarian | direction/acc | 0.5364 vs 0.5146 (+0.0218): beats, noise (DM z +1.19) | 0.5476 vs 0.5074 (+0.0402): beats (DM z +2.17) | 0.5425 vs 0.5111 (+0.0314): beats, noise (DM z +1.68) |
| contrarian | direction/bal_acc | 0.5355 vs 0.5090 (+0.0265): beats, noise (boot z +1.87) | 0.5473 vs 0.5064 (+0.0409): beats (boot z +2.75) | 0.5410 vs 0.5073 (+0.0337): beats (boot z +2.21) |
| class_prior | direction/mcc | 0.0719 vs 0.0000 (+0.0719): beats (boot z +2.56) | 0.0981 vs 0.0000 (+0.0981): beats (boot z +3.30) | 0.0885 vs 0.0000 (+0.0885): beats (boot z +2.79) |
| class_prior | direction/auc | 0.5460 vs 0.5000 (+0.0460): beats (boot z +2.65) | 0.5598 vs 0.5000 (+0.0598): beats (boot z +3.17) | 0.5560 vs 0.5000 (+0.0560): beats (boot z +2.85) |
| class_prior | direction/brier | 0.2488 vs 0.2500 (+0.0013): beats, noise (DM z +1.76) | 0.2484 vs 0.2502 (+0.0018): beats (DM z +2.29) | 0.2486 vs 0.2502 (+0.0015): beats (DM z +1.98) |
| class_prior | direction/ece_pos | 0.0203 vs 0.0092 (-0.0111): does not beat, noise (boot z -0.74) | 0.0313 vs 0.0150 (-0.0163): does not beat, noise (boot z -0.89) | 0.0268 vs 0.0129 (-0.0139): does not beat, noise (boot z -0.79) |
| class_prior | direction/acc | 0.5364 vs 0.5061 (+0.0304): beats, noise (DM z +1.64) | 0.5476 vs 0.5011 (+0.0465): beats (DM z +2.49) | 0.5425 vs 0.5040 (+0.0385): beats (DM z +2.06) |
| class_prior | direction/bal_acc | 0.5355 vs 0.5000 (+0.0355): beats (boot z +2.56) | 0.5473 vs 0.5000 (+0.0473): beats (boot z +3.30) | 0.5410 vs 0.5000 (+0.0410): beats (boot z +2.79) |
| zero_delta | delta/rmse | 65.34 vs 65.27 (-0.06, -0.10%): does not beat, noise (DM z -1.25) | 79.38 vs 79.36 (-0.02, -0.02%): does not beat, noise (DM z -0.33) | 90.99 vs 90.94 (-0.04, -0.05%): does not beat, noise (DM z -0.69) |
| zero_delta | delta/mae | 44.45 vs 44.35 (-0.10, -0.22%): does not beat, significantly worse (DM z -2.38) | 54.19 vs 54.18 (-0.02, -0.03%): does not beat, noise (DM z -0.42) | 62.63 vs 62.58 (-0.05, -0.08%): does not beat, noise (DM z -1.20) |
| mean_delta | delta/rmse | 65.34 vs 65.39 (+0.05, +0.07%): beats, noise (DM z +0.50) | 79.38 vs 79.57 (+0.19, +0.24%): beats, noise (DM z +1.55) | 90.99 vs 91.26 (+0.28, +0.30%): beats, noise (DM z +1.38) |
| mean_delta | delta/mae | 44.45 vs 44.41 (-0.04, -0.09%): does not beat, noise (DM z -0.43) | 54.19 vs 54.25 (+0.06, +0.10%): beats, noise (DM z +0.47) | 62.63 vs 62.73 (+0.09, +0.15%): beats, noise (DM z +0.51) |
| const_var | variance/crps | 34.12 vs 42.43 (+8.31, +19.58%): beats (DM z +34.92) | 41.42 vs 51.70 (+10.28, +19.89%): beats (DM z +28.20) | 48.49 vs 59.42 (+10.93, +18.40%): beats (DM z +25.78) |
| const_var | variance/nll | 5.5497 vs 5.9299 (+0.3802): beats (DM z +24.24) | 5.7336 vs 6.1252 (+0.3916): beats (DM z +19.59) | 5.9088 vs 6.2634 (+0.3545): beats (DM z +20.76) |
| const_var | variance/pit_ks | 0.1084 vs 0.2107 (+0.1023): beats (boot z +11.69) | 0.1024 vs 0.2125 (+0.1100): beats (boot z +15.08) | 0.1127 vs 0.2136 (+0.1009): beats (boot z +11.01) |
| const_var | variance/corr_var_err2_spearman | 0.3971 vs 0.0000 (+0.3971): beats (boot z +14.58) | 0.3826 vs 0.0000 (+0.3826): beats (boot z +13.28) | 0.3837 vs 0.0000 (+0.3837): beats (boot z +13.31) |
| rv_gauss | variance/crps | 34.12 vs 32.77 (-1.35, -4.13%): does not beat, significantly worse (DM z -9.58) | 41.42 vs 40.13 (-1.29, -3.22%): does not beat, significantly worse (DM z -7.05) | 48.49 vs 46.31 (-2.17, -4.69%): does not beat, significantly worse (DM z -7.56) |
| rv_gauss | variance/nll | 5.5497 vs 5.6198 (+0.0701): beats, noise (DM z +1.50) | 5.7336 vs 5.8500 (+0.1164): beats (DM z +2.07) | 5.9088 vs 5.9969 (+0.0880): beats, noise (DM z +1.33) |
| rv_gauss | variance/pit_ks | 0.1084 vs 0.0351 (-0.0732): does not beat, significantly worse (boot z -7.05) | 0.1024 vs 0.0375 (-0.0649): does not beat, significantly worse (boot z -6.20) | 0.1127 vs 0.0421 (-0.0706): does not beat, significantly worse (boot z -5.66) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3971 vs 0.4024 (-0.0053): does not beat, noise (boot z -0.66) | 0.3826 vs 0.3861 (-0.0034): does not beat, noise (boot z -0.38) | 0.3837 vs 0.3788 (+0.0049): beats, noise (boot z +0.53) |
| har | variance/crps | 34.12 vs 32.54 (-1.58, -4.87%): does not beat, significantly worse (DM z -11.96) | 41.42 vs 39.83 (-1.59, -3.99%): does not beat, significantly worse (DM z -9.43) | 48.49 vs 45.96 (-2.53, -5.50%): does not beat, significantly worse (DM z -9.62) |
| har | variance/nll | 5.5497 vs 5.5377 (-0.0120): does not beat, noise (DM z -0.29) | 5.7336 vs 5.7325 (-0.0011): does not beat, noise (DM z -0.03) | 5.9088 vs 5.8683 (-0.0405): does not beat, noise (DM z -0.82) |
| har | variance/pit_ks | 0.1084 vs 0.0284 (-0.0800): does not beat, significantly worse (boot z -8.84) | 0.1024 vs 0.0275 (-0.0749): does not beat, significantly worse (boot z -9.07) | 0.1127 vs 0.0303 (-0.0824): does not beat, significantly worse (boot z -8.33) |
| har | variance/corr_var_err2_spearman | 0.3971 vs 0.4184 (-0.0213): does not beat, significantly worse (boot z -2.81) | 0.3826 vs 0.3975 (-0.0148): does not beat, noise (boot z -1.65) | 0.3837 vs 0.3879 (-0.0041): does not beat, noise (boot z -0.41) |

## Backtest (costs included)

- n_trades: 446
- total_return: 0.0557
- sharpe_net: 12.1022
- sharpe_gross: 12.1022
- sortino: 16.7687
- max_drawdown: 0.0197
- hit_rate: 0.5785
- hit_rate_gross: 0.5785
- profit_factor: 1.2966
- avg_hold_bars: 12.7130
- exposure: 0.3818
- turnover: 917.5193
- fees_paid: 0.0000
- traded_notional: 9175139.4867
- breakeven_cost_bps: 1.2141
- gross_edge_per_trade_bps: 1.2239
- costs_paid: 0.0000
- gross_pnl: 556.9875
- net_pnl: 556.9875

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 44.1060, indicator 100.7365 (clip 20).
Clipped steps over the run: main 5.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.2633 / 8.8578 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3443.0000 / 3694.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0094 / 2.4772 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3504.0000 / 3774.0000 / 3906.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.1920 / 8.8819 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3479.0000 / 3729.0000 / 3899.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.5432 / 8.2328 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4141.0000 / 4442.0000 / 4658.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.1969 / 28.1873 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3445.0000 / 3779.0000 / 3950.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.5885 / 33.7677 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3468.0000 / 3743.0000 / 3917.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 28.3889 / 67.3074 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3601.0000 / 3877.0000 / 4055.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 44.1060 / 100.7365 | 3.0000 / 1.0000 | 7.0% / 2.3% | 0.0000 | 3484.0000 / 3757.0000 / 3929.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.975 (corr skip/tower=0.073), h1=0.881 (corr skip/tower=0.330), h2=0.893 (corr skip/tower=0.156).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-01T19:03:00 .. 2026-08-12T02:33:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3666, long_above 0.5182, short_below 0.4625, median 0.4926. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.57% | +12.10 | +1.97% | 446 |
| buy and hold | +2.01% | +3.06 | +3.30% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.65% .. +3.32%) | +0.13% | +0.32 | | |

The random null enters at the strategy's rate (0.0486 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 99% of its seeds on net return, 99% on net Sharpe and 99% on gross return.
