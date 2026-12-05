# Evaluation report - dev split - run `20261205T054258Z-c0d9ba12-452fbaf7-ratio_floor__f-10__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.1397 | 0.0406 | 0.0122 |
| accuracy | 0.5048 | 0.4949 | 0.4887 |
| balanced accuracy | 0.5091 | 0.5044 | 0.4998 |
| precision (up) | 0.5387 | 0.5649 | 0.5039 |
| recall / sensitivity (up) | 0.1488 | 0.0449 | 0.0120 |
| specificity (down) | 0.8695 | 0.9639 | 0.9876 |
| F1 (up) | 0.2331 | 0.0833 | 0.0235 |
| MCC | 0.0263 | 0.0224 | -0.0017 |
| AUC | 0.5207 | 0.5322 | 0.5498 |
| AUC unmasked (every bar that moved, no deadband) | 0.5138 | 0.5341 | 0.5435 |
| Brier | 0.2499 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0134 | 0.0103 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 655 / 561 / 3738 / 3748 | 222 / 171 / 4569 / 4718 | 64 / 63 / 5027 / 5263 |
| Gaussian readout: calls up | 0.4997 | 0.4949 | 0.4755 |
| Gaussian readout: MCC | 0.0221 | 0.0012 | 0.0031 |
| Gaussian readout: AUC | 0.5028 | 0.4939 | 0.5080 |
| Gaussian readout: Brier | 0.2501 | 0.2506 | 0.2500 |
| Gaussian readout: ECE | 0.0058 | 0.0124 | 0.0113 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.70 | 173.03 | 197.43 |
| RMSE ($), raw heads | 144.42 | 175.28 | 200.57 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.87 | 114.13 | 131.31 |
| MAE ($), raw heads | 94.66 | 116.01 | 133.53 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0010 | -0.0059 | -0.0008 |
| skill vs zero, raw heads | -0.0253 | -0.0323 | -0.0329 |
| EV, served | -0.0011 | -0.0060 | -0.0008 |
| EV, raw heads | -0.0255 | -0.0324 | -0.0327 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0280 | -0.0518 | -0.0288 |
| corr, Spearman, raw heads | -0.0055 | -0.0182 | 0.0108 |
| mean predicted ($), served | 0.21 | 0.15 | -0.07 |
| mean predicted ($), raw heads | 1.86 | 0.50 | -0.91 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.5835 | 0.5586 | 0.5023 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.1114 | 0.3043 | 0.0759 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.88 | 85.66 | 98.71 |
| CRPSS vs constant variance | 0.1388 | 0.1311 | 0.1303 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1666 | 0.1631 | 0.1661 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1616 | 0.1579 | 0.1606 |
| NLL | 6.2193 | 6.4258 | 6.5863 |
| PIT KS | 0.0969 | 0.1013 | 0.0989 |
| var / err^2 Spearman | 0.4710 | 0.4747 | 0.4936 |
| coverage of the 90% interval | 0.8810 | 0.8823 | 0.8931 |
| width of the 90% interval ($) | 390.48 | 479.87 | 559.74 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0068 | [-0.0271, 0.0368] | NOISE |
| h1 | 0.0515 | [0.0100, 0.0885] | WORKS |
| h2 | 0.0919 | [0.0451, 0.1399] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.111 / h1 0.304 / h2 0.076) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6041 | 0.9074 | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.6425 | 0.1897 | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.3396 | 0.1193 | 0.3260 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4276 | 0.4266 | 0.4974 | 0.2813 |
| expected if the two signs were independent | 0.4355 | 0.4451 | 0.4978 | 0.2821 |

- P(up) unanimity (all three horizons call the same side): 0.8874

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0263 vs 0.0327 (-0.0064): does not beat, noise (boot z -0.55) | 0.0224 vs 0.0296 (-0.0071): does not beat, noise (boot z -0.90) | -0.0017 vs 0.0107 (-0.0123): does not beat, noise (boot z -0.77) |
| logreg_lags | direction/auc | 0.5207 vs 0.5254 (-0.0048): does not beat, noise (boot z -1.50) | 0.5322 vs 0.5321 (+0.0001): beats, noise (boot z +0.02) | 0.5498 vs 0.5523 (-0.0024): does not beat, noise (boot z -0.39) |
| logreg_lags | direction/brier | 0.2499 vs 0.2501 (+0.0002): beats, noise (DM z +0.67) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0134 vs 0.0225 (+0.0091): beats, noise (boot z +1.83) | 0.0103 vs 0.0291 (+0.0188): beats, noise (boot z +1.90) | 0.0114 vs 0.0299 (+0.0185): beats (boot z +1.99) |
| logreg_lags | direction/acc | 0.5048 vs 0.5040 (+0.0008): beats, noise (DM z +0.21) | 0.4949 vs 0.4961 (-0.0011): does not beat, noise (DM z -0.77) | 0.4887 vs 0.4912 (-0.0025): does not beat, noise (DM z -0.81) |
| logreg_lags | direction/bal_acc | 0.5091 vs 0.5090 (+0.0001): beats, noise (boot z +0.03) | 0.5044 vs 0.5056 (-0.0012): does not beat, noise (boot z -0.77) | 0.4998 vs 0.5019 (-0.0021): does not beat, noise (boot z -0.75) |
| contrarian | direction/mcc | 0.0263 vs 0.0307 (-0.0044): does not beat, noise (boot z -0.18) | 0.0224 vs 0.0375 (-0.0150): does not beat, noise (boot z -0.73) | -0.0017 vs 0.0584 (-0.0601): does not beat, significantly worse (boot z -3.82) |
| contrarian | direction/auc | 0.5207 vs 0.5223 (-0.0016): does not beat, noise (boot z -0.13) | 0.5322 vs 0.5451 (-0.0129): does not beat, noise (boot z -1.31) | 0.5498 vs 0.5628 (-0.0130): does not beat, noise (boot z -0.91) |
| contrarian | direction/brier | 0.2499 vs 0.2502 (+0.0003): beats, noise (DM z +1.21) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.49) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.14) |
| contrarian | direction/ece_pos | 0.0134 vs 0.0223 (+0.0089): beats, noise (boot z +1.61) | 0.0103 vs 0.0277 (+0.0174): beats, noise (boot z +1.76) | 0.0114 vs 0.0277 (+0.0163): beats (boot z +2.09) |
| contrarian | direction/acc | 0.5048 vs 0.4964 (+0.0084): beats, noise (DM z +1.24) | 0.4949 vs 0.4923 (+0.0027): beats, noise (DM z +0.87) | 0.4887 vs 0.4949 (-0.0061): does not beat, significantly worse (DM z -2.78) |
| contrarian | direction/bal_acc | 0.5091 vs 0.5023 (+0.0068): beats, noise (boot z +1.05) | 0.5044 vs 0.5025 (+0.0019): beats, noise (boot z +0.66) | 0.4998 vs 0.5060 (-0.0062): does not beat, significantly worse (boot z -2.83) |
| class_prior | direction/mcc | 0.0263 vs 0.0000 (+0.0263): beats, noise (boot z +1.43) | 0.0224 vs 0.0000 (+0.0224): beats, noise (boot z +1.55) | -0.0017 vs 0.0000 (-0.0017): does not beat, noise (boot z -0.10) |
| class_prior | direction/auc | 0.5207 vs 0.5000 (+0.0207): beats, noise (boot z +1.91) | 0.5322 vs 0.5000 (+0.0322): beats (boot z +2.61) | 0.5498 vs 0.5000 (+0.0498): beats (boot z +3.10) |
| class_prior | direction/brier | 0.2499 vs 0.2504 (+0.0006): beats, noise (DM z +1.95) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0134 vs 0.0220 (+0.0087): beats, noise (boot z +1.50) | 0.0103 vs 0.0274 (+0.0170): beats, noise (boot z +1.69) | 0.0114 vs 0.0272 (+0.0158): beats, noise (boot z +1.85) |
| class_prior | direction/acc | 0.5048 vs 0.4940 (+0.0108): beats, noise (DM z +1.59) | 0.4949 vs 0.4897 (+0.0053): beats, noise (DM z +1.65) | 0.4887 vs 0.4886 (+0.0001): beats, noise (DM z +0.05) |
| class_prior | direction/bal_acc | 0.5091 vs 0.5000 (+0.0091): beats, noise (boot z +1.44) | 0.5044 vs 0.5000 (+0.0044): beats, noise (boot z +1.57) | 0.4998 vs 0.5000 (-0.0002): does not beat, noise (boot z -0.11) |
| zero_delta | delta/rmse | 142.70 vs 142.63 (-0.07, -0.05%): does not beat, noise (DM z -1.26) | 173.03 vs 172.52 (-0.51, -0.30%): does not beat, significantly worse (DM z -1.99) | 197.43 vs 197.34 (-0.08, -0.04%): does not beat, noise (DM z -0.95) |
| zero_delta | delta/mae | 92.87 vs 92.83 (-0.04, -0.05%): does not beat, noise (DM z -1.04) | 114.13 vs 113.81 (-0.32, -0.28%): does not beat, significantly worse (DM z -2.03) | 131.31 vs 131.31 (+0.00, +0.00%): beats, noise (DM z +0.02) |
| mean_delta | delta/rmse | 142.70 vs 142.87 (+0.17, +0.12%): beats, noise (DM z +1.30) | 173.03 vs 172.98 (-0.06, -0.03%): does not beat, noise (DM z -0.21) | 197.43 vs 198.05 (+0.62, +0.32%): beats, noise (DM z +1.65) |
| mean_delta | delta/mae | 92.87 vs 93.12 (+0.25, +0.27%): beats, noise (DM z +1.81) | 114.13 vs 114.38 (+0.25, +0.22%): beats, noise (DM z +0.89) | 131.31 vs 132.08 (+0.78, +0.59%): beats (DM z +2.22) |
| const_var | variance/crps | 69.88 vs 81.14 (+11.26, +13.88%): beats (DM z +27.16) | 85.66 vs 98.59 (+12.93, +13.11%): beats (DM z +20.70) | 98.71 vs 113.51 (+14.80, +13.03%): beats (DM z +19.88) |
| const_var | variance/nll | 6.2193 vs 6.5293 (+0.3100): beats (DM z +19.24) | 6.4258 vs 6.7201 (+0.2944): beats (DM z +16.01) | 6.5863 vs 6.8607 (+0.2743): beats (DM z +14.58) |
| const_var | variance/pit_ks | 0.0969 vs 0.1771 (+0.0801): beats (boot z +9.16) | 0.1013 vs 0.1768 (+0.0755): beats (boot z +6.54) | 0.0989 vs 0.1837 (+0.0848): beats (boot z +9.10) |
| const_var | variance/corr_var_err2_spearman | 0.4710 vs 0.0000 (+0.4710): beats (boot z +20.59) | 0.4747 vs 0.0000 (+0.4747): beats (boot z +19.71) | 0.4936 vs 0.0000 (+0.4936): beats (boot z +19.43) |
| rv_gauss | variance/crps | 69.88 vs 68.03 (-1.85, -2.72%): does not beat, significantly worse (DM z -8.00) | 85.66 vs 83.02 (-2.64, -3.18%): does not beat, significantly worse (DM z -7.56) | 98.71 vs 95.28 (-3.43, -3.60%): does not beat, significantly worse (DM z -7.06) |
| rv_gauss | variance/nll | 6.2193 vs 6.2109 (-0.0084): does not beat, noise (DM z -0.22) | 6.4258 vs 6.4079 (-0.0178): does not beat, noise (DM z -0.43) | 6.5863 vs 6.5370 (-0.0493): does not beat, noise (DM z -1.13) |
| rv_gauss | variance/pit_ks | 0.0969 vs 0.0317 (-0.0652): does not beat, significantly worse (boot z -7.36) | 0.1013 vs 0.0352 (-0.0662): does not beat, significantly worse (boot z -6.52) | 0.0989 vs 0.0321 (-0.0669): does not beat, significantly worse (boot z -5.74) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4710 vs 0.4709 (+0.0001): beats, noise (boot z +0.01) | 0.4747 vs 0.4708 (+0.0039): beats, noise (boot z +0.62) | 0.4936 vs 0.4833 (+0.0103): beats, noise (boot z +1.59) |
| har | variance/crps | 69.88 vs 67.62 (-2.26, -3.34%): does not beat, significantly worse (DM z -10.55) | 85.66 vs 82.51 (-3.16, -3.83%): does not beat, significantly worse (DM z -9.88) | 98.71 vs 94.65 (-4.06, -4.29%): does not beat, significantly worse (DM z -9.40) |
| har | variance/nll | 6.2193 vs 6.1640 (-0.0553): does not beat, significantly worse (DM z -2.01) | 6.4258 vs 6.3525 (-0.0732): does not beat, significantly worse (DM z -2.10) | 6.5863 vs 6.4776 (-0.1088): does not beat, significantly worse (DM z -3.03) |
| har | variance/pit_ks | 0.0969 vs 0.0251 (-0.0719): does not beat, significantly worse (boot z -8.24) | 0.1013 vs 0.0237 (-0.0776): does not beat, significantly worse (boot z -7.29) | 0.0989 vs 0.0211 (-0.0778): does not beat, significantly worse (boot z -6.76) |
| har | variance/corr_var_err2_spearman | 0.4710 vs 0.4888 (-0.0178): does not beat, significantly worse (boot z -3.15) | 0.4747 vs 0.4863 (-0.0115): does not beat, noise (boot z -1.75) | 0.4936 vs 0.4975 (-0.0039): does not beat, noise (boot z -0.64) |

## Backtest (costs included)

- n_trades: 963
- total_return: 0.0033
- sharpe_net: 0.5716
- sharpe_gross: 0.5716
- sortino: 0.7939
- max_drawdown: 0.0492
- hit_rate: 0.5826
- hit_rate_gross: 0.5826
- profit_factor: 1.0072
- avg_hold_bars: 5.5857
- exposure: 0.3622
- turnover: 1944.6098
- fees_paid: 0.0000
- traded_notional: 19446019.5366
- breakeven_cost_bps: 0.0344
- gross_edge_per_trade_bps: 0.0448
- costs_paid: 0.0000
- gross_pnl: 33.4942
- net_pnl: 33.4942

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 71.6380, indicator 266.8906 (clip 20).
Clipped steps over the run: main 19.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8383 / 6.0962 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.8754 / 0.6878 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.5488 / 7.9343 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.7125 / 13.0425 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 21.3469 / 32.3748 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 22.1212 / 67.2029 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 27.7793 / 70.0459 | 6.0000 / 3.0000 | 14.0% / 7.0% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 71.6380 / 266.8906 | 10.0000 / 5.0000 | 23.3% / 11.6% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.956 (corr skip/tower=0.003), h1=0.991 (corr skip/tower=-0.189), h2=0.989 (corr skip/tower=-0.300).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3838, long_above 0.5001, short_below 0.4854, median 0.4937. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.33% | +0.57 | +4.92% | 963 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.48% .. +5.49%) | -0.27% | -0.48 | | |

The random null enters at the strategy's rate (0.1017 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 57% of its seeds on net return, 56% on net Sharpe and 57% on gross return.
