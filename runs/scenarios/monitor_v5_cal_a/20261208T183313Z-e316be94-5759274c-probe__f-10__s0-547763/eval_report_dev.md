# Evaluation report - dev split - run `20261208T183313Z-e316be94-5759274c-probe__f-10__s0-547763`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.1341 | 0.0395 | 0.0096 |
| accuracy | 0.5059 | 0.4936 | 0.4888 |
| balanced accuracy | 0.5102 | 0.5031 | 0.5000 |
| precision (up) | 0.5441 | 0.5497 | 0.5100 |
| recall / sensitivity (up) | 0.1442 | 0.0425 | 0.0096 |
| specificity (down) | 0.8763 | 0.9637 | 0.9904 |
| F1 (up) | 0.2280 | 0.0789 | 0.0188 |
| MCC | 0.0300 | 0.0160 | -0.0003 |
| AUC | 0.5211 | 0.5324 | 0.5489 |
| AUC unmasked (every bar that moved, no deadband) | 0.5143 | 0.5342 | 0.5409 |
| Brier | 0.2499 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0132 | 0.0104 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 635 / 532 / 3767 / 3768 | 210 / 172 / 4568 / 4730 | 51 / 49 / 5041 / 5276 |
| Gaussian readout: calls up | 0.5219 | 0.5504 | 0.5225 |
| Gaussian readout: MCC | -0.0019 | -0.0125 | -0.0079 |
| Gaussian readout: AUC | 0.4928 | 0.4857 | 0.4957 |
| Gaussian readout: Brier | 0.2504 | 0.2505 | 0.2500 |
| Gaussian readout: ECE | 0.0091 | 0.0137 | 0.0112 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.80 | 172.82 | 197.38 |
| RMSE ($), raw heads | 144.85 | 175.66 | 200.82 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.97 | 114.00 | 131.32 |
| MAE ($), raw heads | 95.25 | 116.73 | 133.82 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0024 | -0.0035 | -0.0004 |
| skill vs zero, raw heads | -0.0315 | -0.0367 | -0.0355 |
| EV, served | -0.0025 | -0.0036 | -0.0004 |
| EV, raw heads | -0.0317 | -0.0370 | -0.0359 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0361 | -0.0553 | -0.0408 |
| corr, Spearman, raw heads | -0.0192 | -0.0265 | 0.0001 |
| mean predicted ($), served | 0.51 | 0.70 | 0.06 |
| mean predicted ($), raw heads | 2.94 | 3.89 | 1.89 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.6080 | 0.6156 | 0.5359 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.1734 | 0.1811 | 0.0299 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.92 | 85.31 | 98.62 |
| CRPSS vs constant variance | 0.1383 | 0.1347 | 0.1312 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1666 | 0.1631 | 0.1661 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1616 | 0.1579 | 0.1606 |
| NLL | 6.2225 | 6.4189 | 6.5839 |
| PIT KS | 0.0962 | 0.0960 | 0.0966 |
| var / err^2 Spearman | 0.4710 | 0.4748 | 0.4930 |
| coverage of the 90% interval | 0.8805 | 0.8830 | 0.8933 |
| width of the 90% interval ($) | 390.17 | 480.84 | 559.92 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0081 | [-0.0245, 0.0379] | NOISE |
| h1 | 0.0500 | [0.0087, 0.0880] | WORKS |
| h2 | 0.0902 | [0.0418, 0.1360] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.173 / h1 0.181 / h2 0.030) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6547 | 0.6821 | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.5891 | 0.1143 | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.3317 | 0.0327 | 0.3260 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3988 | 0.3747 | 0.4666 | 0.2322 |
| expected if the two signs were independent | 0.4155 | 0.3915 | 0.4647 | 0.2367 |

- P(up) unanimity (all three horizons call the same side): 0.8915

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0300 vs 0.0327 (-0.0027): does not beat, noise (boot z -0.25) | 0.0160 vs 0.0296 (-0.0136): does not beat, noise (boot z -1.59) | -0.0003 vs 0.0107 (-0.0109): does not beat, noise (boot z -0.71) |
| logreg_lags | direction/auc | 0.5211 vs 0.5254 (-0.0043): does not beat, noise (boot z -1.44) | 0.5324 vs 0.5321 (+0.0003): beats, noise (boot z +0.06) | 0.5489 vs 0.5523 (-0.0034): does not beat, noise (boot z -0.45) |
| logreg_lags | direction/brier | 0.2499 vs 0.2501 (+0.0002): beats, noise (DM z +0.69) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0132 vs 0.0225 (+0.0093): beats, noise (boot z +1.74) | 0.0104 vs 0.0291 (+0.0188): beats (boot z +1.99) | 0.0114 vs 0.0299 (+0.0185): beats (boot z +1.98) |
| logreg_lags | direction/acc | 0.5059 vs 0.5040 (+0.0018): beats, noise (DM z +0.53) | 0.4936 vs 0.4961 (-0.0025): does not beat, noise (DM z -1.53) | 0.4888 vs 0.4912 (-0.0024): does not beat, noise (DM z -0.77) |
| logreg_lags | direction/bal_acc | 0.5102 vs 0.5090 (+0.0012): beats, noise (boot z +0.35) | 0.5031 vs 0.5056 (-0.0025): does not beat, noise (boot z -1.48) | 0.5000 vs 0.5019 (-0.0019): does not beat, noise (boot z -0.70) |
| contrarian | direction/mcc | 0.0300 vs 0.0307 (-0.0007): does not beat, noise (boot z -0.03) | 0.0160 vs 0.0375 (-0.0215): does not beat, noise (boot z -1.03) | -0.0003 vs 0.0584 (-0.0587): does not beat, significantly worse (boot z -3.47) |
| contrarian | direction/auc | 0.5211 vs 0.5223 (-0.0011): does not beat, noise (boot z -0.09) | 0.5324 vs 0.5451 (-0.0127): does not beat, noise (boot z -1.24) | 0.5489 vs 0.5628 (-0.0139): does not beat, noise (boot z -0.93) |
| contrarian | direction/brier | 0.2499 vs 0.2502 (+0.0004): beats, noise (DM z +1.24) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.49) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.14) |
| contrarian | direction/ece_pos | 0.0132 vs 0.0223 (+0.0091): beats, noise (boot z +1.54) | 0.0104 vs 0.0277 (+0.0174): beats, noise (boot z +1.84) | 0.0114 vs 0.0277 (+0.0163): beats (boot z +2.08) |
| contrarian | direction/acc | 0.5059 vs 0.4964 (+0.0094): beats, noise (DM z +1.44) | 0.4936 vs 0.4923 (+0.0013): beats, noise (DM z +0.44) | 0.4888 vs 0.4949 (-0.0060): does not beat, significantly worse (DM z -2.73) |
| contrarian | direction/bal_acc | 0.5102 vs 0.5023 (+0.0079): beats, noise (boot z +1.25) | 0.5031 vs 0.5025 (+0.0006): beats, noise (boot z +0.21) | 0.5000 vs 0.5060 (-0.0060): does not beat, significantly worse (boot z -2.79) |
| class_prior | direction/mcc | 0.0300 vs 0.0000 (+0.0300): beats, noise (boot z +1.64) | 0.0160 vs 0.0000 (+0.0160): beats, noise (boot z +1.08) | -0.0003 vs 0.0000 (-0.0003): does not beat, noise (boot z -0.02) |
| class_prior | direction/auc | 0.5211 vs 0.5000 (+0.0211): beats (boot z +1.98) | 0.5324 vs 0.5000 (+0.0324): beats (boot z +2.63) | 0.5489 vs 0.5000 (+0.0489): beats (boot z +3.02) |
| class_prior | direction/brier | 0.2499 vs 0.2504 (+0.0006): beats (DM z +1.99) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0132 vs 0.0220 (+0.0089): beats, noise (boot z +1.45) | 0.0104 vs 0.0274 (+0.0170): beats, noise (boot z +1.77) | 0.0114 vs 0.0272 (+0.0158): beats, noise (boot z +1.84) |
| class_prior | direction/acc | 0.5059 vs 0.4940 (+0.0118): beats, noise (DM z +1.80) | 0.4936 vs 0.4897 (+0.0039): beats, noise (DM z +1.26) | 0.4888 vs 0.4886 (+0.0002): beats, noise (DM z +0.12) |
| class_prior | direction/bal_acc | 0.5102 vs 0.5000 (+0.0102): beats, noise (boot z +1.65) | 0.5031 vs 0.5000 (+0.0031): beats, noise (boot z +1.09) | 0.5000 vs 0.5000 (-0.0000): does not beat, noise (boot z -0.02) |
| zero_delta | delta/rmse | 142.80 vs 142.63 (-0.17, -0.12%): does not beat, noise (DM z -1.66) | 172.82 vs 172.52 (-0.30, -0.17%): does not beat, significantly worse (DM z -1.97) | 197.38 vs 197.34 (-0.04, -0.02%): does not beat, noise (DM z -1.09) |
| zero_delta | delta/mae | 92.97 vs 92.83 (-0.14, -0.15%): does not beat, significantly worse (DM z -2.01) | 114.00 vs 113.81 (-0.19, -0.17%): does not beat, noise (DM z -1.90) | 131.32 vs 131.31 (-0.01, -0.01%): does not beat, noise (DM z -0.57) |
| mean_delta | delta/rmse | 142.80 vs 142.87 (+0.08, +0.05%): beats, noise (DM z +0.54) | 172.82 vs 172.98 (+0.16, +0.09%): beats, noise (DM z +0.64) | 197.38 vs 198.05 (+0.67, +0.34%): beats, noise (DM z +1.70) |
| mean_delta | delta/mae | 92.97 vs 93.12 (+0.15, +0.17%): beats, noise (DM z +0.98) | 114.00 vs 114.38 (+0.37, +0.33%): beats, noise (DM z +1.41) | 131.32 vs 132.08 (+0.76, +0.58%): beats (DM z +2.20) |
| const_var | variance/crps | 69.92 vs 81.14 (+11.22, +13.83%): beats (DM z +27.09) | 85.31 vs 98.59 (+13.28, +13.47%): beats (DM z +20.95) | 98.62 vs 113.51 (+14.90, +13.12%): beats (DM z +19.58) |
| const_var | variance/nll | 6.2225 vs 6.5293 (+0.3068): beats (DM z +18.77) | 6.4189 vs 6.7201 (+0.3012): beats (DM z +15.81) | 6.5839 vs 6.8607 (+0.2767): beats (DM z +14.45) |
| const_var | variance/pit_ks | 0.0962 vs 0.1771 (+0.0808): beats (boot z +8.72) | 0.0960 vs 0.1768 (+0.0809): beats (boot z +6.92) | 0.0966 vs 0.1837 (+0.0871): beats (boot z +9.29) |
| const_var | variance/corr_var_err2_spearman | 0.4710 vs 0.0000 (+0.4710): beats (boot z +20.82) | 0.4748 vs 0.0000 (+0.4748): beats (boot z +19.73) | 0.4930 vs 0.0000 (+0.4930): beats (boot z +19.43) |
| rv_gauss | variance/crps | 69.92 vs 68.03 (-1.89, -2.78%): does not beat, significantly worse (DM z -8.16) | 85.31 vs 83.02 (-2.29, -2.76%): does not beat, significantly worse (DM z -6.98) | 98.62 vs 95.28 (-3.33, -3.50%): does not beat, significantly worse (DM z -6.99) |
| rv_gauss | variance/nll | 6.2225 vs 6.2109 (-0.0116): does not beat, noise (DM z -0.30) | 6.4189 vs 6.4079 (-0.0109): does not beat, noise (DM z -0.27) | 6.5839 vs 6.5370 (-0.0469): does not beat, noise (DM z -1.07) |
| rv_gauss | variance/pit_ks | 0.0962 vs 0.0317 (-0.0645): does not beat, significantly worse (boot z -7.08) | 0.0960 vs 0.0352 (-0.0608): does not beat, significantly worse (boot z -5.95) | 0.0966 vs 0.0321 (-0.0645): does not beat, significantly worse (boot z -5.55) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4710 vs 0.4709 (+0.0001): beats, noise (boot z +0.02) | 0.4748 vs 0.4708 (+0.0040): beats, noise (boot z +0.60) | 0.4930 vs 0.4833 (+0.0097): beats, noise (boot z +1.35) |
| har | variance/crps | 69.92 vs 67.62 (-2.30, -3.40%): does not beat, significantly worse (DM z -10.66) | 85.31 vs 82.51 (-2.80, -3.39%): does not beat, significantly worse (DM z -9.43) | 98.62 vs 94.65 (-3.96, -4.19%): does not beat, significantly worse (DM z -9.37) |
| har | variance/nll | 6.2225 vs 6.1640 (-0.0585): does not beat, significantly worse (DM z -2.15) | 6.4189 vs 6.3525 (-0.0664): does not beat, noise (DM z -1.92) | 6.5839 vs 6.4776 (-0.1064): does not beat, significantly worse (DM z -2.95) |
| har | variance/pit_ks | 0.0962 vs 0.0251 (-0.0711): does not beat, significantly worse (boot z -7.84) | 0.0960 vs 0.0237 (-0.0722): does not beat, significantly worse (boot z -6.72) | 0.0966 vs 0.0211 (-0.0755): does not beat, significantly worse (boot z -6.57) |
| har | variance/corr_var_err2_spearman | 0.4710 vs 0.4888 (-0.0177): does not beat, significantly worse (boot z -3.14) | 0.4748 vs 0.4863 (-0.0115): does not beat, noise (boot z -1.78) | 0.4930 vs 0.4975 (-0.0044): does not beat, noise (boot z -0.69) |

## Backtest (costs included)

- n_trades: 980
- total_return: 0.0073
- sharpe_net: 1.0814
- sharpe_gross: 1.0814
- sortino: 1.5079
- max_drawdown: 0.0411
- hit_rate: 0.5745
- hit_rate_gross: 0.5745
- profit_factor: 1.0158
- avg_hold_bars: 5.5092
- exposure: 0.3635
- turnover: 1985.2180
- fees_paid: 0.0000
- traded_notional: 19852143.0585
- breakeven_cost_bps: 0.0739
- gross_edge_per_trade_bps: 0.0841
- costs_paid: 0.0000
- gross_pnl: 73.3833
- net_pnl: 73.3833

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 47.1471, indicator 83.8270 (clip 20).
Clipped steps over the run: main 14.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8083 / 8.7225 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.8979 / 0.7771 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.7325 / 6.2177 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.2713 / 5.9505 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.6964 / 56.4609 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 47.1471 / 83.8270 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 24.6094 / 29.3269 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 37.3311 / 52.1524 | 8.0000 / 2.0000 | 18.6% / 4.7% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.956 (corr skip/tower=0.025), h1=0.991 (corr skip/tower=-0.217), h2=1.009 (corr skip/tower=-0.365).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.369, long_above 0.4999, short_below 0.4859, median 0.4936. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.73% | +1.08 | +4.11% | 980 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.15% .. +5.87%) | -0.21% | -0.39 | | |

The random null enters at the strategy's rate (0.1037 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 61% of its seeds on net return, 60% on net Sharpe and 61% on gross return.
