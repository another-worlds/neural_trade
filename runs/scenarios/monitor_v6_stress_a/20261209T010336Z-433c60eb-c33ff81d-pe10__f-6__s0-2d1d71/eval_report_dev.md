# Evaluation report - dev split - run `20261209T010336Z-433c60eb-c33ff81d-pe10__f-6__s0-2d1d71`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.2475 | 0.2282 | 0.2037 |
| accuracy | 0.5231 | 0.5245 | 0.5208 |
| balanced accuracy | 0.5193 | 0.5226 | 0.5172 |
| precision (up) | 0.5315 | 0.5461 | 0.5360 |
| recall / sensitivity (up) | 0.2671 | 0.2510 | 0.2211 |
| specificity (down) | 0.7715 | 0.7942 | 0.8133 |
| F1 (up) | 0.3555 | 0.3439 | 0.3130 |
| MCC | 0.0448 | 0.0539 | 0.0426 |
| AUC | 0.5167 | 0.5164 | 0.5129 |
| AUC unmasked (every bar that moved, no deadband) | 0.5120 | 0.5137 | 0.5113 |
| Brier | 0.2495 | 0.2497 | 0.2498 |
| ECE (positive class) | 0.0113 | 0.0136 | 0.0111 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1164 / 1026 / 3465 / 3194 | 1231 / 1023 / 3949 / 3674 | 1153 / 998 / 4347 / 4063 |
| Gaussian readout: calls up | 0.7673 | 0.7037 | 0.4942 |
| Gaussian readout: MCC | 0.0107 | -0.0091 | -0.0006 |
| Gaussian readout: AUC | 0.5036 | 0.4947 | 0.5113 |
| Gaussian readout: Brier | 0.2510 | 0.2505 | 0.2500 |
| Gaussian readout: ECE | 0.0228 | 0.0198 | 0.0149 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.86 | 125.72 | 142.54 |
| RMSE ($), raw heads | 106.19 | 128.42 | 145.98 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.98 | 88.64 | 101.75 |
| MAE ($), raw heads | 74.22 | 90.97 | 104.42 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0047 | -0.0036 | -0.0019 |
| skill vs zero, raw heads | -0.0302 | -0.0472 | -0.0509 |
| EV, served | -0.0019 | -0.0018 | -0.0016 |
| EV, raw heads | -0.0176 | -0.0327 | -0.0493 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0079 | -0.0008 | 0.0092 |
| corr, Spearman, raw heads | 0.0097 | 0.0011 | 0.0155 |
| mean predicted ($), served | 3.54 | 2.75 | 0.58 |
| mean predicted ($), raw heads | 9.53 | 11.83 | 2.67 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.7890 | 0.7213 | 0.4865 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.3716 | 0.2330 | 0.2172 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.22 | 67.10 | 76.86 |
| CRPSS vs constant variance | 0.0877 | 0.0845 | 0.0814 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 6.0371 | 6.2360 | 6.3752 |
| PIT KS | 0.1060 | 0.1086 | 0.1056 |
| var / err^2 Spearman | 0.2803 | 0.2805 | 0.2587 |
| coverage of the 90% interval | 0.8985 | 0.9002 | 0.9059 |
| width of the 90% interval ($) | 325.90 | 401.26 | 462.05 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0026 | [-0.0479, 0.0482] | NOISE |
| h1 | -0.0129 | [-0.0684, 0.0393] | NOISE |
| h2 | -0.0207 | [-0.0734, 0.0368] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.372 / h1 0.233 / h2 0.217) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7594 | 0.4654 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.6194 | 0.5812 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.4326 | 0.2686 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3365 | 0.4021 | 0.6136 | 0.2714 |
| expected if the two signs were independent | 0.3289 | 0.3670 | 0.5086 | 0.2201 |

- P(up) unanimity (all three horizons call the same side): 0.9468

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0448 vs 0.0439 (+0.0008): beats, noise (boot z +0.12) | 0.0539 vs 0.0607 (-0.0068): does not beat, noise (boot z -1.16) | 0.0426 vs 0.0425 (+0.0001): beats, noise (boot z +0.02) |
| logreg_lags | direction/auc | 0.5167 vs 0.5174 (-0.0007): does not beat, noise (boot z -0.25) | 0.5164 vs 0.5211 (-0.0047): does not beat, noise (boot z -1.34) | 0.5129 vs 0.5162 (-0.0033): does not beat, noise (boot z -0.76) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0001): beats, noise (DM z +0.29) | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +0.51) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.76) |
| logreg_lags | direction/ece_pos | 0.0113 vs 0.0087 (-0.0026): does not beat, noise (boot z -0.23) | 0.0136 vs 0.0184 (+0.0049): beats, noise (boot z +0.41) | 0.0111 vs 0.0215 (+0.0105): beats, noise (boot z +0.68) |
| logreg_lags | direction/acc | 0.5231 vs 0.5223 (+0.0008): beats, noise (DM z +0.26) | 0.5245 vs 0.5269 (-0.0024): does not beat, noise (DM z -1.02) | 0.5208 vs 0.5205 (+0.0003): beats, noise (DM z +0.11) |
| logreg_lags | direction/bal_acc | 0.5193 vs 0.5180 (+0.0013): beats, noise (boot z +0.43) | 0.5226 vs 0.5250 (-0.0023): does not beat, noise (boot z -0.98) | 0.5172 vs 0.5167 (+0.0004): beats, noise (boot z +0.18) |
| contrarian | direction/mcc | 0.0448 vs 0.0393 (+0.0055): beats, noise (boot z +0.21) | 0.0539 vs 0.0507 (+0.0031): beats, noise (boot z +0.11) | 0.0426 vs 0.0357 (+0.0069): beats, noise (boot z +0.23) |
| contrarian | direction/auc | 0.5167 vs 0.5289 (-0.0122): does not beat, noise (boot z -0.84) | 0.5164 vs 0.5290 (-0.0127): does not beat, noise (boot z -0.85) | 0.5129 vs 0.5191 (-0.0062): does not beat, noise (boot z -0.40) |
| contrarian | direction/brier | 0.2495 vs 0.2491 (-0.0004): does not beat, noise (DM z -1.20) | 0.2497 vs 0.2491 (-0.0006): does not beat, noise (DM z -1.42) | 0.2498 vs 0.2495 (-0.0003): does not beat, noise (DM z -0.59) |
| contrarian | direction/ece_pos | 0.0113 vs 0.0101 (-0.0012): does not beat, noise (boot z -0.16) | 0.0136 vs 0.0128 (-0.0007): does not beat, noise (boot z -0.08) | 0.0111 vs 0.0056 (-0.0054): does not beat, noise (boot z -0.71) |
| contrarian | direction/acc | 0.5231 vs 0.5210 (+0.0021): beats, noise (DM z +0.18) | 0.5245 vs 0.5256 (-0.0011): does not beat, noise (DM z -0.08) | 0.5208 vs 0.5187 (+0.0021): beats, noise (DM z +0.14) |
| contrarian | direction/bal_acc | 0.5193 vs 0.5189 (+0.0004): beats, noise (boot z +0.04) | 0.5226 vs 0.5250 (-0.0024): does not beat, noise (boot z -0.18) | 0.5172 vs 0.5175 (-0.0004): does not beat, noise (boot z -0.03) |
| class_prior | direction/mcc | 0.0448 vs 0.0000 (+0.0448): beats, noise (boot z +1.86) | 0.0539 vs 0.0000 (+0.0539): beats, noise (boot z +1.94) | 0.0426 vs 0.0000 (+0.0426): beats, noise (boot z +1.42) |
| class_prior | direction/auc | 0.5167 vs 0.5000 (+0.0167): beats, noise (boot z +1.11) | 0.5164 vs 0.5000 (+0.0164): beats, noise (boot z +0.95) | 0.5129 vs 0.5000 (+0.0129): beats, noise (boot z +0.68) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +1.20) | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.86) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.54) |
| class_prior | direction/ece_pos | 0.0113 vs 0.0035 (-0.0079): does not beat, noise (boot z -1.14) | 0.0136 vs 0.0002 (-0.0134): does not beat, noise (boot z -1.58) | 0.0111 vs 0.0021 (-0.0089): does not beat, noise (boot z -1.15) |
| class_prior | direction/acc | 0.5231 vs 0.5075 (+0.0156): beats, noise (DM z +1.25) | 0.5245 vs 0.5034 (+0.0211): beats, noise (DM z +1.57) | 0.5208 vs 0.5061 (+0.0147): beats, noise (DM z +1.07) |
| class_prior | direction/bal_acc | 0.5193 vs 0.5000 (+0.0193): beats, noise (boot z +1.89) | 0.5226 vs 0.5000 (+0.0226): beats (boot z +1.98) | 0.5172 vs 0.5000 (+0.0172): beats, noise (boot z +1.45) |
| zero_delta | delta/rmse | 104.86 vs 104.62 (-0.24, -0.23%): does not beat, noise (DM z -1.11) | 125.72 vs 125.50 (-0.23, -0.18%): does not beat, noise (DM z -1.11) | 142.54 vs 142.40 (-0.14, -0.10%): does not beat, noise (DM z -0.50) |
| zero_delta | delta/mae | 72.98 vs 72.82 (-0.16, -0.22%): does not beat, noise (DM z -1.27) | 88.64 vs 88.53 (-0.12, -0.13%): does not beat, noise (DM z -0.88) | 101.75 vs 101.73 (-0.01, -0.01%): does not beat, noise (DM z -0.08) |
| mean_delta | delta/rmse | 104.86 vs 104.64 (-0.22, -0.21%): does not beat, noise (DM z -1.04) | 125.72 vs 125.54 (-0.19, -0.15%): does not beat, noise (DM z -0.95) | 142.54 vs 142.47 (-0.07, -0.05%): does not beat, noise (DM z -0.26) |
| mean_delta | delta/mae | 72.98 vs 72.83 (-0.15, -0.21%): does not beat, noise (DM z -1.30) | 88.64 vs 88.54 (-0.10, -0.12%): does not beat, noise (DM z -0.85) | 101.75 vs 101.75 (-0.00, -0.00%): does not beat, noise (DM z -0.01) |
| const_var | variance/crps | 55.22 vs 60.52 (+5.31, +8.77%): beats (DM z +25.08) | 67.10 vs 73.28 (+6.19, +8.45%): beats (DM z +21.77) | 76.86 vs 83.67 (+6.81, +8.14%): beats (DM z +18.68) |
| const_var | variance/nll | 6.0371 vs 6.2182 (+0.1811): beats (DM z +18.80) | 6.2360 vs 6.4110 (+0.1749): beats (DM z +18.82) | 6.3752 vs 6.5428 (+0.1677): beats (DM z +17.10) |
| const_var | variance/pit_ks | 0.1060 vs 0.1580 (+0.0520): beats (boot z +15.55) | 0.1086 vs 0.1594 (+0.0508): beats (boot z +14.00) | 0.1056 vs 0.1590 (+0.0534): beats (boot z +20.58) |
| const_var | variance/corr_var_err2_spearman | 0.2803 vs 0.0000 (+0.2803): beats (boot z +11.26) | 0.2805 vs 0.0000 (+0.2805): beats (boot z +10.39) | 0.2587 vs 0.0000 (+0.2587): beats (boot z +8.40) |
| rv_gauss | variance/crps | 55.22 vs 53.56 (-1.66, -3.10%): does not beat, significantly worse (DM z -8.36) | 67.10 vs 64.99 (-2.10, -3.24%): does not beat, significantly worse (DM z -7.06) | 76.86 vs 74.54 (-2.33, -3.12%): does not beat, significantly worse (DM z -5.90) |
| rv_gauss | variance/nll | 6.0371 vs 6.0292 (-0.0079): does not beat, noise (DM z -0.33) | 6.2360 vs 6.2250 (-0.0110): does not beat, noise (DM z -0.41) | 6.3752 vs 6.3620 (-0.0132): does not beat, noise (DM z -0.43) |
| rv_gauss | variance/pit_ks | 0.1060 vs 0.0283 (-0.0777): does not beat, significantly worse (boot z -8.97) | 0.1086 vs 0.0281 (-0.0805): does not beat, significantly worse (boot z -8.63) | 0.1056 vs 0.0272 (-0.0783): does not beat, significantly worse (boot z -7.34) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2803 vs 0.2814 (-0.0012): does not beat, noise (boot z -0.13) | 0.2805 vs 0.2695 (+0.0110): beats, noise (boot z +1.02) | 0.2587 vs 0.2566 (+0.0021): beats, noise (boot z +0.19) |
| har | variance/crps | 55.22 vs 53.30 (-1.92, -3.60%): does not beat, significantly worse (DM z -10.78) | 67.10 vs 64.58 (-2.51, -3.89%): does not beat, significantly worse (DM z -9.60) | 76.86 vs 73.98 (-2.88, -3.89%): does not beat, significantly worse (DM z -8.53) |
| har | variance/nll | 6.0371 vs 5.9896 (-0.0475): does not beat, significantly worse (DM z -2.61) | 6.2360 vs 6.1769 (-0.0591): does not beat, significantly worse (DM z -2.98) | 6.3752 vs 6.3060 (-0.0692): does not beat, significantly worse (DM z -3.30) |
| har | variance/pit_ks | 0.1060 vs 0.0229 (-0.0831): does not beat, significantly worse (boot z -10.55) | 0.1086 vs 0.0220 (-0.0866): does not beat, significantly worse (boot z -12.52) | 0.1056 vs 0.0213 (-0.0843): does not beat, significantly worse (boot z -10.63) |
| har | variance/corr_var_err2_spearman | 0.2803 vs 0.3020 (-0.0217): does not beat, significantly worse (boot z -2.58) | 0.2805 vs 0.2984 (-0.0179): does not beat, noise (boot z -1.78) | 0.2587 vs 0.2894 (-0.0308): does not beat, significantly worse (boot z -2.66) |

## Backtest (costs included)

- n_trades: 282
- total_return: 0.0187
- sharpe_net: 3.1707
- sharpe_gross: 3.1707
- sortino: 4.4834
- max_drawdown: 0.0323
- hit_rate: 0.5284
- hit_rate_gross: 0.5284
- profit_factor: 1.0905
- avg_hold_bars: 13.9574
- exposure: 0.2651
- turnover: 571.7949
- fees_paid: 0.0000
- traded_notional: 5718149.6975
- breakeven_cost_bps: 0.6525
- gross_edge_per_trade_bps: 0.6777
- costs_paid: 0.0000
- gross_pnl: 186.5473
- net_pnl: 186.5473

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 38.7268, indicator 121.5906 (clip 20).
Clipped steps over the run: main 13.0000, indicator 13.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.6709 / 4.0894 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.9475 / 3.4683 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.9099 / 29.3007 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.8898 / 9.0687 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 20.1291 / 30.3705 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 38.7268 / 78.9655 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 34.7074 / 121.5906 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 28.9290 / 64.3052 | 8.0000 / 2.0000 | 18.6% / 4.7% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.939 (corr skip/tower=0.579), h1=0.926 (corr skip/tower=0.535), h2=0.897 (corr skip/tower=0.536).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5441, long_above 0.5064, short_below 0.4801, median 0.4899. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.87% | +3.17 | +3.23% | 282 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.77% .. +4.26%) | -0.28% | -0.60 | | |

The random null enters at the strategy's rate (0.0258 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 80% of its seeds on net return, 76% on net Sharpe and 80% on gross return.
