# Evaluation report - dev split - run `20261205T060220Z-c0d9ba12-440148b3-ratio_floor__f-6__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.2444 | 0.2250 | 0.2038 |
| accuracy | 0.5230 | 0.5245 | 0.5197 |
| balanced accuracy | 0.5192 | 0.5226 | 0.5161 |
| precision (up) | 0.5317 | 0.5468 | 0.5335 |
| recall / sensitivity (up) | 0.2639 | 0.2477 | 0.2201 |
| specificity (down) | 0.7744 | 0.7975 | 0.8122 |
| F1 (up) | 0.3527 | 0.3410 | 0.3116 |
| MCC | 0.0446 | 0.0541 | 0.0400 |
| AUC | 0.5166 | 0.5165 | 0.5128 |
| AUC unmasked (every bar that moved, no deadband) | 0.5119 | 0.5138 | 0.5112 |
| Brier | 0.2495 | 0.2497 | 0.2498 |
| ECE (positive class) | 0.0113 | 0.0137 | 0.0101 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1150 / 1013 / 3478 / 3208 | 1215 / 1007 / 3965 / 3690 | 1148 / 1004 / 4341 / 4068 |
| Gaussian readout: calls up | 0.7490 | 0.6800 | 0.4659 |
| Gaussian readout: MCC | 0.0046 | -0.0123 | 0.0015 |
| Gaussian readout: AUC | 0.4995 | 0.4925 | 0.5078 |
| Gaussian readout: Brier | 0.2510 | 0.2506 | 0.2500 |
| Gaussian readout: ECE | 0.0224 | 0.0221 | 0.0135 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.86 | 125.74 | 142.53 |
| RMSE ($), raw heads | 106.17 | 128.27 | 145.85 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.99 | 88.66 | 101.79 |
| MAE ($), raw heads | 74.21 | 90.84 | 104.51 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0046 | -0.0039 | -0.0018 |
| skill vs zero, raw heads | -0.0298 | -0.0446 | -0.0491 |
| EV, served | -0.0020 | -0.0021 | -0.0017 |
| EV, raw heads | -0.0180 | -0.0316 | -0.0487 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0061 | -0.0003 | 0.0086 |
| corr, Spearman, raw heads | 0.0026 | -0.0023 | 0.0103 |
| mean predicted ($), served | 3.36 | 2.82 | 0.20 |
| mean predicted ($), raw heads | 9.12 | 11.10 | 0.89 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.7707 | 0.6975 | 0.4555 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.3682 | 0.2543 | 0.2201 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.22 | 67.13 | 76.81 |
| CRPSS vs constant variance | 0.0877 | 0.0839 | 0.0820 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 6.0366 | 6.2368 | 6.3734 |
| PIT KS | 0.1055 | 0.1092 | 0.1041 |
| var / err^2 Spearman | 0.2793 | 0.2791 | 0.2607 |
| coverage of the 90% interval | 0.8972 | 0.9006 | 0.9057 |
| width of the 90% interval ($) | 325.03 | 401.70 | 461.47 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0004 | [-0.0506, 0.0472] | NOISE |
| h1 | -0.0136 | [-0.0689, 0.0381] | NOISE |
| h2 | -0.0193 | [-0.0727, 0.0388] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.368 / h1 0.254 / h2 0.220) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7484 | 0.5255 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.6245 | 0.5526 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.4290 | 0.2789 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3394 | 0.4171 | 0.6357 | 0.2749 |
| expected if the two signs were independent | 0.3385 | 0.3802 | 0.5284 | 0.2262 |

- P(up) unanimity (all three horizons call the same side): 0.9477

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0446 vs 0.0439 (+0.0007): beats, noise (boot z +0.10) | 0.0541 vs 0.0607 (-0.0066): does not beat, noise (boot z -1.18) | 0.0400 vs 0.0425 (-0.0025): does not beat, noise (boot z -0.38) |
| logreg_lags | direction/auc | 0.5166 vs 0.5174 (-0.0008): does not beat, noise (boot z -0.30) | 0.5165 vs 0.5211 (-0.0046): does not beat, noise (boot z -1.32) | 0.5128 vs 0.5162 (-0.0034): does not beat, noise (boot z -0.79) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0001): beats, noise (DM z +0.28) | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +0.51) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.75) |
| logreg_lags | direction/ece_pos | 0.0113 vs 0.0087 (-0.0026): does not beat, noise (boot z -0.23) | 0.0137 vs 0.0184 (+0.0047): beats, noise (boot z +0.40) | 0.0101 vs 0.0215 (+0.0115): beats, noise (boot z +0.76) |
| logreg_lags | direction/acc | 0.5230 vs 0.5223 (+0.0007): beats, noise (DM z +0.24) | 0.5245 vs 0.5269 (-0.0024): does not beat, noise (DM z -1.08) | 0.5197 vs 0.5205 (-0.0008): does not beat, noise (DM z -0.29) |
| logreg_lags | direction/bal_acc | 0.5192 vs 0.5180 (+0.0011): beats, noise (boot z +0.40) | 0.5226 vs 0.5250 (-0.0024): does not beat, noise (boot z -1.04) | 0.5161 vs 0.5167 (-0.0006): does not beat, noise (boot z -0.24) |
| contrarian | direction/mcc | 0.0446 vs 0.0393 (+0.0053): beats, noise (boot z +0.21) | 0.0541 vs 0.0507 (+0.0034): beats, noise (boot z +0.11) | 0.0400 vs 0.0357 (+0.0043): beats, noise (boot z +0.15) |
| contrarian | direction/auc | 0.5166 vs 0.5289 (-0.0123): does not beat, noise (boot z -0.84) | 0.5165 vs 0.5290 (-0.0125): does not beat, noise (boot z -0.84) | 0.5128 vs 0.5191 (-0.0063): does not beat, noise (boot z -0.41) |
| contrarian | direction/brier | 0.2495 vs 0.2491 (-0.0004): does not beat, noise (DM z -1.21) | 0.2497 vs 0.2491 (-0.0006): does not beat, noise (DM z -1.43) | 0.2498 vs 0.2495 (-0.0003): does not beat, noise (DM z -0.61) |
| contrarian | direction/ece_pos | 0.0113 vs 0.0101 (-0.0012): does not beat, noise (boot z -0.15) | 0.0137 vs 0.0128 (-0.0008): does not beat, noise (boot z -0.09) | 0.0101 vs 0.0056 (-0.0044): does not beat, noise (boot z -0.59) |
| contrarian | direction/acc | 0.5230 vs 0.5210 (+0.0020): beats, noise (DM z +0.17) | 0.5245 vs 0.5256 (-0.0011): does not beat, noise (DM z -0.08) | 0.5197 vs 0.5187 (+0.0010): beats, noise (DM z +0.07) |
| contrarian | direction/bal_acc | 0.5192 vs 0.5189 (+0.0003): beats, noise (boot z +0.02) | 0.5226 vs 0.5250 (-0.0024): does not beat, noise (boot z -0.18) | 0.5161 vs 0.5175 (-0.0014): does not beat, noise (boot z -0.11) |
| class_prior | direction/mcc | 0.0446 vs 0.0000 (+0.0446): beats, noise (boot z +1.85) | 0.0541 vs 0.0000 (+0.0541): beats, noise (boot z +1.95) | 0.0400 vs 0.0000 (+0.0400): beats, noise (boot z +1.33) |
| class_prior | direction/auc | 0.5166 vs 0.5000 (+0.0166): beats, noise (boot z +1.10) | 0.5165 vs 0.5000 (+0.0165): beats, noise (boot z +0.96) | 0.5128 vs 0.5000 (+0.0128): beats, noise (boot z +0.68) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +1.20) | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.87) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.53) |
| class_prior | direction/ece_pos | 0.0113 vs 0.0035 (-0.0079): does not beat, noise (boot z -1.14) | 0.0137 vs 0.0002 (-0.0135): does not beat, noise (boot z -1.58) | 0.0101 vs 0.0021 (-0.0079): does not beat, noise (boot z -1.06) |
| class_prior | direction/acc | 0.5230 vs 0.5075 (+0.0155): beats, noise (DM z +1.25) | 0.5245 vs 0.5034 (+0.0211): beats, noise (DM z +1.57) | 0.5197 vs 0.5061 (+0.0136): beats, noise (DM z +0.99) |
| class_prior | direction/bal_acc | 0.5192 vs 0.5000 (+0.0192): beats, noise (boot z +1.89) | 0.5226 vs 0.5000 (+0.0226): beats (boot z +2.00) | 0.5161 vs 0.5000 (+0.0161): beats, noise (boot z +1.36) |
| zero_delta | delta/rmse | 104.86 vs 104.62 (-0.24, -0.23%): does not beat, noise (DM z -1.14) | 125.74 vs 125.50 (-0.24, -0.20%): does not beat, noise (DM z -1.14) | 142.53 vs 142.40 (-0.13, -0.09%): does not beat, noise (DM z -0.48) |
| zero_delta | delta/mae | 72.99 vs 72.82 (-0.16, -0.22%): does not beat, noise (DM z -1.36) | 88.66 vs 88.53 (-0.13, -0.15%): does not beat, noise (DM z -0.96) | 101.79 vs 101.73 (-0.05, -0.05%): does not beat, noise (DM z -0.32) |
| mean_delta | delta/rmse | 104.86 vs 104.64 (-0.22, -0.21%): does not beat, noise (DM z -1.07) | 125.74 vs 125.54 (-0.20, -0.16%): does not beat, noise (DM z -0.99) | 142.53 vs 142.47 (-0.06, -0.04%): does not beat, noise (DM z -0.23) |
| mean_delta | delta/mae | 72.99 vs 72.83 (-0.16, -0.22%): does not beat, noise (DM z -1.40) | 88.66 vs 88.54 (-0.12, -0.14%): does not beat, noise (DM z -0.94) | 101.79 vs 101.75 (-0.04, -0.04%): does not beat, noise (DM z -0.24) |
| const_var | variance/crps | 55.22 vs 60.52 (+5.31, +8.77%): beats (DM z +25.40) | 67.13 vs 73.28 (+6.15, +8.39%): beats (DM z +21.72) | 76.81 vs 83.67 (+6.86, +8.20%): beats (DM z +18.80) |
| const_var | variance/nll | 6.0366 vs 6.2182 (+0.1816): beats (DM z +18.96) | 6.2368 vs 6.4110 (+0.1741): beats (DM z +18.95) | 6.3734 vs 6.5428 (+0.1694): beats (DM z +17.24) |
| const_var | variance/pit_ks | 0.1055 vs 0.1580 (+0.0525): beats (boot z +15.56) | 0.1092 vs 0.1594 (+0.0502): beats (boot z +13.89) | 0.1041 vs 0.1590 (+0.0549): beats (boot z +20.97) |
| const_var | variance/corr_var_err2_spearman | 0.2793 vs 0.0000 (+0.2793): beats (boot z +11.20) | 0.2791 vs 0.0000 (+0.2791): beats (boot z +10.31) | 0.2607 vs 0.0000 (+0.2607): beats (boot z +8.53) |
| rv_gauss | variance/crps | 55.22 vs 53.56 (-1.66, -3.10%): does not beat, significantly worse (DM z -8.33) | 67.13 vs 64.99 (-2.14, -3.30%): does not beat, significantly worse (DM z -7.12) | 76.81 vs 74.54 (-2.27, -3.05%): does not beat, significantly worse (DM z -5.77) |
| rv_gauss | variance/nll | 6.0366 vs 6.0292 (-0.0074): does not beat, noise (DM z -0.31) | 6.2368 vs 6.2250 (-0.0118): does not beat, noise (DM z -0.43) | 6.3734 vs 6.3620 (-0.0115): does not beat, noise (DM z -0.37) |
| rv_gauss | variance/pit_ks | 0.1055 vs 0.0283 (-0.0773): does not beat, significantly worse (boot z -8.92) | 0.1092 vs 0.0281 (-0.0811): does not beat, significantly worse (boot z -8.75) | 0.1041 vs 0.0272 (-0.0769): does not beat, significantly worse (boot z -7.24) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2793 vs 0.2814 (-0.0022): does not beat, noise (boot z -0.24) | 0.2791 vs 0.2695 (+0.0096): beats, noise (boot z +0.91) | 0.2607 vs 0.2566 (+0.0041): beats, noise (boot z +0.38) |
| har | variance/crps | 55.22 vs 53.30 (-1.92, -3.60%): does not beat, significantly worse (DM z -10.81) | 67.13 vs 64.58 (-2.55, -3.95%): does not beat, significantly worse (DM z -9.64) | 76.81 vs 73.98 (-2.83, -3.82%): does not beat, significantly worse (DM z -8.38) |
| har | variance/nll | 6.0366 vs 5.9896 (-0.0470): does not beat, significantly worse (DM z -2.57) | 6.2368 vs 6.1769 (-0.0599): does not beat, significantly worse (DM z -3.01) | 6.3734 vs 6.3060 (-0.0674): does not beat, significantly worse (DM z -3.22) |
| har | variance/pit_ks | 0.1055 vs 0.0229 (-0.0826): does not beat, significantly worse (boot z -10.50) | 0.1092 vs 0.0220 (-0.0872): does not beat, significantly worse (boot z -12.68) | 0.1041 vs 0.0213 (-0.0829): does not beat, significantly worse (boot z -10.60) |
| har | variance/corr_var_err2_spearman | 0.2793 vs 0.3020 (-0.0227): does not beat, significantly worse (boot z -2.69) | 0.2791 vs 0.2984 (-0.0192): does not beat, noise (boot z -1.93) | 0.2607 vs 0.2894 (-0.0287): does not beat, significantly worse (boot z -2.50) |

## Backtest (costs included)

- n_trades: 283
- total_return: 0.0173
- sharpe_net: 2.9481
- sharpe_gross: 2.9481
- sortino: 4.1638
- max_drawdown: 0.0333
- hit_rate: 0.5336
- hit_rate_gross: 0.5336
- profit_factor: 1.0834
- avg_hold_bars: 13.9541
- exposure: 0.2660
- turnover: 573.6115
- fees_paid: 0.0000
- traded_notional: 5736282.1007
- breakeven_cost_bps: 0.6034
- gross_edge_per_trade_bps: 0.6286
- costs_paid: 0.0000
- gross_pnl: 173.0655
- net_pnl: 173.0655

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 71.3497, indicator 327.3904 (clip 20).
Clipped steps over the run: main 15.0000, indicator 17.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.6847 / 6.8333 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.2327 / 16.8585 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.0957 / 9.5033 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.4121 / 36.0508 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.8430 / 25.6395 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.1788 / 46.1085 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 47.1726 / 181.6069 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 71.3497 / 327.3904 | 12.0000 / 7.0000 | 27.9% / 16.3% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.942 (corr skip/tower=0.575), h1=0.926 (corr skip/tower=0.548), h2=0.896 (corr skip/tower=0.543).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5446, long_above 0.5063, short_below 0.4803, median 0.4900. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.73% | +2.95 | +3.33% | 283 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.78% .. +4.25%) | -0.28% | -0.60 | | |

The random null enters at the strategy's rate (0.0260 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 78% of its seeds on net return, 74% on net Sharpe and 78% on gross return.
