# Evaluation report - dev split - run `20261205T162526Z-2e05c216-54f590b7-window_sigma_lr5e4__f-6__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.3891 | 0.3708 | 0.3489 |
| accuracy | 0.5173 | 0.5267 | 0.5321 |
| balanced accuracy | 0.5157 | 0.5258 | 0.5303 |
| precision (up) | 0.5126 | 0.5314 | 0.5373 |
| recall / sensitivity (up) | 0.4050 | 0.3967 | 0.3796 |
| specificity (down) | 0.6264 | 0.6549 | 0.6810 |
| F1 (up) | 0.4525 | 0.4543 | 0.4449 |
| MCC | 0.0322 | 0.0534 | 0.0636 |
| AUC | 0.5180 | 0.5242 | 0.5228 |
| AUC unmasked (every bar that moved, no deadband) | 0.5147 | 0.5199 | 0.5199 |
| Brier | 0.2496 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0014 | 0.0096 | 0.0159 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1765 / 1678 / 2813 / 2593 | 1946 / 1716 / 3256 / 2959 | 1980 / 1705 / 3640 / 3236 |
| Gaussian readout: calls up | 0.2964 | 0.3273 | 0.3126 |
| Gaussian readout: MCC | 0.0610 | 0.0598 | 0.0714 |
| Gaussian readout: AUC | 0.5349 | 0.5414 | 0.5469 |
| Gaussian readout: Brier | 0.2495 | 0.2493 | 0.2489 |
| Gaussian readout: ECE | 0.0207 | 0.0190 | 0.0180 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.60 | 125.45 | 142.45 |
| RMSE ($), raw heads | 104.85 | 126.16 | 144.08 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.78 | 88.42 | 101.67 |
| MAE ($), raw heads | 72.88 | 88.72 | 102.60 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0004 | 0.0008 | -0.0008 |
| skill vs zero, raw heads | -0.0045 | -0.0107 | -0.0238 |
| EV, served | 0.0002 | 0.0004 | -0.0015 |
| EV, raw heads | -0.0050 | -0.0115 | -0.0250 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0166 | 0.0207 | 0.0083 |
| corr, Spearman, raw heads | 0.0458 | 0.0596 | 0.0595 |
| mean predicted ($), served | -0.54 | -0.88 | -1.80 |
| mean predicted ($), raw heads | -1.81 | -4.26 | -6.28 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.2689 | 0.3159 | 0.3019 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.2977 | 0.2072 | 0.2870 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.78 | 65.34 | 74.91 |
| CRPSS vs constant variance | 0.1114 | 0.1084 | 0.1047 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 5.9836 | 6.1775 | 6.3161 |
| PIT KS | 0.0455 | 0.0525 | 0.0475 |
| var / err^2 Spearman | 0.2761 | 0.2686 | 0.2591 |
| coverage of the 90% interval | 0.8987 | 0.9013 | 0.9068 |
| width of the 90% interval ($) | 325.56 | 401.76 | 464.06 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0111 | [-0.0324, 0.0534] | NOISE |
| h1 | 0.0037 | [-0.0465, 0.0536] | NOISE |
| h2 | -0.0194 | [-0.0738, 0.0303] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.298 / h1 0.207 / h2 0.287) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8434 | 0.7040 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.7970 | 0.8800 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.6670 | 0.6194 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7268 | 0.7531 | 0.8001 | 0.6403 |
| expected if the two signs were independent | 0.5703 | 0.5575 | 0.5685 | 0.4471 |

- P(up) unanimity (all three horizons call the same side): 0.9220

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0322 vs 0.0439 (-0.0118): does not beat, noise (boot z -0.65) | 0.0534 vs 0.0607 (-0.0073): does not beat, noise (boot z -0.36) | 0.0636 vs 0.0425 (+0.0211): beats, noise (boot z +0.96) |
| logreg_lags | direction/auc | 0.5180 vs 0.5174 (+0.0006): beats, noise (boot z +0.15) | 0.5242 vs 0.5211 (+0.0031): beats, noise (boot z +0.69) | 0.5228 vs 0.5162 (+0.0067): beats, noise (boot z +1.33) |
| logreg_lags | direction/brier | 0.2496 vs 0.2497 (+0.0001): beats, noise (DM z +0.13) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +0.91) | 0.2495 vs 0.2506 (+0.0010): beats, noise (DM z +1.22) |
| logreg_lags | direction/ece_pos | 0.0014 vs 0.0087 (+0.0073): beats, noise (boot z +0.88) | 0.0096 vs 0.0184 (+0.0088): beats, noise (boot z +0.83) | 0.0159 vs 0.0215 (+0.0056): beats, noise (boot z +0.33) |
| logreg_lags | direction/acc | 0.5173 vs 0.5223 (-0.0050): does not beat, noise (DM z -0.51) | 0.5267 vs 0.5269 (-0.0002): does not beat, noise (DM z -0.02) | 0.5321 vs 0.5205 (+0.0116): beats, noise (DM z +1.06) |
| logreg_lags | direction/bal_acc | 0.5157 vs 0.5180 (-0.0023): does not beat, noise (boot z -0.28) | 0.5258 vs 0.5250 (+0.0009): beats, noise (boot z +0.09) | 0.5303 vs 0.5167 (+0.0136): beats, noise (boot z +1.34) |
| contrarian | direction/mcc | 0.0322 vs 0.0393 (-0.0071): does not beat, noise (boot z -0.31) | 0.0534 vs 0.0507 (+0.0027): beats, noise (boot z +0.10) | 0.0636 vs 0.0357 (+0.0279): beats, noise (boot z +1.15) |
| contrarian | direction/auc | 0.5180 vs 0.5289 (-0.0109): does not beat, noise (boot z -0.77) | 0.5242 vs 0.5290 (-0.0049): does not beat, noise (boot z -0.32) | 0.5228 vs 0.5191 (+0.0038): beats, noise (boot z +0.26) |
| contrarian | direction/brier | 0.2496 vs 0.2491 (-0.0005): does not beat, noise (DM z -1.03) | 0.2495 vs 0.2491 (-0.0004): does not beat, noise (DM z -0.75) | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.01) |
| contrarian | direction/ece_pos | 0.0014 vs 0.0101 (+0.0087): beats, noise (boot z +1.05) | 0.0096 vs 0.0128 (+0.0033): beats, noise (boot z +0.38) | 0.0159 vs 0.0056 (-0.0103): does not beat, noise (boot z -1.12) |
| contrarian | direction/acc | 0.5173 vs 0.5210 (-0.0036): does not beat, noise (DM z -0.33) | 0.5267 vs 0.5256 (+0.0011): beats, noise (DM z +0.09) | 0.5321 vs 0.5187 (+0.0134): beats, noise (DM z +1.14) |
| contrarian | direction/bal_acc | 0.5157 vs 0.5189 (-0.0032): does not beat, noise (boot z -0.29) | 0.5258 vs 0.5250 (+0.0008): beats, noise (boot z +0.07) | 0.5303 vs 0.5175 (+0.0128): beats, noise (boot z +1.10) |
| class_prior | direction/mcc | 0.0322 vs 0.0000 (+0.0322): beats, noise (boot z +1.33) | 0.0534 vs 0.0000 (+0.0534): beats, noise (boot z +1.90) | 0.0636 vs 0.0000 (+0.0636): beats (boot z +2.04) |
| class_prior | direction/auc | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.20) | 0.5242 vs 0.5000 (+0.0242): beats, noise (boot z +1.36) | 0.5228 vs 0.5000 (+0.0228): beats, noise (boot z +1.13) |
| class_prior | direction/brier | 0.2496 vs 0.2500 (+0.0003): beats, noise (DM z +0.56) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.79) | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +0.65) |
| class_prior | direction/ece_pos | 0.0014 vs 0.0035 (+0.0021): beats, noise (boot z +0.34) | 0.0096 vs 0.0002 (-0.0094): does not beat, noise (boot z -1.15) | 0.0159 vs 0.0021 (-0.0138): does not beat, noise (boot z -1.25) |
| class_prior | direction/acc | 0.5173 vs 0.5075 (+0.0098): beats, noise (DM z +0.62) | 0.5267 vs 0.5034 (+0.0233): beats, noise (DM z +1.35) | 0.5321 vs 0.5061 (+0.0260): beats, noise (DM z +1.43) |
| class_prior | direction/bal_acc | 0.5157 vs 0.5000 (+0.0157): beats, noise (boot z +1.33) | 0.5258 vs 0.5000 (+0.0258): beats, noise (boot z +1.91) | 0.5303 vs 0.5000 (+0.0303): beats (boot z +2.05) |
| zero_delta | delta/rmse | 104.60 vs 104.62 (+0.02, +0.02%): beats, noise (DM z +0.21) | 125.45 vs 125.50 (+0.05, +0.04%): beats, noise (DM z +0.38) | 142.45 vs 142.40 (-0.05, -0.04%): does not beat, noise (DM z -0.20) |
| zero_delta | delta/mae | 72.78 vs 72.82 (+0.05, +0.06%): beats, noise (DM z +0.88) | 88.42 vs 88.53 (+0.11, +0.12%): beats, noise (DM z +1.34) | 101.67 vs 101.73 (+0.06, +0.06%): beats, noise (DM z +0.36) |
| mean_delta | delta/rmse | 104.60 vs 104.64 (+0.04, +0.04%): beats, noise (DM z +0.43) | 125.45 vs 125.54 (+0.09, +0.07%): beats, noise (DM z +0.68) | 142.45 vs 142.47 (+0.01, +0.01%): beats, noise (DM z +0.04) |
| mean_delta | delta/mae | 72.78 vs 72.83 (+0.05, +0.07%): beats, noise (DM z +0.89) | 88.42 vs 88.54 (+0.12, +0.14%): beats, noise (DM z +1.30) | 101.67 vs 101.75 (+0.08, +0.07%): beats, noise (DM z +0.39) |
| const_var | variance/crps | 53.78 vs 60.52 (+6.74, +11.14%): beats (DM z +20.81) | 65.34 vs 73.28 (+7.95, +10.84%): beats (DM z +16.78) | 74.91 vs 83.67 (+8.76, +10.47%): beats (DM z +13.63) |
| const_var | variance/nll | 5.9836 vs 6.2182 (+0.2346): beats (DM z +11.75) | 6.1775 vs 6.4110 (+0.2334): beats (DM z +10.89) | 6.3161 vs 6.5428 (+0.2268): beats (DM z +9.27) |
| const_var | variance/pit_ks | 0.0455 vs 0.1580 (+0.1125): beats (boot z +16.87) | 0.0525 vs 0.1594 (+0.1069): beats (boot z +16.37) | 0.0475 vs 0.1590 (+0.1115): beats (boot z +13.90) |
| const_var | variance/corr_var_err2_spearman | 0.2761 vs 0.0000 (+0.2761): beats (boot z +11.26) | 0.2686 vs 0.0000 (+0.2686): beats (boot z +9.83) | 0.2591 vs 0.0000 (+0.2591): beats (boot z +8.42) |
| rv_gauss | variance/crps | 53.78 vs 53.56 (-0.22, -0.41%): does not beat, significantly worse (DM z -2.52) | 65.34 vs 64.99 (-0.35, -0.53%): does not beat, significantly worse (DM z -2.57) | 74.91 vs 74.54 (-0.38, -0.50%): does not beat, significantly worse (DM z -2.01) |
| rv_gauss | variance/nll | 5.9836 vs 6.0292 (+0.0456): beats (DM z +3.79) | 6.1775 vs 6.2250 (+0.0475): beats (DM z +3.34) | 6.3161 vs 6.3620 (+0.0459): beats (DM z +2.97) |
| rv_gauss | variance/pit_ks | 0.0455 vs 0.0283 (-0.0172): does not beat, significantly worse (boot z -2.32) | 0.0525 vs 0.0281 (-0.0244): does not beat, significantly worse (boot z -2.87) | 0.0475 vs 0.0272 (-0.0203): does not beat, significantly worse (boot z -2.13) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2761 vs 0.2814 (-0.0054): does not beat, noise (boot z -1.77) | 0.2686 vs 0.2695 (-0.0009): does not beat, noise (boot z -0.40) | 0.2591 vs 0.2566 (+0.0025): beats, noise (boot z +0.89) |
| har | variance/crps | 53.78 vs 53.30 (-0.48, -0.90%): does not beat, significantly worse (DM z -4.19) | 65.34 vs 64.58 (-0.75, -1.17%): does not beat, significantly worse (DM z -4.29) | 74.91 vs 73.98 (-0.93, -1.26%): does not beat, significantly worse (DM z -3.79) |
| har | variance/nll | 5.9836 vs 5.9896 (+0.0059): beats, noise (DM z +0.53) | 6.1775 vs 6.1769 (-0.0006): does not beat, noise (DM z -0.05) | 6.3161 vs 6.3060 (-0.0101): does not beat, noise (DM z -0.94) |
| har | variance/pit_ks | 0.0455 vs 0.0229 (-0.0226): does not beat, significantly worse (boot z -4.41) | 0.0525 vs 0.0220 (-0.0305): does not beat, significantly worse (boot z -6.19) | 0.0475 vs 0.0213 (-0.0263): does not beat, significantly worse (boot z -4.60) |
| har | variance/corr_var_err2_spearman | 0.2761 vs 0.3020 (-0.0259): does not beat, significantly worse (boot z -2.98) | 0.2686 vs 0.2984 (-0.0298): does not beat, significantly worse (boot z -3.19) | 0.2591 vs 0.2894 (-0.0303): does not beat, significantly worse (boot z -2.78) |

## Backtest (costs included)

- n_trades: 349
- total_return: 0.0423
- sharpe_net: 7.0213
- sharpe_gross: 7.0213
- sortino: 9.9061
- max_drawdown: 0.0258
- hit_rate: 0.5473
- hit_rate_gross: 0.5473
- profit_factor: 1.1908
- avg_hold_bars: 13.7393
- exposure: 0.3229
- turnover: 716.7842
- fees_paid: 0.0000
- traded_notional: 7168243.1359
- breakeven_cost_bps: 1.1804
- gross_edge_per_trade_bps: 1.2039
- costs_paid: 0.0000
- gross_pnl: 423.0558
- net_pnl: 423.0558

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 395.1707, indicator 610.5221 (clip 20).
Clipped steps over the run: main 4.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.4353 / 35.0796 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.6101 / 1.8723 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.3786 / 3.5940 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.1624 / 9.8472 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.2216 / 67.5143 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.2590 / 42.6842 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 395.1707 / 610.5221 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 50.4358 / 209.0415 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.979 (corr skip/tower=0.713), h1=0.981 (corr skip/tower=0.645), h2=0.969 (corr skip/tower=0.747).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3397, long_above 0.5162, short_below 0.4657, median 0.4903. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.23% | +7.02 | +2.58% | 349 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.61% .. +4.26%) | -0.20% | -0.35 | | |

The random null enters at the strategy's rate (0.0347 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 94% of its seeds on net return, 93% on net Sharpe and 94% on gross return.
