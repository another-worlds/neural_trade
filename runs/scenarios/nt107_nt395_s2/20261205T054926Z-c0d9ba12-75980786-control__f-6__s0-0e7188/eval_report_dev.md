# Evaluation report - dev split - run `20261205T054926Z-c0d9ba12-75980786-control__f-6__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.2458 | 0.2256 | 0.1998 |
| accuracy | 0.5230 | 0.5249 | 0.5203 |
| balanced accuracy | 0.5192 | 0.5230 | 0.5166 |
| precision (up) | 0.5315 | 0.5476 | 0.5355 |
| recall / sensitivity (up) | 0.2653 | 0.2487 | 0.2166 |
| specificity (down) | 0.7731 | 0.7973 | 0.8167 |
| F1 (up) | 0.3539 | 0.3421 | 0.3085 |
| MCC | 0.0445 | 0.0550 | 0.0416 |
| AUC | 0.5167 | 0.5164 | 0.5130 |
| AUC unmasked (every bar that moved, no deadband) | 0.5120 | 0.5137 | 0.5114 |
| Brier | 0.2495 | 0.2497 | 0.2498 |
| ECE (positive class) | 0.0112 | 0.0141 | 0.0108 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1156 / 1019 / 3472 / 3202 | 1220 / 1008 / 3964 / 3685 | 1130 / 980 / 4365 / 4086 |
| Gaussian readout: calls up | 0.7359 | 0.6505 | 0.4400 |
| Gaussian readout: MCC | 0.0087 | -0.0160 | 0.0038 |
| Gaussian readout: AUC | 0.5037 | 0.4944 | 0.5117 |
| Gaussian readout: Brier | 0.2509 | 0.2506 | 0.2499 |
| Gaussian readout: ECE | 0.0217 | 0.0240 | 0.0125 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.85 | 125.74 | 142.50 |
| RMSE ($), raw heads | 106.00 | 128.13 | 145.64 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.97 | 88.65 | 101.75 |
| MAE ($), raw heads | 74.02 | 90.65 | 104.27 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0045 | -0.0039 | -0.0014 |
| skill vs zero, raw heads | -0.0267 | -0.0423 | -0.0460 |
| EV, served | -0.0020 | -0.0023 | -0.0016 |
| EV, raw heads | -0.0166 | -0.0322 | -0.0466 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0099 | -0.0015 | 0.0105 |
| corr, Spearman, raw heads | 0.0084 | -0.0004 | 0.0156 |
| mean predicted ($), served | 3.29 | 2.49 | -0.28 |
| mean predicted ($), raw heads | 8.27 | 9.44 | -1.23 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.7590 | 0.6688 | 0.4297 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.3978 | 0.2635 | 0.2262 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.19 | 67.05 | 76.82 |
| CRPSS vs constant variance | 0.0881 | 0.0851 | 0.0819 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1194 | 0.1187 | 0.1158 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1151 | 0.1132 | 0.1092 |
| NLL | 6.0362 | 6.2344 | 6.3743 |
| PIT KS | 0.1049 | 0.1068 | 0.1036 |
| var / err^2 Spearman | 0.2804 | 0.2811 | 0.2597 |
| coverage of the 90% interval | 0.8982 | 0.9003 | 0.9053 |
| width of the 90% interval ($) | 325.68 | 401.37 | 461.82 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0016 | [-0.0480, 0.0483] | NOISE |
| h1 | -0.0136 | [-0.0691, 0.0388] | NOISE |
| h2 | -0.0191 | [-0.0706, 0.0386] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.398 / h1 0.264 / h2 0.226) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7446 | 0.5174 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.6463 | 0.5691 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.4461 | 0.2859 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3531 | 0.4412 | 0.6559 | 0.2842 |
| expected if the two signs were independent | 0.3459 | 0.3977 | 0.5453 | 0.2309 |

- P(up) unanimity (all three horizons call the same side): 0.9459

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0445 vs 0.0439 (+0.0006): beats, noise (boot z +0.09) | 0.0550 vs 0.0607 (-0.0057): does not beat, noise (boot z -0.98) | 0.0416 vs 0.0425 (-0.0009): does not beat, noise (boot z -0.15) |
| logreg_lags | direction/auc | 0.5167 vs 0.5174 (-0.0007): does not beat, noise (boot z -0.26) | 0.5164 vs 0.5211 (-0.0047): does not beat, noise (boot z -1.34) | 0.5130 vs 0.5162 (-0.0032): does not beat, noise (boot z -0.72) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0001): beats, noise (DM z +0.29) | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +0.51) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.75) |
| logreg_lags | direction/ece_pos | 0.0112 vs 0.0087 (-0.0025): does not beat, noise (boot z -0.22) | 0.0141 vs 0.0184 (+0.0043): beats, noise (boot z +0.36) | 0.0108 vs 0.0215 (+0.0107): beats, noise (boot z +0.71) |
| logreg_lags | direction/acc | 0.5230 vs 0.5223 (+0.0007): beats, noise (DM z +0.23) | 0.5249 vs 0.5269 (-0.0020): does not beat, noise (DM z -0.86) | 0.5203 vs 0.5205 (-0.0002): does not beat, noise (DM z -0.08) |
| logreg_lags | direction/bal_acc | 0.5192 vs 0.5180 (+0.0012): beats, noise (boot z +0.39) | 0.5230 vs 0.5250 (-0.0020): does not beat, noise (boot z -0.83) | 0.5166 vs 0.5167 (-0.0001): does not beat, noise (boot z -0.04) |
| contrarian | direction/mcc | 0.0445 vs 0.0393 (+0.0052): beats, noise (boot z +0.21) | 0.0550 vs 0.0507 (+0.0043): beats, noise (boot z +0.15) | 0.0416 vs 0.0357 (+0.0059): beats, noise (boot z +0.20) |
| contrarian | direction/auc | 0.5167 vs 0.5289 (-0.0122): does not beat, noise (boot z -0.84) | 0.5164 vs 0.5290 (-0.0127): does not beat, noise (boot z -0.85) | 0.5130 vs 0.5191 (-0.0061): does not beat, noise (boot z -0.39) |
| contrarian | direction/brier | 0.2495 vs 0.2491 (-0.0004): does not beat, noise (DM z -1.21) | 0.2497 vs 0.2491 (-0.0006): does not beat, noise (DM z -1.43) | 0.2498 vs 0.2495 (-0.0003): does not beat, noise (DM z -0.59) |
| contrarian | direction/ece_pos | 0.0112 vs 0.0101 (-0.0011): does not beat, noise (boot z -0.14) | 0.0141 vs 0.0128 (-0.0013): does not beat, noise (boot z -0.14) | 0.0108 vs 0.0056 (-0.0052): does not beat, noise (boot z -0.68) |
| contrarian | direction/acc | 0.5230 vs 0.5210 (+0.0020): beats, noise (DM z +0.17) | 0.5249 vs 0.5256 (-0.0007): does not beat, noise (DM z -0.05) | 0.5203 vs 0.5187 (+0.0016): beats, noise (DM z +0.11) |
| contrarian | direction/bal_acc | 0.5192 vs 0.5189 (+0.0003): beats, noise (boot z +0.03) | 0.5230 vs 0.5250 (-0.0020): does not beat, noise (boot z -0.15) | 0.5166 vs 0.5175 (-0.0009): does not beat, noise (boot z -0.07) |
| class_prior | direction/mcc | 0.0445 vs 0.0000 (+0.0445): beats, noise (boot z +1.85) | 0.0550 vs 0.0000 (+0.0550): beats (boot z +1.98) | 0.0416 vs 0.0000 (+0.0416): beats, noise (boot z +1.39) |
| class_prior | direction/auc | 0.5167 vs 0.5000 (+0.0167): beats, noise (boot z +1.11) | 0.5164 vs 0.5000 (+0.0164): beats, noise (boot z +0.95) | 0.5130 vs 0.5000 (+0.0130): beats, noise (boot z +0.69) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +1.19) | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.87) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.56) |
| class_prior | direction/ece_pos | 0.0112 vs 0.0035 (-0.0078): does not beat, noise (boot z -1.13) | 0.0141 vs 0.0002 (-0.0139): does not beat, noise (boot z -1.61) | 0.0108 vs 0.0021 (-0.0087): does not beat, noise (boot z -1.14) |
| class_prior | direction/acc | 0.5230 vs 0.5075 (+0.0155): beats, noise (DM z +1.25) | 0.5249 vs 0.5034 (+0.0215): beats, noise (DM z +1.60) | 0.5203 vs 0.5061 (+0.0142): beats, noise (DM z +1.05) |
| class_prior | direction/bal_acc | 0.5192 vs 0.5000 (+0.0192): beats, noise (boot z +1.88) | 0.5230 vs 0.5000 (+0.0230): beats (boot z +2.02) | 0.5166 vs 0.5000 (+0.0166): beats, noise (boot z +1.42) |
| zero_delta | delta/rmse | 104.85 vs 104.62 (-0.23, -0.22%): does not beat, noise (DM z -1.00) | 125.74 vs 125.50 (-0.25, -0.20%): does not beat, noise (DM z -1.10) | 142.50 vs 142.40 (-0.10, -0.07%): does not beat, noise (DM z -0.37) |
| zero_delta | delta/mae | 72.97 vs 72.82 (-0.15, -0.21%): does not beat, noise (DM z -1.20) | 88.65 vs 88.53 (-0.13, -0.14%): does not beat, noise (DM z -0.90) | 101.75 vs 101.73 (-0.02, -0.02%): does not beat, noise (DM z -0.10) |
| mean_delta | delta/rmse | 104.85 vs 104.64 (-0.21, -0.20%): does not beat, noise (DM z -0.93) | 125.74 vs 125.54 (-0.20, -0.16%): does not beat, noise (DM z -0.94) | 142.50 vs 142.47 (-0.04, -0.02%): does not beat, noise (DM z -0.13) |
| mean_delta | delta/mae | 72.97 vs 72.83 (-0.14, -0.20%): does not beat, noise (DM z -1.22) | 88.65 vs 88.54 (-0.11, -0.13%): does not beat, noise (DM z -0.85) | 101.75 vs 101.75 (-0.01, -0.01%): does not beat, noise (DM z -0.03) |
| const_var | variance/crps | 55.19 vs 60.52 (+5.33, +8.81%): beats (DM z +25.13) | 67.05 vs 73.28 (+6.24, +8.51%): beats (DM z +21.65) | 76.82 vs 83.67 (+6.86, +8.19%): beats (DM z +18.78) |
| const_var | variance/nll | 6.0362 vs 6.2182 (+0.1820): beats (DM z +18.87) | 6.2344 vs 6.4110 (+0.1766): beats (DM z +18.70) | 6.3743 vs 6.5428 (+0.1686): beats (DM z +17.15) |
| const_var | variance/pit_ks | 0.1049 vs 0.1580 (+0.0531): beats (boot z +15.91) | 0.1068 vs 0.1594 (+0.0526): beats (boot z +15.08) | 0.1036 vs 0.1590 (+0.0555): beats (boot z +20.93) |
| const_var | variance/corr_var_err2_spearman | 0.2804 vs 0.0000 (+0.2804): beats (boot z +11.28) | 0.2811 vs 0.0000 (+0.2811): beats (boot z +10.38) | 0.2597 vs 0.0000 (+0.2597): beats (boot z +8.43) |
| rv_gauss | variance/crps | 55.19 vs 53.56 (-1.63, -3.05%): does not beat, significantly worse (DM z -8.20) | 67.05 vs 64.99 (-2.06, -3.16%): does not beat, significantly worse (DM z -6.93) | 76.82 vs 74.54 (-2.28, -3.06%): does not beat, significantly worse (DM z -5.77) |
| rv_gauss | variance/nll | 6.0362 vs 6.0292 (-0.0070): does not beat, noise (DM z -0.30) | 6.2344 vs 6.2250 (-0.0094): does not beat, noise (DM z -0.35) | 6.3743 vs 6.3620 (-0.0123): does not beat, noise (DM z -0.40) |
| rv_gauss | variance/pit_ks | 0.1049 vs 0.0283 (-0.0766): does not beat, significantly worse (boot z -8.82) | 0.1068 vs 0.0281 (-0.0786): does not beat, significantly worse (boot z -8.49) | 0.1036 vs 0.0272 (-0.0763): does not beat, significantly worse (boot z -7.24) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2804 vs 0.2814 (-0.0010): does not beat, noise (boot z -0.11) | 0.2811 vs 0.2695 (+0.0116): beats, noise (boot z +1.09) | 0.2597 vs 0.2566 (+0.0031): beats, noise (boot z +0.29) |
| har | variance/crps | 55.19 vs 53.30 (-1.89, -3.55%): does not beat, significantly worse (DM z -10.59) | 67.05 vs 64.58 (-2.46, -3.82%): does not beat, significantly worse (DM z -9.45) | 76.82 vs 73.98 (-2.84, -3.83%): does not beat, significantly worse (DM z -8.37) |
| har | variance/nll | 6.0362 vs 5.9896 (-0.0466): does not beat, significantly worse (DM z -2.56) | 6.2344 vs 6.1769 (-0.0575): does not beat, significantly worse (DM z -2.92) | 6.3743 vs 6.3060 (-0.0683): does not beat, significantly worse (DM z -3.26) |
| har | variance/pit_ks | 0.1049 vs 0.0229 (-0.0820): does not beat, significantly worse (boot z -10.39) | 0.1068 vs 0.0220 (-0.0847): does not beat, significantly worse (boot z -12.49) | 0.1036 vs 0.0213 (-0.0823): does not beat, significantly worse (boot z -10.78) |
| har | variance/corr_var_err2_spearman | 0.2804 vs 0.3020 (-0.0216): does not beat, significantly worse (boot z -2.55) | 0.2811 vs 0.2984 (-0.0172): does not beat, noise (boot z -1.72) | 0.2597 vs 0.2894 (-0.0297): does not beat, significantly worse (boot z -2.60) |

## Backtest (costs included)

- n_trades: 287
- total_return: 0.0238
- sharpe_net: 3.9975
- sharpe_gross: 3.9975
- sortino: 5.6648
- max_drawdown: 0.0323
- hit_rate: 0.5366
- hit_rate_gross: 0.5366
- profit_factor: 1.1147
- avg_hold_bars: 13.9268
- exposure: 0.2692
- turnover: 583.9171
- fees_paid: 0.0000
- traded_notional: 5839332.0098
- breakeven_cost_bps: 0.8151
- gross_edge_per_trade_bps: 0.8417
- costs_paid: 0.0000
- gross_pnl: 237.9907
- net_pnl: 237.9907

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 110.7688, indicator 207.3320 (clip 20).
Clipped steps over the run: main 10.0000, indicator 22.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.6709 / 6.3814 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.9016 / 3.1963 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.7057 / 2.8315 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.1800 / 36.0372 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 19.5689 / 38.8372 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 25.6191 / 61.0954 | 2.0000 / 7.0000 | 4.7% / 16.3% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 18.2004 / 40.1795 | 0.0000 / 7.0000 | 0.0% / 16.3% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 110.7688 / 207.3320 | 7.0000 / 4.0000 | 16.3% / 9.3% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.941 (corr skip/tower=0.577), h1=0.929 (corr skip/tower=0.529), h2=0.899 (corr skip/tower=0.543).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5403, long_above 0.5063, short_below 0.4803, median 0.4900. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.38% | +4.00 | +3.23% | 287 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.56% .. +4.31%) | -0.25% | -0.53 | | |

The random null enters at the strategy's rate (0.0264 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 87% of its seeds on net return, 81% on net Sharpe and 87% on gross return.
