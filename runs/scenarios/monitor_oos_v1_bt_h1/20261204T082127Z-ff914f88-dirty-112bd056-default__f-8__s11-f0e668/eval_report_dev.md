# Evaluation report - dev split - run `20261204T082127Z-ff914f88-dirty-112bd056-default__f-8__s11-f0e668`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10887 | 11630 | 12191 |
| n_eff of the scored moves (n scored // bars ahead) | 1088 | 775 | 609 |
| true up-rate | 0.4989 | 0.4930 | 0.4895 |
| calls up (predicted up-rate) | 0.6005 | 0.6419 | 0.6631 |
| accuracy | 0.5148 | 0.5120 | 0.5137 |
| balanced accuracy | 0.5150 | 0.5140 | 0.5172 |
| precision (up) | 0.5115 | 0.5040 | 0.5025 |
| recall / sensitivity (up) | 0.6156 | 0.6561 | 0.6806 |
| specificity (down) | 0.4145 | 0.3719 | 0.3537 |
| F1 (up) | 0.5587 | 0.5700 | 0.5781 |
| MCC | 0.0307 | 0.0292 | 0.0363 |
| AUC | 0.5203 | 0.5284 | 0.5314 |
| AUC unmasked (every bar that moved, no deadband) | 0.5233 | 0.5238 | 0.5297 |
| Brier | 0.2494 | 0.2494 | 0.2494 |
| ECE (positive class) | 0.0068 | 0.0166 | 0.0207 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0011 | 0.0070 | 0.0105 |
| TP / FP / TN / FN | 3344 / 3194 / 2261 / 2088 | 3762 / 3703 / 2193 / 1972 | 4062 / 4022 / 2201 / 1906 |
| Gaussian readout: calls up | 0.4779 | 0.3641 | 0.5192 |
| Gaussian readout: MCC | 0.0210 | 0.0188 | 0.0166 |
| Gaussian readout: AUC | 0.5044 | 0.5096 | 0.5119 |
| Gaussian readout: Brier | 0.2501 | 0.2501 | 0.2499 |
| Gaussian readout: ECE | 0.0043 | 0.0058 | 0.0125 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 154.62 | 187.58 | 215.49 |
| RMSE ($), raw heads | 155.74 | 189.64 | 219.52 |
| RMSE ($), zero prediction | 154.55 | 187.44 | 215.27 |
| MAE ($), served | 106.04 | 129.73 | 149.71 |
| MAE ($), raw heads | 106.90 | 131.35 | 152.65 |
| MAE ($), zero prediction | 106.03 | 129.66 | 149.71 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0009 | -0.0015 | -0.0021 |
| skill vs zero, raw heads | -0.0154 | -0.0237 | -0.0398 |
| EV, served | -0.0008 | -0.0015 | -0.0020 |
| EV, raw heads | -0.0152 | -0.0237 | -0.0387 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0054 | -0.0072 | 0.0018 |
| corr, Spearman, raw heads | 0.0043 | 0.0086 | 0.0020 |
| mean predicted ($), served | 0.36 | -0.12 | 1.48 |
| mean predicted ($), raw heads | 1.79 | -0.55 | 6.34 |
| mean realised ($) | -0.54 | -0.78 | -1.08 |
| share predicted up, raw heads | 0.4712 | 0.3512 | 0.5153 |
| share realised up | 0.4969 | 0.4928 | 0.4913 |
| shrink beta (served = beta x raw, fit on cal) | 0.2030 | 0.2172 | 0.2326 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 78.86 | 95.88 | 110.87 |
| CRPSS vs constant variance | 0.0155 | 0.0169 | 0.0102 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0323 | 0.0279 | 0.0249 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0276 | 0.0237 | 0.0214 |
| NLL | 6.3767 | 6.5628 | 6.7140 |
| PIT KS | 0.0642 | 0.0551 | 0.0608 |
| var / err^2 Spearman | 0.3382 | 0.3250 | 0.2937 |
| coverage of the 90% interval | 0.8966 | 0.8981 | 0.9022 |
| width of the 90% interval ($) | 461.66 | 574.06 | 670.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0056 | [-0.0215, 0.0328] | NOISE |
| h1 | 0.0191 | [-0.0164, 0.0528] | NOISE |
| h2 | 0.0197 | [-0.0197, 0.0529] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.203 / h1 0.217 / h2 0.233) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7437 | 0.7656 | 0.5998 |
| abs(d h1) <= abs(d h2) | 0.6946 | 0.7193 | 0.5823 |
| full chain h0 <= h1 <= h2 | 0.4806 | 0.5187 | 0.3138 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6293 | 0.6287 | 0.7435 | 0.4247 |
| expected if the two signs were independent | 0.4943 | 0.4587 | 0.5050 | 0.2549 |

- P(up) unanimity (all three horizons call the same side): 0.8367

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0307 vs 0.0337 (-0.0030): does not beat, noise (boot z -0.44) | 0.0292 vs 0.0422 (-0.0130): does not beat, noise (boot z -1.75) | 0.0363 vs 0.0405 (-0.0042): does not beat, noise (boot z -0.52) |
| logreg_lags | direction/auc | 0.5203 vs 0.5215 (-0.0012): does not beat, noise (boot z -0.42) | 0.5284 vs 0.5306 (-0.0021): does not beat, noise (boot z -0.62) | 0.5314 vs 0.5307 (+0.0007): beats, noise (boot z +0.17) |
| logreg_lags | direction/brier | 0.2494 vs 0.2501 (+0.0006): beats, noise (DM z +1.21) | 0.2494 vs 0.2501 (+0.0007): beats, noise (DM z +1.14) | 0.2494 vs 0.2505 (+0.0011): beats, noise (DM z +1.35) |
| logreg_lags | direction/ece_pos | 0.0068 vs 0.0193 (+0.0124): beats, noise (boot z +1.77) | 0.0166 vs 0.0241 (+0.0075): beats (boot z +2.36) | 0.0207 vs 0.0326 (+0.0120): beats (boot z +2.18) |
| logreg_lags | direction/acc | 0.5148 vs 0.5162 (-0.0014): does not beat, noise (DM z -0.42) | 0.5120 vs 0.5177 (-0.0057): does not beat, noise (DM z -1.52) | 0.5137 vs 0.5148 (-0.0011): does not beat, noise (DM z -0.26) |
| logreg_lags | direction/bal_acc | 0.5150 vs 0.5164 (-0.0014): does not beat, noise (boot z -0.42) | 0.5140 vs 0.5200 (-0.0060): does not beat, noise (boot z -1.67) | 0.5172 vs 0.5188 (-0.0016): does not beat, noise (boot z -0.42) |
| contrarian | direction/mcc | 0.0307 vs 0.0084 (+0.0224): beats, noise (boot z +0.91) | 0.0292 vs 0.0034 (+0.0258): beats, noise (boot z +1.16) | 0.0363 vs 0.0154 (+0.0209): beats, noise (boot z +1.34) |
| contrarian | direction/auc | 0.5203 vs 0.5234 (-0.0030): does not beat, noise (boot z -0.22) | 0.5284 vs 0.5229 (+0.0056): beats, noise (boot z +0.44) | 0.5314 vs 0.5253 (+0.0061): beats, noise (boot z +0.69) |
| contrarian | direction/brier | 0.2494 vs 0.2496 (+0.0002): beats, noise (DM z +0.36) | 0.2494 vs 0.2498 (+0.0004): beats, noise (DM z +0.72) | 0.2494 vs 0.2504 (+0.0010): beats, noise (DM z +1.61) |
| contrarian | direction/ece_pos | 0.0068 vs 0.0104 (+0.0036): beats, noise (boot z +0.58) | 0.0166 vs 0.0233 (+0.0067): beats, noise (boot z +0.97) | 0.0207 vs 0.0294 (+0.0088): beats, noise (boot z +1.02) |
| contrarian | direction/acc | 0.5148 vs 0.5034 (+0.0115): beats, noise (DM z +0.98) | 0.5120 vs 0.4985 (+0.0135): beats, noise (DM z +1.27) | 0.5137 vs 0.5041 (+0.0096): beats, noise (DM z +1.27) |
| contrarian | direction/bal_acc | 0.5150 vs 0.5038 (+0.0113): beats, noise (boot z +0.98) | 0.5140 vs 0.5015 (+0.0125): beats, noise (boot z +1.20) | 0.5172 vs 0.5073 (+0.0098): beats, noise (boot z +1.32) |
| class_prior | direction/mcc | 0.0307 vs 0.0000 (+0.0307): beats, noise (boot z +1.76) | 0.0292 vs 0.0000 (+0.0292): beats, noise (boot z +1.28) | 0.0363 vs 0.0000 (+0.0363): beats, noise (boot z +1.54) |
| class_prior | direction/auc | 0.5203 vs 0.5000 (+0.0203): beats, noise (boot z +1.90) | 0.5284 vs 0.5000 (+0.0284): beats (boot z +2.06) | 0.5314 vs 0.5000 (+0.0314): beats (boot z +2.13) |
| class_prior | direction/brier | 0.2494 vs 0.2501 (+0.0006): beats, noise (DM z +1.38) | 0.2494 vs 0.2503 (+0.0009): beats, noise (DM z +1.39) | 0.2494 vs 0.2504 (+0.0010): beats, noise (DM z +1.72) |
| class_prior | direction/ece_pos | 0.0068 vs 0.0077 (+0.0008): beats, noise (boot z +0.19) | 0.0166 vs 0.0179 (+0.0013): beats, noise (boot z +0.24) | 0.0207 vs 0.0226 (+0.0020): beats, noise (boot z +0.44) |
| class_prior | direction/acc | 0.5148 vs 0.4989 (+0.0159): beats, noise (DM z +1.15) | 0.5120 vs 0.4930 (+0.0190): beats, noise (DM z +1.25) | 0.5137 vs 0.4895 (+0.0242): beats, noise (DM z +1.55) |
| class_prior | direction/bal_acc | 0.5150 vs 0.5000 (+0.0150): beats, noise (boot z +1.76) | 0.5140 vs 0.5000 (+0.0140): beats, noise (boot z +1.28) | 0.5172 vs 0.5000 (+0.0172): beats, noise (boot z +1.54) |
| zero_delta | delta/rmse | 154.62 vs 154.55 (-0.07, -0.04%): does not beat, noise (DM z -0.68) | 187.58 vs 187.44 (-0.14, -0.07%): does not beat, noise (DM z -0.87) | 215.49 vs 215.27 (-0.22, -0.10%): does not beat, noise (DM z -0.74) |
| zero_delta | delta/mae | 106.04 vs 106.03 (-0.01, -0.01%): does not beat, noise (DM z -0.16) | 129.73 vs 129.66 (-0.07, -0.06%): does not beat, noise (DM z -0.60) | 149.71 vs 149.71 (-0.00, -0.00%): does not beat, noise (DM z -0.01) |
| mean_delta | delta/rmse | 154.62 vs 154.55 (-0.06, -0.04%): does not beat, noise (DM z -0.65) | 187.58 vs 187.44 (-0.13, -0.07%): does not beat, noise (DM z -0.82) | 215.49 vs 215.28 (-0.22, -0.10%): does not beat, noise (DM z -0.72) |
| mean_delta | delta/mae | 106.04 vs 106.03 (-0.01, -0.00%): does not beat, noise (DM z -0.08) | 129.73 vs 129.67 (-0.06, -0.05%): does not beat, noise (DM z -0.47) | 149.71 vs 149.73 (+0.02, +0.01%): beats, noise (DM z +0.09) |
| const_var | variance/crps | 78.86 vs 80.10 (+1.24, +1.55%): beats (DM z +4.11) | 95.88 vs 97.53 (+1.65, +1.69%): beats (DM z +4.77) | 110.87 vs 112.02 (+1.14, +1.02%): beats (DM z +2.22) |
| const_var | variance/nll | 6.3767 vs 6.4781 (+0.1014): beats (DM z +4.15) | 6.5628 vs 6.6674 (+0.1047): beats (DM z +4.87) | 6.7140 vs 6.8032 (+0.0891): beats (DM z +3.33) |
| const_var | variance/pit_ks | 0.0642 vs 0.0531 (-0.0111): does not beat, significantly worse (boot z -2.04) | 0.0551 vs 0.0497 (-0.0054): does not beat, noise (boot z -1.20) | 0.0608 vs 0.0467 (-0.0142): does not beat, significantly worse (boot z -2.03) |
| const_var | variance/corr_var_err2_spearman | 0.3382 vs 0.0000 (+0.3382): beats (boot z +13.53) | 0.3250 vs 0.0000 (+0.3250): beats (boot z +12.01) | 0.2937 vs 0.0000 (+0.2937): beats (boot z +10.37) |
| rv_gauss | variance/crps | 78.86 vs 77.89 (-0.97, -1.24%): does not beat, significantly worse (DM z -4.50) | 95.88 vs 95.21 (-0.67, -0.70%): does not beat, significantly worse (DM z -2.35) | 110.87 vs 109.62 (-1.26, -1.15%): does not beat, significantly worse (DM z -3.00) |
| rv_gauss | variance/nll | 6.3767 vs 6.4075 (+0.0308): beats, noise (DM z +1.57) | 6.5628 vs 6.6049 (+0.0421): beats, noise (DM z +1.91) | 6.7140 vs 6.7445 (+0.0304): beats, noise (DM z +1.31) |
| rv_gauss | variance/pit_ks | 0.0642 vs 0.0222 (-0.0419): does not beat, significantly worse (boot z -6.40) | 0.0551 vs 0.0241 (-0.0310): does not beat, significantly worse (boot z -4.05) | 0.0608 vs 0.0258 (-0.0350): does not beat, significantly worse (boot z -3.54) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3382 vs 0.3251 (+0.0131): beats, noise (boot z +1.42) | 0.3250 vs 0.3118 (+0.0132): beats, noise (boot z +1.28) | 0.2937 vs 0.3023 (-0.0086): does not beat, noise (boot z -0.66) |
| har | variance/crps | 78.86 vs 77.51 (-1.35, -1.74%): does not beat, significantly worse (DM z -6.70) | 95.88 vs 94.81 (-1.07, -1.13%): does not beat, significantly worse (DM z -4.07) | 110.87 vs 109.22 (-1.65, -1.51%): does not beat, significantly worse (DM z -4.09) |
| har | variance/nll | 6.3767 vs 6.3737 (-0.0030): does not beat, noise (DM z -0.19) | 6.5628 vs 6.5774 (+0.0147): beats, noise (DM z +0.78) | 6.7140 vs 6.7192 (+0.0052): beats, noise (DM z +0.23) |
| har | variance/pit_ks | 0.0642 vs 0.0168 (-0.0474): does not beat, significantly worse (boot z -11.39) | 0.0551 vs 0.0180 (-0.0371): does not beat, significantly worse (boot z -6.91) | 0.0608 vs 0.0191 (-0.0417): does not beat, significantly worse (boot z -5.56) |
| har | variance/corr_var_err2_spearman | 0.3382 vs 0.3392 (-0.0010): does not beat, noise (boot z -0.11) | 0.3250 vs 0.3190 (+0.0059): beats, noise (boot z +0.58) | 0.2937 vs 0.3030 (-0.0093): does not beat, noise (boot z -0.68) |

## Backtest (costs included)

- n_trades: 437
- total_return: 0.0099
- sharpe_net: 1.1205
- sharpe_gross: 1.1205
- sortino: 1.5497
- max_drawdown: 0.0457
- hit_rate: 0.5469
- hit_rate_gross: 0.5469
- profit_factor: 1.0221
- avg_hold_bars: 12.0160
- exposure: 0.3536
- turnover: 875.2406
- fees_paid: 0.0000
- traded_notional: 8752969.8930
- breakeven_cost_bps: 0.2263
- gross_edge_per_trade_bps: 0.2627
- costs_paid: 0.0000
- gross_pnl: 99.0442
- net_pnl: 99.0442

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 20.1738, indicator 65.7709 (clip 20).
Clipped steps over the run: main 1.0000, indicator 5.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 20.1738 / 8.2185 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2909.0000 / 3268.0000 / 3495.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.2579 / 2.3838 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2937.0000 / 3320.0000 / 3540.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.6219 / 5.4544 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2965.0000 / 3314.0000 / 3511.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 4.7394 / 11.6630 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3514.0000 / 3927.0000 / 4188.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 19.3191 / 64.6782 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 2933.0000 / 3320.0000 / 3536.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.1240 / 65.7709 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 2931.0000 / 3238.0000 / 3470.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.2663 / 27.9805 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3040.0000 / 3447.0000 / 3676.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.8755 / 10.8474 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2921.0000 / 3237.0000 / 3412.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.894 (corr skip/tower=0.196), h1=0.834 (corr skip/tower=0.228), h2=0.883 (corr skip/tower=0.219).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-05T06:04:00 .. 2026-03-15T13:34:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.333, long_above 0.5345, short_below 0.4825, median 0.5051. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.99% | +1.12 | +4.57% | 437 |
| buy and hold | -1.36% | -0.68 | +10.70% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.77% .. +7.22%) | -0.41% | -0.42 | | |

The random null enters at the strategy's rate (0.0455 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 67% of its seeds on net return, 62% on net Sharpe and 67% on gross return.
