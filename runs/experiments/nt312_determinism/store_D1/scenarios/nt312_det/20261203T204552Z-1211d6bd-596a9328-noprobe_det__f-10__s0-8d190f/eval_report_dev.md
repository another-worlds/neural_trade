# Evaluation report - dev split - run `20261203T204552Z-1211d6bd-596a9328-noprobe_det__f-10__s0-8d190f`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5879 | 0.7031 | 0.6765 |
| accuracy | 0.5198 | 0.5292 | 0.5330 |
| balanced accuracy | 0.5182 | 0.5245 | 0.5286 |
| precision (up) | 0.5247 | 0.5291 | 0.5337 |
| recall / sensitivity (up) | 0.6058 | 0.7270 | 0.7045 |
| specificity (down) | 0.4306 | 0.3219 | 0.3528 |
| F1 (up) | 0.5623 | 0.6124 | 0.6073 |
| MCC | 0.0370 | 0.0535 | 0.0612 |
| AUC | 0.5210 | 0.5287 | 0.5404 |
| AUC unmasked (every bar that moved, no deadband) | 0.5193 | 0.5200 | 0.5289 |
| Brier | 0.2496 | 0.2495 | 0.2492 |
| ECE (positive class) | 0.0103 | 0.0183 | 0.0212 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2671 / 2420 / 1830 / 1738 | 3611 / 3214 / 1526 / 1356 | 3716 / 3247 / 1770 / 1559 |
| Gaussian readout: calls up | 0.8047 | 0.7795 | 0.7718 |
| Gaussian readout: MCC | 0.0367 | 0.0298 | 0.0370 |
| Gaussian readout: AUC | 0.5236 | 0.5267 | 0.5175 |
| Gaussian readout: Brier | 0.2499 | 0.2495 | 0.2498 |
| Gaussian readout: ECE | 0.0180 | 0.0078 | 0.0178 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.28 | 154.32 | 178.54 |
| RMSE ($), raw heads | 126.60 | 155.55 | 182.72 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.30 | 101.66 | 118.16 |
| MAE ($), raw heads | 84.64 | 103.83 | 123.98 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0003 | 0.0014 | 0.0004 |
| skill vs zero, raw heads | -0.0208 | -0.0146 | -0.0470 |
| EV, served | 0.0002 | 0.0008 | -0.0001 |
| EV, raw heads | -0.0111 | -0.0105 | -0.0335 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0270 | 0.0286 | 0.0012 |
| corr, Spearman, raw heads | 0.0207 | 0.0184 | 0.0101 |
| mean predicted ($), served | 0.43 | 2.32 | 1.35 |
| mean predicted ($), raw heads | 15.60 | 15.23 | 27.50 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.8480 | 0.8108 | 0.7998 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0278 | 0.1526 | 0.0492 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.25 | 76.37 | 89.85 |
| CRPSS vs constant variance | 0.1474 | 0.1451 | 0.1308 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1475 | 6.3412 | 6.5201 |
| PIT KS | 0.0973 | 0.0836 | 0.1051 |
| var / err^2 Spearman | 0.3493 | 0.3348 | 0.3356 |
| coverage of the 90% interval | 0.8923 | 0.8845 | 0.8788 |
| width of the 90% interval ($) | 346.26 | 418.43 | 477.72 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0071 | [-0.0271, 0.0409] | NOISE |
| h1 | -0.0088 | [-0.0497, 0.0237] | NOISE |
| h2 | 0.0133 | [-0.0356, 0.0520] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.028 / h1 0.153 / h2 0.049) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5672 | 0.9727 | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.8066 | 0.1240 | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.4443 | 0.1012 | 0.3277 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6591 | 0.7702 | 0.7721 | 0.5892 |
| expected if the two signs were independent | 0.5864 | 0.6442 | 0.6195 | 0.4746 |

- P(up) unanimity (all three horizons call the same side): 0.8112

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0370 vs 0.0008 (+0.0362): beats (boot z +2.30) | 0.0535 vs 0.0176 (+0.0359): beats, noise (boot z +1.49) | 0.0612 vs 0.0411 (+0.0201): beats, noise (boot z +0.76) |
| logreg_lags | direction/auc | 0.5210 vs 0.5127 (+0.0082): beats, noise (boot z +1.85) | 0.5287 vs 0.5147 (+0.0140): beats (boot z +2.02) | 0.5404 vs 0.5271 (+0.0133): beats, noise (boot z +1.42) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.99) | 0.2495 vs 0.2498 (+0.0004): beats, noise (DM z +1.12) | 0.2492 vs 0.2495 (+0.0003): beats, noise (DM z +1.04) |
| logreg_lags | direction/ece_pos | 0.0103 vs 0.0173 (+0.0071): beats, noise (boot z +0.63) | 0.0183 vs 0.0174 (-0.0009): does not beat, noise (boot z -0.09) | 0.0212 vs 0.0170 (-0.0042): does not beat, noise (boot z -0.42) |
| logreg_lags | direction/acc | 0.5198 vs 0.4986 (+0.0212): beats (DM z +2.26) | 0.5292 vs 0.5060 (+0.0232): beats, noise (DM z +1.54) | 0.5330 vs 0.5179 (+0.0152): beats, noise (DM z +0.98) |
| logreg_lags | direction/bal_acc | 0.5182 vs 0.5004 (+0.0178): beats (boot z +2.31) | 0.5245 vs 0.5086 (+0.0159): beats, noise (boot z +1.40) | 0.5286 vs 0.5202 (+0.0084): beats, noise (boot z +0.67) |
| contrarian | direction/mcc | 0.0370 vs 0.0009 (+0.0361): beats, noise (boot z +1.73) | 0.0535 vs 0.0099 (+0.0436): beats, noise (boot z +1.63) | 0.0612 vs 0.0239 (+0.0373): beats, noise (boot z +1.27) |
| contrarian | direction/auc | 0.5210 vs 0.5048 (+0.0162): beats, noise (boot z +1.88) | 0.5287 vs 0.5139 (+0.0147): beats, noise (boot z +1.63) | 0.5404 vs 0.5316 (+0.0088): beats, noise (boot z +0.81) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.45) | 0.2495 vs 0.2499 (+0.0005): beats, noise (DM z +1.32) | 0.2492 vs 0.2494 (+0.0002): beats, noise (DM z +0.60) |
| contrarian | direction/ece_pos | 0.0103 vs 0.0150 (+0.0047): beats, noise (boot z +0.46) | 0.0183 vs 0.0169 (-0.0014): does not beat, noise (boot z -0.13) | 0.0212 vs 0.0167 (-0.0045): does not beat, noise (boot z -0.41) |
| contrarian | direction/acc | 0.5198 vs 0.4976 (+0.0222): beats, noise (DM z +1.81) | 0.5292 vs 0.5015 (+0.0277): beats, noise (DM z +1.66) | 0.5330 vs 0.5075 (+0.0256): beats, noise (DM z +1.39) |
| contrarian | direction/bal_acc | 0.5182 vs 0.5004 (+0.0178): beats, noise (boot z +1.76) | 0.5245 vs 0.5048 (+0.0197): beats, noise (boot z +1.57) | 0.5286 vs 0.5114 (+0.0173): beats, noise (boot z +1.25) |
| class_prior | direction/mcc | 0.0370 vs 0.0000 (+0.0370): beats, noise (boot z +1.61) | 0.0535 vs 0.0000 (+0.0535): beats (boot z +2.24) | 0.0612 vs 0.0000 (+0.0612): beats (boot z +2.20) |
| class_prior | direction/auc | 0.5210 vs 0.5000 (+0.0210): beats, noise (boot z +1.47) | 0.5287 vs 0.5000 (+0.0287): beats, noise (boot z +1.89) | 0.5404 vs 0.5000 (+0.0404): beats (boot z +2.39) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.43) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.48) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +1.84) |
| class_prior | direction/ece_pos | 0.0103 vs 0.0131 (+0.0028): beats, noise (boot z +0.37) | 0.0183 vs 0.0150 (-0.0033): does not beat, noise (boot z -0.35) | 0.0212 vs 0.0157 (-0.0055): does not beat, noise (boot z -0.49) |
| class_prior | direction/acc | 0.5198 vs 0.4908 (+0.0290): beats, noise (DM z +1.43) | 0.5292 vs 0.4883 (+0.0409): beats, noise (DM z +1.57) | 0.5330 vs 0.4875 (+0.0456): beats, noise (DM z +1.65) |
| class_prior | direction/bal_acc | 0.5182 vs 0.5000 (+0.0182): beats, noise (boot z +1.61) | 0.5245 vs 0.5000 (+0.0245): beats (boot z +2.26) | 0.5286 vs 0.5000 (+0.0286): beats (boot z +2.21) |
| zero_delta | delta/rmse | 125.28 vs 125.30 (+0.02, +0.02%): beats, noise (DM z +1.71) | 154.32 vs 154.43 (+0.11, +0.07%): beats, noise (DM z +1.07) | 178.54 vs 178.57 (+0.03, +0.02%): beats, noise (DM z +0.60) |
| zero_delta | delta/mae | 82.30 vs 82.32 (+0.02, +0.03%): beats, noise (DM z +1.64) | 101.66 vs 101.69 (+0.03, +0.03%): beats, noise (DM z +0.37) | 118.16 vs 118.17 (+0.02, +0.01%): beats, noise (DM z +0.30) |
| mean_delta | delta/rmse | 125.28 vs 125.37 (+0.09, +0.07%): beats, noise (DM z +1.59) | 154.32 vs 154.55 (+0.23, +0.15%): beats, noise (DM z +1.45) | 178.54 vs 178.76 (+0.22, +0.12%): beats, noise (DM z +1.30) |
| mean_delta | delta/mae | 82.30 vs 82.39 (+0.09, +0.11%): beats, noise (DM z +1.72) | 101.66 vs 101.77 (+0.12, +0.11%): beats, noise (DM z +0.76) | 118.16 vs 118.30 (+0.15, +0.12%): beats, noise (DM z +0.92) |
| const_var | variance/crps | 62.25 vs 73.01 (+10.76, +14.74%): beats (DM z +32.44) | 76.37 vs 89.33 (+12.96, +14.51%): beats (DM z +23.58) | 89.85 vs 103.37 (+13.52, +13.08%): beats (DM z +22.03) |
| const_var | variance/nll | 6.1475 vs 6.4391 (+0.2916): beats (DM z +15.62) | 6.3412 vs 6.6337 (+0.2926): beats (DM z +12.12) | 6.5201 vs 6.7746 (+0.2545): beats (DM z +12.45) |
| const_var | variance/pit_ks | 0.0973 vs 0.1872 (+0.0899): beats (boot z +21.98) | 0.0836 vs 0.1888 (+0.1052): beats (boot z +13.93) | 0.1051 vs 0.1889 (+0.0838): beats (boot z +18.48) |
| const_var | variance/corr_var_err2_spearman | 0.3493 vs 0.0000 (+0.3493): beats (boot z +12.97) | 0.3348 vs 0.0000 (+0.3348): beats (boot z +11.45) | 0.3356 vs 0.0000 (+0.3356): beats (boot z +11.05) |
| rv_gauss | variance/crps | 62.25 vs 60.31 (-1.94, -3.22%): does not beat, significantly worse (DM z -8.96) | 76.37 vs 74.73 (-1.64, -2.19%): does not beat, significantly worse (DM z -5.29) | 89.85 vs 87.11 (-2.74, -3.14%): does not beat, significantly worse (DM z -6.07) |
| rv_gauss | variance/nll | 6.1475 vs 6.1853 (+0.0379): beats, noise (DM z +0.96) | 6.3412 vs 6.4271 (+0.0860): beats, noise (DM z +1.92) | 6.5201 vs 6.5912 (+0.0711): beats, noise (DM z +1.35) |
| rv_gauss | variance/pit_ks | 0.0973 vs 0.0285 (-0.0688): does not beat, significantly worse (boot z -8.14) | 0.0836 vs 0.0362 (-0.0474): does not beat, significantly worse (boot z -4.35) | 0.1051 vs 0.0405 (-0.0646): does not beat, significantly worse (boot z -5.72) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3493 vs 0.3612 (-0.0119): does not beat, noise (boot z -1.52) | 0.3348 vs 0.3506 (-0.0158): does not beat, noise (boot z -1.69) | 0.3356 vs 0.3413 (-0.0057): does not beat, noise (boot z -0.62) |
| har | variance/crps | 62.25 vs 60.06 (-2.19, -3.65%): does not beat, significantly worse (DM z -10.16) | 76.37 vs 74.29 (-2.08, -2.79%): does not beat, significantly worse (DM z -6.78) | 89.85 vs 86.52 (-3.32, -3.84%): does not beat, significantly worse (DM z -7.88) |
| har | variance/nll | 6.1475 vs 6.1874 (+0.0399): beats, noise (DM z +0.77) | 6.3412 vs 6.3925 (+0.0514): beats, noise (DM z +1.03) | 6.5201 vs 6.5343 (+0.0143): beats, noise (DM z +0.27) |
| har | variance/pit_ks | 0.0973 vs 0.0277 (-0.0696): does not beat, significantly worse (boot z -8.18) | 0.0836 vs 0.0310 (-0.0525): does not beat, significantly worse (boot z -4.86) | 0.1051 vs 0.0331 (-0.0720): does not beat, significantly worse (boot z -6.48) |
| har | variance/corr_var_err2_spearman | 0.3493 vs 0.3674 (-0.0181): does not beat, significantly worse (boot z -2.69) | 0.3348 vs 0.3568 (-0.0220): does not beat, significantly worse (boot z -2.39) | 0.3356 vs 0.3464 (-0.0108): does not beat, noise (boot z -1.15) |

## Backtest (costs included)

- n_trades: 404
- total_return: 0.0079
- sharpe_net: 1.3477
- sharpe_gross: 1.3477
- sortino: 1.8660
- max_drawdown: 0.0322
- hit_rate: 0.5990
- hit_rate_gross: 0.5990
- profit_factor: 1.0289
- avg_hold_bars: 10.3193
- exposure: 0.2807
- turnover: 820.8603
- fees_paid: 0.0000
- traded_notional: 8208640.4694
- breakeven_cost_bps: 0.1921
- gross_edge_per_trade_bps: 0.2124
- costs_paid: 0.0000
- gross_pnl: 78.8490
- net_pnl: 78.8490

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 30.9599, indicator 96.0957 (clip 20).
Clipped steps over the run: main 4.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9599 / 3.4274 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.6040 / 4.2374 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.8908 / 10.6321 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.4744 / 5.4457 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 17.7738 / 96.0957 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3556.0000 / 3857.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 19.2600 / 26.2088 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3642.0000 / 3841.0000 / 4029.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.8934 / 45.8715 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3744.0000 / 4002.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 25.7142 / 64.8386 | 3.0000 / 6.0000 | 7.0% / 14.0% | 0.0000 | 3617.0000 / 3836.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.979 (corr skip/tower=0.425), h1=0.957 (corr skip/tower=0.289), h2=0.941 (corr skip/tower=0.404).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4693, long_above 0.5162, short_below 0.4827, median 0.5036. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.79% | +1.35 | +3.22% | 404 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.48% .. +3.94%) | +0.04% | +0.07 | | |

The random null enters at the strategy's rate (0.0378 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 57% of its seeds on net return, 55% on net Sharpe and 57% on gross return.
