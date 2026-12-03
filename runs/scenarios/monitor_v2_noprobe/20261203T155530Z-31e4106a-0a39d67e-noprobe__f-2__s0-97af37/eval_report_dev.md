# Evaluation report - dev split - run `20261203T155530Z-31e4106a-0a39d67e-noprobe__f-2__s0-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8946 | 9920 | 10549 |
| n_eff of the scored moves (n scored // bars ahead) | 894 | 661 | 527 |
| true up-rate | 0.4964 | 0.5032 | 0.5045 |
| calls up (predicted up-rate) | 0.3613 | 0.3020 | 0.2729 |
| accuracy | 0.5282 | 0.5270 | 0.5273 |
| balanced accuracy | 0.5272 | 0.5283 | 0.5293 |
| precision (up) | 0.5340 | 0.5501 | 0.5582 |
| recall / sensitivity (up) | 0.3887 | 0.3301 | 0.3020 |
| specificity (down) | 0.6657 | 0.7265 | 0.7566 |
| F1 (up) | 0.4499 | 0.4126 | 0.3919 |
| MCC | 0.0566 | 0.0616 | 0.0658 |
| AUC | 0.5289 | 0.5347 | 0.5306 |
| AUC unmasked (every bar that moved, no deadband) | 0.5197 | 0.5231 | 0.5216 |
| Brier | 0.2494 | 0.2493 | 0.2494 |
| ECE (positive class) | 0.0136 | 0.0123 | 0.0145 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0036 | 0.0032 | 0.0045 |
| TP / FP / TN / FN | 1726 / 1506 / 2999 / 2715 | 1648 / 1348 / 3580 / 3344 | 1607 / 1272 / 3955 / 3715 |
| Gaussian readout: calls up | 0.2504 | 0.2482 | 0.2532 |
| Gaussian readout: MCC | 0.0501 | 0.0598 | 0.0521 |
| Gaussian readout: AUC | 0.5165 | 0.5175 | 0.5156 |
| Gaussian readout: Brier | 0.2496 | 0.2499 | 0.2502 |
| Gaussian readout: ECE | 0.0077 | 0.0126 | 0.0190 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 121.17 | 147.51 | 170.44 |
| RMSE ($), raw heads | 121.99 | 150.30 | 174.14 |
| RMSE ($), zero prediction | 121.20 | 147.57 | 170.49 |
| MAE ($), served | 78.42 | 95.83 | 110.35 |
| MAE ($), raw heads | 79.27 | 98.91 | 114.68 |
| MAE ($), zero prediction | 78.43 | 95.85 | 110.32 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0005 | 0.0009 | 0.0006 |
| skill vs zero, raw heads | -0.0132 | -0.0373 | -0.0432 |
| EV, served | 0.0007 | 0.0010 | 0.0009 |
| EV, raw heads | -0.0105 | -0.0247 | -0.0292 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0265 | 0.0338 | 0.0301 |
| corr, Spearman, raw heads | 0.0201 | 0.0221 | 0.0219 |
| mean predicted ($), served | -1.60 | -1.83 | -3.06 |
| mean predicted ($), raw heads | -6.48 | -16.73 | -20.38 |
| mean realised ($) | -0.16 | -0.18 | -0.19 |
| share predicted up, raw heads | 0.2565 | 0.2481 | 0.2476 |
| share realised up | 0.4953 | 0.4997 | 0.4996 |
| shrink beta (served = beta x raw, fit on cal) | 0.2476 | 0.1096 | 0.1502 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 57.59 | 70.38 | 81.20 |
| CRPSS vs constant variance | 0.0390 | 0.0386 | 0.0354 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0405 | 0.0394 | 0.0364 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0362 | 0.0346 | 0.0306 |
| NLL | 6.0739 | 6.2694 | 6.4366 |
| PIT KS | 0.0249 | 0.0244 | 0.0221 |
| var / err^2 Spearman | 0.3640 | 0.3595 | 0.3470 |
| coverage of the 90% interval | 0.9114 | 0.9079 | 0.9115 |
| width of the 90% interval ($) | 363.26 | 442.27 | 516.91 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0097 | [-0.0208, 0.0404] | NOISE |
| h1 | 0.0250 | [-0.0130, 0.0663] | NOISE |
| h2 | 0.0150 | [-0.0297, 0.0578] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.248 / h1 0.110 / h2 0.150) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8381 | 0.4020 | 0.6003 |
| abs(d h1) <= abs(d h2) | 0.7939 | 0.9007 | 0.5806 |
| full chain h0 <= h1 <= h2 | 0.6637 | 0.3621 | 0.3178 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7116 | 0.7913 | 0.8572 | 0.6385 |
| expected if the two signs were independent | 0.5696 | 0.5943 | 0.6168 | 0.4475 |

- P(up) unanimity (all three horizons call the same side): 0.8129

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0566 vs 0.0456 (+0.0110): beats, noise (boot z +0.87) | 0.0616 vs 0.0441 (+0.0175): beats, noise (boot z +0.81) | 0.0658 vs 0.0532 (+0.0126): beats, noise (boot z +0.51) |
| logreg_lags | direction/auc | 0.5289 vs 0.5289 (+0.0000): beats, noise (boot z +0.00) | 0.5347 vs 0.5338 (+0.0008): beats, noise (boot z +0.09) | 0.5306 vs 0.5344 (-0.0037): does not beat, noise (boot z -0.30) |
| logreg_lags | direction/brier | 0.2494 vs 0.2495 (+0.0000): beats, noise (DM z +0.17) | 0.2493 vs 0.2493 (+0.0000): beats, noise (DM z +0.11) | 0.2494 vs 0.2495 (+0.0001): beats, noise (DM z +0.18) |
| logreg_lags | direction/ece_pos | 0.0136 vs 0.0068 (-0.0068): does not beat, noise (boot z -1.18) | 0.0123 vs 0.0100 (-0.0023): does not beat, noise (boot z -0.33) | 0.0145 vs 0.0117 (-0.0028): does not beat, noise (boot z -0.38) |
| logreg_lags | direction/acc | 0.5282 vs 0.5225 (+0.0057): beats, noise (DM z +0.97) | 0.5270 vs 0.5201 (+0.0070): beats, noise (DM z +0.71) | 0.5273 vs 0.5240 (+0.0032): beats, noise (DM z +0.28) |
| logreg_lags | direction/bal_acc | 0.5272 vs 0.5211 (+0.0060): beats, noise (boot z +1.01) | 0.5283 vs 0.5210 (+0.0073): beats, noise (boot z +0.72) | 0.5293 vs 0.5254 (+0.0039): beats, noise (boot z +0.34) |
| contrarian | direction/mcc | 0.0566 vs 0.0111 (+0.0455): beats (boot z +2.15) | 0.0616 vs 0.0271 (+0.0345): beats, noise (boot z +1.16) | 0.0658 vs 0.0355 (+0.0302): beats, noise (boot z +0.95) |
| contrarian | direction/auc | 0.5289 vs 0.5252 (+0.0036): beats, noise (boot z +0.27) | 0.5347 vs 0.5244 (+0.0102): beats, noise (boot z +0.64) | 0.5306 vs 0.5222 (+0.0085): beats, noise (boot z +0.48) |
| contrarian | direction/brier | 0.2494 vs 0.2496 (+0.0002): beats, noise (DM z +0.45) | 0.2493 vs 0.2498 (+0.0005): beats, noise (DM z +1.22) | 0.2494 vs 0.2499 (+0.0005): beats, noise (DM z +0.73) |
| contrarian | direction/ece_pos | 0.0136 vs 0.0031 (-0.0105): does not beat, noise (boot z -1.19) | 0.0123 vs 0.0078 (-0.0045): does not beat, noise (boot z -0.54) | 0.0145 vs 0.0093 (-0.0052): does not beat, noise (boot z -0.59) |
| contrarian | direction/acc | 0.5282 vs 0.5066 (+0.0216): beats (DM z +2.07) | 0.5270 vs 0.5112 (+0.0158): beats, noise (DM z +1.26) | 0.5273 vs 0.5153 (+0.0119): beats, noise (DM z +0.82) |
| contrarian | direction/bal_acc | 0.5272 vs 0.5047 (+0.0225): beats (boot z +2.35) | 0.5283 vs 0.5125 (+0.0158): beats, noise (boot z +1.17) | 0.5293 vs 0.5168 (+0.0125): beats, noise (boot z +0.86) |
| class_prior | direction/mcc | 0.0566 vs 0.0000 (+0.0566): beats (boot z +2.91) | 0.0616 vs 0.0000 (+0.0616): beats (boot z +2.75) | 0.0658 vs 0.0000 (+0.0658): beats (boot z +2.60) |
| class_prior | direction/auc | 0.5289 vs 0.5000 (+0.0289): beats (boot z +2.20) | 0.5347 vs 0.5000 (+0.0347): beats (boot z +2.34) | 0.5306 vs 0.5000 (+0.0306): beats, noise (boot z +1.86) |
| class_prior | direction/brier | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +1.20) | 0.2493 vs 0.2500 (+0.0008): beats, noise (DM z +1.54) | 0.2494 vs 0.2501 (+0.0007): beats, noise (DM z +0.80) |
| class_prior | direction/ece_pos | 0.0136 vs 0.0024 (-0.0113): does not beat, noise (boot z -1.30) | 0.0123 vs 0.0075 (-0.0048): does not beat, noise (boot z -0.56) | 0.0145 vs 0.0086 (-0.0059): does not beat, noise (boot z -0.83) |
| class_prior | direction/acc | 0.5282 vs 0.5036 (+0.0246): beats, noise (DM z +1.81) | 0.5270 vs 0.4968 (+0.0302): beats (DM z +2.19) | 0.5273 vs 0.4955 (+0.0318): beats (DM z +2.19) |
| class_prior | direction/bal_acc | 0.5272 vs 0.5000 (+0.0272): beats (boot z +2.93) | 0.5283 vs 0.5000 (+0.0283): beats (boot z +2.77) | 0.5293 vs 0.5000 (+0.0293): beats (boot z +2.62) |
| zero_delta | delta/rmse | 121.17 vs 121.20 (+0.03, +0.03%): beats, noise (DM z +0.29) | 147.51 vs 147.57 (+0.06, +0.04%): beats, noise (DM z +0.65) | 170.44 vs 170.49 (+0.05, +0.03%): beats, noise (DM z +0.30) |
| zero_delta | delta/mae | 78.42 vs 78.43 (+0.01, +0.01%): beats, noise (DM z +0.12) | 95.83 vs 95.85 (+0.02, +0.02%): beats, noise (DM z +0.28) | 110.35 vs 110.32 (-0.03, -0.02%): does not beat, noise (DM z -0.17) |
| mean_delta | delta/rmse | 121.17 vs 121.20 (+0.03, +0.03%): beats, noise (DM z +0.30) | 147.51 vs 147.57 (+0.07, +0.05%): beats, noise (DM z +0.61) | 170.44 vs 170.50 (+0.06, +0.03%): beats, noise (DM z +0.30) |
| mean_delta | delta/mae | 78.42 vs 78.44 (+0.02, +0.02%): beats, noise (DM z +0.20) | 95.83 vs 95.85 (+0.03, +0.03%): beats, noise (DM z +0.28) | 110.35 vs 110.33 (-0.02, -0.02%): does not beat, noise (DM z -0.11) |
| const_var | variance/crps | 57.59 vs 59.92 (+2.34, +3.90%): beats (DM z +10.71) | 70.38 vs 73.20 (+2.82, +3.86%): beats (DM z +9.66) | 81.20 vs 84.18 (+2.98, +3.54%): beats (DM z +7.53) |
| const_var | variance/nll | 6.0739 vs 6.2286 (+0.1547): beats (DM z +4.29) | 6.2694 vs 6.4227 (+0.1533): beats (DM z +4.32) | 6.4366 vs 6.5670 (+0.1303): beats (DM z +3.00) |
| const_var | variance/pit_ks | 0.0249 vs 0.0694 (+0.0446): beats (boot z +6.06) | 0.0244 vs 0.0696 (+0.0452): beats (boot z +6.59) | 0.0221 vs 0.0689 (+0.0468): beats (boot z +5.07) |
| const_var | variance/corr_var_err2_spearman | 0.3640 vs 0.0000 (+0.3640): beats (boot z +14.33) | 0.3595 vs 0.0000 (+0.3595): beats (boot z +12.95) | 0.3470 vs 0.0000 (+0.3470): beats (boot z +12.23) |
| rv_gauss | variance/crps | 57.59 vs 57.76 (+0.17, +0.29%): beats, noise (DM z +1.08) | 70.38 vs 70.67 (+0.29, +0.41%): beats, noise (DM z +1.29) | 81.20 vs 81.60 (+0.41, +0.50%): beats, noise (DM z +1.36) |
| rv_gauss | variance/nll | 6.0739 vs 6.1004 (+0.0265): beats, noise (DM z +1.88) | 6.2694 vs 6.2968 (+0.0274): beats, noise (DM z +1.62) | 6.4366 vs 6.4499 (+0.0133): beats, noise (DM z +0.73) |
| rv_gauss | variance/pit_ks | 0.0249 vs 0.0208 (-0.0041): does not beat, noise (boot z -0.58) | 0.0244 vs 0.0222 (-0.0022): does not beat, noise (boot z -0.28) | 0.0221 vs 0.0225 (+0.0004): beats, noise (boot z +0.05) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3640 vs 0.3541 (+0.0099): beats, noise (boot z +1.03) | 0.3595 vs 0.3572 (+0.0023): beats, noise (boot z +0.22) | 0.3470 vs 0.3386 (+0.0084): beats, noise (boot z +0.69) |
| har | variance/crps | 57.59 vs 57.49 (-0.09, -0.16%): does not beat, noise (DM z -0.53) | 70.38 vs 70.32 (-0.06, -0.09%): does not beat, noise (DM z -0.30) | 81.20 vs 81.12 (-0.08, -0.09%): does not beat, noise (DM z -0.31) |
| har | variance/nll | 6.0739 vs 6.0792 (+0.0053): beats, noise (DM z +0.19) | 6.2694 vs 6.2565 (-0.0129): does not beat, noise (DM z -0.50) | 6.4366 vs 6.3922 (-0.0445): does not beat, noise (DM z -1.26) |
| har | variance/pit_ks | 0.0249 vs 0.0270 (+0.0021): beats, noise (boot z +0.28) | 0.0244 vs 0.0243 (-0.0001): does not beat, noise (boot z -0.01) | 0.0221 vs 0.0199 (-0.0022): does not beat, noise (boot z -0.31) |
| har | variance/corr_var_err2_spearman | 0.3640 vs 0.3658 (-0.0017): does not beat, noise (boot z -0.22) | 0.3595 vs 0.3673 (-0.0077): does not beat, noise (boot z -0.84) | 0.3470 vs 0.3497 (-0.0027): does not beat, noise (boot z -0.28) |

## Backtest (costs included)

- n_trades: 521
- total_return: -0.0021
- sharpe_net: -0.1544
- sharpe_gross: -0.1544
- sortino: -0.2144
- max_drawdown: 0.0337
- hit_rate: 0.5873
- hit_rate_gross: 0.5873
- profit_factor: 0.9941
- avg_hold_bars: 8.9290
- exposure: 0.3132
- turnover: 1038.8190
- fees_paid: 0.0000
- traded_notional: 10388192.1195
- breakeven_cost_bps: -0.0412
- gross_edge_per_trade_bps: -0.0226
- costs_paid: 0.0000
- gross_pnl: -21.4136
- net_pnl: -21.4136

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 41.1704, indicator 241.8066 (clip 20).
Clipped steps over the run: main 5.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9743 / 6.5644 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3403.0000 / 3652.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.3130 / 2.4004 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3372.0000 / 3677.0000 / 3889.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.2953 / 1.7299 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3380.0000 / 3679.0000 / 3854.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.8703 / 14.6765 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3997.0000 / 4332.0000 / 4588.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.2309 / 17.0302 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3332.0000 / 3678.0000 / 3800.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.2199 / 51.1274 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3386.0000 / 3637.0000 / 3880.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 41.1704 / 241.8066 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 3519.0000 / 3768.0000 / 4022.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 19.9406 / 122.0002 | 0.0000 / 5.0000 | 0.0% / 11.6% | 0.0000 | 3332.0000 / 3640.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 20.8234 / 121.4023 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3330.0000 / 3650.0000 / 3839.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.798 (corr skip/tower=0.118), h1=0.578 (corr skip/tower=0.203), h2=0.468 (corr skip/tower=0.273).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-01T17:36:00 .. 2026-09-12T01:06:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5836, long_above 0.5127, short_below 0.4707, median 0.4956. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.21% | -0.15 | +3.37% | 521 |
| buy and hold | -0.45% | -0.27 | +6.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.90% .. +4.24%) | -0.70% | -1.21 | | |

The random null enters at the strategy's rate (0.0511 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 57% of its seeds on net return, 57% on net Sharpe and 57% on gross return.
