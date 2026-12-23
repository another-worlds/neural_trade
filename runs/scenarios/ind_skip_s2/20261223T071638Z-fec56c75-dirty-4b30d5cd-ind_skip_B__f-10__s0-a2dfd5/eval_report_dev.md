# Evaluation report - dev split - run `20261223T071638Z-fec56c75-dirty-4b30d5cd-ind_skip_B__f-10__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8764 | 9725 | 10263 |
| n_eff of the scored moves (n scored // bars ahead) | 876 | 648 | 513 |
| true up-rate | 0.4932 | 0.4929 | 0.4967 |
| calls up (predicted up-rate) | 0.4518 | 0.5032 | 0.4549 |
| accuracy | 0.5333 | 0.5398 | 0.5373 |
| balanced accuracy | 0.5327 | 0.5399 | 0.5370 |
| precision (up) | 0.5293 | 0.5325 | 0.5374 |
| recall / sensitivity (up) | 0.4850 | 0.5437 | 0.4922 |
| specificity (down) | 0.5804 | 0.5361 | 0.5818 |
| F1 (up) | 0.5062 | 0.5380 | 0.5138 |
| MCC | 0.0656 | 0.0798 | 0.0743 |
| AUC | 0.5488 | 0.5532 | 0.5537 |
| AUC unmasked (every bar that moved, no deadband) | 0.5428 | 0.5484 | 0.5384 |
| Brier | 0.2489 | 0.2485 | 0.2481 |
| ECE (positive class) | 0.0185 | 0.0196 | 0.0130 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0068 | 0.0071 | 0.0033 |
| TP / FP / TN / FN | 2096 / 1864 / 2578 / 2226 | 2606 / 2288 / 2644 / 2187 | 2509 / 2160 / 3005 / 2589 |
| Gaussian readout: calls up | 0.3395 | 0.3781 | 0.4144 |
| Gaussian readout: MCC | 0.0443 | 0.0495 | 0.0417 |
| Gaussian readout: AUC | 0.5422 | 0.5376 | 0.5368 |
| Gaussian readout: Brier | 0.2493 | 0.2488 | 0.2489 |
| Gaussian readout: ECE | 0.0111 | 0.0041 | 0.0068 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.20 | 178.14 | 208.17 |
| RMSE ($), raw heads | 148.58 | 181.65 | 214.25 |
| RMSE ($), zero prediction | 145.26 | 178.52 | 208.51 |
| MAE ($), served | 92.47 | 113.98 | 131.49 |
| MAE ($), raw heads | 94.95 | 118.74 | 138.54 |
| MAE ($), zero prediction | 92.57 | 114.19 | 131.70 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0008 | 0.0042 | 0.0033 |
| skill vs zero, raw heads | -0.0462 | -0.0354 | -0.0558 |
| EV, served | 0.0007 | 0.0037 | 0.0029 |
| EV, raw heads | -0.0471 | -0.0366 | -0.0571 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0273 | 0.0614 | 0.0556 |
| corr, Spearman, raw heads | 0.0599 | 0.0526 | 0.0589 |
| mean predicted ($), served | -0.47 | -1.47 | -1.03 |
| mean predicted ($), raw heads | -3.26 | -7.43 | -4.52 |
| mean realised ($) | -4.15 | -6.23 | -8.31 |
| share predicted up, raw heads | 0.2934 | 0.3341 | 0.3736 |
| share realised up | 0.4918 | 0.4938 | 0.5012 |
| shrink beta (served = beta x raw, fit on cal) | 0.1453 | 0.1977 | 0.2282 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.27 | 85.05 | 98.93 |
| CRPSS vs constant variance | 0.1289 | 0.1304 | 0.1284 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1442 | 0.1436 | 0.1437 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1404 | 0.1383 | 0.1372 |
| NLL | 6.2063 | 6.4097 | 6.5563 |
| PIT KS | 0.0804 | 0.0743 | 0.0866 |
| var / err^2 Spearman | 0.4561 | 0.4535 | 0.4400 |
| coverage of the 90% interval | 0.9016 | 0.9040 | 0.9018 |
| width of the 90% interval ($) | 422.37 | 520.48 | 596.79 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0452 | [0.0127, 0.0764] | WORKS |
| h1 | 0.0464 | [0.0172, 0.0844] | WORKS |
| h2 | 0.0392 | [0.0009, 0.0769] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.145 / h1 0.198 / h2 0.228) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8379 | 0.8959 | 0.5993 |
| abs(d h1) <= abs(d h2) | 0.7549 | 0.8358 | 0.5729 |
| full chain h0 <= h1 <= h2 | 0.6271 | 0.7483 | 0.3116 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6556 | 0.6213 | 0.6892 | 0.5192 |
| expected if the two signs were independent | 0.5222 | 0.4994 | 0.5132 | 0.3767 |

- P(up) unanimity (all three horizons call the same side): 0.8360

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0656 vs 0.0269 (+0.0387): beats, noise (boot z +1.76) | 0.0798 vs 0.0330 (+0.0468): beats (boot z +2.07) | 0.0743 vs 0.0472 (+0.0271): beats, noise (boot z +1.04) |
| logreg_lags | direction/auc | 0.5488 vs 0.5109 (+0.0379): beats (boot z +2.99) | 0.5532 vs 0.5167 (+0.0365): beats (boot z +3.10) | 0.5537 vs 0.5366 (+0.0172): beats, noise (boot z +1.28) |
| logreg_lags | direction/brier | 0.2489 vs 0.2499 (+0.0010): beats (DM z +2.01) | 0.2485 vs 0.2499 (+0.0014): beats, noise (DM z +1.85) | 0.2481 vs 0.2496 (+0.0015): beats, noise (DM z +1.66) |
| logreg_lags | direction/ece_pos | 0.0185 vs 0.0054 (-0.0130): does not beat, noise (boot z -1.54) | 0.0196 vs 0.0102 (-0.0094): does not beat, noise (boot z -1.12) | 0.0130 vs 0.0146 (+0.0016): beats, noise (boot z +0.18) |
| logreg_lags | direction/acc | 0.5333 vs 0.5149 (+0.0184): beats, noise (DM z +1.52) | 0.5398 vs 0.5177 (+0.0221): beats, noise (DM z +1.60) | 0.5373 vs 0.5226 (+0.0147): beats, noise (DM z +1.09) |
| logreg_lags | direction/bal_acc | 0.5327 vs 0.5111 (+0.0216): beats (boot z +2.06) | 0.5399 vs 0.5139 (+0.0260): beats (boot z +2.39) | 0.5370 vs 0.5211 (+0.0159): beats, noise (boot z +1.28) |
| contrarian | direction/mcc | 0.0656 vs -0.0028 (+0.0684): beats (boot z +2.93) | 0.0798 vs 0.0240 (+0.0558): beats, noise (boot z +1.91) | 0.0743 vs 0.0664 (+0.0079): beats, noise (boot z +0.31) |
| contrarian | direction/auc | 0.5488 vs 0.5328 (+0.0161): beats, noise (boot z +1.30) | 0.5532 vs 0.5440 (+0.0092): beats, noise (boot z +0.72) | 0.5537 vs 0.5471 (+0.0067): beats, noise (boot z +0.48) |
| contrarian | direction/brier | 0.2489 vs 0.2499 (+0.0010): beats, noise (DM z +1.94) | 0.2485 vs 0.2497 (+0.0012): beats, noise (DM z +1.60) | 0.2481 vs 0.2497 (+0.0016): beats, noise (DM z +1.76) |
| contrarian | direction/ece_pos | 0.0185 vs 0.0012 (-0.0172): does not beat, noise (boot z -1.80) | 0.0196 vs 0.0063 (-0.0133): does not beat, noise (boot z -1.46) | 0.0130 vs 0.0236 (+0.0106): beats, noise (boot z +1.00) |
| contrarian | direction/acc | 0.5333 vs 0.5060 (+0.0273): beats, noise (DM z +1.74) | 0.5398 vs 0.5133 (+0.0265): beats, noise (DM z +1.54) | 0.5373 vs 0.5297 (+0.0076): beats, noise (DM z +0.52) |
| contrarian | direction/bal_acc | 0.5327 vs 0.4996 (+0.0331): beats (boot z +3.37) | 0.5399 vs 0.5080 (+0.0319): beats (boot z +2.58) | 0.5370 vs 0.5279 (+0.0091): beats, noise (boot z +0.77) |
| class_prior | direction/mcc | 0.0656 vs 0.0000 (+0.0656): beats (boot z +3.17) | 0.0798 vs 0.0000 (+0.0798): beats (boot z +3.14) | 0.0743 vs 0.0000 (+0.0743): beats (boot z +2.70) |
| class_prior | direction/auc | 0.5488 vs 0.5000 (+0.0488): beats (boot z +3.73) | 0.5532 vs 0.5000 (+0.0532): beats (boot z +3.42) | 0.5537 vs 0.5000 (+0.0537): beats (boot z +3.18) |
| class_prior | direction/brier | 0.2489 vs 0.2500 (+0.0011): beats (DM z +1.99) | 0.2485 vs 0.2500 (+0.0014): beats, noise (DM z +1.68) | 0.2481 vs 0.2500 (+0.0018): beats, noise (DM z +1.83) |
| class_prior | direction/ece_pos | 0.0185 vs 0.0004 (-0.0181): does not beat, noise (boot z -1.93) | 0.0196 vs 0.0015 (-0.0181): does not beat, noise (boot z -1.91) | 0.0130 vs 0.0002 (-0.0128): does not beat, noise (boot z -1.54) |
| class_prior | direction/acc | 0.5333 vs 0.5068 (+0.0265): beats, noise (DM z +1.64) | 0.5398 vs 0.5071 (+0.0327): beats, noise (DM z +1.60) | 0.5373 vs 0.5033 (+0.0340): beats, noise (DM z +1.68) |
| class_prior | direction/bal_acc | 0.5327 vs 0.5000 (+0.0327): beats (boot z +3.17) | 0.5399 vs 0.5000 (+0.0399): beats (boot z +3.14) | 0.5370 vs 0.5000 (+0.0370): beats (boot z +2.70) |
| zero_delta | delta/rmse | 145.20 vs 145.26 (+0.06, +0.04%): beats, noise (DM z +0.33) | 178.14 vs 178.52 (+0.37, +0.21%): beats, noise (DM z +1.20) | 208.17 vs 208.51 (+0.34, +0.16%): beats, noise (DM z +0.51) |
| zero_delta | delta/mae | 92.47 vs 92.57 (+0.10, +0.11%): beats, noise (DM z +1.04) | 113.98 vs 114.19 (+0.21, +0.19%): beats, noise (DM z +1.07) | 131.49 vs 131.70 (+0.21, +0.16%): beats, noise (DM z +0.60) |
| mean_delta | delta/rmse | 145.20 vs 145.21 (+0.01, +0.01%): beats, noise (DM z +0.04) | 178.14 vs 178.42 (+0.28, +0.16%): beats, noise (DM z +0.76) | 208.17 vs 208.37 (+0.20, +0.09%): beats, noise (DM z +0.26) |
| mean_delta | delta/mae | 92.47 vs 92.59 (+0.12, +0.13%): beats, noise (DM z +1.18) | 113.98 vs 114.24 (+0.26, +0.23%): beats, noise (DM z +1.28) | 131.49 vs 131.85 (+0.35, +0.27%): beats, noise (DM z +0.96) |
| const_var | variance/crps | 69.27 vs 79.52 (+10.25, +12.89%): beats (DM z +24.91) | 85.05 vs 97.80 (+12.75, +13.04%): beats (DM z +20.34) | 98.93 vs 113.51 (+14.58, +12.84%): beats (DM z +17.35) |
| const_var | variance/nll | 6.2063 vs 6.4984 (+0.2920): beats (DM z +14.32) | 6.4097 vs 6.7001 (+0.2905): beats (DM z +10.59) | 6.5563 vs 6.8498 (+0.2934): beats (DM z +10.50) |
| const_var | variance/pit_ks | 0.0804 vs 0.1629 (+0.0825): beats (boot z +15.60) | 0.0743 vs 0.1616 (+0.0873): beats (boot z +15.23) | 0.0866 vs 0.1644 (+0.0779): beats (boot z +9.70) |
| const_var | variance/corr_var_err2_spearman | 0.4561 vs 0.0000 (+0.4561): beats (boot z +20.33) | 0.4535 vs 0.0000 (+0.4535): beats (boot z +19.05) | 0.4400 vs 0.0000 (+0.4400): beats (boot z +17.86) |
| rv_gauss | variance/crps | 69.27 vs 68.35 (-0.92, -1.34%): does not beat, significantly worse (DM z -4.29) | 85.05 vs 84.27 (-0.77, -0.92%): does not beat, significantly worse (DM z -2.40) | 98.93 vs 97.93 (-1.00, -1.02%): does not beat, significantly worse (DM z -2.17) |
| rv_gauss | variance/nll | 6.2063 vs 6.4299 (+0.2235): beats, noise (DM z +1.33) | 6.4097 vs 6.5686 (+0.1589): beats, noise (DM z +1.49) | 6.5563 vs 6.6910 (+0.1346): beats, noise (DM z +1.63) |
| rv_gauss | variance/pit_ks | 0.0804 vs 0.0260 (-0.0544): does not beat, significantly worse (boot z -6.96) | 0.0743 vs 0.0290 (-0.0452): does not beat, significantly worse (boot z -4.94) | 0.0866 vs 0.0305 (-0.0561): does not beat, significantly worse (boot z -6.62) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4561 vs 0.4597 (-0.0036): does not beat, noise (boot z -0.59) | 0.4535 vs 0.4643 (-0.0108): does not beat, noise (boot z -1.43) | 0.4400 vs 0.4479 (-0.0079): does not beat, noise (boot z -0.93) |
| har | variance/crps | 69.27 vs 68.05 (-1.22, -1.79%): does not beat, significantly worse (DM z -6.35) | 85.05 vs 83.75 (-1.30, -1.55%): does not beat, significantly worse (DM z -4.88) | 98.93 vs 97.20 (-1.73, -1.78%): does not beat, significantly worse (DM z -4.69) |
| har | variance/nll | 6.2063 vs 6.4680 (+0.2617): beats, noise (DM z +1.07) | 6.4097 vs 6.4394 (+0.0297): beats, noise (DM z +0.57) | 6.5563 vs 6.5604 (+0.0041): beats, noise (DM z +0.11) |
| har | variance/pit_ks | 0.0804 vs 0.0218 (-0.0586): does not beat, significantly worse (boot z -8.79) | 0.0743 vs 0.0227 (-0.0516): does not beat, significantly worse (boot z -7.26) | 0.0866 vs 0.0268 (-0.0597): does not beat, significantly worse (boot z -9.82) |
| har | variance/corr_var_err2_spearman | 0.4561 vs 0.4725 (-0.0164): does not beat, significantly worse (boot z -2.70) | 0.4535 vs 0.4794 (-0.0259): does not beat, significantly worse (boot z -3.31) | 0.4400 vs 0.4679 (-0.0279): does not beat, significantly worse (boot z -3.02) |

## Backtest (costs included)

- n_trades: 457
- total_return: -0.0053
- sharpe_net: -0.7181
- sharpe_gross: -0.7181
- sortino: -0.9715
- max_drawdown: 0.0379
- hit_rate: 0.5996
- hit_rate_gross: 0.5996
- profit_factor: 0.9786
- avg_hold_bars: 10.8600
- exposure: 0.3342
- turnover: 908.9234
- fees_paid: 0.0000
- traded_notional: 9088757.0560
- breakeven_cost_bps: -0.1174
- gross_edge_per_trade_bps: -0.1030
- costs_paid: 0.0000
- gross_pnl: -53.3496
- net_pnl: -53.3496

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 218.1873, indicator 283.1179 (clip 20).
Clipped steps over the run: main 10.0000, indicator 20.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.2707 / 12.9372 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3842.0000 / 4076.0000 / 4183.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.3702 / 4.6387 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3860.0000 / 4077.0000 / 4216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.1440 / 15.0179 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3810.0000 / 4021.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 15.4985 / 74.2919 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4602.0000 / 4884.0000 / 5077.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 45.6964 / 110.7461 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3869.0000 / 4102.0000 / 4208.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 218.1873 / 190.0582 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3867.0000 / 4091.0000 / 4211.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 38.3890 / 120.2915 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3947.0000 / 4253.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 25.7146 / 283.1179 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3795.0000 / 4079.0000 / 4226.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 44.8288 / 102.7768 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3849.0000 / 4076.0000 / 4218.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.898 (corr skip/tower=0.125), h1=0.858 (corr skip/tower=0.151), h2=0.790 (corr skip/tower=0.173).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-17T20:14:00 .. 2026-01-28T03:44:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3184, long_above 0.5295, short_below 0.4632, median 0.4977. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.53% | -0.72 | +3.79% | 457 |
| buy and hold | -6.52% | -5.89 | +9.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.14% .. +6.21%) | +0.45% | +0.75 | | |

The random null enters at the strategy's rate (0.0462 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 41% of its seeds on net return, 41% on net Sharpe and 41% on gross return.
