# Evaluation report - dev split - run `20261208T173831Z-e316be94-ab7d7ce0-probe__f-9__s0-547763`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.6097 | 0.7062 | 0.5850 |
| accuracy | 0.5416 | 0.5330 | 0.5409 |
| balanced accuracy | 0.5390 | 0.5272 | 0.5391 |
| precision (up) | 0.5438 | 0.5333 | 0.5436 |
| recall / sensitivity (up) | 0.6478 | 0.7326 | 0.6234 |
| specificity (down) | 0.4302 | 0.3218 | 0.4549 |
| F1 (up) | 0.5913 | 0.6173 | 0.5808 |
| MCC | 0.0799 | 0.0598 | 0.0794 |
| AUC | 0.5590 | 0.5595 | 0.5611 |
| AUC unmasked (every bar that moved, no deadband) | 0.5504 | 0.5530 | 0.5554 |
| Brier | 0.2489 | 0.2485 | 0.2480 |
| ECE (positive class) | 0.0326 | 0.0206 | 0.0243 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 3839 / 3220 / 2431 / 2087 | 4565 / 3995 / 1896 / 1666 | 3966 / 3330 / 2779 / 2396 |
| Gaussian readout: calls up | 0.5811 | 0.6148 | 0.6719 |
| Gaussian readout: MCC | 0.0408 | 0.0502 | 0.0750 |
| Gaussian readout: AUC | 0.5225 | 0.5343 | 0.5419 |
| Gaussian readout: Brier | 0.2498 | 0.2495 | 0.2494 |
| Gaussian readout: ECE | 0.0165 | 0.0205 | 0.0320 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.54 | 213.12 | 245.92 |
| RMSE ($), raw heads | 176.49 | 215.39 | 248.56 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.78 | 148.72 | 171.32 |
| MAE ($), raw heads | 123.43 | 150.39 | 173.89 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0008 | 0.0025 | 0.0029 |
| skill vs zero, raw heads | -0.0101 | -0.0189 | -0.0186 |
| EV, served | 0.0008 | 0.0025 | 0.0029 |
| EV, raw heads | -0.0096 | -0.0187 | -0.0162 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0327 | 0.0638 | 0.0782 |
| corr, Spearman, raw heads | 0.0451 | 0.0644 | 0.0714 |
| mean predicted ($), served | 0.51 | 0.33 | 1.16 |
| mean predicted ($), raw heads | 4.03 | 2.88 | 12.22 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.5763 | 0.6117 | 0.6637 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.1269 | 0.1149 | 0.0948 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 90.51 | 109.82 | 126.95 |
| CRPSS vs constant variance | 0.0201 | 0.0236 | 0.0213 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0305 | 0.0304 | 0.0299 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0296 | 0.0292 | 0.0278 |
| NLL | 6.5068 | 6.7005 | 6.8465 |
| PIT KS | 0.0535 | 0.0555 | 0.0565 |
| var / err^2 Spearman | 0.3006 | 0.2865 | 0.2763 |
| coverage of the 90% interval | 0.9127 | 0.9091 | 0.9122 |
| width of the 90% interval ($) | 563.42 | 688.52 | 800.45 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0524 | [0.0295, 0.0794] | WORKS |
| h1 | 0.0736 | [0.0422, 0.1097] | WORKS |
| h2 | 0.0532 | [0.0239, 0.0870] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.127 / h1 0.115 / h2 0.095) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7748 | 0.7369 | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.7424 | 0.6182 | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.5490 | 0.4049 | 0.2860 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6936 | 0.7745 | 0.7484 | 0.5486 |
| expected if the two signs were independent | 0.5155 | 0.5446 | 0.5254 | 0.3440 |

- P(up) unanimity (all three horizons call the same side): 0.8136

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0799 vs 0.0691 (+0.0108): beats, noise (boot z +1.21) | 0.0598 vs 0.0496 (+0.0102): beats, noise (boot z +0.68) | 0.0794 vs 0.0527 (+0.0267): beats, noise (boot z +1.71) |
| logreg_lags | direction/auc | 0.5590 vs 0.5537 (+0.0053): beats, noise (boot z +1.25) | 0.5595 vs 0.5520 (+0.0075): beats, noise (boot z +0.97) | 0.5611 vs 0.5501 (+0.0109): beats, noise (boot z +1.31) |
| logreg_lags | direction/brier | 0.2489 vs 0.2483 (-0.0007): does not beat, significantly worse (DM z -2.07) | 0.2485 vs 0.2481 (-0.0004): does not beat, noise (DM z -0.94) | 0.2480 vs 0.2480 (-0.0001): does not beat, noise (DM z -0.10) |
| logreg_lags | direction/ece_pos | 0.0326 vs 0.0180 (-0.0146): does not beat, significantly worse (boot z -2.60) | 0.0206 vs 0.0061 (-0.0145): does not beat, noise (boot z -1.48) | 0.0243 vs 0.0084 (-0.0159): does not beat, noise (boot z -1.23) |
| logreg_lags | direction/acc | 0.5416 vs 0.5365 (+0.0051): beats, noise (DM z +1.20) | 0.5330 vs 0.5285 (+0.0045): beats, noise (DM z +0.67) | 0.5409 vs 0.5279 (+0.0129): beats, noise (DM z +1.39) |
| logreg_lags | direction/bal_acc | 0.5390 vs 0.5332 (+0.0058): beats, noise (boot z +1.32) | 0.5272 vs 0.5214 (+0.0058): beats, noise (boot z +0.86) | 0.5391 vs 0.5230 (+0.0161): beats (boot z +2.10) |
| contrarian | direction/mcc | 0.0799 vs 0.0672 (+0.0127): beats, noise (boot z +0.66) | 0.0598 vs 0.0331 (+0.0267): beats, noise (boot z +1.25) | 0.0794 vs 0.0265 (+0.0529): beats (boot z +2.09) |
| contrarian | direction/auc | 0.5590 vs 0.5432 (+0.0158): beats, noise (boot z +1.50) | 0.5595 vs 0.5351 (+0.0244): beats (boot z +2.16) | 0.5611 vs 0.5352 (+0.0258): beats (boot z +2.09) |
| contrarian | direction/brier | 0.2489 vs 0.2491 (+0.0002): beats, noise (DM z +0.70) | 0.2485 vs 0.2490 (+0.0005): beats, noise (DM z +1.17) | 0.2480 vs 0.2489 (+0.0008): beats, noise (DM z +1.49) |
| contrarian | direction/ece_pos | 0.0326 vs 0.0221 (-0.0105): does not beat, noise (boot z -1.14) | 0.0206 vs 0.0030 (-0.0175): does not beat, noise (boot z -1.72) | 0.0243 vs 0.0035 (-0.0209): does not beat, noise (boot z -1.63) |
| contrarian | direction/acc | 0.5416 vs 0.5356 (+0.0060): beats, noise (DM z +0.66) | 0.5330 vs 0.5213 (+0.0117): beats, noise (DM z +1.23) | 0.5409 vs 0.5166 (+0.0243): beats, noise (DM z +1.86) |
| contrarian | direction/bal_acc | 0.5390 vs 0.5321 (+0.0069): beats, noise (boot z +0.75) | 0.5272 vs 0.5144 (+0.0128): beats, noise (boot z +1.35) | 0.5391 vs 0.5114 (+0.0277): beats (boot z +2.36) |
| class_prior | direction/mcc | 0.0799 vs 0.0000 (+0.0799): beats (boot z +4.54) | 0.0598 vs 0.0000 (+0.0598): beats (boot z +2.83) | 0.0794 vs 0.0000 (+0.0794): beats (boot z +3.35) |
| class_prior | direction/auc | 0.5590 vs 0.5000 (+0.0590): beats (boot z +5.52) | 0.5595 vs 0.5000 (+0.0595): beats (boot z +4.52) | 0.5611 vs 0.5000 (+0.0611): beats (boot z +4.18) |
| class_prior | direction/brier | 0.2489 vs 0.2499 (+0.0010): beats (DM z +4.31) | 0.2485 vs 0.2498 (+0.0013): beats (DM z +3.26) | 0.2480 vs 0.2499 (+0.0019): beats (DM z +3.05) |
| class_prior | direction/ece_pos | 0.0326 vs 0.0064 (-0.0262): does not beat, significantly worse (boot z -2.45) | 0.0206 vs 0.0027 (-0.0178): does not beat, noise (boot z -1.67) | 0.0243 vs 0.0020 (-0.0223): does not beat, noise (boot z -1.70) |
| class_prior | direction/acc | 0.5416 vs 0.5119 (+0.0297): beats (DM z +2.40) | 0.5330 vs 0.5140 (+0.0190): beats, noise (DM z +1.49) | 0.5409 vs 0.5101 (+0.0307): beats, noise (DM z +1.78) |
| class_prior | direction/bal_acc | 0.5390 vs 0.5000 (+0.0390): beats (boot z +4.54) | 0.5272 vs 0.5000 (+0.0272): beats (boot z +2.83) | 0.5391 vs 0.5000 (+0.0391): beats (boot z +3.35) |
| zero_delta | delta/rmse | 175.54 vs 175.61 (+0.07, +0.04%): beats, noise (DM z +0.89) | 213.12 vs 213.39 (+0.27, +0.13%): beats, noise (DM z +1.45) | 245.92 vs 246.28 (+0.36, +0.14%): beats, noise (DM z +1.74) |
| zero_delta | delta/mae | 122.78 vs 122.85 (+0.08, +0.06%): beats, noise (DM z +1.41) | 148.72 vs 148.95 (+0.22, +0.15%): beats (DM z +2.15) | 171.32 vs 171.67 (+0.35, +0.20%): beats (DM z +2.87) |
| mean_delta | delta/rmse | 175.54 vs 175.61 (+0.07, +0.04%): beats, noise (DM z +0.87) | 213.12 vs 213.39 (+0.27, +0.13%): beats, noise (DM z +1.48) | 245.92 vs 246.28 (+0.36, +0.15%): beats, noise (DM z +1.68) |
| mean_delta | delta/mae | 122.78 vs 122.87 (+0.09, +0.08%): beats, noise (DM z +1.58) | 148.72 vs 148.97 (+0.25, +0.17%): beats (DM z +2.27) | 171.32 vs 171.71 (+0.39, +0.23%): beats (DM z +2.74) |
| const_var | variance/crps | 90.51 vs 92.37 (+1.85, +2.01%): beats (DM z +5.78) | 109.82 vs 112.47 (+2.65, +2.36%): beats (DM z +5.55) | 126.95 vs 129.71 (+2.76, +2.13%): beats (DM z +3.95) |
| const_var | variance/nll | 6.5068 vs 6.5876 (+0.0808): beats (DM z +4.61) | 6.7005 vs 6.7821 (+0.0816): beats (DM z +4.05) | 6.8465 vs 6.9254 (+0.0789): beats (DM z +3.39) |
| const_var | variance/pit_ks | 0.0535 vs 0.0644 (+0.0109): beats, noise (boot z +1.71) | 0.0555 vs 0.0740 (+0.0185): beats (boot z +2.80) | 0.0565 vs 0.0767 (+0.0203): beats (boot z +3.06) |
| const_var | variance/corr_var_err2_spearman | 0.3006 vs 0.0000 (+0.3006): beats (boot z +11.49) | 0.2865 vs 0.0000 (+0.2865): beats (boot z +10.27) | 0.2763 vs 0.0000 (+0.2763): beats (boot z +8.97) |
| rv_gauss | variance/crps | 90.51 vs 89.63 (-0.88, -0.98%): does not beat, significantly worse (DM z -4.54) | 109.82 vs 109.19 (-0.64, -0.58%): does not beat, significantly worse (DM z -2.39) | 126.95 vs 126.11 (-0.84, -0.67%): does not beat, significantly worse (DM z -2.46) |
| rv_gauss | variance/nll | 6.5068 vs 6.5484 (+0.0416): beats (DM z +1.98) | 6.7005 vs 6.7479 (+0.0474): beats, noise (DM z +1.84) | 6.8465 vs 6.8982 (+0.0517): beats, noise (DM z +1.72) |
| rv_gauss | variance/pit_ks | 0.0535 vs 0.0166 (-0.0369): does not beat, significantly worse (boot z -7.06) | 0.0555 vs 0.0223 (-0.0332): does not beat, significantly worse (boot z -7.05) | 0.0565 vs 0.0214 (-0.0351): does not beat, significantly worse (boot z -5.54) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3006 vs 0.2978 (+0.0027): beats, noise (boot z +0.30) | 0.2865 vs 0.2798 (+0.0068): beats, noise (boot z +0.66) | 0.2763 vs 0.2753 (+0.0010): beats, noise (boot z +0.10) |
| har | variance/crps | 90.51 vs 89.55 (-0.96, -1.07%): does not beat, significantly worse (DM z -5.22) | 109.82 vs 109.05 (-0.77, -0.70%): does not beat, significantly worse (DM z -2.90) | 126.95 vs 125.84 (-1.11, -0.88%): does not beat, significantly worse (DM z -3.18) |
| har | variance/nll | 6.5068 vs 6.5174 (+0.0106): beats, noise (DM z +0.73) | 6.7005 vs 6.7066 (+0.0061): beats, noise (DM z +0.36) | 6.8465 vs 6.8489 (+0.0024): beats, noise (DM z +0.14) |
| har | variance/pit_ks | 0.0535 vs 0.0192 (-0.0343): does not beat, significantly worse (boot z -6.85) | 0.0555 vs 0.0285 (-0.0270): does not beat, significantly worse (boot z -7.06) | 0.0565 vs 0.0273 (-0.0292): does not beat, significantly worse (boot z -7.03) |
| har | variance/corr_var_err2_spearman | 0.3006 vs 0.3046 (-0.0040): does not beat, noise (boot z -0.48) | 0.2865 vs 0.2852 (+0.0014): beats, noise (boot z +0.13) | 0.2763 vs 0.2776 (-0.0013): does not beat, noise (boot z -0.11) |

## Backtest (costs included)

- n_trades: 436
- total_return: 0.0335
- sharpe_net: 2.9960
- sharpe_gross: 2.9960
- sortino: 4.0373
- max_drawdown: 0.0480
- hit_rate: 0.6239
- hit_rate_gross: 0.6239
- profit_factor: 1.0650
- avg_hold_bars: 9.7248
- exposure: 0.2856
- turnover: 909.1394
- fees_paid: 0.0000
- traded_notional: 9090782.3571
- breakeven_cost_bps: 0.7360
- gross_edge_per_trade_bps: 0.8041
- costs_paid: 0.0000
- gross_pnl: 334.5626
- net_pnl: 334.5626

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 59.3238, indicator 184.2633 (clip 20).
Clipped steps over the run: main 10.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8449 / 4.8436 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5570 / 0.7695 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.5319 / 3.4627 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.1764 / 11.9189 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 27.7536 / 52.9077 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 54.2089 / 114.1528 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.0650 / 83.1235 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 59.3238 / 184.2633 | 2.0000 / 8.0000 | 4.7% / 18.6% | 0.0000 | 3331.0000 / 3613.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 21.9304 / 45.9422 | 3.0000 / 2.0000 | 7.0% / 4.7% | 0.0000 | 3321.0000 / 3609.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.830 (corr skip/tower=0.270), h1=0.544 (corr skip/tower=0.308), h2=0.542 (corr skip/tower=0.198).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7281, long_above 0.5246, short_below 0.4863, median 0.5015. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.35% | +3.00 | +4.80% | 436 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.28% .. +8.72%) | +0.64% | +0.71 | | |

The random null enters at the strategy's rate (0.0411 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 73% of its seeds on net return, 66% on net Sharpe and 73% on gross return.
