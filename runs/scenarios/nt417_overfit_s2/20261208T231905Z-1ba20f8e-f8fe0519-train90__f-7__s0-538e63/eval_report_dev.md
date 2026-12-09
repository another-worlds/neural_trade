# Evaluation report - dev split - run `20261208T231905Z-1ba20f8e-f8fe0519-train90__f-7__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9950 | 10794 | 11303 |
| n_eff of the scored moves (n scored // bars ahead) | 995 | 719 | 565 |
| true up-rate | 0.5172 | 0.5207 | 0.5198 |
| calls up (predicted up-rate) | 0.4725 | 0.5109 | 0.3560 |
| accuracy | 0.5299 | 0.5358 | 0.5376 |
| balanced accuracy | 0.5309 | 0.5354 | 0.5433 |
| precision (up) | 0.5499 | 0.5552 | 0.5805 |
| recall / sensitivity (up) | 0.5023 | 0.5448 | 0.3976 |
| specificity (down) | 0.5595 | 0.5259 | 0.6890 |
| F1 (up) | 0.5250 | 0.5500 | 0.4720 |
| MCC | 0.0619 | 0.0707 | 0.0904 |
| AUC | 0.5379 | 0.5459 | 0.5487 |
| AUC unmasked (every bar that moved, no deadband) | 0.5372 | 0.5382 | 0.5408 |
| Brier | 0.2491 | 0.2483 | 0.2487 |
| ECE (positive class) | 0.0172 | 0.0177 | 0.0281 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0172 | 0.0207 | 0.0198 |
| TP / FP / TN / FN | 2585 / 2116 / 2688 / 2561 | 3062 / 2453 / 2721 / 2558 | 2336 / 1688 / 3740 / 3539 |
| Gaussian readout: calls up | 0.7877 | 0.2476 | 0.1809 |
| Gaussian readout: MCC | -0.0043 | 0.0452 | 0.0437 |
| Gaussian readout: AUC | 0.5078 | 0.5316 | 0.5395 |
| Gaussian readout: Brier | 0.2497 | 0.2500 | 0.2502 |
| Gaussian readout: ECE | 0.0120 | 0.0298 | 0.0361 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 124.91 | 153.37 | 177.21 |
| RMSE ($), raw heads | 125.03 | 153.75 | 178.41 |
| RMSE ($), zero prediction | 124.94 | 153.35 | 177.09 |
| MAE ($), served | 85.86 | 105.70 | 122.14 |
| MAE ($), raw heads | 85.84 | 105.99 | 123.35 |
| MAE ($), zero prediction | 85.93 | 105.70 | 122.06 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0004 | -0.0003 | -0.0014 |
| skill vs zero, raw heads | -0.0015 | -0.0052 | -0.0150 |
| EV, served | 0.0002 | 0.0008 | 0.0008 |
| EV, raw heads | -0.0018 | -0.0017 | -0.0044 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0130 | 0.0279 | 0.0283 |
| corr, Spearman, raw heads | 0.0333 | 0.0304 | 0.0370 |
| mean predicted ($), served | 1.02 | -2.34 | -4.53 |
| mean predicted ($), raw heads | 3.98 | -6.02 | -13.77 |
| mean realised ($) | 2.68 | 3.99 | 5.24 |
| share predicted up, raw heads | 0.8027 | 0.2388 | 0.1648 |
| share realised up | 0.5113 | 0.5193 | 0.5196 |
| shrink beta (served = beta x raw, fit on cal) | 0.2559 | 0.3887 | 0.3286 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.07 | 77.60 | 89.80 |
| CRPSS vs constant variance | 0.0956 | 0.0937 | 0.0919 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0996 | 0.0983 | 0.0988 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0937 | 0.0916 | 0.0919 |
| NLL | 6.1764 | 6.4291 | 6.5661 |
| PIT KS | 0.0442 | 0.0462 | 0.0559 |
| var / err^2 Spearman | 0.3179 | 0.3047 | 0.3034 |
| coverage of the 90% interval | 0.9049 | 0.9057 | 0.9047 |
| width of the 90% interval ($) | 391.86 | 486.50 | 562.37 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0159 | [-0.0168, 0.0504] | NOISE |
| h1 | 0.0340 | [-0.0056, 0.0779] | NOISE |
| h2 | 0.0107 | [-0.0321, 0.0488] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.256 / h1 0.389 / h2 0.329) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6169 | 0.7156 | 0.5972 |
| abs(d h1) <= abs(d h2) | 0.8367 | 0.7847 | 0.5736 |
| full chain h0 <= h1 <= h2 | 0.5179 | 0.5501 | 0.3075 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5991 | 0.6513 | 0.7498 | 0.2813 |
| expected if the two signs were independent | 0.4771 | 0.4969 | 0.6035 | 0.1445 |

- P(up) unanimity (all three horizons call the same side): 0.8009

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0619 vs 0.0584 (+0.0035): beats, noise (boot z +0.49) | 0.0707 vs 0.0728 (-0.0021): does not beat, noise (boot z -0.24) | 0.0904 vs 0.0766 (+0.0138): beats, noise (boot z +0.86) |
| logreg_lags | direction/auc | 0.5379 vs 0.5341 (+0.0038): beats, noise (boot z +1.16) | 0.5459 vs 0.5458 (+0.0000): beats, noise (boot z +0.01) | 0.5487 vs 0.5488 (-0.0001): does not beat, noise (boot z -0.02) |
| logreg_lags | direction/brier | 0.2491 vs 0.2494 (+0.0004): beats, noise (DM z +0.63) | 0.2483 vs 0.2490 (+0.0007): beats, noise (DM z +1.38) | 0.2487 vs 0.2488 (+0.0001): beats, noise (DM z +0.16) |
| logreg_lags | direction/ece_pos | 0.0172 vs 0.0195 (+0.0023): beats, noise (boot z +0.39) | 0.0177 vs 0.0239 (+0.0062): beats, noise (boot z +0.94) | 0.0281 vs 0.0260 (-0.0021): does not beat, noise (boot z -0.23) |
| logreg_lags | direction/acc | 0.5299 vs 0.5271 (+0.0028): beats, noise (DM z +0.81) | 0.5358 vs 0.5369 (-0.0011): does not beat, noise (DM z -0.25) | 0.5376 vs 0.5390 (-0.0014): does not beat, noise (DM z -0.15) |
| logreg_lags | direction/bal_acc | 0.5309 vs 0.5290 (+0.0019): beats, noise (boot z +0.53) | 0.5354 vs 0.5364 (-0.0011): does not beat, noise (boot z -0.24) | 0.5433 vs 0.5383 (+0.0050): beats, noise (boot z +0.63) |
| contrarian | direction/mcc | 0.0619 vs 0.0308 (+0.0311): beats, noise (boot z +1.87) | 0.0707 vs 0.0615 (+0.0092): beats, noise (boot z +0.62) | 0.0904 vs 0.0716 (+0.0188): beats, noise (boot z +0.87) |
| contrarian | direction/auc | 0.5379 vs 0.5233 (+0.0146): beats, noise (boot z +1.46) | 0.5459 vs 0.5366 (+0.0093): beats, noise (boot z +1.15) | 0.5487 vs 0.5462 (+0.0024): beats, noise (boot z +0.30) |
| contrarian | direction/brier | 0.2491 vs 0.2498 (+0.0007): beats, noise (DM z +0.95) | 0.2483 vs 0.2494 (+0.0011): beats, noise (DM z +1.74) | 0.2487 vs 0.2491 (+0.0004): beats, noise (DM z +0.62) |
| contrarian | direction/ece_pos | 0.0172 vs 0.0177 (+0.0005): beats, noise (boot z +0.10) | 0.0177 vs 0.0212 (+0.0036): beats, noise (boot z +0.54) | 0.0281 vs 0.0264 (-0.0017): does not beat, noise (boot z -0.16) |
| contrarian | direction/acc | 0.5299 vs 0.5151 (+0.0149): beats, noise (DM z +1.69) | 0.5358 vs 0.5326 (+0.0031): beats, noise (DM z +0.41) | 0.5376 vs 0.5384 (-0.0009): does not beat, noise (DM z -0.07) |
| contrarian | direction/bal_acc | 0.5309 vs 0.5154 (+0.0155): beats, noise (boot z +1.87) | 0.5354 vs 0.5306 (+0.0048): beats, noise (boot z +0.64) | 0.5433 vs 0.5354 (+0.0079): beats, noise (boot z +0.75) |
| class_prior | direction/mcc | 0.0619 vs 0.0000 (+0.0619): beats (boot z +2.97) | 0.0707 vs 0.0000 (+0.0707): beats (boot z +2.86) | 0.0904 vs 0.0000 (+0.0904): beats (boot z +3.82) |
| class_prior | direction/auc | 0.5379 vs 0.5000 (+0.0379): beats (boot z +2.89) | 0.5459 vs 0.5000 (+0.0459): beats (boot z +2.96) | 0.5487 vs 0.5000 (+0.0487): beats (boot z +3.16) |
| class_prior | direction/brier | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.02) | 0.2483 vs 0.2499 (+0.0016): beats, noise (DM z +1.70) | 0.2487 vs 0.2499 (+0.0012): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0172 vs 0.0169 (-0.0003): does not beat, noise (boot z -0.05) | 0.0177 vs 0.0183 (+0.0006): beats, noise (boot z +0.08) | 0.0281 vs 0.0162 (-0.0119): does not beat, significantly worse (boot z -2.06) |
| class_prior | direction/acc | 0.5299 vs 0.5172 (+0.0128): beats, noise (DM z +0.73) | 0.5358 vs 0.5207 (+0.0151): beats, noise (DM z +0.79) | 0.5376 vs 0.5198 (+0.0178): beats, noise (DM z +0.71) |
| class_prior | direction/bal_acc | 0.5309 vs 0.5000 (+0.0309): beats (boot z +2.97) | 0.5354 vs 0.5000 (+0.0354): beats (boot z +2.86) | 0.5433 vs 0.5000 (+0.0433): beats (boot z +3.82) |
| zero_delta | delta/rmse | 124.91 vs 124.94 (+0.03, +0.02%): beats, noise (DM z +0.46) | 153.37 vs 153.35 (-0.02, -0.01%): does not beat, noise (DM z -0.11) | 177.21 vs 177.09 (-0.12, -0.07%): does not beat, noise (DM z -0.48) |
| zero_delta | delta/mae | 85.86 vs 85.93 (+0.07, +0.08%): beats, noise (DM z +1.76) | 105.70 vs 105.70 (+0.00, +0.00%): beats, noise (DM z +0.04) | 122.14 vs 122.06 (-0.09, -0.07%): does not beat, noise (DM z -0.45) |
| mean_delta | delta/rmse | 124.91 vs 124.99 (+0.08, +0.07%): beats, noise (DM z +0.92) | 153.37 vs 153.45 (+0.08, +0.05%): beats, noise (DM z +0.48) | 177.21 vs 177.24 (+0.03, +0.02%): beats, noise (DM z +0.13) |
| mean_delta | delta/mae | 85.86 vs 86.00 (+0.13, +0.15%): beats (DM z +1.98) | 105.70 vs 105.84 (+0.15, +0.14%): beats, noise (DM z +1.44) | 122.14 vs 122.25 (+0.11, +0.09%): beats, noise (DM z +0.75) |
| const_var | variance/crps | 63.07 vs 69.74 (+6.67, +9.56%): beats (DM z +20.25) | 77.60 vs 85.62 (+8.03, +9.37%): beats (DM z +15.58) | 89.80 vs 98.89 (+9.09, +9.19%): beats (DM z +13.51) |
| const_var | variance/nll | 6.1764 vs 6.3438 (+0.1673): beats (DM z +3.73) | 6.4291 vs 6.5475 (+0.1184): beats, noise (DM z +1.48) | 6.5661 vs 6.6913 (+0.1252): beats, noise (DM z +1.61) |
| const_var | variance/pit_ks | 0.0442 vs 0.1503 (+0.1061): beats (boot z +13.52) | 0.0462 vs 0.1488 (+0.1026): beats (boot z +14.31) | 0.0559 vs 0.1487 (+0.0928): beats (boot z +13.42) |
| const_var | variance/corr_var_err2_spearman | 0.3179 vs 0.0000 (+0.3179): beats (boot z +13.17) | 0.3047 vs 0.0000 (+0.3047): beats (boot z +11.20) | 0.3034 vs 0.0000 (+0.3034): beats (boot z +10.50) |
| rv_gauss | variance/crps | 63.07 vs 63.20 (+0.13, +0.20%): beats, noise (DM z +1.06) | 77.60 vs 77.78 (+0.18, +0.23%): beats, noise (DM z +1.10) | 89.80 vs 89.80 (+0.00, +0.00%): beats, noise (DM z +0.01) |
| rv_gauss | variance/nll | 6.1764 vs 6.2683 (+0.0919): beats (DM z +4.04) | 6.4291 vs 6.5126 (+0.0835): beats (DM z +4.11) | 6.5661 vs 6.6740 (+0.1079): beats (DM z +2.76) |
| rv_gauss | variance/pit_ks | 0.0442 vs 0.0204 (-0.0238): does not beat, significantly worse (boot z -4.42) | 0.0462 vs 0.0247 (-0.0216): does not beat, significantly worse (boot z -4.44) | 0.0559 vs 0.0225 (-0.0333): does not beat, significantly worse (boot z -4.89) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3179 vs 0.2901 (+0.0278): beats (boot z +3.46) | 0.3047 vs 0.2788 (+0.0259): beats (boot z +2.88) | 0.3034 vs 0.2815 (+0.0219): beats (boot z +2.05) |
| har | variance/crps | 63.07 vs 62.79 (-0.28, -0.45%): does not beat, significantly worse (DM z -3.02) | 77.60 vs 77.21 (-0.39, -0.50%): does not beat, significantly worse (DM z -2.94) | 89.80 vs 89.12 (-0.68, -0.77%): does not beat, significantly worse (DM z -3.47) |
| har | variance/nll | 6.1764 vs 6.1923 (+0.0159): beats, noise (DM z +1.37) | 6.4291 vs 6.4195 (-0.0095): does not beat, noise (DM z -0.94) | 6.5661 vs 6.5682 (+0.0021): beats, noise (DM z +0.16) |
| har | variance/pit_ks | 0.0442 vs 0.0243 (-0.0199): does not beat, significantly worse (boot z -3.92) | 0.0462 vs 0.0277 (-0.0185): does not beat, significantly worse (boot z -6.27) | 0.0559 vs 0.0251 (-0.0308): does not beat, significantly worse (boot z -5.50) |
| har | variance/corr_var_err2_spearman | 0.3179 vs 0.3103 (+0.0076): beats, noise (boot z +1.09) | 0.3047 vs 0.3016 (+0.0031): beats, noise (boot z +0.38) | 0.3034 vs 0.3101 (-0.0067): does not beat, noise (boot z -0.67) |

## Backtest (costs included)

- n_trades: 466
- total_return: 0.0829
- sharpe_net: 9.5677
- sharpe_gross: 9.5677
- sortino: 13.1668
- max_drawdown: 0.0317
- hit_rate: 0.6330
- hit_rate_gross: 0.6330
- profit_factor: 1.2160
- avg_hold_bars: 10.9721
- exposure: 0.3443
- turnover: 972.9054
- fees_paid: 0.0000
- traded_notional: 9729093.5589
- breakeven_cost_bps: 1.7043
- gross_edge_per_trade_bps: 1.7336
- costs_paid: 0.0000
- gross_pnl: 829.0549
- net_pnl: 829.0549

## Training health

7 epoch(s). Pre-clip gradient norm maximum over the run: main 44.1970, indicator 66.4351 (clip 20).
Clipped steps over the run: main 3.0000, indicator 22.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 29.4397 / 11.0191 | 1.0000 / 0.0000 | 0.8% / 0.0% | 0.0000 | 8793.0000 / 9558.0000 / 10052.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.8475 / 3.9277 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 9560.0000 / 10382.0000 / 10845.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.5130 / 32.5571 | 0.0000 / 2.0000 | 0.0% / 1.6% | 0.0000 | 9257.0000 / 10074.0000 / 10501.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 16.6047 / 66.4351 | 0.0000 / 3.0000 | 0.0% / 2.4% | 0.0000 | 8899.0000 / 9644.0000 / 10131.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 44.1970 / 38.9517 | 1.0000 / 2.0000 | 0.8% / 1.6% | 0.0000 | 9538.0000 / 10438.0000 / 10764.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.2512 / 48.6256 | 0.0000 / 4.0000 | 0.0% / 3.1% | 0.0000 | 9487.0000 / 10315.0000 / 10731.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.2023 / 58.5717 | 1.0000 / 11.0000 | 0.8% / 8.7% | 0.0000 | 8901.0000 / 9668.0000 / 10121.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.900 (corr skip/tower=0.526), h1=0.812 (corr skip/tower=0.548), h2=0.767 (corr skip/tower=0.538).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3761, long_above 0.5462, short_below 0.4621, median 0.4974. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +8.29% | +9.57 | +3.17% | 466 |
| buy and hold | +5.54% | +4.90 | +5.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.66% .. +6.13%) | +0.27% | +0.43 | | |

The random null enters at the strategy's rate (0.0479 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 99% of its seeds on net return, 95% on net Sharpe and 99% on gross return.
