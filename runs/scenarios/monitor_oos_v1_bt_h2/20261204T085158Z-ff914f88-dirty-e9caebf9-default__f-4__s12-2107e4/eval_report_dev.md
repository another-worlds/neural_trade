# Evaluation report - dev split - run `20261204T085158Z-ff914f88-dirty-e9caebf9-default__f-4__s12-2107e4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7848 | 8831 | 9453 |
| n_eff of the scored moves (n scored // bars ahead) | 784 | 588 | 472 |
| true up-rate | 0.5015 | 0.5119 | 0.5136 |
| calls up (predicted up-rate) | 0.2427 | 0.3412 | 0.2750 |
| accuracy | 0.5200 | 0.5264 | 0.5033 |
| balanced accuracy | 0.5208 | 0.5303 | 0.5095 |
| precision (up) | 0.5444 | 0.5563 | 0.5308 |
| recall / sensitivity (up) | 0.2635 | 0.3707 | 0.2842 |
| specificity (down) | 0.7781 | 0.6898 | 0.7347 |
| F1 (up) | 0.3551 | 0.4449 | 0.3702 |
| MCC | 0.0485 | 0.0638 | 0.0212 |
| AUC | 0.5361 | 0.5426 | 0.5221 |
| AUC unmasked (every bar that moved, no deadband) | 0.5267 | 0.5372 | 0.5123 |
| Brier | 0.2496 | 0.2495 | 0.2500 |
| ECE (positive class) | 0.0109 | 0.0183 | 0.0213 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0015 | 0.0119 | 0.0136 |
| TP / FP / TN / FN | 1037 / 868 / 3044 / 2899 | 1676 / 1337 / 2973 / 2845 | 1380 / 1220 / 3378 / 3475 |
| Gaussian readout: calls up | 0.4067 | 0.5433 | 0.4896 |
| Gaussian readout: MCC | 0.0193 | 0.0362 | 0.0364 |
| Gaussian readout: AUC | 0.5133 | 0.5252 | 0.5188 |
| Gaussian readout: Brier | 0.2500 | 0.2497 | 0.2499 |
| Gaussian readout: ECE | 0.0029 | 0.0140 | 0.0137 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 78.26 | 96.00 | 109.97 |
| RMSE ($), raw heads | 79.86 | 97.76 | 113.70 |
| RMSE ($), zero prediction | 78.21 | 95.96 | 109.88 |
| MAE ($), served | 52.36 | 63.99 | 73.67 |
| MAE ($), raw heads | 53.46 | 65.27 | 76.18 |
| MAE ($), zero prediction | 52.35 | 64.00 | 73.65 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0012 | -0.0008 | -0.0016 |
| skill vs zero, raw heads | -0.0426 | -0.0378 | -0.0707 |
| EV, served | -0.0012 | -0.0008 | -0.0016 |
| EV, raw heads | -0.0425 | -0.0381 | -0.0710 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0203 | -0.0231 | -0.0378 |
| corr, Spearman, raw heads | 0.0105 | 0.0160 | 0.0112 |
| mean predicted ($), served | -0.04 | 0.15 | 0.09 |
| mean predicted ($), raw heads | -0.34 | 1.92 | 1.14 |
| mean realised ($) | 1.17 | 1.77 | 2.34 |
| share predicted up, raw heads | 0.4135 | 0.5630 | 0.4955 |
| share realised up | 0.5022 | 0.5074 | 0.5088 |
| shrink beta (served = beta x raw, fit on cal) | 0.1046 | 0.0799 | 0.0748 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 39.16 | 47.71 | 55.41 |
| CRPSS vs constant variance | 0.1234 | 0.1263 | 0.1170 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1425 | 0.1396 | 0.1385 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1364 | 0.1334 | 0.1317 |
| NLL | 5.6335 | 5.8304 | 5.9900 |
| PIT KS | 0.0787 | 0.0683 | 0.0878 |
| var / err^2 Spearman | 0.3869 | 0.3840 | 0.3877 |
| coverage of the 90% interval | 0.8917 | 0.8959 | 0.8939 |
| width of the 90% interval ($) | 227.53 | 284.60 | 327.01 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0248 | [-0.0189, 0.0681] | NOISE |
| h1 | 0.0299 | [-0.0142, 0.0745] | NOISE |
| h2 | 0.0177 | [-0.0297, 0.0605] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.105 / h1 0.080 / h2 0.075) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6144 | 0.4758 | 0.5975 |
| abs(d h1) <= abs(d h2) | 0.7662 | 0.7402 | 0.5763 |
| full chain h0 <= h1 <= h2 | 0.4585 | 0.3335 | 0.3097 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6880 | 0.6001 | 0.7273 | 0.4441 |
| expected if the two signs were independent | 0.5479 | 0.4847 | 0.5019 | 0.2742 |

- P(up) unanimity (all three horizons call the same side): 0.7161

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0485 vs 0.0404 (+0.0081): beats, noise (boot z +0.35) | 0.0638 vs 0.0284 (+0.0354): beats, noise (boot z +1.24) | 0.0212 vs 0.0238 (-0.0027): does not beat, noise (boot z -0.08) |
| logreg_lags | direction/auc | 0.5361 vs 0.5387 (-0.0026): does not beat, noise (boot z -0.27) | 0.5426 vs 0.5411 (+0.0015): beats, noise (boot z +0.18) | 0.5221 vs 0.5383 (-0.0161): does not beat, noise (boot z -1.10) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0001): beats, noise (DM z +0.24) | 0.2495 vs 0.2503 (+0.0008): beats, noise (DM z +1.35) | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +0.67) |
| logreg_lags | direction/ece_pos | 0.0109 vs 0.0222 (+0.0113): beats, noise (boot z +1.41) | 0.0183 vs 0.0342 (+0.0159): beats, noise (boot z +1.41) | 0.0213 vs 0.0377 (+0.0164): beats (boot z +2.02) |
| logreg_lags | direction/acc | 0.5200 vs 0.5110 (+0.0090): beats, noise (DM z +0.92) | 0.5264 vs 0.4979 (+0.0285): beats (DM z +1.98) | 0.5033 vs 0.4931 (+0.0103): beats, noise (DM z +0.71) |
| logreg_lags | direction/bal_acc | 0.5208 vs 0.5122 (+0.0086): beats, noise (boot z +0.93) | 0.5303 vs 0.5079 (+0.0224): beats, noise (boot z +1.76) | 0.5095 vs 0.5053 (+0.0042): beats, noise (boot z +0.33) |
| contrarian | direction/mcc | 0.0485 vs 0.0262 (+0.0223): beats, noise (boot z +0.91) | 0.0638 vs 0.0276 (+0.0362): beats, noise (boot z +1.07) | 0.0212 vs -0.0037 (+0.0249): beats, noise (boot z +0.71) |
| contrarian | direction/auc | 0.5361 vs 0.5343 (+0.0018): beats, noise (boot z +0.15) | 0.5426 vs 0.5366 (+0.0060): beats, noise (boot z +0.54) | 0.5221 vs 0.5364 (-0.0143): does not beat, noise (boot z -0.81) |
| contrarian | direction/brier | 0.2496 vs 0.2501 (+0.0004): beats, noise (DM z +0.87) | 0.2495 vs 0.2505 (+0.0010): beats, noise (DM z +1.60) | 0.2500 vs 0.2508 (+0.0008): beats, noise (DM z +0.92) |
| contrarian | direction/ece_pos | 0.0109 vs 0.0233 (+0.0123): beats, noise (boot z +1.37) | 0.0183 vs 0.0355 (+0.0173): beats, noise (boot z +1.50) | 0.0213 vs 0.0422 (+0.0208): beats (boot z +2.26) |
| contrarian | direction/acc | 0.5200 vs 0.5055 (+0.0145): beats, noise (DM z +1.36) | 0.5264 vs 0.4963 (+0.0301): beats (DM z +1.97) | 0.5033 vs 0.4867 (+0.0166): beats, noise (DM z +1.13) |
| contrarian | direction/bal_acc | 0.5208 vs 0.5068 (+0.0140): beats, noise (boot z +1.46) | 0.5303 vs 0.5067 (+0.0235): beats, noise (boot z +1.73) | 0.5095 vs 0.4993 (+0.0102): beats, noise (boot z +0.81) |
| class_prior | direction/mcc | 0.0485 vs 0.0000 (+0.0485): beats, noise (boot z +1.87) | 0.0638 vs 0.0000 (+0.0638): beats (boot z +2.14) | 0.0212 vs 0.0000 (+0.0212): beats, noise (boot z +0.72) |
| class_prior | direction/auc | 0.5361 vs 0.5000 (+0.0361): beats (boot z +2.25) | 0.5426 vs 0.5000 (+0.0426): beats (boot z +2.31) | 0.5221 vs 0.5000 (+0.0221): beats, noise (boot z +1.15) |
| class_prior | direction/brier | 0.2496 vs 0.2505 (+0.0008): beats, noise (DM z +1.45) | 0.2495 vs 0.2510 (+0.0015): beats (DM z +2.20) | 0.2500 vs 0.2513 (+0.0013): beats, noise (DM z +1.59) |
| class_prior | direction/ece_pos | 0.0109 vs 0.0218 (+0.0109): beats, noise (boot z +1.18) | 0.0183 vs 0.0337 (+0.0155): beats, noise (boot z +1.37) | 0.0213 vs 0.0387 (+0.0174): beats (boot z +2.00) |
| class_prior | direction/acc | 0.5200 vs 0.4985 (+0.0215): beats, noise (DM z +1.71) | 0.5264 vs 0.4881 (+0.0384): beats (DM z +2.26) | 0.5033 vs 0.4864 (+0.0169): beats, noise (DM z +1.06) |
| class_prior | direction/bal_acc | 0.5208 vs 0.5000 (+0.0208): beats, noise (boot z +1.90) | 0.5303 vs 0.5000 (+0.0303): beats (boot z +2.14) | 0.5095 vs 0.5000 (+0.0095): beats, noise (boot z +0.72) |
| zero_delta | delta/rmse | 78.26 vs 78.21 (-0.05, -0.06%): does not beat, noise (DM z -1.09) | 96.00 vs 95.96 (-0.04, -0.04%): does not beat, noise (DM z -0.92) | 109.97 vs 109.88 (-0.09, -0.08%): does not beat, noise (DM z -1.35) |
| zero_delta | delta/mae | 52.36 vs 52.35 (-0.01, -0.02%): does not beat, noise (DM z -0.37) | 63.99 vs 64.00 (+0.01, +0.02%): beats, noise (DM z +0.45) | 73.67 vs 73.65 (-0.02, -0.03%): does not beat, noise (DM z -0.47) |
| mean_delta | delta/rmse | 78.26 vs 78.42 (+0.17, +0.21%): beats, noise (DM z +1.40) | 96.00 vs 96.36 (+0.36, +0.37%): beats, noise (DM z +1.74) | 109.97 vs 110.49 (+0.52, +0.47%): beats, noise (DM z +1.64) |
| mean_delta | delta/mae | 52.36 vs 52.57 (+0.21, +0.40%): beats (DM z +2.25) | 63.99 vs 64.49 (+0.50, +0.77%): beats (DM z +2.87) | 73.67 vs 74.42 (+0.75, +1.01%): beats (DM z +2.83) |
| const_var | variance/crps | 39.16 vs 44.67 (+5.51, +12.34%): beats (DM z +23.84) | 47.71 vs 54.61 (+6.90, +12.63%): beats (DM z +19.80) | 55.41 vs 62.75 (+7.34, +11.70%): beats (DM z +16.83) |
| const_var | variance/nll | 5.6335 vs 5.9185 (+0.2851): beats (DM z +18.26) | 5.8304 vs 6.1173 (+0.2869): beats (DM z +14.34) | 5.9900 vs 6.2526 (+0.2627): beats (DM z +13.42) |
| const_var | variance/pit_ks | 0.0787 vs 0.1761 (+0.0974): beats (boot z +13.58) | 0.0683 vs 0.1780 (+0.1097): beats (boot z +13.21) | 0.0878 vs 0.1817 (+0.0939): beats (boot z +12.36) |
| const_var | variance/corr_var_err2_spearman | 0.3869 vs 0.0000 (+0.3869): beats (boot z +16.38) | 0.3840 vs 0.0000 (+0.3840): beats (boot z +15.61) | 0.3877 vs 0.0000 (+0.3877): beats (boot z +14.44) |
| rv_gauss | variance/crps | 39.16 vs 38.58 (-0.58, -1.50%): does not beat, significantly worse (DM z -5.11) | 47.71 vs 47.32 (-0.39, -0.83%): does not beat, significantly worse (DM z -2.77) | 55.41 vs 54.48 (-0.93, -1.70%): does not beat, significantly worse (DM z -4.30) |
| rv_gauss | variance/nll | 5.6335 vs 5.7307 (+0.0972): beats (DM z +2.09) | 5.8304 vs 5.9353 (+0.1049): beats (DM z +2.13) | 5.9900 vs 6.0534 (+0.0635): beats, noise (DM z +1.37) |
| rv_gauss | variance/pit_ks | 0.0787 vs 0.0292 (-0.0496): does not beat, significantly worse (boot z -5.84) | 0.0683 vs 0.0295 (-0.0388): does not beat, significantly worse (boot z -4.31) | 0.0878 vs 0.0298 (-0.0580): does not beat, significantly worse (boot z -6.45) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3869 vs 0.3823 (+0.0046): beats, noise (boot z +0.67) | 0.3840 vs 0.3785 (+0.0056): beats, noise (boot z +0.74) | 0.3877 vs 0.3806 (+0.0071): beats, noise (boot z +0.69) |
| har | variance/crps | 39.16 vs 38.31 (-0.85, -2.23%): does not beat, significantly worse (DM z -8.82) | 47.71 vs 46.98 (-0.73, -1.55%): does not beat, significantly worse (DM z -6.75) | 55.41 vs 54.06 (-1.35, -2.50%): does not beat, significantly worse (DM z -8.02) |
| har | variance/nll | 5.6335 vs 5.6124 (-0.0211): does not beat, noise (DM z -1.17) | 5.8304 vs 5.8095 (-0.0209): does not beat, noise (DM z -1.35) | 5.9900 vs 5.9401 (-0.0498): does not beat, significantly worse (DM z -2.95) |
| har | variance/pit_ks | 0.0787 vs 0.0203 (-0.0585): does not beat, significantly worse (boot z -13.39) | 0.0683 vs 0.0279 (-0.0405): does not beat, significantly worse (boot z -7.34) | 0.0878 vs 0.0355 (-0.0523): does not beat, significantly worse (boot z -10.66) |
| har | variance/corr_var_err2_spearman | 0.3869 vs 0.3970 (-0.0101): does not beat, noise (boot z -1.75) | 0.3840 vs 0.3940 (-0.0100): does not beat, noise (boot z -1.58) | 0.3877 vs 0.3988 (-0.0112): does not beat, noise (boot z -1.23) |

## Backtest (costs included)

- n_trades: 331
- total_return: -0.0040
- sharpe_net: -0.6894
- sharpe_gross: -0.6894
- sortino: -0.9345
- max_drawdown: 0.0322
- hit_rate: 0.5982
- hit_rate_gross: 0.5982
- profit_factor: 0.9811
- avg_hold_bars: 11.0363
- exposure: 0.2460
- turnover: 657.7366
- fees_paid: 0.0000
- traded_notional: 6577360.2672
- breakeven_cost_bps: -0.1218
- gross_edge_per_trade_bps: -0.1069
- costs_paid: 0.0000
- gross_pnl: -40.0496
- net_pnl: -40.0496

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 274.1387, indicator 539.1434 (clip 20).
Clipped steps over the run: main 11.0000, indicator 19.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 72.0895 / 19.2044 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3154.0000 / 3472.0000 / 3674.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.4019 / 3.2504 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3132.0000 / 3482.0000 / 3746.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.9636 / 6.1766 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3196.0000 / 3464.0000 / 3662.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.8495 / 12.0923 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3736.0000 / 4227.0000 / 4468.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.3482 / 27.9179 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3141.0000 / 3483.0000 / 3683.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 25.0494 / 9.4002 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3139.0000 / 3408.0000 / 3674.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 274.1387 / 539.1434 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3255.0000 / 3623.0000 / 3851.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 101.1688 / 72.1348 | 4.0000 / 4.0000 | 9.3% / 9.3% | 0.0000 | 3118.0000 / 3448.0000 / 3654.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 35.0453 / 118.8581 | 4.0000 / 9.0000 | 9.3% / 20.9% | 0.0000 | 3158.0000 / 3485.0000 / 3728.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.649 (corr skip/tower=0.076), h1=0.844 (corr skip/tower=0.001), h2=0.410 (corr skip/tower=0.082).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-17T07:47:00 .. 2026-07-27T15:17:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5728, long_above 0.5119, short_below 0.4684, median 0.4902. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.40% | -0.69 | +3.22% | 331 |
| buy and hold | +2.70% | +3.52 | +4.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.47% .. +3.17%) | -0.18% | -0.41 | | |

The random null enters at the strategy's rate (0.0296 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 51% of its seeds on net return, 52% on net Sharpe and 51% on gross return.
