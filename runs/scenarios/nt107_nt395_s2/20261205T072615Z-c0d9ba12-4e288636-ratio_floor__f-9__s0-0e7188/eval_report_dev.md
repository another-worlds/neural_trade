# Evaluation report - dev split - run `20261205T072615Z-c0d9ba12-4e288636-ratio_floor__f-9__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.6194 | 0.6684 | 0.5372 |
| accuracy | 0.5376 | 0.5274 | 0.5321 |
| balanced accuracy | 0.5348 | 0.5227 | 0.5314 |
| precision (up) | 0.5400 | 0.5310 | 0.5393 |
| recall / sensitivity (up) | 0.6534 | 0.6904 | 0.5679 |
| specificity (down) | 0.4162 | 0.3549 | 0.4948 |
| F1 (up) | 0.5913 | 0.6003 | 0.5533 |
| MCC | 0.0717 | 0.0482 | 0.0629 |
| AUC | 0.5553 | 0.5443 | 0.5432 |
| AUC unmasked (every bar that moved, no deadband) | 0.5478 | 0.5399 | 0.5398 |
| Brier | 0.2491 | 0.2489 | 0.2489 |
| ECE (positive class) | 0.0300 | 0.0147 | 0.0157 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 3872 / 3299 / 2352 / 2054 | 4302 / 3800 / 2091 / 1929 | 3613 / 3086 / 3023 / 2749 |
| Gaussian readout: calls up | 0.4729 | 0.5992 | 0.5530 |
| Gaussian readout: MCC | 0.0313 | 0.0081 | 0.0150 |
| Gaussian readout: AUC | 0.5149 | 0.5141 | 0.5156 |
| Gaussian readout: Brier | 0.2499 | 0.2496 | 0.2498 |
| Gaussian readout: ECE | 0.0123 | 0.0104 | 0.0086 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.55 | 213.21 | 246.05 |
| RMSE ($), raw heads | 176.31 | 215.80 | 250.10 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.88 | 148.99 | 171.73 |
| MAE ($), raw heads | 123.59 | 151.62 | 175.89 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0007 | 0.0016 | 0.0019 |
| skill vs zero, raw heads | -0.0080 | -0.0228 | -0.0313 |
| EV, served | 0.0008 | 0.0016 | 0.0019 |
| EV, raw heads | -0.0078 | -0.0227 | -0.0313 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0335 | 0.0407 | 0.0442 |
| corr, Spearman, raw heads | 0.0285 | 0.0157 | 0.0193 |
| mean predicted ($), served | -0.92 | 0.27 | -0.28 |
| mean predicted ($), raw heads | -2.25 | 1.16 | -1.19 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.4833 | 0.6047 | 0.5569 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.4101 | 0.2346 | 0.2387 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 90.22 | 109.93 | 127.15 |
| CRPSS vs constant variance | 0.0232 | 0.0226 | 0.0197 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0305 | 0.0304 | 0.0299 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0296 | 0.0292 | 0.0278 |
| NLL | 6.5130 | 6.7171 | 6.8642 |
| PIT KS | 0.0435 | 0.0424 | 0.0461 |
| var / err^2 Spearman | 0.3033 | 0.2893 | 0.2766 |
| coverage of the 90% interval | 0.9133 | 0.9110 | 0.9124 |
| width of the 90% interval ($) | 563.44 | 690.60 | 798.90 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0557 | [0.0323, 0.0811] | WORKS |
| h1 | 0.0583 | [0.0312, 0.0920] | WORKS |
| h2 | 0.0246 | [-0.0080, 0.0587] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.410 / h1 0.235 / h2 0.239) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7589 | 0.4924 | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.7352 | 0.7435 | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.5335 | 0.3234 | 0.2860 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6074 | 0.7322 | 0.7148 | 0.4720 |
| expected if the two signs were independent | 0.4963 | 0.5345 | 0.5041 | 0.3096 |

- P(up) unanimity (all three horizons call the same side): 0.7765

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0717 vs 0.0691 (+0.0025): beats, noise (boot z +0.34) | 0.0482 vs 0.0496 (-0.0014): does not beat, noise (boot z -0.08) | 0.0629 vs 0.0527 (+0.0102): beats, noise (boot z +0.53) |
| logreg_lags | direction/auc | 0.5553 vs 0.5537 (+0.0016): beats, noise (boot z +0.41) | 0.5443 vs 0.5520 (-0.0077): does not beat, noise (boot z -0.64) | 0.5432 vs 0.5501 (-0.0070): does not beat, noise (boot z -0.51) |
| logreg_lags | direction/brier | 0.2491 vs 0.2483 (-0.0008): does not beat, significantly worse (DM z -2.38) | 0.2489 vs 0.2481 (-0.0008): does not beat, noise (DM z -1.34) | 0.2489 vs 0.2480 (-0.0009): does not beat, noise (DM z -1.06) |
| logreg_lags | direction/ece_pos | 0.0300 vs 0.0180 (-0.0120): does not beat, significantly worse (boot z -2.47) | 0.0147 vs 0.0061 (-0.0086): does not beat, noise (boot z -0.93) | 0.0157 vs 0.0084 (-0.0073): does not beat, noise (boot z -0.58) |
| logreg_lags | direction/acc | 0.5376 vs 0.5365 (+0.0011): beats, noise (DM z +0.30) | 0.5274 vs 0.5285 (-0.0011): does not beat, noise (DM z -0.13) | 0.5321 vs 0.5279 (+0.0042): beats, noise (DM z +0.37) |
| logreg_lags | direction/bal_acc | 0.5348 vs 0.5332 (+0.0016): beats, noise (boot z +0.45) | 0.5227 vs 0.5214 (+0.0013): beats, noise (boot z +0.15) | 0.5314 vs 0.5230 (+0.0084): beats, noise (boot z +0.90) |
| contrarian | direction/mcc | 0.0717 vs 0.0672 (+0.0044): beats, noise (boot z +0.25) | 0.0482 vs 0.0331 (+0.0151): beats, noise (boot z +0.66) | 0.0629 vs 0.0265 (+0.0364): beats, noise (boot z +1.33) |
| contrarian | direction/auc | 0.5553 vs 0.5432 (+0.0121): beats, noise (boot z +1.23) | 0.5443 vs 0.5351 (+0.0092): beats, noise (boot z +0.70) | 0.5432 vs 0.5352 (+0.0079): beats, noise (boot z +0.49) |
| contrarian | direction/brier | 0.2491 vs 0.2491 (+0.0000): beats, noise (DM z +0.02) | 0.2489 vs 0.2490 (+0.0001): beats, noise (DM z +0.19) | 0.2489 vs 0.2489 (-0.0000): does not beat, noise (DM z -0.01) |
| contrarian | direction/ece_pos | 0.0300 vs 0.0221 (-0.0079): does not beat, noise (boot z -0.96) | 0.0147 vs 0.0030 (-0.0117): does not beat, noise (boot z -1.26) | 0.0157 vs 0.0035 (-0.0122): does not beat, noise (boot z -1.07) |
| contrarian | direction/acc | 0.5376 vs 0.5356 (+0.0020): beats, noise (DM z +0.24) | 0.5274 vs 0.5213 (+0.0061): beats, noise (DM z +0.59) | 0.5321 vs 0.5166 (+0.0156): beats, noise (DM z +1.09) |
| contrarian | direction/bal_acc | 0.5348 vs 0.5321 (+0.0027): beats, noise (boot z +0.33) | 0.5227 vs 0.5144 (+0.0083): beats, noise (boot z +0.80) | 0.5314 vs 0.5114 (+0.0200): beats, noise (boot z +1.56) |
| class_prior | direction/mcc | 0.0717 vs 0.0000 (+0.0717): beats (boot z +4.28) | 0.0482 vs 0.0000 (+0.0482): beats (boot z +2.20) | 0.0629 vs 0.0000 (+0.0629): beats (boot z +2.60) |
| class_prior | direction/auc | 0.5553 vs 0.5000 (+0.0553): beats (boot z +5.30) | 0.5443 vs 0.5000 (+0.0443): beats (boot z +3.16) | 0.5432 vs 0.5000 (+0.0432): beats (boot z +2.79) |
| class_prior | direction/brier | 0.2491 vs 0.2499 (+0.0008): beats (DM z +4.25) | 0.2489 vs 0.2498 (+0.0009): beats (DM z +2.26) | 0.2489 vs 0.2499 (+0.0010): beats, noise (DM z +1.57) |
| class_prior | direction/ece_pos | 0.0300 vs 0.0064 (-0.0236): does not beat, significantly worse (boot z -2.31) | 0.0147 vs 0.0027 (-0.0120): does not beat, noise (boot z -1.26) | 0.0157 vs 0.0020 (-0.0137): does not beat, noise (boot z -1.19) |
| class_prior | direction/acc | 0.5376 vs 0.5119 (+0.0257): beats (DM z +2.17) | 0.5274 vs 0.5140 (+0.0134): beats, noise (DM z +0.98) | 0.5321 vs 0.5101 (+0.0220): beats, noise (DM z +1.20) |
| class_prior | direction/bal_acc | 0.5348 vs 0.5000 (+0.0348): beats (boot z +4.28) | 0.5227 vs 0.5000 (+0.0227): beats (boot z +2.21) | 0.5314 vs 0.5000 (+0.0314): beats (boot z +2.60) |
| zero_delta | delta/rmse | 175.55 vs 175.61 (+0.06, +0.04%): beats, noise (DM z +0.24) | 213.21 vs 213.39 (+0.17, +0.08%): beats, noise (DM z +0.50) | 246.05 vs 246.28 (+0.23, +0.09%): beats, noise (DM z +0.43) |
| zero_delta | delta/mae | 122.88 vs 122.85 (-0.03, -0.02%): does not beat, noise (DM z -0.16) | 148.99 vs 148.95 (-0.04, -0.03%): does not beat, noise (DM z -0.22) | 171.73 vs 171.67 (-0.05, -0.03%): does not beat, noise (DM z -0.17) |
| mean_delta | delta/rmse | 175.55 vs 175.61 (+0.07, +0.04%): beats, noise (DM z +0.25) | 213.21 vs 213.39 (+0.18, +0.08%): beats, noise (DM z +0.52) | 246.05 vs 246.28 (+0.23, +0.10%): beats, noise (DM z +0.45) |
| mean_delta | delta/mae | 122.88 vs 122.87 (-0.01, -0.01%): does not beat, noise (DM z -0.07) | 148.99 vs 148.97 (-0.02, -0.01%): does not beat, noise (DM z -0.08) | 171.73 vs 171.71 (-0.02, -0.01%): does not beat, noise (DM z -0.05) |
| const_var | variance/crps | 90.22 vs 92.37 (+2.15, +2.32%): beats (DM z +6.10) | 109.93 vs 112.47 (+2.54, +2.26%): beats (DM z +4.50) | 127.15 vs 129.71 (+2.56, +1.97%): beats (DM z +3.17) |
| const_var | variance/nll | 6.5130 vs 6.5876 (+0.0746): beats (DM z +3.78) | 6.7171 vs 6.7821 (+0.0650): beats (DM z +2.74) | 6.8642 vs 6.9254 (+0.0612): beats (DM z +2.31) |
| const_var | variance/pit_ks | 0.0435 vs 0.0644 (+0.0209): beats (boot z +3.06) | 0.0424 vs 0.0740 (+0.0316): beats (boot z +3.37) | 0.0461 vs 0.0767 (+0.0306): beats (boot z +3.71) |
| const_var | variance/corr_var_err2_spearman | 0.3033 vs 0.0000 (+0.3033): beats (boot z +11.60) | 0.2893 vs 0.0000 (+0.2893): beats (boot z +10.19) | 0.2766 vs 0.0000 (+0.2766): beats (boot z +8.81) |
| rv_gauss | variance/crps | 90.22 vs 89.63 (-0.59, -0.66%): does not beat, significantly worse (DM z -3.01) | 109.93 vs 109.19 (-0.74, -0.68%): does not beat, significantly worse (DM z -2.67) | 127.15 vs 126.11 (-1.04, -0.83%): does not beat, significantly worse (DM z -2.81) |
| rv_gauss | variance/nll | 6.5130 vs 6.5484 (+0.0354): beats (DM z +2.06) | 6.7171 vs 6.7479 (+0.0308): beats, noise (DM z +1.47) | 6.8642 vs 6.8982 (+0.0339): beats, noise (DM z +1.30) |
| rv_gauss | variance/pit_ks | 0.0435 vs 0.0166 (-0.0268): does not beat, significantly worse (boot z -5.27) | 0.0424 vs 0.0223 (-0.0201): does not beat, significantly worse (boot z -3.38) | 0.0461 vs 0.0214 (-0.0247): does not beat, significantly worse (boot z -4.18) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3033 vs 0.2978 (+0.0054): beats, noise (boot z +0.58) | 0.2893 vs 0.2798 (+0.0096): beats, noise (boot z +0.87) | 0.2766 vs 0.2753 (+0.0013): beats, noise (boot z +0.12) |
| har | variance/crps | 90.22 vs 89.55 (-0.67, -0.74%): does not beat, significantly worse (DM z -3.41) | 109.93 vs 109.05 (-0.87, -0.80%): does not beat, significantly worse (DM z -3.03) | 127.15 vs 125.84 (-1.31, -1.04%): does not beat, significantly worse (DM z -3.31) |
| har | variance/nll | 6.5130 vs 6.5174 (+0.0045): beats, noise (DM z +0.36) | 6.7171 vs 6.7066 (-0.0105): does not beat, noise (DM z -0.70) | 6.8642 vs 6.8489 (-0.0153): does not beat, noise (DM z -0.91) |
| har | variance/pit_ks | 0.0435 vs 0.0192 (-0.0243): does not beat, significantly worse (boot z -4.88) | 0.0424 vs 0.0285 (-0.0139): does not beat, significantly worse (boot z -2.29) | 0.0461 vs 0.0273 (-0.0189): does not beat, significantly worse (boot z -4.49) |
| har | variance/corr_var_err2_spearman | 0.3033 vs 0.3046 (-0.0013): does not beat, noise (boot z -0.14) | 0.2893 vs 0.2852 (+0.0042): beats, noise (boot z +0.36) | 0.2766 vs 0.2776 (-0.0010): does not beat, noise (boot z -0.08) |

## Backtest (costs included)

- n_trades: 521
- total_return: 0.0674
- sharpe_net: 5.7029
- sharpe_gross: 5.7029
- sortino: 7.7466
- max_drawdown: 0.0311
- hit_rate: 0.6334
- hit_rate_gross: 0.6334
- profit_factor: 1.1262
- avg_hold_bars: 8.8004
- exposure: 0.3088
- turnover: 1087.4501
- fees_paid: 0.0000
- traded_notional: 10874037.9627
- breakeven_cost_bps: 1.2395
- gross_edge_per_trade_bps: 1.2931
- costs_paid: 0.0000
- gross_pnl: 673.9066
- net_pnl: 673.9066

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 62.2244, indicator 155.3462 (clip 20).
Clipped steps over the run: main 13.0000, indicator 18.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8763 / 28.1535 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 8.5454 / 16.5083 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.6027 / 6.1250 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.1297 / 32.1241 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.5321 / 31.4783 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.4510 / 25.2753 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 62.2244 / 155.3462 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 25.3869 / 51.2693 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3331.0000 / 3613.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 29.0404 / 76.0520 | 7.0000 / 4.0000 | 16.3% / 9.3% | 0.0000 | 3321.0000 / 3609.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.886 (corr skip/tower=0.113), h1=0.542 (corr skip/tower=-0.036), h2=0.529 (corr skip/tower=-0.069).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6524, long_above 0.5221, short_below 0.4874, median 0.5018. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +6.74% | +5.70 | +3.11% | 521 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.79% .. +9.99%) | +0.69% | +0.74 | | |

The random null enters at the strategy's rate (0.0508 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 90% of its seeds on net return, 86% on net Sharpe and 90% on gross return.
