# Evaluation report - dev split - run `20261223T021329Z-d371ae8e-dirty-f3f38626-ind_skip_A__f-9__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.5405 | 0.5572 | 0.5275 |
| accuracy | 0.5514 | 0.5500 | 0.5536 |
| balanced accuracy | 0.5505 | 0.5484 | 0.5531 |
| precision (up) | 0.5586 | 0.5574 | 0.5604 |
| recall / sensitivity (up) | 0.5898 | 0.6042 | 0.5795 |
| specificity (down) | 0.5112 | 0.4926 | 0.5266 |
| F1 (up) | 0.5738 | 0.5799 | 0.5698 |
| MCC | 0.1013 | 0.0975 | 0.1063 |
| AUC | 0.5610 | 0.5643 | 0.5681 |
| AUC unmasked (every bar that moved, no deadband) | 0.5528 | 0.5548 | 0.5589 |
| Brier | 0.2484 | 0.2479 | 0.2475 |
| ECE (positive class) | 0.0361 | 0.0296 | 0.0293 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 3495 / 2762 / 2889 / 2431 | 3765 / 2989 / 2902 / 2466 | 3687 / 2892 / 3217 / 2675 |
| Gaussian readout: calls up | 0.5209 | 0.6059 | 0.6716 |
| Gaussian readout: MCC | 0.0155 | 0.0204 | 0.0475 |
| Gaussian readout: AUC | 0.5074 | 0.5215 | 0.5365 |
| Gaussian readout: Brier | 0.2499 | 0.2495 | 0.2493 |
| Gaussian readout: ECE | 0.0114 | 0.0119 | 0.0173 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.63 | 213.13 | 245.87 |
| RMSE ($), raw heads | 177.16 | 215.78 | 248.73 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.87 | 148.77 | 171.28 |
| MAE ($), raw heads | 124.10 | 150.93 | 174.27 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0003 | 0.0024 | 0.0033 |
| skill vs zero, raw heads | -0.0177 | -0.0226 | -0.0200 |
| EV, served | -0.0003 | 0.0024 | 0.0033 |
| EV, raw heads | -0.0177 | -0.0225 | -0.0182 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0004 | 0.0519 | 0.0736 |
| corr, Spearman, raw heads | 0.0122 | 0.0334 | 0.0606 |
| mean predicted ($), served | 0.11 | 0.28 | 1.30 |
| mean predicted ($), raw heads | 0.86 | 1.75 | 10.74 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.5246 | 0.6048 | 0.6665 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.1273 | 0.1600 | 0.1208 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 90.26 | 109.61 | 126.73 |
| CRPSS vs constant variance | 0.0228 | 0.0255 | 0.0230 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0305 | 0.0304 | 0.0299 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0296 | 0.0292 | 0.0278 |
| NLL | 6.5127 | 6.7122 | 6.8618 |
| PIT KS | 0.0438 | 0.0452 | 0.0453 |
| var / err^2 Spearman | 0.2983 | 0.2825 | 0.2710 |
| coverage of the 90% interval | 0.9131 | 0.9097 | 0.9123 |
| width of the 90% interval ($) | 563.65 | 689.20 | 799.33 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0335 | [0.0067, 0.0609] | WORKS |
| h1 | 0.0508 | [0.0174, 0.0848] | WORKS |
| h2 | 0.0493 | [0.0123, 0.0855] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.127 / h1 0.160 / h2 0.121) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7546 | 0.8224 | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.7545 | 0.5961 | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.5538 | 0.4553 | 0.2860 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6026 | 0.6461 | 0.6417 | 0.4445 |
| expected if the two signs were independent | 0.5017 | 0.5120 | 0.5082 | 0.3296 |

- P(up) unanimity (all three horizons call the same side): 0.8608

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.1013 vs 0.0691 (+0.0322): beats (boot z +2.29) | 0.0975 vs 0.0496 (+0.0479): beats (boot z +2.87) | 0.1063 vs 0.0527 (+0.0536): beats (boot z +3.01) |
| logreg_lags | direction/auc | 0.5610 vs 0.5537 (+0.0073): beats, noise (boot z +0.87) | 0.5643 vs 0.5520 (+0.0123): beats, noise (boot z +1.27) | 0.5681 vs 0.5501 (+0.0180): beats, noise (boot z +1.60) |
| logreg_lags | direction/brier | 0.2484 vs 0.2483 (-0.0002): does not beat, noise (DM z -0.39) | 0.2479 vs 0.2481 (+0.0001): beats, noise (DM z +0.23) | 0.2475 vs 0.2480 (+0.0005): beats, noise (DM z +0.54) |
| logreg_lags | direction/ece_pos | 0.0361 vs 0.0180 (-0.0181): does not beat, significantly worse (boot z -2.43) | 0.0296 vs 0.0061 (-0.0236): does not beat, significantly worse (boot z -2.28) | 0.0293 vs 0.0084 (-0.0209): does not beat, noise (boot z -1.61) |
| logreg_lags | direction/acc | 0.5514 vs 0.5365 (+0.0149): beats (DM z +2.03) | 0.5500 vs 0.5285 (+0.0215): beats (DM z +2.08) | 0.5536 vs 0.5279 (+0.0257): beats (DM z +2.18) |
| logreg_lags | direction/bal_acc | 0.5505 vs 0.5332 (+0.0173): beats (boot z +2.48) | 0.5484 vs 0.5214 (+0.0270): beats (boot z +3.39) | 0.5531 vs 0.5230 (+0.0301): beats (boot z +3.46) |
| contrarian | direction/mcc | 0.1013 vs 0.0672 (+0.0341): beats, noise (boot z +1.73) | 0.0975 vs 0.0331 (+0.0644): beats (boot z +2.76) | 0.1063 vs 0.0265 (+0.0798): beats (boot z +3.02) |
| contrarian | direction/auc | 0.5610 vs 0.5432 (+0.0178): beats, noise (boot z +1.40) | 0.5643 vs 0.5351 (+0.0293): beats (boot z +2.19) | 0.5681 vs 0.5352 (+0.0329): beats (boot z +2.20) |
| contrarian | direction/brier | 0.2484 vs 0.2491 (+0.0007): beats, noise (DM z +1.74) | 0.2479 vs 0.2490 (+0.0011): beats, noise (DM z +1.70) | 0.2475 vs 0.2489 (+0.0014): beats, noise (DM z +1.66) |
| contrarian | direction/ece_pos | 0.0361 vs 0.0221 (-0.0139): does not beat, noise (boot z -1.41) | 0.0296 vs 0.0030 (-0.0266): does not beat, significantly worse (boot z -2.37) | 0.0293 vs 0.0035 (-0.0258): does not beat, significantly worse (boot z -2.00) |
| contrarian | direction/acc | 0.5514 vs 0.5356 (+0.0158): beats, noise (DM z +1.59) | 0.5500 vs 0.5213 (+0.0287): beats (DM z +2.34) | 0.5536 vs 0.5166 (+0.0370): beats (DM z +2.52) |
| contrarian | direction/bal_acc | 0.5505 vs 0.5321 (+0.0184): beats, noise (boot z +1.92) | 0.5484 vs 0.5144 (+0.0340): beats (boot z +3.12) | 0.5531 vs 0.5114 (+0.0417): beats (boot z +3.37) |
| class_prior | direction/mcc | 0.1013 vs 0.0000 (+0.1013): beats (boot z +5.81) | 0.0975 vs 0.0000 (+0.0975): beats (boot z +4.79) | 0.1063 vs 0.0000 (+0.1063): beats (boot z +4.56) |
| class_prior | direction/auc | 0.5610 vs 0.5000 (+0.0610): beats (boot z +5.40) | 0.5643 vs 0.5000 (+0.0643): beats (boot z +4.77) | 0.5681 vs 0.5000 (+0.0681): beats (boot z +4.45) |
| class_prior | direction/brier | 0.2484 vs 0.2499 (+0.0015): beats (DM z +3.78) | 0.2479 vs 0.2498 (+0.0019): beats (DM z +2.92) | 0.2475 vs 0.2499 (+0.0024): beats (DM z +2.76) |
| class_prior | direction/ece_pos | 0.0361 vs 0.0064 (-0.0296): does not beat, significantly worse (boot z -2.69) | 0.0296 vs 0.0027 (-0.0269): does not beat, significantly worse (boot z -2.33) | 0.0293 vs 0.0020 (-0.0273): does not beat, significantly worse (boot z -2.06) |
| class_prior | direction/acc | 0.5514 vs 0.5119 (+0.0396): beats (DM z +2.81) | 0.5500 vs 0.5140 (+0.0360): beats (DM z +2.19) | 0.5536 vs 0.5101 (+0.0435): beats (DM z +2.28) |
| class_prior | direction/bal_acc | 0.5505 vs 0.5000 (+0.0505): beats (boot z +5.82) | 0.5484 vs 0.5000 (+0.0484): beats (boot z +4.80) | 0.5531 vs 0.5000 (+0.0531): beats (boot z +4.57) |
| zero_delta | delta/rmse | 175.63 vs 175.61 (-0.02, -0.01%): does not beat, noise (DM z -0.32) | 213.13 vs 213.39 (+0.25, +0.12%): beats, noise (DM z +1.03) | 245.87 vs 246.28 (+0.40, +0.16%): beats, noise (DM z +1.55) |
| zero_delta | delta/mae | 122.87 vs 122.85 (-0.01, -0.01%): does not beat, noise (DM z -0.22) | 148.77 vs 148.95 (+0.17, +0.12%): beats, noise (DM z +1.25) | 171.28 vs 171.67 (+0.39, +0.23%): beats (DM z +2.49) |
| mean_delta | delta/rmse | 175.63 vs 175.61 (-0.02, -0.01%): does not beat, noise (DM z -0.28) | 213.13 vs 213.39 (+0.26, +0.12%): beats, noise (DM z +1.06) | 245.87 vs 246.28 (+0.41, +0.17%): beats, noise (DM z +1.53) |
| mean_delta | delta/mae | 122.87 vs 122.87 (+0.00, +0.00%): beats, noise (DM z +0.08) | 148.77 vs 148.97 (+0.20, +0.14%): beats, noise (DM z +1.40) | 171.28 vs 171.71 (+0.43, +0.25%): beats (DM z +2.45) |
| const_var | variance/crps | 90.26 vs 92.37 (+2.11, +2.28%): beats (DM z +6.42) | 109.61 vs 112.47 (+2.87, +2.55%): beats (DM z +5.45) | 126.73 vs 129.71 (+2.98, +2.30%): beats (DM z +3.94) |
| const_var | variance/nll | 6.5127 vs 6.5876 (+0.0749): beats (DM z +3.92) | 6.7122 vs 6.7821 (+0.0698): beats (DM z +3.05) | 6.8618 vs 6.9254 (+0.0636): beats (DM z +2.40) |
| const_var | variance/pit_ks | 0.0438 vs 0.0644 (+0.0206): beats (boot z +3.32) | 0.0452 vs 0.0740 (+0.0288): beats (boot z +4.22) | 0.0453 vs 0.0767 (+0.0315): beats (boot z +4.31) |
| const_var | variance/corr_var_err2_spearman | 0.2983 vs 0.0000 (+0.2983): beats (boot z +11.30) | 0.2825 vs 0.0000 (+0.2825): beats (boot z +9.91) | 0.2710 vs 0.0000 (+0.2710): beats (boot z +8.76) |
| rv_gauss | variance/crps | 90.26 vs 89.63 (-0.63, -0.70%): does not beat, significantly worse (DM z -3.62) | 109.61 vs 109.19 (-0.42, -0.38%): does not beat, noise (DM z -1.78) | 126.73 vs 126.11 (-0.62, -0.49%): does not beat, noise (DM z -1.93) |
| rv_gauss | variance/nll | 6.5127 vs 6.5484 (+0.0357): beats (DM z +1.98) | 6.7122 vs 6.7479 (+0.0357): beats, noise (DM z +1.60) | 6.8618 vs 6.8982 (+0.0364): beats, noise (DM z +1.33) |
| rv_gauss | variance/pit_ks | 0.0438 vs 0.0166 (-0.0271): does not beat, significantly worse (boot z -5.63) | 0.0452 vs 0.0223 (-0.0229): does not beat, significantly worse (boot z -5.12) | 0.0453 vs 0.0214 (-0.0239): does not beat, significantly worse (boot z -3.88) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2983 vs 0.2978 (+0.0005): beats, noise (boot z +0.06) | 0.2825 vs 0.2798 (+0.0027): beats, noise (boot z +0.27) | 0.2710 vs 0.2753 (-0.0043): does not beat, noise (boot z -0.41) |
| har | variance/crps | 90.26 vs 89.55 (-0.71, -0.79%): does not beat, significantly worse (DM z -4.20) | 109.61 vs 109.05 (-0.55, -0.51%): does not beat, significantly worse (DM z -2.27) | 126.73 vs 125.84 (-0.89, -0.71%): does not beat, significantly worse (DM z -2.58) |
| har | variance/nll | 6.5127 vs 6.5174 (+0.0047): beats, noise (DM z +0.36) | 6.7122 vs 6.7066 (-0.0056): does not beat, noise (DM z -0.35) | 6.8618 vs 6.8489 (-0.0129): does not beat, noise (DM z -0.69) |
| har | variance/pit_ks | 0.0438 vs 0.0192 (-0.0246): does not beat, significantly worse (boot z -5.53) | 0.0452 vs 0.0285 (-0.0167): does not beat, significantly worse (boot z -4.90) | 0.0453 vs 0.0273 (-0.0180): does not beat, significantly worse (boot z -4.67) |
| har | variance/corr_var_err2_spearman | 0.2983 vs 0.3046 (-0.0062): does not beat, noise (boot z -0.76) | 0.2825 vs 0.2852 (-0.0027): does not beat, noise (boot z -0.25) | 0.2710 vs 0.2776 (-0.0066): does not beat, noise (boot z -0.56) |

## Backtest (costs included)

- n_trades: 486
- total_return: 0.0649
- sharpe_net: 6.2042
- sharpe_gross: 6.2042
- sortino: 8.3690
- max_drawdown: 0.0306
- hit_rate: 0.6029
- hit_rate_gross: 0.6029
- profit_factor: 1.1303
- avg_hold_bars: 11.0967
- exposure: 0.3632
- turnover: 1021.0644
- fees_paid: 0.0000
- traded_notional: 10210563.0631
- breakeven_cost_bps: 1.2717
- gross_edge_per_trade_bps: 1.3329
- costs_paid: 0.0000
- gross_pnl: 649.2381
- net_pnl: 649.2381

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 37.6442, indicator 609.3264 (clip 20).
Clipped steps over the run: main 4.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8263 / 11.7847 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.9652 / 3.9695 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.2058 / 2.4399 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.6668 / 24.5188 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.2520 / 49.8420 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.0968 / 39.1786 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 37.6442 / 142.6048 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.5015 / 609.3264 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3331.0000 / 3613.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 18.0876 / 37.3045 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3321.0000 / 3609.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.980 (corr skip/tower=0.077), h1=0.931 (corr skip/tower=0.105), h2=0.929 (corr skip/tower=0.141).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6357, long_above 0.5350, short_below 0.4709, median 0.5036. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +6.49% | +6.20 | +3.06% | 486 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.45% .. +11.35%) | +0.96% | +0.94 | | |

The random null enters at the strategy's rate (0.0514 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 81% of its seeds on net return, 80% on net Sharpe and 81% on gross return.
