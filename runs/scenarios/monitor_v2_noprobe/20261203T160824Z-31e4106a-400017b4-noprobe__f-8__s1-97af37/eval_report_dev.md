# Evaluation report - dev split - run `20261203T160824Z-31e4106a-400017b4-noprobe__f-8__s1-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11552 | 12297 | 12730 |
| n_eff of the scored moves (n scored // bars ahead) | 1155 | 819 | 636 |
| true up-rate | 0.4973 | 0.4911 | 0.4885 |
| calls up (predicted up-rate) | 0.6120 | 0.7286 | 0.8150 |
| accuracy | 0.5150 | 0.5057 | 0.4986 |
| balanced accuracy | 0.5156 | 0.5098 | 0.5059 |
| precision (up) | 0.5100 | 0.4978 | 0.4920 |
| recall / sensitivity (up) | 0.6277 | 0.7385 | 0.8210 |
| specificity (down) | 0.4035 | 0.2811 | 0.1907 |
| F1 (up) | 0.5628 | 0.5947 | 0.6153 |
| MCC | 0.0320 | 0.0220 | 0.0151 |
| AUC | 0.5298 | 0.5431 | 0.5440 |
| AUC unmasked (every bar that moved, no deadband) | 0.5278 | 0.5392 | 0.5411 |
| Brier | 0.2498 | 0.2495 | 0.2499 |
| ECE (positive class) | 0.0139 | 0.0285 | 0.0320 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0027 | 0.0089 | 0.0115 |
| TP / FP / TN / FN | 3606 / 3464 / 2343 / 2139 | 4460 / 4499 / 1759 / 1579 | 5105 / 5270 / 1242 / 1113 |
| Gaussian readout: calls up | 0.5078 | 0.5514 | 0.6004 |
| Gaussian readout: MCC | 0.0616 | 0.0204 | 0.0557 |
| Gaussian readout: AUC | 0.5398 | 0.5179 | 0.5275 |
| Gaussian readout: Brier | 0.2497 | 0.2499 | 0.2499 |
| Gaussian readout: ECE | 0.0269 | 0.0103 | 0.0201 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 184.60 | 227.31 | 261.07 |
| RMSE ($), raw heads | 184.81 | 231.07 | 265.16 |
| RMSE ($), zero prediction | 184.65 | 227.35 | 261.14 |
| MAE ($), served | 127.34 | 158.47 | 183.17 |
| MAE ($), raw heads | 127.23 | 161.61 | 187.19 |
| MAE ($), zero prediction | 127.43 | 158.51 | 183.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0006 | 0.0003 | 0.0005 |
| skill vs zero, raw heads | -0.0017 | -0.0329 | -0.0310 |
| EV, served | 0.0005 | 0.0002 | 0.0002 |
| EV, raw heads | -0.0018 | -0.0332 | -0.0301 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0322 | 0.0143 | 0.0158 |
| corr, Spearman, raw heads | 0.0623 | 0.0252 | 0.0372 |
| mean predicted ($), served | 0.10 | 0.86 | 1.36 |
| mean predicted ($), raw heads | 0.88 | 9.15 | 17.45 |
| mean realised ($) | 3.45 | 5.16 | 6.84 |
| share predicted up, raw heads | 0.5093 | 0.5467 | 0.5944 |
| share realised up | 0.4965 | 0.4920 | 0.4878 |
| shrink beta (served = beta x raw, fit on cal) | 0.1150 | 0.0940 | 0.0779 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 94.49 | 117.76 | 135.79 |
| CRPSS vs constant variance | 0.0167 | 0.0101 | 0.0075 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0228 | 0.0206 | 0.0174 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0195 | 0.0179 | 0.0145 |
| NLL | 6.5792 | 6.8065 | 6.9576 |
| PIT KS | 0.0412 | 0.0549 | 0.0566 |
| var / err^2 Spearman | 0.2824 | 0.2580 | 0.2548 |
| coverage of the 90% interval | 0.8881 | 0.8892 | 0.8904 |
| width of the 90% interval ($) | 542.61 | 676.52 | 785.90 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0200 | [-0.0102, 0.0451] | NOISE |
| h1 | 0.0555 | [0.0198, 0.0886] | WORKS |
| h2 | 0.0567 | [0.0169, 0.0996] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.115 / h1 0.094 / h2 0.078) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7373 | 0.6828 | 0.5997 |
| abs(d h1) <= abs(d h2) | 0.7077 | 0.6075 | 0.5743 |
| full chain h0 <= h1 <= h2 | 0.4876 | 0.3636 | 0.3095 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5523 | 0.6060 | 0.6191 | 0.3299 |
| expected if the two signs were independent | 0.5021 | 0.5215 | 0.5604 | 0.2653 |

- P(up) unanimity (all three horizons call the same side): 0.7764

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0320 vs 0.0282 (+0.0037): beats, noise (boot z +0.81) | 0.0220 vs 0.0353 (-0.0132): does not beat, noise (boot z -1.67) | 0.0151 vs 0.0433 (-0.0282): does not beat, significantly worse (boot z -2.27) |
| logreg_lags | direction/auc | 0.5298 vs 0.5321 (-0.0023): does not beat, noise (boot z -1.39) | 0.5431 vs 0.5466 (-0.0035): does not beat, noise (boot z -1.22) | 0.5440 vs 0.5469 (-0.0029): does not beat, noise (boot z -0.84) |
| logreg_lags | direction/brier | 0.2498 vs 0.2514 (+0.0016): beats (DM z +2.11) | 0.2495 vs 0.2513 (+0.0018): beats, noise (DM z +1.47) | 0.2499 vs 0.2520 (+0.0021): beats, noise (DM z +1.45) |
| logreg_lags | direction/ece_pos | 0.0139 vs 0.0370 (+0.0231): beats (boot z +3.59) | 0.0285 vs 0.0428 (+0.0144): beats (boot z +2.32) | 0.0320 vs 0.0529 (+0.0208): beats (boot z +4.07) |
| logreg_lags | direction/acc | 0.5150 vs 0.5127 (+0.0023): beats, noise (DM z +0.93) | 0.5057 vs 0.5131 (-0.0073): does not beat, noise (DM z -1.91) | 0.4986 vs 0.5145 (-0.0159): does not beat, significantly worse (DM z -2.71) |
| logreg_lags | direction/bal_acc | 0.5156 vs 0.5135 (+0.0021): beats, noise (boot z +0.93) | 0.5098 vs 0.5164 (-0.0066): does not beat, noise (boot z -1.84) | 0.5059 vs 0.5195 (-0.0137): does not beat, significantly worse (boot z -2.62) |
| contrarian | direction/mcc | 0.0320 vs -0.0083 (+0.0403): beats, noise (boot z +1.59) | 0.0220 vs 0.0081 (+0.0140): beats, noise (boot z +0.58) | 0.0151 vs 0.0029 (+0.0122): beats, noise (boot z +0.71) |
| contrarian | direction/auc | 0.5298 vs 0.5187 (+0.0111): beats, noise (boot z +0.76) | 0.5431 vs 0.5314 (+0.0116): beats, noise (boot z +0.79) | 0.5440 vs 0.5286 (+0.0155): beats, noise (boot z +1.77) |
| contrarian | direction/brier | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.29) | 0.2495 vs 0.2503 (+0.0008): beats, noise (DM z +0.97) | 0.2499 vs 0.2523 (+0.0024): beats (DM z +2.10) |
| contrarian | direction/ece_pos | 0.0139 vs 0.0255 (+0.0116): beats, noise (boot z +1.34) | 0.0285 vs 0.0337 (+0.0053): beats, noise (boot z +0.73) | 0.0320 vs 0.0520 (+0.0200): beats, noise (boot z +1.90) |
| contrarian | direction/acc | 0.5150 vs 0.4951 (+0.0199): beats, noise (DM z +1.78) | 0.5057 vs 0.4996 (+0.0061): beats, noise (DM z +0.63) | 0.4986 vs 0.4976 (+0.0010): beats, noise (DM z +0.12) |
| contrarian | direction/bal_acc | 0.5156 vs 0.4963 (+0.0193): beats, noise (boot z +1.64) | 0.5098 vs 0.5036 (+0.0062): beats, noise (boot z +0.58) | 0.5059 vs 0.5014 (+0.0045): beats, noise (boot z +0.61) |
| class_prior | direction/mcc | 0.0320 vs 0.0000 (+0.0320): beats, noise (boot z +1.65) | 0.0220 vs 0.0000 (+0.0220): beats, noise (boot z +0.93) | 0.0151 vs 0.0000 (+0.0151): beats, noise (boot z +0.62) |
| class_prior | direction/auc | 0.5298 vs 0.5000 (+0.0298): beats (boot z +2.37) | 0.5431 vs 0.5000 (+0.0431): beats (boot z +2.77) | 0.5440 vs 0.5000 (+0.0440): beats (boot z +2.78) |
| class_prior | direction/brier | 0.2498 vs 0.2502 (+0.0004): beats, noise (DM z +0.45) | 0.2495 vs 0.2506 (+0.0011): beats, noise (DM z +1.24) | 0.2499 vs 0.2508 (+0.0009): beats, noise (DM z +1.10) |
| class_prior | direction/ece_pos | 0.0139 vs 0.0132 (-0.0007): does not beat, noise (boot z -0.12) | 0.0285 vs 0.0260 (-0.0025): does not beat, noise (boot z -0.46) | 0.0320 vs 0.0302 (-0.0018): does not beat, noise (boot z -0.37) |
| class_prior | direction/acc | 0.5150 vs 0.4973 (+0.0177): beats, noise (DM z +1.33) | 0.5057 vs 0.4911 (+0.0146): beats, noise (DM z +1.19) | 0.4986 vs 0.4885 (+0.0101): beats, noise (DM z +0.94) |
| class_prior | direction/bal_acc | 0.5156 vs 0.5000 (+0.0156): beats, noise (boot z +1.65) | 0.5098 vs 0.5000 (+0.0098): beats, noise (boot z +0.93) | 0.5059 vs 0.5000 (+0.0059): beats, noise (boot z +0.62) |
| zero_delta | delta/rmse | 184.60 vs 184.65 (+0.05, +0.03%): beats, noise (DM z +1.16) | 227.31 vs 227.35 (+0.04, +0.02%): beats, noise (DM z +0.28) | 261.07 vs 261.14 (+0.06, +0.02%): beats, noise (DM z +0.45) |
| zero_delta | delta/mae | 127.34 vs 127.43 (+0.10, +0.08%): beats (DM z +2.89) | 158.47 vs 158.51 (+0.03, +0.02%): beats, noise (DM z +0.36) | 183.17 vs 183.19 (+0.02, +0.01%): beats, noise (DM z +0.20) |
| mean_delta | delta/rmse | 184.60 vs 184.63 (+0.02, +0.01%): beats, noise (DM z +0.39) | 227.31 vs 227.30 (-0.01, -0.00%): does not beat, noise (DM z -0.06) | 261.07 vs 261.06 (-0.01, -0.00%): does not beat, noise (DM z -0.06) |
| mean_delta | delta/mae | 127.34 vs 127.46 (+0.12, +0.10%): beats (DM z +2.43) | 158.47 vs 158.58 (+0.11, +0.07%): beats, noise (DM z +0.98) | 183.17 vs 183.33 (+0.16, +0.09%): beats, noise (DM z +1.35) |
| const_var | variance/crps | 94.49 vs 96.09 (+1.60, +1.67%): beats (DM z +6.50) | 117.76 vs 118.96 (+1.20, +1.01%): beats (DM z +2.78) | 135.79 vs 136.82 (+1.03, +0.75%): beats, noise (DM z +1.58) |
| const_var | variance/nll | 6.5792 vs 6.7308 (+0.1516): beats (DM z +6.19) | 6.8065 vs 6.9427 (+0.1362): beats (DM z +4.08) | 6.9576 vs 7.0764 (+0.1188): beats (DM z +2.74) |
| const_var | variance/pit_ks | 0.0412 vs 0.0327 (-0.0084): does not beat, noise (boot z -1.19) | 0.0549 vs 0.0368 (-0.0181): does not beat, noise (boot z -1.71) | 0.0566 vs 0.0354 (-0.0212): does not beat, significantly worse (boot z -2.05) |
| const_var | variance/corr_var_err2_spearman | 0.2824 vs 0.0000 (+0.2824): beats (boot z +10.98) | 0.2580 vs 0.0000 (+0.2580): beats (boot z +9.20) | 0.2548 vs 0.0000 (+0.2548): beats (boot z +8.72) |
| rv_gauss | variance/crps | 94.49 vs 94.22 (-0.27, -0.29%): does not beat, noise (DM z -1.35) | 117.76 vs 116.83 (-0.93, -0.79%): does not beat, significantly worse (DM z -2.76) | 135.79 vs 134.84 (-0.95, -0.71%): does not beat, significantly worse (DM z -2.30) |
| rv_gauss | variance/nll | 6.5792 vs 6.6368 (+0.0576): beats (DM z +3.05) | 6.8065 vs 6.8753 (+0.0688): beats (DM z +2.57) | 6.9576 vs 7.0498 (+0.0922): beats (DM z +2.36) |
| rv_gauss | variance/pit_ks | 0.0412 vs 0.0256 (-0.0156): does not beat, significantly worse (boot z -2.10) | 0.0549 vs 0.0301 (-0.0248): does not beat, significantly worse (boot z -2.27) | 0.0566 vs 0.0321 (-0.0245): does not beat, significantly worse (boot z -2.25) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2824 vs 0.2685 (+0.0139): beats, noise (boot z +1.51) | 0.2580 vs 0.2674 (-0.0094): does not beat, noise (boot z -0.87) | 0.2548 vs 0.2566 (-0.0018): does not beat, noise (boot z -0.16) |
| har | variance/crps | 94.49 vs 93.90 (-0.59, -0.62%): does not beat, significantly worse (DM z -3.43) | 117.76 vs 116.50 (-1.25, -1.08%): does not beat, significantly worse (DM z -3.87) | 135.79 vs 134.44 (-1.35, -1.01%): does not beat, significantly worse (DM z -3.22) |
| har | variance/nll | 6.5792 vs 6.6183 (+0.0391): beats (DM z +2.17) | 6.8065 vs 6.8560 (+0.0495): beats, noise (DM z +1.86) | 6.9576 vs 7.0205 (+0.0629): beats, noise (DM z +1.91) |
| har | variance/pit_ks | 0.0412 vs 0.0241 (-0.0171): does not beat, significantly worse (boot z -2.49) | 0.0549 vs 0.0284 (-0.0265): does not beat, significantly worse (boot z -2.52) | 0.0566 vs 0.0297 (-0.0270): does not beat, significantly worse (boot z -2.51) |
| har | variance/corr_var_err2_spearman | 0.2824 vs 0.2894 (-0.0070): does not beat, noise (boot z -0.76) | 0.2580 vs 0.2811 (-0.0231): does not beat, noise (boot z -1.86) | 0.2548 vs 0.2626 (-0.0078): does not beat, noise (boot z -0.57) |

## Backtest (costs included)

- n_trades: 551
- total_return: 0.0053
- sharpe_net: 0.6334
- sharpe_gross: 0.6334
- sortino: 0.8661
- max_drawdown: 0.0840
- hit_rate: 0.5517
- hit_rate_gross: 0.5517
- profit_factor: 1.0080
- avg_hold_bars: 11.4519
- exposure: 0.4250
- turnover: 1078.2750
- fees_paid: 0.0000
- traded_notional: 10783943.7758
- breakeven_cost_bps: 0.0980
- gross_edge_per_trade_bps: 0.1498
- costs_paid: 0.0000
- gross_pnl: 52.8528
- net_pnl: 52.8528

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 17.2613, indicator 216.7770 (clip 20).
Clipped steps over the run: main 0.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 14.5654 / 7.4638 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3002.0000 / 3319.0000 / 3522.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.6123 / 3.5695 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2986.0000 / 3316.0000 / 3529.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.9241 / 5.2233 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3002.0000 / 3349.0000 / 3584.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.2014 / 1.8030 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3604.0000 / 3969.0000 / 4273.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.6485 / 216.7770 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2978.0000 / 3342.0000 / 3530.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 7.3089 / 13.4714 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2986.0000 / 3319.0000 / 3571.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 12.0735 / 21.0237 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3111.0000 / 3469.0000 / 3665.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 17.2613 / 25.1129 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3013.0000 / 3296.0000 / 3541.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.976 (corr skip/tower=0.231), h1=0.921 (corr skip/tower=0.261), h2=0.881 (corr skip/tower=0.242).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-28T02:18:00 .. 2026-03-10T09:48:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.185, long_above 0.5407, short_below 0.4835, median 0.5092. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.53% | +0.63 | +8.40% | 551 |
| buy and hold | +7.70% | +4.57 | +11.31% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.80% .. +13.26%) | +0.38% | +0.34 | | |

The random null enters at the strategy's rate (0.0645 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 58% of its seeds on net return, 58% on net Sharpe and 58% on gross return.
