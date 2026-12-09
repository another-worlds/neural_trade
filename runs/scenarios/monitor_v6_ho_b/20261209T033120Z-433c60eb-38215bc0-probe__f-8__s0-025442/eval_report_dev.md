# Evaluation report - dev split - run `20261209T033120Z-433c60eb-38215bc0-probe__f-8__s0-025442`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11552 | 12297 | 12730 |
| n_eff of the scored moves (n scored // bars ahead) | 1155 | 819 | 636 |
| true up-rate | 0.4973 | 0.4911 | 0.4885 |
| calls up (predicted up-rate) | 0.6195 | 0.6353 | 0.6104 |
| accuracy | 0.5093 | 0.5180 | 0.5214 |
| balanced accuracy | 0.5099 | 0.5204 | 0.5239 |
| precision (up) | 0.5053 | 0.5072 | 0.5080 |
| recall / sensitivity (up) | 0.6294 | 0.6561 | 0.6349 |
| specificity (down) | 0.3904 | 0.3848 | 0.4129 |
| F1 (up) | 0.5606 | 0.5721 | 0.5644 |
| MCC | 0.0204 | 0.0424 | 0.0491 |
| AUC | 0.5294 | 0.5453 | 0.5454 |
| AUC unmasked (every bar that moved, no deadband) | 0.5280 | 0.5410 | 0.5423 |
| Brier | 0.2498 | 0.2492 | 0.2494 |
| ECE (positive class) | 0.0174 | 0.0244 | 0.0271 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0027 | 0.0089 | 0.0115 |
| TP / FP / TN / FN | 3616 / 3540 / 2267 / 2129 | 3962 / 3850 / 2408 / 2077 | 3948 / 3823 / 2689 / 2270 |
| Gaussian readout: calls up | 0.6905 | 0.3789 | 0.4066 |
| Gaussian readout: MCC | 0.0146 | 0.0536 | 0.0457 |
| Gaussian readout: AUC | 0.5165 | 0.5386 | 0.5432 |
| Gaussian readout: Brier | 0.2498 | 0.2491 | 0.2490 |
| Gaussian readout: ECE | 0.0051 | 0.0171 | 0.0133 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 184.60 | 227.24 | 260.95 |
| RMSE ($), raw heads | 185.50 | 229.15 | 263.29 |
| RMSE ($), zero prediction | 184.65 | 227.35 | 261.14 |
| MAE ($), served | 127.38 | 158.25 | 182.88 |
| MAE ($), raw heads | 128.25 | 159.46 | 184.78 |
| MAE ($), zero prediction | 127.43 | 158.51 | 183.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0006 | 0.0010 | 0.0014 |
| skill vs zero, raw heads | -0.0092 | -0.0159 | -0.0165 |
| EV, served | 0.0004 | 0.0012 | 0.0016 |
| EV, raw heads | -0.0080 | -0.0145 | -0.0153 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0246 | 0.0346 | 0.0425 |
| corr, Spearman, raw heads | 0.0145 | 0.0410 | 0.0466 |
| mean predicted ($), served | 1.04 | -0.90 | -0.74 |
| mean predicted ($), raw heads | 10.68 | -4.85 | -4.66 |
| mean realised ($) | 3.45 | 5.16 | 6.84 |
| share predicted up, raw heads | 0.6846 | 0.3766 | 0.4028 |
| share realised up | 0.4965 | 0.4920 | 0.4878 |
| shrink beta (served = beta x raw, fit on cal) | 0.0976 | 0.1852 | 0.1583 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 95.16 | 117.97 | 135.51 |
| CRPSS vs constant variance | 0.0097 | 0.0083 | 0.0096 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0228 | 0.0206 | 0.0174 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0195 | 0.0179 | 0.0145 |
| NLL | 6.5852 | 6.8137 | 6.9737 |
| PIT KS | 0.0577 | 0.0551 | 0.0430 |
| var / err^2 Spearman | 0.2697 | 0.2362 | 0.2177 |
| coverage of the 90% interval | 0.8885 | 0.8901 | 0.8904 |
| width of the 90% interval ($) | 544.00 | 677.32 | 786.42 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0303 | [0.0007, 0.0575] | WORKS |
| h1 | 0.0510 | [0.0129, 0.0848] | WORKS |
| h2 | 0.0462 | [0.0067, 0.0808] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.098 / h1 0.185 / h2 0.158) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7507 | 0.8779 | 0.5997 |
| abs(d h1) <= abs(d h2) | 0.7008 | 0.5839 | 0.5743 |
| full chain h0 <= h1 <= h2 | 0.5047 | 0.4829 | 0.3095 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5885 | 0.6164 | 0.6347 | 0.3796 |
| expected if the two signs were independent | 0.5458 | 0.4670 | 0.4779 | 0.2720 |

- P(up) unanimity (all three horizons call the same side): 0.8564

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0204 vs 0.0282 (-0.0078): does not beat, noise (boot z -1.31) | 0.0424 vs 0.0353 (+0.0072): beats, noise (boot z +1.05) | 0.0491 vs 0.0433 (+0.0057): beats, noise (boot z +0.52) |
| logreg_lags | direction/auc | 0.5294 vs 0.5321 (-0.0028): does not beat, noise (boot z -1.26) | 0.5453 vs 0.5466 (-0.0013): does not beat, noise (boot z -0.58) | 0.5454 vs 0.5469 (-0.0016): does not beat, noise (boot z -0.49) |
| logreg_lags | direction/brier | 0.2498 vs 0.2514 (+0.0016): beats (DM z +2.15) | 0.2492 vs 0.2513 (+0.0021): beats, noise (DM z +1.90) | 0.2494 vs 0.2520 (+0.0026): beats (DM z +2.09) |
| logreg_lags | direction/ece_pos | 0.0174 vs 0.0370 (+0.0196): beats (boot z +4.25) | 0.0244 vs 0.0428 (+0.0184): beats (boot z +2.54) | 0.0271 vs 0.0529 (+0.0257): beats (boot z +4.62) |
| logreg_lags | direction/acc | 0.5093 vs 0.5127 (-0.0035): does not beat, noise (DM z -1.21) | 0.5180 vs 0.5131 (+0.0050): beats, noise (DM z +1.36) | 0.5214 vs 0.5145 (+0.0068): beats, noise (DM z +1.10) |
| logreg_lags | direction/bal_acc | 0.5099 vs 0.5135 (-0.0036): does not beat, noise (boot z -1.24) | 0.5204 vs 0.5164 (+0.0041): beats, noise (boot z +1.25) | 0.5239 vs 0.5195 (+0.0044): beats, noise (boot z +0.84) |
| contrarian | direction/mcc | 0.0204 vs -0.0083 (+0.0287): beats, noise (boot z +1.17) | 0.0424 vs 0.0081 (+0.0344): beats, noise (boot z +1.42) | 0.0491 vs 0.0029 (+0.0461): beats (boot z +2.75) |
| contrarian | direction/auc | 0.5294 vs 0.5187 (+0.0106): beats, noise (boot z +0.75) | 0.5453 vs 0.5314 (+0.0139): beats, noise (boot z +0.99) | 0.5454 vs 0.5286 (+0.0168): beats (boot z +2.12) |
| contrarian | direction/brier | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.26) | 0.2492 vs 0.2503 (+0.0011): beats, noise (DM z +1.30) | 0.2494 vs 0.2523 (+0.0029): beats (DM z +3.20) |
| contrarian | direction/ece_pos | 0.0174 vs 0.0255 (+0.0081): beats, noise (boot z +0.93) | 0.0244 vs 0.0337 (+0.0093): beats, noise (boot z +1.19) | 0.0271 vs 0.0520 (+0.0249): beats (boot z +2.29) |
| contrarian | direction/acc | 0.5093 vs 0.4951 (+0.0142): beats, noise (DM z +1.30) | 0.5180 vs 0.4996 (+0.0184): beats, noise (DM z +1.75) | 0.5214 vs 0.4976 (+0.0238): beats (DM z +3.09) |
| contrarian | direction/bal_acc | 0.5099 vs 0.4963 (+0.0136): beats, noise (boot z +1.19) | 0.5204 vs 0.5036 (+0.0168): beats, noise (boot z +1.49) | 0.5239 vs 0.5014 (+0.0225): beats (boot z +2.79) |
| class_prior | direction/mcc | 0.0204 vs 0.0000 (+0.0204): beats, noise (boot z +1.04) | 0.0424 vs 0.0000 (+0.0424): beats, noise (boot z +1.83) | 0.0491 vs 0.0000 (+0.0491): beats (boot z +2.08) |
| class_prior | direction/auc | 0.5294 vs 0.5000 (+0.0294): beats (boot z +2.34) | 0.5453 vs 0.5000 (+0.0453): beats (boot z +2.97) | 0.5454 vs 0.5000 (+0.0454): beats (boot z +2.94) |
| class_prior | direction/brier | 0.2498 vs 0.2502 (+0.0004): beats, noise (DM z +0.41) | 0.2492 vs 0.2506 (+0.0014): beats, noise (DM z +1.34) | 0.2494 vs 0.2508 (+0.0014): beats, noise (DM z +1.16) |
| class_prior | direction/ece_pos | 0.0174 vs 0.0132 (-0.0042): does not beat, noise (boot z -0.53) | 0.0244 vs 0.0260 (+0.0015): beats, noise (boot z +0.26) | 0.0271 vs 0.0302 (+0.0031): beats, noise (boot z +0.49) |
| class_prior | direction/acc | 0.5093 vs 0.4973 (+0.0119): beats, noise (DM z +0.90) | 0.5180 vs 0.4911 (+0.0269): beats, noise (DM z +1.83) | 0.5214 vs 0.4885 (+0.0329): beats (DM z +1.99) |
| class_prior | direction/bal_acc | 0.5099 vs 0.5000 (+0.0099): beats, noise (boot z +1.04) | 0.5204 vs 0.5000 (+0.0204): beats, noise (boot z +1.83) | 0.5239 vs 0.5000 (+0.0239): beats (boot z +2.08) |
| zero_delta | delta/rmse | 184.60 vs 184.65 (+0.06, +0.03%): beats, noise (DM z +1.09) | 227.24 vs 227.35 (+0.11, +0.05%): beats, noise (DM z +0.54) | 260.95 vs 261.14 (+0.19, +0.07%): beats, noise (DM z +0.83) |
| zero_delta | delta/mae | 127.38 vs 127.43 (+0.06, +0.05%): beats, noise (DM z +1.40) | 158.25 vs 158.51 (+0.26, +0.16%): beats, noise (DM z +1.75) | 182.88 vs 183.19 (+0.31, +0.17%): beats, noise (DM z +1.72) |
| mean_delta | delta/rmse | 184.60 vs 184.63 (+0.03, +0.02%): beats, noise (DM z +0.56) | 227.24 vs 227.30 (+0.06, +0.03%): beats, noise (DM z +0.25) | 260.95 vs 261.06 (+0.11, +0.04%): beats, noise (DM z +0.38) |
| mean_delta | delta/mae | 127.38 vs 127.46 (+0.08, +0.07%): beats (DM z +1.97) | 158.25 vs 158.58 (+0.33, +0.21%): beats, noise (DM z +1.87) | 182.88 vs 183.33 (+0.45, +0.24%): beats (DM z +2.01) |
| const_var | variance/crps | 95.16 vs 96.09 (+0.93, +0.97%): beats (DM z +2.96) | 117.97 vs 118.96 (+0.98, +0.83%): beats (DM z +2.36) | 135.51 vs 136.82 (+1.31, +0.96%): beats (DM z +2.63) |
| const_var | variance/nll | 6.5852 vs 6.7308 (+0.1456): beats (DM z +5.26) | 6.8137 vs 6.9427 (+0.1290): beats (DM z +4.12) | 6.9737 vs 7.0764 (+0.1027): beats (DM z +2.74) |
| const_var | variance/pit_ks | 0.0577 vs 0.0327 (-0.0250): does not beat, significantly worse (boot z -3.47) | 0.0551 vs 0.0368 (-0.0183): does not beat, noise (boot z -1.87) | 0.0430 vs 0.0354 (-0.0076): does not beat, noise (boot z -0.76) |
| const_var | variance/corr_var_err2_spearman | 0.2697 vs 0.0000 (+0.2697): beats (boot z +10.34) | 0.2362 vs 0.0000 (+0.2362): beats (boot z +8.55) | 0.2177 vs 0.0000 (+0.2177): beats (boot z +7.25) |
| rv_gauss | variance/crps | 95.16 vs 94.22 (-0.94, -1.00%): does not beat, significantly worse (DM z -4.03) | 117.97 vs 116.83 (-1.14, -0.98%): does not beat, significantly worse (DM z -2.89) | 135.51 vs 134.84 (-0.67, -0.50%): does not beat, noise (DM z -1.48) |
| rv_gauss | variance/nll | 6.5852 vs 6.6368 (+0.0516): beats (DM z +2.47) | 6.8137 vs 6.8753 (+0.0615): beats (DM z +1.98) | 6.9737 vs 7.0498 (+0.0761): beats (DM z +2.00) |
| rv_gauss | variance/pit_ks | 0.0577 vs 0.0256 (-0.0322): does not beat, significantly worse (boot z -4.43) | 0.0551 vs 0.0301 (-0.0250): does not beat, significantly worse (boot z -2.49) | 0.0430 vs 0.0321 (-0.0109): does not beat, noise (boot z -1.03) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2697 vs 0.2685 (+0.0013): beats, noise (boot z +0.11) | 0.2362 vs 0.2674 (-0.0312): does not beat, noise (boot z -1.87) | 0.2177 vs 0.2566 (-0.0389): does not beat, significantly worse (boot z -2.24) |
| har | variance/crps | 95.16 vs 93.90 (-1.26, -1.34%): does not beat, significantly worse (DM z -5.86) | 117.97 vs 116.50 (-1.47, -1.26%): does not beat, significantly worse (DM z -3.95) | 135.51 vs 134.44 (-1.07, -0.80%): does not beat, significantly worse (DM z -2.44) |
| har | variance/nll | 6.5852 vs 6.6183 (+0.0330): beats, noise (DM z +1.65) | 6.8137 vs 6.8560 (+0.0422): beats, noise (DM z +1.44) | 6.9737 vs 7.0205 (+0.0469): beats, noise (DM z +1.49) |
| har | variance/pit_ks | 0.0577 vs 0.0241 (-0.0337): does not beat, significantly worse (boot z -4.94) | 0.0551 vs 0.0284 (-0.0267): does not beat, significantly worse (boot z -2.78) | 0.0430 vs 0.0297 (-0.0133): does not beat, noise (boot z -1.28) |
| har | variance/corr_var_err2_spearman | 0.2697 vs 0.2894 (-0.0197): does not beat, noise (boot z -1.85) | 0.2362 vs 0.2811 (-0.0449): does not beat, significantly worse (boot z -2.83) | 0.2177 vs 0.2626 (-0.0449): does not beat, significantly worse (boot z -2.51) |

## Backtest (costs included)

- n_trades: 532
- total_return: -0.0164
- sharpe_net: -1.0104
- sharpe_gross: -1.0104
- sortino: -1.3689
- max_drawdown: 0.0770
- hit_rate: 0.5639
- hit_rate_gross: 0.5639
- profit_factor: 0.9758
- avg_hold_bars: 11.9455
- exposure: 0.4280
- turnover: 1038.6540
- fees_paid: 0.0000
- traded_notional: 10387566.7502
- breakeven_cost_bps: -0.3150
- gross_edge_per_trade_bps: -0.2526
- costs_paid: 0.0000
- gross_pnl: -163.6241
- net_pnl: -163.6241

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 637.2993, indicator 1488.9683 (clip 20).
Clipped steps over the run: main 9.0000, indicator 22.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.6450 / 5.0792 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3009.0000 / 3311.0000 / 3542.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.3748 / 13.0475 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2981.0000 / 3327.0000 / 3512.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.2803 / 10.1652 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2943.0000 / 3361.0000 / 3538.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.7098 / 9.0269 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3607.0000 / 4005.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 236.1291 / 278.9028 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 2977.0000 / 3320.0000 / 3567.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.1586 / 35.1391 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3039.0000 / 3338.0000 / 3528.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 52.6140 / 238.8873 | 3.0000 / 8.0000 | 7.0% / 18.6% | 0.0000 | 3077.0000 / 3459.0000 / 3652.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 637.2993 / 1488.9683 | 4.0000 / 5.0000 | 9.3% / 11.6% | 0.0000 | 3014.0000 / 3357.0000 / 3581.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 8 | gap_growth | soft | 1.9792 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | val_far_below_baseline | soft | 0.5408 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (no healthy levels are recorded for configs/monitor_thresholds_v6.yaml on layout 'binance_timed') | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.962 (corr skip/tower=0.509), h1=0.932 (corr skip/tower=0.362), h2=0.893 (corr skip/tower=0.577).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-28T02:18:00 .. 2026-03-10T09:48:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.373, long_above 0.5437, short_below 0.4766, median 0.5065. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.64% | -1.01 | +7.70% | 532 |
| buy and hold | +7.70% | +4.57 | +11.31% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -10.02% .. +11.12%) | +0.16% | +0.12 | | |

The random null enters at the strategy's rate (0.0626 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 42% of its seeds on net return, 43% on net Sharpe and 42% on gross return.
