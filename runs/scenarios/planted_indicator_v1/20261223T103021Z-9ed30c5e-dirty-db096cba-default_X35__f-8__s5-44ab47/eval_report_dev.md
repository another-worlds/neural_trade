# Evaluation report - dev split - run `20261223T103021Z-9ed30c5e-dirty-db096cba-default_X35__f-8__s5-44ab47`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11217 | 11859 | 12351 |
| n_eff of the scored moves (n scored // bars ahead) | 1121 | 790 | 617 |
| true up-rate | 0.4353 | 0.4067 | 0.3825 |
| calls up (predicted up-rate) | 0.2453 | 0.2027 | 0.1630 |
| accuracy | 0.6082 | 0.6318 | 0.6479 |
| balanced accuracy | 0.5765 | 0.5790 | 0.5727 |
| precision (up) | 0.5887 | 0.5948 | 0.5931 |
| recall / sensitivity (up) | 0.3318 | 0.2965 | 0.2528 |
| specificity (down) | 0.8213 | 0.8616 | 0.8926 |
| F1 (up) | 0.4244 | 0.3957 | 0.3545 |
| MCC | 0.1763 | 0.1931 | 0.1913 |
| AUC | 0.5611 | 0.5807 | 0.5874 |
| AUC unmasked (every bar that moved, no deadband) | 0.5405 | 0.5601 | 0.5691 |
| Brier | 0.2403 | 0.2337 | 0.2299 |
| ECE (positive class) | 0.0711 | 0.0406 | 0.0517 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0647 | 0.0933 | 0.1175 |
| TP / FP / TN / FN | 1620 / 1132 / 5202 / 3263 | 1430 / 974 / 6062 / 3393 | 1194 / 819 / 6808 / 3530 |
| Gaussian readout: calls up | 0.1870 | 0.1920 | 0.1886 |
| Gaussian readout: MCC | 0.1866 | 0.1713 | 0.1824 |
| Gaussian readout: AUC | 0.6188 | 0.6131 | 0.5907 |
| Gaussian readout: Brier | 0.2362 | 0.2314 | 0.2293 |
| Gaussian readout: ECE | 0.0383 | 0.0155 | 0.0341 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 307.48 | 382.37 | 450.64 |
| RMSE ($), raw heads | 306.26 | 381.44 | 449.60 |
| RMSE ($), zero prediction | 311.81 | 390.19 | 460.95 |
| MAE ($), served | 220.64 | 274.65 | 323.72 |
| MAE ($), raw heads | 217.93 | 272.34 | 321.39 |
| MAE ($), zero prediction | 226.05 | 284.43 | 336.67 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0276 | 0.0397 | 0.0442 |
| skill vs zero, raw heads | 0.0353 | 0.0443 | 0.0486 |
| EV, served | 0.0244 | 0.0348 | 0.0381 |
| EV, raw heads | 0.0329 | 0.0417 | 0.0440 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.1815 | 0.2043 | 0.2111 |
| corr, Spearman, raw heads | 0.2027 | 0.2316 | 0.1982 |
| mean predicted ($), served | -14.13 | -28.03 | -38.18 |
| mean predicted ($), raw heads | -28.26 | -45.88 | -55.10 |
| mean realised ($) | -18.41 | -27.67 | -36.92 |
| share predicted up, raw heads | 0.1800 | 0.1816 | 0.1749 |
| share realised up | 0.4359 | 0.4130 | 0.3935 |
| shrink beta (served = beta x raw, fit on cal) | 0.5001 | 0.6111 | 0.6929 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 164.85 | 206.31 | 244.96 |
| CRPSS vs constant variance | 0.0809 | 0.0874 | 0.0836 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0808 | 0.0792 | 0.0775 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0767 | 0.0744 | 0.0726 |
| NLL | 7.4389 | 7.6998 | 7.9156 |
| PIT KS | 0.0785 | 0.0845 | 0.0984 |
| var / err^2 Spearman | 0.3068 | 0.3193 | 0.3272 |
| coverage of the 90% interval | 0.9063 | 0.9109 | 0.9170 |
| width of the 90% interval ($) | 1080.47 | 1404.36 | 1720.18 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0014 | [-0.0460, 0.0427] | NOISE |
| h1 | 0.0324 | [-0.0060, 0.0775] | NOISE |
| h2 | 0.0400 | [-0.0013, 0.0871] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.500 / h1 0.611 / h2 0.693) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8420 | 0.8954 | 0.6182 |
| abs(d h1) <= abs(d h2) | 0.8553 | 0.9020 | 0.6076 |
| full chain h0 <= h1 <= h2 | 0.7618 | 0.8319 | 0.3476 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8483 | 0.9218 | 0.9585 | 0.8333 |
| expected if the two signs were independent | 0.6806 | 0.7033 | 0.7285 | 0.6224 |

- P(up) unanimity (all three horizons call the same side): 0.9296

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.1763 vs 0.1769 (-0.0006): does not beat, noise (boot z -0.08) | 0.1931 vs 0.1904 (+0.0028): beats, noise (boot z +0.23) | 0.1913 vs 0.1732 (+0.0181): beats, noise (boot z +1.31) |
| logreg_lags | direction/auc | 0.5611 vs 0.5628 (-0.0017): does not beat, noise (boot z -0.73) | 0.5807 vs 0.5778 (+0.0029): beats, noise (boot z +0.66) | 0.5874 vs 0.5876 (-0.0002): does not beat, noise (boot z -0.06) |
| logreg_lags | direction/brier | 0.2403 vs 0.2434 (+0.0031): beats (DM z +4.14) | 0.2337 vs 0.2375 (+0.0038): beats (DM z +3.67) | 0.2299 vs 0.2316 (+0.0017): beats, noise (DM z +1.68) |
| logreg_lags | direction/ece_pos | 0.0711 vs 0.0737 (+0.0027): beats, noise (boot z +0.37) | 0.0406 vs 0.0589 (+0.0183): beats (boot z +2.31) | 0.0517 vs 0.0528 (+0.0011): beats, noise (boot z +0.15) |
| logreg_lags | direction/acc | 0.6082 vs 0.6086 (-0.0004): does not beat, noise (DM z -0.16) | 0.6318 vs 0.6318 (-0.0001): does not beat, noise (DM z -0.02) | 0.6479 vs 0.6440 (+0.0039): beats, noise (DM z +0.80) |
| logreg_lags | direction/bal_acc | 0.5765 vs 0.5758 (+0.0007): beats, noise (boot z +0.22) | 0.5790 vs 0.5727 (+0.0063): beats, noise (boot z +1.31) | 0.5727 vs 0.5581 (+0.0146): beats (boot z +2.91) |
| contrarian | direction/mcc | 0.1763 vs 0.1131 (+0.0632): beats (boot z +3.39) | 0.1931 vs 0.1449 (+0.0483): beats (boot z +2.90) | 0.1913 vs 0.1345 (+0.0568): beats (boot z +2.92) |
| contrarian | direction/auc | 0.5611 vs 0.5417 (+0.0194): beats, noise (boot z +1.90) | 0.5807 vs 0.5518 (+0.0289): beats (boot z +2.83) | 0.5874 vs 0.5635 (+0.0239): beats (boot z +2.28) |
| contrarian | direction/brier | 0.2403 vs 0.2467 (+0.0064): beats (DM z +5.02) | 0.2337 vs 0.2406 (+0.0069): beats (DM z +5.06) | 0.2299 vs 0.2341 (+0.0042): beats (DM z +3.52) |
| contrarian | direction/ece_pos | 0.0711 vs 0.0676 (-0.0035): does not beat, noise (boot z -0.38) | 0.0406 vs 0.0627 (+0.0221): beats (boot z +2.17) | 0.0517 vs 0.0522 (+0.0006): beats, noise (boot z +0.06) |
| contrarian | direction/acc | 0.6082 vs 0.5784 (+0.0298): beats (DM z +3.99) | 0.6318 vs 0.6124 (+0.0194): beats (DM z +3.15) | 0.6479 vs 0.6294 (+0.0185): beats (DM z +2.90) |
| contrarian | direction/bal_acc | 0.5765 vs 0.5515 (+0.0250): beats (boot z +3.14) | 0.5790 vs 0.5597 (+0.0193): beats (boot z +2.81) | 0.5727 vs 0.5488 (+0.0239): beats (boot z +3.24) |
| class_prior | direction/mcc | 0.1763 vs 0.0000 (+0.1763): beats (boot z +5.85) | 0.1931 vs 0.0000 (+0.1931): beats (boot z +5.83) | 0.1913 vs 0.0000 (+0.1913): beats (boot z +5.58) |
| class_prior | direction/auc | 0.5611 vs 0.5000 (+0.0611): beats (boot z +3.14) | 0.5807 vs 0.5000 (+0.0807): beats (boot z +4.01) | 0.5874 vs 0.5000 (+0.0874): beats (boot z +4.18) |
| class_prior | direction/brier | 0.2403 vs 0.2471 (+0.0068): beats (DM z +3.28) | 0.2337 vs 0.2430 (+0.0092): beats (DM z +3.60) | 0.2299 vs 0.2384 (+0.0084): beats (DM z +3.59) |
| class_prior | direction/ece_pos | 0.0711 vs 0.0363 (-0.0348): does not beat, significantly worse (boot z -2.59) | 0.0406 vs 0.0408 (+0.0002): beats, noise (boot z +0.01) | 0.0517 vs 0.0466 (-0.0050): does not beat, noise (boot z -0.38) |
| class_prior | direction/acc | 0.6082 vs 0.5647 (+0.0435): beats (DM z +3.05) | 0.6318 vs 0.5933 (+0.0385): beats (DM z +2.73) | 0.6479 vs 0.6175 (+0.0304): beats (DM z +2.35) |
| class_prior | direction/bal_acc | 0.5765 vs 0.5000 (+0.0765): beats (boot z +5.50) | 0.5790 vs 0.5000 (+0.0790): beats (boot z +5.38) | 0.5727 vs 0.5000 (+0.0727): beats (boot z +5.08) |
| zero_delta | delta/rmse | 307.48 vs 311.81 (+4.33, +1.39%): beats (DM z +5.67) | 382.37 vs 390.19 (+7.82, +2.00%): beats (DM z +5.38) | 450.64 vs 460.95 (+10.31, +2.24%): beats (DM z +4.99) |
| zero_delta | delta/mae | 220.64 vs 226.05 (+5.41, +2.39%): beats (DM z +9.09) | 274.65 vs 284.43 (+9.78, +3.44%): beats (DM z +8.22) | 323.72 vs 336.67 (+12.96, +3.85%): beats (DM z +7.28) |
| mean_delta | delta/rmse | 307.48 vs 311.90 (+4.42, +1.42%): beats (DM z +5.67) | 382.37 vs 390.34 (+7.97, +2.04%): beats (DM z +5.37) | 450.64 vs 461.18 (+10.55, +2.29%): beats (DM z +5.01) |
| mean_delta | delta/mae | 220.64 vs 226.23 (+5.59, +2.47%): beats (DM z +9.22) | 274.65 vs 284.80 (+10.15, +3.56%): beats (DM z +8.36) | 323.72 vs 337.28 (+13.56, +4.02%): beats (DM z +7.44) |
| const_var | variance/crps | 164.85 vs 179.36 (+14.51, +8.09%): beats (DM z +17.99) | 206.31 vs 226.07 (+19.76, +8.74%): beats (DM z +14.29) | 244.96 vs 267.31 (+22.36, +8.36%): beats (DM z +11.91) |
| const_var | variance/nll | 7.4389 vs 8.7059 (+1.2670): beats (DM z +13.28) | 7.6998 vs 8.8898 (+1.1901): beats (DM z +10.59) | 7.9156 vs 9.0370 (+1.1214): beats (DM z +8.98) |
| const_var | variance/pit_ks | 0.0785 vs 0.1764 (+0.0978): beats (boot z +15.67) | 0.0845 vs 0.1931 (+0.1086): beats (boot z +10.16) | 0.0984 vs 0.1991 (+0.1007): beats (boot z +6.70) |
| const_var | variance/corr_var_err2_spearman | 0.3068 vs 0.0000 (+0.3068): beats (boot z +12.46) | 0.3193 vs 0.0000 (+0.3193): beats (boot z +12.06) | 0.3272 vs 0.0000 (+0.3272): beats (boot z +11.86) |
| rv_gauss | variance/crps | 164.85 vs 165.59 (+0.75, +0.45%): beats, noise (DM z +0.86) | 206.31 vs 209.24 (+2.93, +1.40%): beats, noise (DM z +1.94) | 244.96 vs 247.91 (+2.95, +1.19%): beats, noise (DM z +1.33) |
| rv_gauss | variance/nll | 7.4389 vs 7.1630 (-0.2759): does not beat, significantly worse (DM z -6.74) | 7.6998 vs 7.3924 (-0.3073): does not beat, significantly worse (DM z -5.82) | 7.9156 vs 7.5516 (-0.3640): does not beat, significantly worse (DM z -5.62) |
| rv_gauss | variance/pit_ks | 0.0785 vs 0.0658 (-0.0128): does not beat, noise (boot z -1.06) | 0.0845 vs 0.0950 (+0.0105): beats, noise (boot z +0.62) | 0.0984 vs 0.1122 (+0.0138): beats, noise (boot z +0.65) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3068 vs 0.2540 (+0.0528): beats (boot z +2.58) | 0.3193 vs 0.2447 (+0.0746): beats (boot z +2.80) | 0.3272 vs 0.2386 (+0.0886): beats (boot z +3.00) |
| har | variance/crps | 164.85 vs 164.86 (+0.02, +0.01%): beats, noise (DM z +0.02) | 206.31 vs 208.16 (+1.86, +0.89%): beats, noise (DM z +1.23) | 244.96 vs 246.58 (+1.63, +0.66%): beats, noise (DM z +0.74) |
| har | variance/nll | 7.4389 vs 7.1226 (-0.3162): does not beat, significantly worse (DM z -7.37) | 7.6998 vs 7.3485 (-0.3513): does not beat, significantly worse (DM z -6.42) | 7.9156 vs 7.5095 (-0.4061): does not beat, significantly worse (DM z -6.06) |
| har | variance/pit_ks | 0.0785 vs 0.0673 (-0.0113): does not beat, noise (boot z -0.88) | 0.0845 vs 0.0971 (+0.0127): beats, noise (boot z +0.74) | 0.0984 vs 0.1144 (+0.0160): beats, noise (boot z +0.75) |
| har | variance/corr_var_err2_spearman | 0.3068 vs 0.2684 (+0.0384): beats, noise (boot z +1.87) | 0.3193 vs 0.2620 (+0.0573): beats (boot z +2.11) | 0.3272 vs 0.2582 (+0.0690): beats (boot z +2.27) |

## Backtest (costs included)

- n_trades: 305
- total_return: 0.2200
- sharpe_net: 22.0739
- sharpe_gross: 22.0739
- sortino: 33.0373
- max_drawdown: 0.0404
- hit_rate: 0.5344
- hit_rate_gross: 0.5344
- profit_factor: 1.6733
- avg_hold_bars: 12.8951
- exposure: 0.2648
- turnover: 683.7700
- fees_paid: 0.0000
- traded_notional: 6839109.0781
- breakeven_cost_bps: 6.4348
- gross_edge_per_trade_bps: 6.5694
- costs_paid: 0.0000
- gross_pnl: 2200.4113
- net_pnl: 2200.4113

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 43.5888, indicator 105.6275 (clip 20).
Clipped steps over the run: main 4.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 13.6215 / 7.3530 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3085.0000 / 3442.0000 / 3611.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.5251 / 10.3602 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3083.0000 / 3414.0000 / 3600.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.6135 / 9.0701 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3071.0000 / 3394.0000 / 3627.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 43.5888 / 90.3475 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3731.0000 / 4132.0000 / 4415.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 24.1812 / 105.6275 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3126.0000 / 3478.0000 / 3690.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.1541 / 31.9087 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3081.0000 / 3394.0000 / 3646.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 15.8766 / 51.4260 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3219.0000 / 3555.0000 / 3843.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.1377 / 53.3631 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3059.0000 / 3437.0000 / 3657.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 7 | gap_growth | soft | 2.4363 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | gap_growth | soft | 2.6180 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | val_far_below_baseline | soft | 0.6224 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (on the healthy calibration runs of configs/monitor_thresholds_v2.yaml a typical epoch sits +0.03 nats above it, and the median run's worst epoch +0.29) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.754 (corr skip/tower=0.652), h1=0.523 (corr skip/tower=0.604), h2=0.667 (corr skip/tower=0.577).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.673, long_above 0.5908, short_below 0.3557, median 0.4207. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +22.00% | +22.07 | +4.04% | 305 |
| buy and hold | -17.10% | -12.93 | +18.85% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.98% .. +8.06%) | +0.02% | +0.01 | | |

The random null enters at the strategy's rate (0.0279 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 100% on net Sharpe and 100% on gross return.
