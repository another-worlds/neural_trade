# Evaluation report - dev split - run `20261223T093343Z-b4a4371f-dirty-3cb15a7a-default_X20__f-3__s4-44ab47`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7879 | 8871 | 9516 |
| n_eff of the scored moves (n scored // bars ahead) | 787 | 591 | 475 |
| true up-rate | 0.4857 | 0.4732 | 0.4640 |
| calls up (predicted up-rate) | 0.0362 | 0.0262 | 0.0146 |
| accuracy | 0.5195 | 0.5302 | 0.5361 |
| balanced accuracy | 0.5062 | 0.5048 | 0.5012 |
| precision (up) | 0.5719 | 0.5647 | 0.5036 |
| recall / sensitivity (up) | 0.0426 | 0.0312 | 0.0159 |
| specificity (down) | 0.9699 | 0.9784 | 0.9865 |
| F1 (up) | 0.0793 | 0.0591 | 0.0307 |
| MCC | 0.0334 | 0.0300 | 0.0097 |
| AUC | 0.5370 | 0.5380 | 0.5340 |
| AUC unmasked (every bar that moved, no deadband) | 0.5259 | 0.5210 | 0.5223 |
| Brier | 0.2498 | 0.2489 | 0.2482 |
| ECE (positive class) | 0.0187 | 0.0125 | 0.0080 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0143 | 0.0268 | 0.0360 |
| TP / FP / TN / FN | 163 / 122 / 3930 / 3664 | 131 / 101 / 4572 / 4067 | 70 / 69 / 5032 / 4345 |
| Gaussian readout: calls up | 0.4578 | 0.6846 | 0.4312 |
| Gaussian readout: MCC | 0.0887 | 0.0928 | 0.0517 |
| Gaussian readout: AUC | 0.5590 | 0.5479 | 0.5405 |
| Gaussian readout: Brier | 0.2483 | 0.2496 | 0.2493 |
| Gaussian readout: ECE | 0.0271 | 0.0354 | 0.0350 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 164.66 | 201.16 | 231.63 |
| RMSE ($), raw heads | 166.30 | 204.13 | 236.49 |
| RMSE ($), zero prediction | 164.80 | 201.17 | 231.73 |
| MAE ($), served | 93.97 | 117.12 | 136.25 |
| MAE ($), raw heads | 96.36 | 120.08 | 140.85 |
| MAE ($), zero prediction | 93.96 | 116.99 | 136.36 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0017 | 0.0001 | 0.0009 |
| skill vs zero, raw heads | -0.0183 | -0.0296 | -0.0415 |
| EV, served | 0.0017 | 0.0003 | 0.0009 |
| EV, raw heads | -0.0182 | -0.0263 | -0.0409 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0415 | 0.0227 | 0.0300 |
| corr, Spearman, raw heads | 0.0823 | 0.0860 | 0.0717 |
| mean predicted ($), served | -0.48 | 2.10 | -1.17 |
| mean predicted ($), raw heads | -1.85 | 10.45 | -7.45 |
| mean realised ($) | -0.76 | -1.12 | -1.45 |
| share predicted up, raw heads | 0.4637 | 0.7501 | 0.4283 |
| share realised up | 0.4796 | 0.4640 | 0.4617 |
| shrink beta (served = beta x raw, fit on cal) | 0.2604 | 0.2006 | 0.1576 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.64 | 86.89 | 100.59 |
| CRPSS vs constant variance | 0.1775 | 0.1722 | 0.1757 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1807 | 0.1828 | 0.1820 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1784 | 0.1771 | 0.1761 |
| NLL | 6.0824 | 6.3268 | 6.4658 |
| PIT KS | 0.0677 | 0.0904 | 0.0736 |
| var / err^2 Spearman | 0.5687 | 0.5673 | 0.5589 |
| coverage of the 90% interval | 0.8969 | 0.8937 | 0.8949 |
| width of the 90% interval ($) | 442.88 | 548.47 | 651.48 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0298 | [-0.0196, 0.0819] | NOISE |
| h1 | 0.0347 | [-0.0264, 0.0949] | NOISE |
| h2 | 0.0291 | [-0.0307, 0.0886] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.260 / h1 0.201 / h2 0.158) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6319 | 0.5160 | 0.6264 |
| abs(d h1) <= abs(d h2) | 0.6375 | 0.5412 | 0.6000 |
| full chain h0 <= h1 <= h2 | 0.3103 | 0.1618 | 0.3503 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5576 | 0.2940 | 0.5813 | 0.2285 |
| expected if the two signs were independent | 0.5325 | 0.2766 | 0.5683 | 0.2085 |

- P(up) unanimity (all three horizons call the same side): 0.9537

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0334 vs 0.0205 (+0.0129): beats, noise (boot z +0.81) | 0.0300 vs -0.0024 (+0.0324): beats, noise (boot z +1.40) | 0.0097 vs 0.0030 (+0.0067): beats, noise (boot z +0.29) |
| logreg_lags | direction/auc | 0.5370 vs 0.5205 (+0.0165): beats, noise (boot z +1.89) | 0.5380 vs 0.5204 (+0.0176): beats, noise (boot z +1.34) | 0.5340 vs 0.5185 (+0.0155): beats, noise (boot z +1.14) |
| logreg_lags | direction/brier | 0.2498 vs 0.2508 (+0.0010): beats (DM z +3.40) | 0.2489 vs 0.2504 (+0.0015): beats (DM z +2.10) | 0.2482 vs 0.2499 (+0.0017): beats, noise (DM z +1.79) |
| logreg_lags | direction/ece_pos | 0.0187 vs 0.0237 (+0.0051): beats, noise (boot z +1.53) | 0.0125 vs 0.0294 (+0.0170): beats, noise (boot z +1.52) | 0.0080 vs 0.0314 (+0.0235): beats, noise (boot z +1.52) |
| logreg_lags | direction/acc | 0.5195 vs 0.5171 (+0.0024): beats, noise (DM z +0.83) | 0.5302 vs 0.5259 (+0.0043): beats, noise (DM z +1.29) | 0.5361 vs 0.5358 (+0.0003): beats, noise (DM z +0.14) |
| logreg_lags | direction/bal_acc | 0.5062 vs 0.5038 (+0.0024): beats, noise (boot z +0.77) | 0.5048 vs 0.4997 (+0.0051): beats, noise (boot z +1.38) | 0.5012 vs 0.5002 (+0.0009): beats, noise (boot z +0.35) |
| contrarian | direction/mcc | 0.0334 vs -0.0022 (+0.0356): beats, noise (boot z +1.48) | 0.0300 vs 0.0157 (+0.0143): beats, noise (boot z +0.48) | 0.0097 vs -0.0089 (+0.0186): beats, noise (boot z +0.69) |
| contrarian | direction/auc | 0.5370 vs 0.5186 (+0.0184): beats, noise (boot z +1.26) | 0.5380 vs 0.5217 (+0.0163): beats, noise (boot z +0.86) | 0.5340 vs 0.5138 (+0.0201): beats, noise (boot z +0.94) |
| contrarian | direction/brier | 0.2498 vs 0.2504 (+0.0006): beats, noise (DM z +1.22) | 0.2489 vs 0.2501 (+0.0012): beats, noise (DM z +1.34) | 0.2482 vs 0.2499 (+0.0017): beats, noise (DM z +1.50) |
| contrarian | direction/ece_pos | 0.0187 vs 0.0250 (+0.0064): beats, noise (boot z +1.15) | 0.0125 vs 0.0302 (+0.0177): beats, noise (boot z +1.49) | 0.0080 vs 0.0337 (+0.0257): beats, noise (boot z +1.57) |
| contrarian | direction/acc | 0.5195 vs 0.5134 (+0.0061): beats, noise (DM z +1.61) | 0.5302 vs 0.5278 (+0.0024): beats, noise (DM z +0.64) | 0.5361 vs 0.5350 (+0.0012): beats, noise (DM z +0.44) |
| contrarian | direction/bal_acc | 0.5062 vs 0.4997 (+0.0065): beats, noise (boot z +1.51) | 0.5048 vs 0.5015 (+0.0033): beats, noise (boot z +0.77) | 0.5012 vs 0.4993 (+0.0018): beats, noise (boot z +0.62) |
| class_prior | direction/mcc | 0.0334 vs 0.0000 (+0.0334): beats, noise (boot z +1.41) | 0.0300 vs 0.0000 (+0.0300): beats, noise (boot z +1.21) | 0.0097 vs 0.0000 (+0.0097): beats, noise (boot z +0.39) |
| class_prior | direction/auc | 0.5370 vs 0.5000 (+0.0370): beats (boot z +2.20) | 0.5380 vs 0.5000 (+0.0380): beats, noise (boot z +1.95) | 0.5340 vs 0.5000 (+0.0340): beats, noise (boot z +1.76) |
| class_prior | direction/brier | 0.2498 vs 0.2503 (+0.0006): beats, noise (DM z +0.90) | 0.2489 vs 0.2501 (+0.0012): beats, noise (DM z +1.15) | 0.2482 vs 0.2498 (+0.0016): beats, noise (DM z +1.27) |
| class_prior | direction/ece_pos | 0.0187 vs 0.0232 (+0.0045): beats, noise (boot z +0.84) | 0.0125 vs 0.0294 (+0.0169): beats, noise (boot z +1.26) | 0.0080 vs 0.0325 (+0.0245): beats, noise (boot z +1.38) |
| class_prior | direction/acc | 0.5195 vs 0.5143 (+0.0052): beats, noise (DM z +1.15) | 0.5302 vs 0.5268 (+0.0034): beats, noise (DM z +0.85) | 0.5361 vs 0.5360 (+0.0001): beats, noise (DM z +0.04) |
| class_prior | direction/bal_acc | 0.5062 vs 0.5000 (+0.0062): beats, noise (boot z +1.33) | 0.5048 vs 0.5000 (+0.0048): beats, noise (boot z +1.15) | 0.5012 vs 0.5000 (+0.0012): beats, noise (boot z +0.38) |
| zero_delta | delta/rmse | 164.66 vs 164.80 (+0.14, +0.09%): beats, noise (DM z +0.57) | 201.16 vs 201.17 (+0.01, +0.00%): beats, noise (DM z +0.02) | 231.63 vs 231.73 (+0.10, +0.04%): beats, noise (DM z +0.27) |
| zero_delta | delta/mae | 93.97 vs 93.96 (-0.01, -0.01%): does not beat, noise (DM z -0.05) | 117.12 vs 116.99 (-0.13, -0.11%): does not beat, noise (DM z -0.66) | 136.25 vs 136.36 (+0.11, +0.08%): beats, noise (DM z +0.51) |
| mean_delta | delta/rmse | 164.66 vs 164.82 (+0.16, +0.10%): beats, noise (DM z +0.60) | 201.16 vs 201.20 (+0.04, +0.02%): beats, noise (DM z +0.12) | 231.63 vs 231.78 (+0.16, +0.07%): beats, noise (DM z +0.44) |
| mean_delta | delta/mae | 93.97 vs 93.96 (-0.00, -0.00%): does not beat, noise (DM z -0.03) | 117.12 vs 116.86 (-0.25, -0.22%): does not beat, noise (DM z -1.04) | 136.25 vs 136.11 (-0.14, -0.10%): does not beat, noise (DM z -0.56) |
| const_var | variance/crps | 69.64 vs 84.67 (+15.03, +17.75%): beats (DM z +27.43) | 86.89 vs 104.97 (+18.08, +17.22%): beats (DM z +23.67) | 100.59 vs 122.04 (+21.45, +17.57%): beats (DM z +20.53) |
| const_var | variance/nll | 6.0824 vs 6.5816 (+0.4992): beats (DM z +19.95) | 6.3268 vs 6.7887 (+0.4619): beats (DM z +17.28) | 6.4658 vs 6.9361 (+0.4704): beats (DM z +14.86) |
| const_var | variance/pit_ks | 0.0677 vs 0.1823 (+0.1147): beats (boot z +10.01) | 0.0904 vs 0.1832 (+0.0928): beats (boot z +6.00) | 0.0736 vs 0.1847 (+0.1110): beats (boot z +8.52) |
| const_var | variance/corr_var_err2_spearman | 0.5687 vs 0.0000 (+0.5687): beats (boot z +25.98) | 0.5673 vs 0.0000 (+0.5673): beats (boot z +23.06) | 0.5589 vs 0.0000 (+0.5589): beats (boot z +22.21) |
| rv_gauss | variance/crps | 69.64 vs 69.56 (-0.08, -0.11%): does not beat, noise (DM z -0.30) | 86.89 vs 86.38 (-0.51, -0.59%): does not beat, noise (DM z -1.42) | 100.59 vs 100.55 (-0.04, -0.04%): does not beat, noise (DM z -0.11) |
| rv_gauss | variance/nll | 6.0824 vs 268.6889 (+262.6065): beats, noise (DM z +1.02) | 6.3268 vs 61.5927 (+55.2659): beats, noise (DM z +1.01) | 6.4658 vs 38.7481 (+32.2823): beats, noise (DM z +1.02) |
| rv_gauss | variance/pit_ks | 0.0677 vs 0.0372 (-0.0305): does not beat, significantly worse (boot z -4.84) | 0.0904 vs 0.0443 (-0.0461): does not beat, significantly worse (boot z -5.99) | 0.0736 vs 0.0507 (-0.0229): does not beat, significantly worse (boot z -2.78) |
| rv_gauss | variance/corr_var_err2_spearman | 0.5687 vs 0.5821 (-0.0134): does not beat, significantly worse (boot z -2.00) | 0.5673 vs 0.5687 (-0.0014): does not beat, noise (boot z -0.21) | 0.5589 vs 0.5667 (-0.0079): does not beat, noise (boot z -1.00) |
| har | variance/crps | 69.64 vs 69.37 (-0.27, -0.39%): does not beat, noise (DM z -1.16) | 86.89 vs 85.78 (-1.11, -1.30%): does not beat, significantly worse (DM z -3.44) | 100.59 vs 99.82 (-0.77, -0.77%): does not beat, significantly worse (DM z -1.98) |
| har | variance/nll | 6.0824 vs 6.6286 (+0.5462): beats, noise (DM z +1.55) | 6.3268 vs 6.4656 (+0.1387): beats, noise (DM z +1.57) | 6.4658 vs 6.5655 (+0.0997): beats, noise (DM z +1.41) |
| har | variance/pit_ks | 0.0677 vs 0.0345 (-0.0332): does not beat, significantly worse (boot z -5.32) | 0.0904 vs 0.0452 (-0.0452): does not beat, significantly worse (boot z -6.21) | 0.0736 vs 0.0504 (-0.0232): does not beat, significantly worse (boot z -2.66) |
| har | variance/corr_var_err2_spearman | 0.5687 vs 0.5877 (-0.0190): does not beat, significantly worse (boot z -2.69) | 0.5673 vs 0.5719 (-0.0046): does not beat, noise (boot z -0.62) | 0.5589 vs 0.5705 (-0.0116): does not beat, noise (boot z -1.33) |

## Backtest (costs included)

- n_trades: 423
- total_return: 0.0473
- sharpe_net: 5.0291
- sharpe_gross: 5.0291
- sortino: 6.8243
- max_drawdown: 0.0359
- hit_rate: 0.4917
- hit_rate_gross: 0.4917
- profit_factor: 1.1559
- avg_hold_bars: 13.3806
- exposure: 0.3811
- turnover: 848.5684
- fees_paid: 0.0000
- traded_notional: 8485699.5991
- breakeven_cost_bps: 1.1156
- gross_edge_per_trade_bps: 1.1219
- costs_paid: 0.0000
- gross_pnl: 473.3143
- net_pnl: 473.3143

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.1702, indicator 88.6427 (clip 20).
Clipped steps over the run: main 2.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 9.2899 / 9.8791 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3864.0000 / 4114.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.3964 / 1.7065 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3848.0000 / 4048.0000 / 4227.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.7847 / 3.1197 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3773.0000 / 4055.0000 / 4196.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.3964 / 11.2971 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4535.0000 / 4876.0000 / 5055.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.6445 / 11.4209 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3869.0000 / 4123.0000 / 4270.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 31.1702 / 88.6427 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3785.0000 / 4099.0000 / 4186.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.8101 / 43.6982 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3951.0000 / 4257.0000 / 4376.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 30.8765 / 30.7118 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3785.0000 / 4064.0000 / 4237.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 2 | p_up_collapsed | soft | 0.0104 | < 0.0200 | P(up) collapsed to one side: the direction head predicts a constant class | val_pred_up_rate_h*, val_mean_dir_prob_h*; the direction head and its skip; the temperature fit |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.841 (corr skip/tower=-0.139), h1=0.804 (corr skip/tower=0.331), h2=0.777 (corr skip/tower=0.178).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.1937, long_above 0.4877, short_below 0.4512, median 0.4699. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.73% | +5.03 | +3.59% | 423 |
| buy and hold | -1.28% | -0.83 | +9.16% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.40% .. +7.29%) | +0.44% | +0.62 | | |

The random null enters at the strategy's rate (0.0460 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 77% of its seeds on net return, 71% on net Sharpe and 77% on gross return.
