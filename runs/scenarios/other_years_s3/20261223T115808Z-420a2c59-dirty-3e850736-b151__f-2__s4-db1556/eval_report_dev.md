# Evaluation report - dev split - run `20261223T115808Z-420a2c59-dirty-3e850736-b151__f-2__s4-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11999 | 12467 | 12897 |
| n_eff of the scored moves (n scored // bars ahead) | 1199 | 831 | 644 |
| true up-rate | 0.4770 | 0.4729 | 0.4738 |
| calls up (predicted up-rate) | 0.5076 | 0.6107 | 0.5962 |
| accuracy | 0.5205 | 0.5113 | 0.5173 |
| balanced accuracy | 0.5209 | 0.5174 | 0.5223 |
| precision (up) | 0.4975 | 0.4871 | 0.4925 |
| recall / sensitivity (up) | 0.5294 | 0.6291 | 0.6197 |
| specificity (down) | 0.5123 | 0.4057 | 0.4250 |
| F1 (up) | 0.5130 | 0.5491 | 0.5488 |
| MCC | 0.0417 | 0.0356 | 0.0455 |
| AUC | 0.5190 | 0.5131 | 0.5205 |
| AUC unmasked (every bar that moved, no deadband) | 0.5191 | 0.5121 | 0.5194 |
| Brier | 0.2509 | 0.2509 | 0.2505 |
| ECE (positive class) | 0.0258 | 0.0321 | 0.0320 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0230 | 0.0271 | 0.0262 |
| TP / FP / TN / FN | 3030 / 3061 / 3215 / 2693 | 3709 / 3905 / 2666 / 2187 | 3787 / 3902 / 2884 / 2324 |
| Gaussian readout: calls up | 0.4253 | 0.5171 | 0.5016 |
| Gaussian readout: MCC | -0.0044 | -0.0022 | -0.0100 |
| Gaussian readout: AUC | 0.5057 | 0.4982 | 0.4987 |
| Gaussian readout: Brier | 0.2499 | 0.2500 | 0.2501 |
| Gaussian readout: ECE | 0.0223 | 0.0276 | 0.0266 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 108.40 | 132.39 | 154.40 |
| RMSE ($), raw heads | 109.20 | 134.86 | 159.75 |
| RMSE ($), zero prediction | 108.39 | 132.36 | 154.30 |
| MAE ($), served | 71.15 | 87.79 | 103.29 |
| MAE ($), raw heads | 71.66 | 89.53 | 107.21 |
| MAE ($), zero prediction | 71.16 | 87.78 | 103.26 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0002 | -0.0004 | -0.0014 |
| skill vs zero, raw heads | -0.0150 | -0.0381 | -0.0719 |
| EV, served | -0.0003 | -0.0003 | -0.0012 |
| EV, raw heads | -0.0160 | -0.0325 | -0.0678 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0155 | -0.0364 | -0.0567 |
| corr, Spearman, raw heads | -0.0029 | -0.0199 | -0.0178 |
| mean predicted ($), served | -0.08 | 0.13 | 0.18 |
| mean predicted ($), raw heads | -1.16 | 4.65 | 3.93 |
| mean realised ($) | -5.70 | -8.56 | -11.40 |
| share predicted up, raw heads | 0.4275 | 0.5195 | 0.5057 |
| share realised up | 0.4765 | 0.4755 | 0.4782 |
| shrink beta (served = beta x raw, fit on cal) | 0.0665 | 0.0282 | 0.0467 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.97 | 65.10 | 76.53 |
| CRPSS vs constant variance | 0.0427 | 0.0423 | 0.0376 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0509 | 0.0495 | 0.0463 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0486 | 0.0490 | 0.0458 |
| NLL | 5.9347 | 6.1529 | 6.3292 |
| PIT KS | 0.0698 | 0.0565 | 0.0555 |
| var / err^2 Spearman | 0.4319 | 0.4448 | 0.4428 |
| coverage of the 90% interval | 0.9022 | 0.9020 | 0.8976 |
| width of the 90% interval ($) | 317.51 | 387.17 | 449.21 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0090 | [-0.0361, 0.0158] | NOISE |
| h1 | -0.0096 | [-0.0405, 0.0194] | NOISE |
| h2 | -0.0071 | [-0.0451, 0.0281] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.067 / h1 0.028 / h2 0.047) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6030 | 0.2636 | 0.5935 |
| abs(d h1) <= abs(d h2) | 0.8616 | 0.9304 | 0.5916 |
| full chain h0 <= h1 <= h2 | 0.4911 | 0.2316 | 0.3060 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7100 | 0.7312 | 0.7727 | 0.5547 |
| expected if the two signs were independent | 0.4988 | 0.5048 | 0.5012 | 0.3179 |

- P(up) unanimity (all three horizons call the same side): 0.7853

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0417 vs 0.0379 (+0.0037): beats, noise (boot z +0.47) | 0.0356 vs 0.0192 (+0.0164): beats, noise (boot z +1.41) | 0.0455 vs 0.0494 (-0.0039): does not beat, noise (boot z -0.40) |
| logreg_lags | direction/auc | 0.5190 vs 0.5167 (+0.0023): beats, noise (boot z +0.77) | 0.5131 vs 0.5087 (+0.0044): beats, noise (boot z +0.91) | 0.5205 vs 0.5233 (-0.0028): does not beat, noise (boot z -0.55) |
| logreg_lags | direction/brier | 0.2509 vs 0.2583 (+0.0074): beats (DM z +6.10) | 0.2509 vs 0.2573 (+0.0063): beats (DM z +4.41) | 0.2505 vs 0.2543 (+0.0039): beats (DM z +2.76) |
| logreg_lags | direction/ece_pos | 0.0258 vs 0.0562 (+0.0304): beats (boot z +5.43) | 0.0321 vs 0.0577 (+0.0256): beats (boot z +2.91) | 0.0320 vs 0.0523 (+0.0203): beats (boot z +2.59) |
| logreg_lags | direction/acc | 0.5205 vs 0.5177 (+0.0028): beats, noise (DM z +0.74) | 0.5113 vs 0.5077 (+0.0037): beats, noise (DM z +0.64) | 0.5173 vs 0.5221 (-0.0049): does not beat, noise (DM z -1.03) |
| logreg_lags | direction/bal_acc | 0.5209 vs 0.5190 (+0.0019): beats, noise (boot z +0.48) | 0.5174 vs 0.5096 (+0.0078): beats, noise (boot z +1.38) | 0.5223 vs 0.5246 (-0.0023): does not beat, noise (boot z -0.48) |
| contrarian | direction/mcc | 0.0417 vs 0.0005 (+0.0412): beats (boot z +2.30) | 0.0356 vs -0.0139 (+0.0495): beats, noise (boot z +1.82) | 0.0455 vs 0.0107 (+0.0347): beats, noise (boot z +1.17) |
| contrarian | direction/auc | 0.5190 vs 0.5019 (+0.0170): beats, noise (boot z +1.71) | 0.5131 vs 0.4870 (+0.0261): beats, noise (boot z +1.57) | 0.5205 vs 0.4996 (+0.0209): beats, noise (boot z +1.14) |
| contrarian | direction/brier | 0.2509 vs 0.2575 (+0.0065): beats (DM z +5.40) | 0.2509 vs 0.2536 (+0.0027): beats (DM z +2.49) | 0.2505 vs 0.2524 (+0.0020): beats, noise (DM z +1.77) |
| contrarian | direction/ece_pos | 0.0258 vs 0.0591 (+0.0333): beats (boot z +3.60) | 0.0321 vs 0.0416 (+0.0095): beats, noise (boot z +1.07) | 0.0320 vs 0.0373 (+0.0052): beats, noise (boot z +0.83) |
| contrarian | direction/acc | 0.5205 vs 0.4983 (+0.0222): beats (DM z +2.75) | 0.5113 vs 0.4881 (+0.0233): beats, noise (DM z +1.86) | 0.5173 vs 0.4971 (+0.0202): beats, noise (DM z +1.50) |
| contrarian | direction/bal_acc | 0.5209 vs 0.5002 (+0.0206): beats (boot z +2.31) | 0.5174 vs 0.4932 (+0.0242): beats, noise (boot z +1.82) | 0.5223 vs 0.5051 (+0.0172): beats, noise (boot z +1.19) |
| class_prior | direction/mcc | 0.0417 vs 0.0000 (+0.0417): beats (boot z +2.18) | 0.0356 vs 0.0000 (+0.0356): beats, noise (boot z +1.45) | 0.0455 vs 0.0000 (+0.0455): beats, noise (boot z +1.59) |
| class_prior | direction/auc | 0.5190 vs 0.5000 (+0.0190): beats, noise (boot z +1.55) | 0.5131 vs 0.5000 (+0.0131): beats, noise (boot z +0.84) | 0.5205 vs 0.5000 (+0.0205): beats, noise (boot z +1.12) |
| class_prior | direction/brier | 0.2509 vs 0.2501 (-0.0008): does not beat, noise (DM z -0.82) | 0.2509 vs 0.2503 (-0.0007): does not beat, noise (DM z -0.77) | 0.2505 vs 0.2504 (-0.0001): does not beat, noise (DM z -0.05) |
| class_prior | direction/ece_pos | 0.0258 vs 0.0255 (-0.0003): does not beat, noise (boot z -0.06) | 0.0321 vs 0.0314 (-0.0007): does not beat, noise (boot z -0.20) | 0.0320 vs 0.0331 (+0.0011): beats, noise (boot z +0.22) |
| class_prior | direction/acc | 0.5205 vs 0.4770 (+0.0435): beats (DM z +3.02) | 0.5113 vs 0.4729 (+0.0384): beats (DM z +2.48) | 0.5173 vs 0.4738 (+0.0434): beats (DM z +2.48) |
| class_prior | direction/bal_acc | 0.5209 vs 0.5000 (+0.0209): beats (boot z +2.18) | 0.5174 vs 0.5000 (+0.0174): beats, noise (boot z +1.46) | 0.5223 vs 0.5000 (+0.0223): beats, noise (boot z +1.59) |
| zero_delta | delta/rmse | 108.40 vs 108.39 (-0.01, -0.01%): does not beat, noise (DM z -0.50) | 132.39 vs 132.36 (-0.03, -0.02%): does not beat, noise (DM z -1.46) | 154.40 vs 154.30 (-0.11, -0.07%): does not beat, noise (DM z -1.94) |
| zero_delta | delta/mae | 71.15 vs 71.16 (+0.01, +0.02%): beats, noise (DM z +0.89) | 87.79 vs 87.78 (-0.01, -0.01%): does not beat, noise (DM z -0.93) | 103.29 vs 103.26 (-0.03, -0.03%): does not beat, noise (DM z -0.88) |
| mean_delta | delta/rmse | 108.40 vs 108.34 (-0.06, -0.06%): does not beat, noise (DM z -1.88) | 132.39 vs 132.27 (-0.12, -0.09%): does not beat, significantly worse (DM z -2.15) | 154.40 vs 154.15 (-0.25, -0.16%): does not beat, significantly worse (DM z -2.50) |
| mean_delta | delta/mae | 71.15 vs 71.12 (-0.03, -0.04%): does not beat, noise (DM z -1.12) | 87.79 vs 87.72 (-0.07, -0.08%): does not beat, noise (DM z -1.64) | 103.29 vs 103.19 (-0.11, -0.10%): does not beat, noise (DM z -1.38) |
| const_var | variance/crps | 52.97 vs 55.34 (+2.36, +4.27%): beats (DM z +13.54) | 65.10 vs 67.97 (+2.87, +4.23%): beats (DM z +13.02) | 76.53 vs 79.52 (+2.99, +3.76%): beats (DM z +11.52) |
| const_var | variance/nll | 5.9347 vs 6.1393 (+0.2046): beats (DM z +9.38) | 6.1529 vs 6.3461 (+0.1933): beats (DM z +7.95) | 6.3292 vs 6.5101 (+0.1810): beats (DM z +7.79) |
| const_var | variance/pit_ks | 0.0698 vs 0.0827 (+0.0129): beats (boot z +2.80) | 0.0565 vs 0.0759 (+0.0194): beats (boot z +3.84) | 0.0555 vs 0.0706 (+0.0152): beats (boot z +3.19) |
| const_var | variance/corr_var_err2_spearman | 0.4319 vs 0.0000 (+0.4319): beats (boot z +21.86) | 0.4448 vs 0.0000 (+0.4448): beats (boot z +20.41) | 0.4428 vs 0.0000 (+0.4428): beats (boot z +17.96) |
| rv_gauss | variance/crps | 52.97 vs 52.65 (-0.33, -0.62%): does not beat, significantly worse (DM z -2.32) | 65.10 vs 64.64 (-0.46, -0.71%): does not beat, significantly worse (DM z -2.34) | 76.53 vs 75.88 (-0.65, -0.85%): does not beat, significantly worse (DM z -2.32) |
| rv_gauss | variance/nll | 5.9347 vs 6.0199 (+0.0852): beats (DM z +2.72) | 6.1529 vs 6.2388 (+0.0859): beats (DM z +2.19) | 6.3292 vs 6.4215 (+0.0923): beats, noise (DM z +1.89) |
| rv_gauss | variance/pit_ks | 0.0698 vs 0.0331 (-0.0366): does not beat, significantly worse (boot z -7.26) | 0.0565 vs 0.0295 (-0.0270): does not beat, significantly worse (boot z -4.10) | 0.0555 vs 0.0314 (-0.0241): does not beat, significantly worse (boot z -2.90) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4319 vs 0.4326 (-0.0007): does not beat, noise (boot z -0.08) | 0.4448 vs 0.4468 (-0.0021): does not beat, noise (boot z -0.24) | 0.4428 vs 0.4432 (-0.0004): does not beat, noise (boot z -0.04) |
| har | variance/crps | 52.97 vs 52.52 (-0.45, -0.86%): does not beat, significantly worse (DM z -4.05) | 65.10 vs 64.61 (-0.49, -0.76%): does not beat, significantly worse (DM z -3.51) | 76.53 vs 75.84 (-0.69, -0.91%): does not beat, significantly worse (DM z -3.54) |
| har | variance/nll | 5.9347 vs 5.9678 (+0.0331): beats, noise (DM z +1.61) | 6.1529 vs 6.1914 (+0.0385): beats, noise (DM z +1.40) | 6.3292 vs 6.3676 (+0.0384): beats, noise (DM z +1.16) |
| har | variance/pit_ks | 0.0698 vs 0.0358 (-0.0339): does not beat, significantly worse (boot z -8.00) | 0.0565 vs 0.0309 (-0.0256): does not beat, significantly worse (boot z -4.03) | 0.0555 vs 0.0303 (-0.0252): does not beat, significantly worse (boot z -3.28) |
| har | variance/corr_var_err2_spearman | 0.4319 vs 0.4409 (-0.0090): does not beat, noise (boot z -1.14) | 0.4448 vs 0.4544 (-0.0097): does not beat, noise (boot z -1.08) | 0.4428 vs 0.4526 (-0.0098): does not beat, noise (boot z -0.86) |

## Backtest (costs included)

- n_trades: 831
- total_return: -0.0563
- sharpe_net: -1.9117
- sharpe_gross: -1.9117
- sortino: -2.6674
- max_drawdown: 0.2187
- hit_rate: 0.6101
- hit_rate_gross: 0.6101
- profit_factor: 0.9626
- avg_hold_bars: 8.1227
- exposure: 0.4546
- turnover: 1723.1660
- fees_paid: 0.0000
- traded_notional: 17229027.0763
- breakeven_cost_bps: -0.6537
- gross_edge_per_trade_bps: -0.5735
- costs_paid: 0.0000
- gross_pnl: -563.1676
- net_pnl: -563.1676

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 173.0091, indicator 125.7757 (clip 20).
Clipped steps over the run: main 2.0000, indicator 6.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 10.3718 / 35.2672 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3607.0000 / 3895.0000 / 4033.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.5638 / 7.2990 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3635.0000 / 3873.0000 / 4082.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.0807 / 4.1138 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3642.0000 / 3847.0000 / 4038.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.0182 / 26.0583 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4401.0000 / 4660.0000 / 4849.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.3769 / 24.0553 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3663.0000 / 3884.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 12.5734 / 14.1803 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3625.0000 / 3838.0000 / 4055.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 173.0091 / 125.7757 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3779.0000 / 4039.0000 / 4251.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 11.9433 / 13.4320 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3644.0000 / 3846.0000 / 4084.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 8 | gap_growth | soft | 1.9067 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.964 (corr skip/tower=0.234), h1=0.904 (corr skip/tower=0.439), h2=0.860 (corr skip/tower=0.355).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2022-06-05T07:01:00 .. 2022-06-15T14:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6409, long_above 0.5337, short_below 0.4699, median 0.5052. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -5.63% | -1.91 | +21.87% | 831 |
| buy and hold | -28.42% | -10.76 | +36.63% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -13.82% .. +22.35%) | +0.89% | +0.49 | | |

The random null enters at the strategy's rate (0.1026 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 36% of its seeds on net return, 38% on net Sharpe and 36% on gross return.
