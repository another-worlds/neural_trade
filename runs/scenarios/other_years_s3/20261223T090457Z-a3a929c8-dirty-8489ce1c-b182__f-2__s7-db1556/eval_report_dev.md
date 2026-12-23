# Evaluation report - dev split - run `20261223T090457Z-a3a929c8-dirty-8489ce1c-b182__f-2__s7-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9941 | 10935 | 11397 |
| n_eff of the scored moves (n scored // bars ahead) | 994 | 729 | 569 |
| true up-rate | 0.5130 | 0.5166 | 0.5197 |
| calls up (predicted up-rate) | 0.2855 | 0.2516 | 0.3311 |
| accuracy | 0.5061 | 0.5122 | 0.5348 |
| balanced accuracy | 0.5117 | 0.5205 | 0.5415 |
| precision (up) | 0.5335 | 0.5573 | 0.5823 |
| recall / sensitivity (up) | 0.2969 | 0.2714 | 0.3709 |
| specificity (down) | 0.7265 | 0.7696 | 0.7121 |
| F1 (up) | 0.3815 | 0.3650 | 0.4532 |
| MCC | 0.0259 | 0.0472 | 0.0881 |
| AUC | 0.5222 | 0.5351 | 0.5608 |
| AUC unmasked (every bar that moved, no deadband) | 0.5167 | 0.5300 | 0.5501 |
| Brier | 0.2504 | 0.2501 | 0.2494 |
| ECE (positive class) | 0.0251 | 0.0290 | 0.0347 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0130 | 0.0166 | 0.0197 |
| TP / FP / TN / FN | 1514 / 1324 / 3517 / 3586 | 1533 / 1218 / 4068 / 4116 | 2197 / 1576 / 3898 / 3726 |
| Gaussian readout: calls up | 0.4621 | 0.4135 | 0.5939 |
| Gaussian readout: MCC | 0.0505 | 0.0438 | 0.0369 |
| Gaussian readout: AUC | 0.5261 | 0.5277 | 0.5252 |
| Gaussian readout: Brier | 0.2496 | 0.2499 | 0.2496 |
| Gaussian readout: ECE | 0.0154 | 0.0177 | 0.0181 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 66.74 | 84.63 | 99.68 |
| RMSE ($), raw heads | 66.73 | 84.62 | 99.79 |
| RMSE ($), zero prediction | 66.80 | 84.63 | 99.77 |
| MAE ($), served | 38.20 | 48.30 | 56.00 |
| MAE ($), raw heads | 38.17 | 48.36 | 56.35 |
| MAE ($), zero prediction | 38.26 | 48.30 | 56.06 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0018 | 0.0002 | 0.0019 |
| skill vs zero, raw heads | 0.0020 | 0.0003 | -0.0003 |
| EV, served | 0.0018 | 0.0002 | 0.0019 |
| EV, raw heads | 0.0020 | 0.0007 | -0.0003 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0511 | 0.0531 | 0.0827 |
| corr, Spearman, raw heads | 0.0414 | 0.0431 | 0.0465 |
| mean predicted ($), served | 0.06 | -0.03 | 0.01 |
| mean predicted ($), raw heads | 0.20 | -1.49 | 0.20 |
| mean realised ($) | 0.24 | 0.36 | 0.49 |
| share predicted up, raw heads | 0.4675 | 0.4196 | 0.6084 |
| share realised up | 0.5061 | 0.5134 | 0.5104 |
| shrink beta (served = beta x raw, fit on cal) | 0.3086 | 0.0202 | 0.0745 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 28.79 | 36.48 | 42.55 |
| CRPSS vs constant variance | 0.0376 | 0.0336 | 0.0334 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0443 | 0.0423 | 0.0400 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0350 | 0.0327 | 0.0293 |
| NLL | 5.4870 | 5.7845 | 6.0085 |
| PIT KS | 0.0325 | 0.0261 | 0.0315 |
| var / err^2 Spearman | 0.3675 | 0.3787 | 0.3642 |
| coverage of the 90% interval | 0.8933 | 0.8917 | 0.8910 |
| width of the 90% interval ($) | 163.42 | 203.50 | 235.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0283 | [-0.0036, 0.0591] | NOISE |
| h1 | 0.0188 | [-0.0126, 0.0523] | NOISE |
| h2 | 0.0374 | [-0.0009, 0.0745] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.309 / h1 0.020 / h2 0.075) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7947 | 0.0719 | 0.6171 |
| abs(d h1) <= abs(d h2) | 0.6960 | 0.9202 | 0.5814 |
| full chain h0 <= h1 <= h2 | 0.5082 | 0.0607 | 0.3252 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6103 | 0.6205 | 0.5713 | 0.3341 |
| expected if the two signs were independent | 0.5162 | 0.5432 | 0.4613 | 0.2537 |

- P(up) unanimity (all three horizons call the same side): 0.8505

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0259 vs 0.0129 (+0.0130): beats (boot z +2.05) | 0.0472 vs 0.0316 (+0.0156): beats (boot z +2.14) | 0.0881 vs 0.0639 (+0.0242): beats, noise (boot z +1.41) |
| logreg_lags | direction/auc | 0.5222 vs 0.5188 (+0.0034): beats, noise (boot z +1.32) | 0.5351 vs 0.5381 (-0.0030): does not beat, noise (boot z -1.16) | 0.5608 vs 0.5581 (+0.0027): beats, noise (boot z +0.43) |
| logreg_lags | direction/brier | 0.2504 vs 0.2513 (+0.0009): beats (DM z +2.52) | 0.2501 vs 0.2507 (+0.0007): beats, noise (DM z +1.54) | 0.2494 vs 0.2502 (+0.0008): beats, noise (DM z +1.36) |
| logreg_lags | direction/ece_pos | 0.0251 vs 0.0309 (+0.0058): beats, noise (boot z +1.40) | 0.0290 vs 0.0380 (+0.0090): beats (boot z +2.17) | 0.0347 vs 0.0413 (+0.0066): beats, noise (boot z +0.94) |
| logreg_lags | direction/acc | 0.5061 vs 0.4989 (+0.0071): beats (DM z +2.48) | 0.5122 vs 0.5023 (+0.0099): beats (DM z +2.75) | 0.5348 vs 0.5120 (+0.0228): beats (DM z +2.52) |
| logreg_lags | direction/bal_acc | 0.5117 vs 0.5056 (+0.0061): beats (boot z +2.17) | 0.5205 vs 0.5125 (+0.0080): beats (boot z +2.57) | 0.5415 vs 0.5246 (+0.0169): beats (boot z +2.24) |
| contrarian | direction/mcc | 0.0259 vs 0.0063 (+0.0196): beats, noise (boot z +1.58) | 0.0472 vs 0.0487 (-0.0015): does not beat, noise (boot z -0.10) | 0.0881 vs 0.0594 (+0.0287): beats, noise (boot z +1.34) |
| contrarian | direction/auc | 0.5222 vs 0.5136 (+0.0086): beats, noise (boot z +1.03) | 0.5351 vs 0.5481 (-0.0131): does not beat, noise (boot z -1.33) | 0.5608 vs 0.5558 (+0.0050): beats, noise (boot z +0.51) |
| contrarian | direction/brier | 0.2504 vs 0.2515 (+0.0011): beats (DM z +2.65) | 0.2501 vs 0.2504 (+0.0004): beats, noise (DM z +0.74) | 0.2494 vs 0.2503 (+0.0009): beats, noise (DM z +1.29) |
| contrarian | direction/ece_pos | 0.0251 vs 0.0310 (+0.0060): beats, noise (boot z +1.21) | 0.0290 vs 0.0399 (+0.0110): beats (boot z +3.16) | 0.0347 vs 0.0426 (+0.0079): beats, noise (boot z +1.11) |
| contrarian | direction/acc | 0.5061 vs 0.4962 (+0.0099): beats, noise (DM z +1.75) | 0.5122 vs 0.5060 (+0.0062): beats, noise (DM z +0.88) | 0.5348 vs 0.5058 (+0.0290): beats (DM z +2.69) |
| contrarian | direction/bal_acc | 0.5117 vs 0.5027 (+0.0090): beats, noise (boot z +1.63) | 0.5205 vs 0.5175 (+0.0029): beats, noise (boot z +0.46) | 0.5415 vs 0.5203 (+0.0212): beats (boot z +2.37) |
| class_prior | direction/mcc | 0.0259 vs 0.0000 (+0.0259): beats, noise (boot z +1.23) | 0.0472 vs 0.0000 (+0.0472): beats (boot z +2.22) | 0.0881 vs 0.0000 (+0.0881): beats (boot z +3.45) |
| class_prior | direction/auc | 0.5222 vs 0.5000 (+0.0222): beats, noise (boot z +1.65) | 0.5351 vs 0.5000 (+0.0351): beats (boot z +2.51) | 0.5608 vs 0.5000 (+0.0608): beats (boot z +3.58) |
| class_prior | direction/brier | 0.2504 vs 0.2505 (+0.0001): beats, noise (DM z +0.13) | 0.2501 vs 0.2509 (+0.0008): beats, noise (DM z +1.05) | 0.2494 vs 0.2510 (+0.0016): beats, noise (DM z +1.11) |
| class_prior | direction/ece_pos | 0.0251 vs 0.0259 (+0.0008): beats, noise (boot z +0.18) | 0.0290 vs 0.0341 (+0.0051): beats, noise (boot z +1.17) | 0.0347 vs 0.0370 (+0.0023): beats, noise (boot z +0.27) |
| class_prior | direction/acc | 0.5061 vs 0.4870 (+0.0191): beats, noise (DM z +1.66) | 0.5122 vs 0.4834 (+0.0288): beats (DM z +2.56) | 0.5348 vs 0.4803 (+0.0545): beats (DM z +3.54) |
| class_prior | direction/bal_acc | 0.5117 vs 0.5000 (+0.0117): beats, noise (boot z +1.24) | 0.5205 vs 0.5000 (+0.0205): beats (boot z +2.23) | 0.5415 vs 0.5000 (+0.0415): beats (boot z +3.46) |
| zero_delta | delta/rmse | 66.74 vs 66.80 (+0.06, +0.09%): beats, noise (DM z +1.17) | 84.63 vs 84.63 (+0.01, +0.01%): beats, noise (DM z +1.42) | 99.68 vs 99.77 (+0.10, +0.10%): beats, noise (DM z +1.95) |
| zero_delta | delta/mae | 38.20 vs 38.26 (+0.06, +0.16%): beats (DM z +2.28) | 48.30 vs 48.30 (+0.01, +0.01%): beats, noise (DM z +1.73) | 56.00 vs 56.06 (+0.06, +0.11%): beats, noise (DM z +1.92) |
| mean_delta | delta/rmse | 66.74 vs 66.80 (+0.07, +0.10%): beats, noise (DM z +1.13) | 84.63 vs 84.65 (+0.02, +0.02%): beats, noise (DM z +0.64) | 99.68 vs 99.79 (+0.11, +0.11%): beats, noise (DM z +1.86) |
| mean_delta | delta/mae | 38.20 vs 38.29 (+0.09, +0.24%): beats (DM z +2.90) | 48.30 vs 48.36 (+0.06, +0.13%): beats (DM z +2.45) | 56.00 vs 56.12 (+0.12, +0.22%): beats (DM z +2.43) |
| const_var | variance/crps | 28.79 vs 29.92 (+1.13, +3.76%): beats (DM z +7.73) | 36.48 vs 37.75 (+1.27, +3.36%): beats (DM z +6.13) | 42.55 vs 44.02 (+1.47, +3.34%): beats (DM z +5.98) |
| const_var | variance/nll | 5.4870 vs 5.8062 (+0.3192): beats (DM z +2.65) | 5.7845 vs 6.0736 (+0.2892): beats (DM z +1.96) | 6.0085 vs 6.2584 (+0.2499): beats, noise (DM z +1.52) |
| const_var | variance/pit_ks | 0.0325 vs 0.0744 (+0.0419): beats (boot z +5.44) | 0.0261 vs 0.0683 (+0.0421): beats (boot z +4.11) | 0.0315 vs 0.0744 (+0.0429): beats (boot z +3.28) |
| const_var | variance/corr_var_err2_spearman | 0.3675 vs 0.0000 (+0.3675): beats (boot z +16.29) | 0.3787 vs 0.0000 (+0.3787): beats (boot z +15.68) | 0.3642 vs 0.0000 (+0.3642): beats (boot z +14.01) |
| rv_gauss | variance/crps | 28.79 vs 28.87 (+0.08, +0.27%): beats, noise (DM z +0.70) | 36.48 vs 36.52 (+0.04, +0.10%): beats, noise (DM z +0.22) | 42.55 vs 42.73 (+0.18, +0.42%): beats, noise (DM z +0.92) |
| rv_gauss | variance/nll | 5.4870 vs 5.6752 (+0.1882): beats (DM z +3.55) | 5.7845 vs 5.9811 (+0.1966): beats (DM z +2.82) | 6.0085 vs 6.2179 (+0.2094): beats (DM z +2.54) |
| rv_gauss | variance/pit_ks | 0.0325 vs 0.0360 (+0.0035): beats, noise (boot z +0.38) | 0.0261 vs 0.0367 (+0.0106): beats, noise (boot z +1.84) | 0.0315 vs 0.0370 (+0.0055): beats, noise (boot z +1.46) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3675 vs 0.3637 (+0.0038): beats, noise (boot z +0.38) | 0.3787 vs 0.3682 (+0.0106): beats, noise (boot z +0.99) | 0.3642 vs 0.3494 (+0.0148): beats, noise (boot z +1.23) |
| har | variance/crps | 28.79 vs 28.59 (-0.20, -0.70%): does not beat, significantly worse (DM z -2.34) | 36.48 vs 36.15 (-0.33, -0.91%): does not beat, significantly worse (DM z -2.79) | 42.55 vs 42.26 (-0.29, -0.69%): does not beat, significantly worse (DM z -2.01) |
| har | variance/nll | 5.4870 vs 5.4410 (-0.0460): does not beat, noise (DM z -1.56) | 5.7845 vs 5.7048 (-0.0797): does not beat, significantly worse (DM z -2.26) | 6.0085 vs 5.9060 (-0.1025): does not beat, significantly worse (DM z -2.52) |
| har | variance/pit_ks | 0.0325 vs 0.0264 (-0.0061): does not beat, noise (boot z -0.93) | 0.0261 vs 0.0259 (-0.0002): does not beat, noise (boot z -0.07) | 0.0315 vs 0.0237 (-0.0077): does not beat, noise (boot z -1.68) |
| har | variance/corr_var_err2_spearman | 0.3675 vs 0.3891 (-0.0216): does not beat, significantly worse (boot z -2.56) | 0.3787 vs 0.3949 (-0.0161): does not beat, noise (boot z -1.63) | 0.3642 vs 0.3791 (-0.0149): does not beat, noise (boot z -1.30) |

## Backtest (costs included)

- n_trades: 740
- total_return: -0.1072
- sharpe_net: -9.7816
- sharpe_gross: -9.7816
- sortino: -12.5360
- max_drawdown: 0.1585
- hit_rate: 0.5851
- hit_rate_gross: 0.5851
- profit_factor: 0.8221
- avg_hold_bars: 8.4905
- exposure: 0.4231
- turnover: 1373.6254
- fees_paid: 0.0000
- traded_notional: 13736368.5710
- breakeven_cost_bps: -1.5614
- gross_edge_per_trade_bps: -1.5027
- costs_paid: 0.0000
- gross_pnl: -1072.4077
- net_pnl: -1072.4077

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 26.2713, indicator 337.6143 (clip 20).
Clipped steps over the run: main 5.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 26.2713 / 23.4519 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3269.0000 / 3484.0000 / 3655.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.1800 / 5.3617 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3196.0000 / 3418.0000 / 3636.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.6069 / 2.7564 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3196.0000 / 3484.0000 / 3690.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.0064 / 16.7401 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3882.0000 / 4208.0000 / 4382.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.5895 / 7.7698 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3257.0000 / 3473.0000 / 3689.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.3039 / 11.9320 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3290.0000 / 3504.0000 / 3698.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.2048 / 337.6143 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3424.0000 / 3715.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.4409 / 59.4761 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3262.0000 / 3480.0000 / 3685.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 21.5999 / 68.0221 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3225.0000 / 3464.0000 / 3663.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 9 | gap_growth | soft | 2.3456 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.972 (corr skip/tower=0.270), h1=0.973 (corr skip/tower=0.140), h2=0.797 (corr skip/tower=0.259).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-04-21T00:02:00 .. 2023-05-01T07:32:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4762, long_above 0.5126, short_below 0.4697, median 0.4872. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -10.72% | -9.78 | +15.85% | 740 |
| buy and hold | +1.34% | +1.19 | +8.77% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.87% .. +10.47%) | +0.79% | +0.87 | | |

The random null enters at the strategy's rate (0.0864 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 1% of its seeds on net return, 4% on net Sharpe and 1% on gross return.
