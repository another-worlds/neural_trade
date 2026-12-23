# Evaluation report - dev split - run `20261223T105659Z-b499f49e-dirty-5226aa16-b182__f-2__s7-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9941 | 10935 | 11397 |
| n_eff of the scored moves (n scored // bars ahead) | 994 | 729 | 569 |
| true up-rate | 0.5130 | 0.5166 | 0.5197 |
| calls up (predicted up-rate) | 0.2898 | 0.2491 | 0.3167 |
| accuracy | 0.5058 | 0.5108 | 0.5274 |
| balanced accuracy | 0.5113 | 0.5192 | 0.5347 |
| precision (up) | 0.5325 | 0.5551 | 0.5744 |
| recall / sensitivity (up) | 0.3008 | 0.2677 | 0.3500 |
| specificity (down) | 0.7218 | 0.7707 | 0.7194 |
| F1 (up) | 0.3844 | 0.3612 | 0.4350 |
| MCC | 0.0248 | 0.0443 | 0.0745 |
| AUC | 0.5226 | 0.5363 | 0.5601 |
| AUC unmasked (every bar that moved, no deadband) | 0.5171 | 0.5315 | 0.5497 |
| Brier | 0.2504 | 0.2500 | 0.2497 |
| ECE (positive class) | 0.0241 | 0.0297 | 0.0366 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0130 | 0.0166 | 0.0197 |
| TP / FP / TN / FN | 1534 / 1347 / 3494 / 3566 | 1512 / 1212 / 4074 / 4137 | 2073 / 1536 / 3938 / 3850 |
| Gaussian readout: calls up | 0.4547 | 0.4083 | 0.4932 |
| Gaussian readout: MCC | 0.0433 | 0.0616 | 0.0129 |
| Gaussian readout: AUC | 0.5171 | 0.5406 | 0.5197 |
| Gaussian readout: Brier | 0.2498 | 0.2496 | 0.2497 |
| Gaussian readout: ECE | 0.0130 | 0.0215 | 0.0193 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 66.84 | 84.62 | 99.73 |
| RMSE ($), raw heads | 67.15 | 84.95 | 100.57 |
| RMSE ($), zero prediction | 66.80 | 84.63 | 99.77 |
| MAE ($), served | 38.22 | 48.25 | 56.00 |
| MAE ($), raw heads | 38.24 | 48.28 | 56.54 |
| MAE ($), zero prediction | 38.26 | 48.30 | 56.06 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0011 | 0.0004 | 0.0008 |
| skill vs zero, raw heads | -0.0105 | -0.0074 | -0.0160 |
| EV, served | -0.0011 | 0.0004 | 0.0009 |
| EV, raw heads | -0.0105 | -0.0072 | -0.0157 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0202 | 0.0236 | 0.0393 |
| corr, Spearman, raw heads | 0.0274 | 0.0471 | 0.0231 |
| mean predicted ($), served | 0.11 | -0.12 | -0.10 |
| mean predicted ($), raw heads | 0.49 | -1.11 | -1.31 |
| mean realised ($) | 0.24 | 0.36 | 0.49 |
| share predicted up, raw heads | 0.4493 | 0.4075 | 0.5003 |
| share realised up | 0.5061 | 0.5134 | 0.5104 |
| shrink beta (served = beta x raw, fit on cal) | 0.2279 | 0.1123 | 0.0767 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 28.82 | 36.45 | 42.61 |
| CRPSS vs constant variance | 0.0367 | 0.0344 | 0.0322 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0443 | 0.0423 | 0.0400 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0350 | 0.0327 | 0.0293 |
| NLL | 5.4964 | 5.7902 | 6.0365 |
| PIT KS | 0.0299 | 0.0261 | 0.0305 |
| var / err^2 Spearman | 0.3671 | 0.3776 | 0.3615 |
| coverage of the 90% interval | 0.8926 | 0.8915 | 0.8911 |
| width of the 90% interval ($) | 163.32 | 203.17 | 235.20 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0269 | [-0.0067, 0.0581] | NOISE |
| h1 | 0.0267 | [-0.0058, 0.0597] | NOISE |
| h2 | 0.0510 | [0.0122, 0.0919] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.228 / h1 0.112 / h2 0.077) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7691 | 0.5095 | 0.6171 |
| abs(d h1) <= abs(d h2) | 0.6925 | 0.5408 | 0.5814 |
| full chain h0 <= h1 <= h2 | 0.4916 | 0.2152 | 0.3252 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6563 | 0.6636 | 0.6105 | 0.3726 |
| expected if the two signs were independent | 0.5248 | 0.5500 | 0.4999 | 0.2693 |

- P(up) unanimity (all three horizons call the same side): 0.8551

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0248 vs 0.0129 (+0.0120): beats, noise (boot z +1.79) | 0.0443 vs 0.0316 (+0.0128): beats, noise (boot z +1.70) | 0.0745 vs 0.0639 (+0.0106): beats, noise (boot z +0.65) |
| logreg_lags | direction/auc | 0.5226 vs 0.5188 (+0.0038): beats, noise (boot z +1.60) | 0.5363 vs 0.5381 (-0.0018): does not beat, noise (boot z -0.58) | 0.5601 vs 0.5581 (+0.0020): beats, noise (boot z +0.33) |
| logreg_lags | direction/brier | 0.2504 vs 0.2513 (+0.0009): beats (DM z +2.70) | 0.2500 vs 0.2507 (+0.0007): beats, noise (DM z +1.70) | 0.2497 vs 0.2502 (+0.0005): beats, noise (DM z +0.92) |
| logreg_lags | direction/ece_pos | 0.0241 vs 0.0309 (+0.0067): beats, noise (boot z +1.89) | 0.0297 vs 0.0380 (+0.0082): beats (boot z +2.34) | 0.0366 vs 0.0413 (+0.0047): beats, noise (boot z +1.13) |
| logreg_lags | direction/acc | 0.5058 vs 0.4989 (+0.0068): beats (DM z +2.24) | 0.5108 vs 0.5023 (+0.0085): beats (DM z +2.34) | 0.5274 vs 0.5120 (+0.0154): beats, noise (DM z +1.82) |
| logreg_lags | direction/bal_acc | 0.5113 vs 0.5056 (+0.0057): beats, noise (boot z +1.90) | 0.5192 vs 0.5125 (+0.0067): beats (boot z +2.09) | 0.5347 vs 0.5246 (+0.0101): beats, noise (boot z +1.42) |
| contrarian | direction/mcc | 0.0248 vs 0.0063 (+0.0185): beats, noise (boot z +1.48) | 0.0443 vs 0.0487 (-0.0044): does not beat, noise (boot z -0.28) | 0.0745 vs 0.0594 (+0.0151): beats, noise (boot z +0.75) |
| contrarian | direction/auc | 0.5226 vs 0.5136 (+0.0090): beats, noise (boot z +1.08) | 0.5363 vs 0.5481 (-0.0119): does not beat, noise (boot z -1.29) | 0.5601 vs 0.5558 (+0.0044): beats, noise (boot z +0.46) |
| contrarian | direction/brier | 0.2504 vs 0.2515 (+0.0011): beats (DM z +2.62) | 0.2500 vs 0.2504 (+0.0004): beats, noise (DM z +0.84) | 0.2497 vs 0.2503 (+0.0007): beats, noise (DM z +0.95) |
| contrarian | direction/ece_pos | 0.0241 vs 0.0310 (+0.0069): beats, noise (boot z +1.50) | 0.0297 vs 0.0399 (+0.0102): beats (boot z +3.53) | 0.0366 vs 0.0426 (+0.0060): beats, noise (boot z +1.42) |
| contrarian | direction/acc | 0.5058 vs 0.4962 (+0.0096): beats, noise (DM z +1.68) | 0.5108 vs 0.5060 (+0.0048): beats, noise (DM z +0.70) | 0.5274 vs 0.5058 (+0.0216): beats (DM z +2.12) |
| contrarian | direction/bal_acc | 0.5113 vs 0.5027 (+0.0085): beats, noise (boot z +1.53) | 0.5192 vs 0.5175 (+0.0017): beats, noise (boot z +0.27) | 0.5347 vs 0.5203 (+0.0144): beats, noise (boot z +1.73) |
| class_prior | direction/mcc | 0.0248 vs 0.0000 (+0.0248): beats, noise (boot z +1.16) | 0.0443 vs 0.0000 (+0.0443): beats (boot z +2.07) | 0.0745 vs 0.0000 (+0.0745): beats (boot z +2.94) |
| class_prior | direction/auc | 0.5226 vs 0.5000 (+0.0226): beats, noise (boot z +1.69) | 0.5363 vs 0.5000 (+0.0363): beats (boot z +2.58) | 0.5601 vs 0.5000 (+0.0601): beats (boot z +3.58) |
| class_prior | direction/brier | 0.2504 vs 0.2505 (+0.0001): beats, noise (DM z +0.11) | 0.2500 vs 0.2509 (+0.0009): beats, noise (DM z +1.07) | 0.2497 vs 0.2510 (+0.0013): beats, noise (DM z +0.93) |
| class_prior | direction/ece_pos | 0.0241 vs 0.0259 (+0.0018): beats, noise (boot z +0.35) | 0.0297 vs 0.0341 (+0.0043): beats, noise (boot z +1.11) | 0.0366 vs 0.0370 (+0.0004): beats, noise (boot z +0.07) |
| class_prior | direction/acc | 0.5058 vs 0.4870 (+0.0188): beats, noise (DM z +1.61) | 0.5108 vs 0.4834 (+0.0274): beats (DM z +2.45) | 0.5274 vs 0.4803 (+0.0471): beats (DM z +3.15) |
| class_prior | direction/bal_acc | 0.5113 vs 0.5000 (+0.0113): beats, noise (boot z +1.17) | 0.5192 vs 0.5000 (+0.0192): beats (boot z +2.08) | 0.5347 vs 0.5000 (+0.0347): beats (boot z +2.97) |
| zero_delta | delta/rmse | 66.84 vs 66.80 (-0.04, -0.06%): does not beat, noise (DM z -0.69) | 84.62 vs 84.63 (+0.02, +0.02%): beats, noise (DM z +0.46) | 99.73 vs 99.77 (+0.04, +0.04%): beats, noise (DM z +0.83) |
| zero_delta | delta/mae | 38.22 vs 38.26 (+0.04, +0.11%): beats, noise (DM z +1.83) | 48.25 vs 48.30 (+0.05, +0.10%): beats (DM z +2.20) | 56.00 vs 56.06 (+0.06, +0.10%): beats, noise (DM z +1.77) |
| mean_delta | delta/rmse | 66.84 vs 66.80 (-0.03, -0.05%): does not beat, noise (DM z -0.48) | 84.62 vs 84.65 (+0.03, +0.04%): beats, noise (DM z +0.70) | 99.73 vs 99.79 (+0.06, +0.06%): beats, noise (DM z +0.83) |
| mean_delta | delta/mae | 38.22 vs 38.29 (+0.07, +0.19%): beats (DM z +2.51) | 48.25 vs 48.36 (+0.11, +0.22%): beats (DM z +3.36) | 56.00 vs 56.12 (+0.12, +0.21%): beats (DM z +2.43) |
| const_var | variance/crps | 28.82 vs 29.92 (+1.10, +3.67%): beats (DM z +7.81) | 36.45 vs 37.75 (+1.30, +3.44%): beats (DM z +6.23) | 42.61 vs 44.02 (+1.42, +3.22%): beats (DM z +5.76) |
| const_var | variance/nll | 5.4964 vs 5.8062 (+0.3098): beats (DM z +2.55) | 5.7902 vs 6.0736 (+0.2834): beats, noise (DM z +1.92) | 6.0365 vs 6.2584 (+0.2219): beats, noise (DM z +1.32) |
| const_var | variance/pit_ks | 0.0299 vs 0.0744 (+0.0445): beats (boot z +5.62) | 0.0261 vs 0.0683 (+0.0421): beats (boot z +4.15) | 0.0305 vs 0.0744 (+0.0439): beats (boot z +3.43) |
| const_var | variance/corr_var_err2_spearman | 0.3671 vs 0.0000 (+0.3671): beats (boot z +16.28) | 0.3776 vs 0.0000 (+0.3776): beats (boot z +15.67) | 0.3615 vs 0.0000 (+0.3615): beats (boot z +13.90) |
| rv_gauss | variance/crps | 28.82 vs 28.87 (+0.05, +0.18%): beats, noise (DM z +0.47) | 36.45 vs 36.52 (+0.07, +0.18%): beats, noise (DM z +0.41) | 42.61 vs 42.73 (+0.13, +0.30%): beats, noise (DM z +0.64) |
| rv_gauss | variance/nll | 5.4964 vs 5.6752 (+0.1788): beats (DM z +3.55) | 5.7902 vs 5.9811 (+0.1909): beats (DM z +2.82) | 6.0365 vs 6.2179 (+0.1814): beats (DM z +2.30) |
| rv_gauss | variance/pit_ks | 0.0299 vs 0.0360 (+0.0061): beats, noise (boot z +0.69) | 0.0261 vs 0.0367 (+0.0106): beats, noise (boot z +1.79) | 0.0305 vs 0.0370 (+0.0065): beats, noise (boot z +1.51) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3671 vs 0.3637 (+0.0034): beats, noise (boot z +0.34) | 0.3776 vs 0.3682 (+0.0094): beats, noise (boot z +0.84) | 0.3615 vs 0.3494 (+0.0120): beats, noise (boot z +0.96) |
| har | variance/crps | 28.82 vs 28.59 (-0.23, -0.80%): does not beat, significantly worse (DM z -2.75) | 36.45 vs 36.15 (-0.30, -0.83%): does not beat, significantly worse (DM z -2.50) | 42.61 vs 42.26 (-0.34, -0.81%): does not beat, significantly worse (DM z -2.35) |
| har | variance/nll | 5.4964 vs 5.4410 (-0.0554): does not beat, noise (DM z -1.86) | 5.7902 vs 5.7048 (-0.0854): does not beat, significantly worse (DM z -2.39) | 6.0365 vs 5.9060 (-0.1305): does not beat, significantly worse (DM z -2.54) |
| har | variance/pit_ks | 0.0299 vs 0.0264 (-0.0035): does not beat, noise (boot z -0.55) | 0.0261 vs 0.0259 (-0.0002): does not beat, noise (boot z -0.06) | 0.0305 vs 0.0237 (-0.0068): does not beat, noise (boot z -1.65) |
| har | variance/corr_var_err2_spearman | 0.3671 vs 0.3891 (-0.0220): does not beat, significantly worse (boot z -2.54) | 0.3776 vs 0.3949 (-0.0173): does not beat, noise (boot z -1.66) | 0.3615 vs 0.3791 (-0.0177): does not beat, noise (boot z -1.48) |

## Backtest (costs included)

- n_trades: 745
- total_return: -0.1333
- sharpe_net: -12.1365
- sharpe_gross: -12.1365
- sortino: -15.3766
- max_drawdown: 0.1824
- hit_rate: 0.5839
- hit_rate_gross: 0.5839
- profit_factor: 0.7864
- avg_hold_bars: 8.3826
- exposure: 0.4206
- turnover: 1364.0078
- fees_paid: 0.0000
- traded_notional: 13640289.8985
- breakeven_cost_bps: -1.9540
- gross_edge_per_trade_bps: -1.8878
- costs_paid: 0.0000
- gross_pnl: -1332.6384
- net_pnl: -1332.6384

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 27.0931, indicator 40.7998 (clip 20).
Clipped steps over the run: main 2.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 26.2712 / 3.7698 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3269.0000 / 3484.0000 / 3655.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.1098 / 14.0168 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3196.0000 / 3418.0000 / 3636.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.5252 / 2.3173 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3196.0000 / 3484.0000 / 3690.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.4087 / 3.3976 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3882.0000 / 4208.0000 / 4382.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.9235 / 23.3656 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3257.0000 / 3473.0000 / 3689.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.4270 / 12.6202 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3290.0000 / 3504.0000 / 3698.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 13.2177 / 16.6225 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3424.0000 / 3715.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.2371 / 22.5253 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3262.0000 / 3480.0000 / 3685.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 27.0931 / 40.7998 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3225.0000 / 3464.0000 / 3663.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 9 | gap_growth | soft | 2.3891 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.961 (corr skip/tower=0.317), h1=0.960 (corr skip/tower=0.176), h2=0.803 (corr skip/tower=0.206).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-04-21T00:02:00 .. 2023-05-01T07:32:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4737, long_above 0.5130, short_below 0.4692, median 0.4870. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -13.33% | -12.14 | +18.24% | 745 |
| buy and hold | +1.34% | +1.19 | +8.77% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.10% .. +10.28%) | +0.77% | +0.85 | | |

The random null enters at the strategy's rate (0.0866 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 0% of its seeds on net return, 2% on net Sharpe and 0% on gross return.
