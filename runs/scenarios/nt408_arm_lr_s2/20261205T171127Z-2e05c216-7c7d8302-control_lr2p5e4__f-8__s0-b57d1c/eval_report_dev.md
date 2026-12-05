# Evaluation report - dev split - run `20261205T171127Z-2e05c216-7c7d8302-control_lr2p5e4__f-8__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.4992 | 0.5448 | 0.5118 |
| accuracy | 0.5133 | 0.5215 | 0.5196 |
| balanced accuracy | 0.5133 | 0.5211 | 0.5196 |
| precision (up) | 0.5127 | 0.5235 | 0.5213 |
| recall / sensitivity (up) | 0.5125 | 0.5658 | 0.5313 |
| specificity (down) | 0.5140 | 0.4764 | 0.5079 |
| F1 (up) | 0.5126 | 0.5438 | 0.5262 |
| MCC | 0.0265 | 0.0424 | 0.0391 |
| AUC | 0.5187 | 0.5342 | 0.5300 |
| AUC unmasked (every bar that moved, no deadband) | 0.5206 | 0.5250 | 0.5251 |
| Brier | 0.2497 | 0.2491 | 0.2491 |
| ECE (positive class) | 0.0060 | 0.0024 | 0.0045 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2827 / 2687 / 2842 / 2689 | 3333 / 3034 / 2761 / 2558 | 3272 / 3005 / 3101 / 2887 |
| Gaussian readout: calls up | 0.4354 | 0.3929 | 0.4335 |
| Gaussian readout: MCC | 0.0198 | 0.0430 | 0.0474 |
| Gaussian readout: AUC | 0.5141 | 0.5298 | 0.5281 |
| Gaussian readout: Brier | 0.2500 | 0.2497 | 0.2496 |
| Gaussian readout: ECE | 0.0031 | 0.0147 | 0.0137 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.39 | 188.82 | 216.72 |
| RMSE ($), raw heads | 159.53 | 193.20 | 224.20 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.78 | 132.31 | 153.00 |
| MAE ($), raw heads | 111.38 | 135.21 | 158.05 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0008 | 0.0005 | 0.0004 |
| skill vs zero, raw heads | -0.0548 | -0.0465 | -0.0698 |
| EV, served | -0.0008 | 0.0005 | 0.0004 |
| EV, raw heads | -0.0548 | -0.0465 | -0.0696 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0079 | 0.0223 | 0.0211 |
| corr, Spearman, raw heads | 0.0106 | 0.0337 | 0.0388 |
| mean predicted ($), served | 0.00 | -0.18 | 0.10 |
| mean predicted ($), raw heads | 0.02 | -2.62 | 1.16 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.4334 | 0.3945 | 0.4334 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.0915 | 0.0668 | 0.0897 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 79.90 | 97.89 | 111.93 |
| CRPSS vs constant variance | 0.0179 | 0.0117 | 0.0167 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0291 | 0.0260 | 0.0251 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0246 | 0.0212 | 0.0205 |
| NLL | 6.3892 | 6.6083 | 6.7415 |
| PIT KS | 0.0418 | 0.0486 | 0.0346 |
| var / err^2 Spearman | 0.3038 | 0.2612 | 0.2638 |
| coverage of the 90% interval | 0.9017 | 0.9035 | 0.9059 |
| width of the 90% interval ($) | 474.05 | 586.84 | 685.13 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0094 | [-0.0213, 0.0487] | NOISE |
| h1 | 0.0416 | [0.0040, 0.0838] | WORKS |
| h2 | 0.0318 | [-0.0057, 0.0745] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.092 / h1 0.067 / h2 0.090) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6994 | 0.5438 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.7445 | 0.8436 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.5023 | 0.4489 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6511 | 0.7066 | 0.7088 | 0.5109 |
| expected if the two signs were independent | 0.5020 | 0.4917 | 0.4995 | 0.3250 |

- P(up) unanimity (all three horizons call the same side): 0.8526

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0265 vs 0.0272 (-0.0007): does not beat, noise (boot z -0.13) | 0.0424 vs 0.0519 (-0.0095): does not beat, noise (boot z -1.28) | 0.0391 vs 0.0380 (+0.0011): beats, noise (boot z +0.11) |
| logreg_lags | direction/auc | 0.5187 vs 0.5190 (-0.0004): does not beat, noise (boot z -0.21) | 0.5342 vs 0.5338 (+0.0003): beats, noise (boot z +0.11) | 0.5300 vs 0.5302 (-0.0002): does not beat, noise (boot z -0.09) |
| logreg_lags | direction/brier | 0.2497 vs 0.2503 (+0.0006): beats, noise (DM z +1.38) | 0.2491 vs 0.2496 (+0.0006): beats, noise (DM z +0.90) | 0.2491 vs 0.2501 (+0.0010): beats, noise (DM z +1.10) |
| logreg_lags | direction/ece_pos | 0.0060 vs 0.0205 (+0.0146): beats (boot z +2.48) | 0.0024 vs 0.0132 (+0.0107): beats, noise (boot z +1.65) | 0.0045 vs 0.0240 (+0.0194): beats (boot z +2.02) |
| logreg_lags | direction/acc | 0.5133 vs 0.5135 (-0.0003): does not beat, noise (DM z -0.10) | 0.5215 vs 0.5263 (-0.0048): does not beat, noise (DM z -1.36) | 0.5196 vs 0.5190 (+0.0006): beats, noise (DM z +0.09) |
| logreg_lags | direction/bal_acc | 0.5133 vs 0.5136 (-0.0003): does not beat, noise (boot z -0.12) | 0.5211 vs 0.5257 (-0.0046): does not beat, noise (boot z -1.25) | 0.5196 vs 0.5186 (+0.0010): beats, noise (boot z +0.19) |
| contrarian | direction/mcc | 0.0265 vs 0.0360 (-0.0095): does not beat, noise (boot z -0.42) | 0.0424 vs 0.0239 (+0.0185): beats, noise (boot z +0.86) | 0.0391 vs 0.0288 (+0.0103): beats, noise (boot z +0.56) |
| contrarian | direction/auc | 0.5187 vs 0.5233 (-0.0047): does not beat, noise (boot z -0.35) | 0.5342 vs 0.5236 (+0.0106): beats, noise (boot z +0.84) | 0.5300 vs 0.5263 (+0.0037): beats, noise (boot z +0.37) |
| contrarian | direction/brier | 0.2497 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.30) | 0.2491 vs 0.2493 (+0.0003): beats, noise (DM z +0.40) | 0.2491 vs 0.2496 (+0.0005): beats, noise (DM z +0.80) |
| contrarian | direction/ece_pos | 0.0060 vs 0.0036 (-0.0024): does not beat, noise (boot z -0.35) | 0.0024 vs 0.0103 (+0.0078): beats, noise (boot z +1.08) | 0.0045 vs 0.0181 (+0.0135): beats, noise (boot z +1.54) |
| contrarian | direction/acc | 0.5133 vs 0.5180 (-0.0047): does not beat, noise (DM z -0.40) | 0.5215 vs 0.5122 (+0.0092): beats, noise (DM z +0.84) | 0.5196 vs 0.5146 (+0.0051): beats, noise (DM z +0.50) |
| contrarian | direction/bal_acc | 0.5133 vs 0.5180 (-0.0047): does not beat, noise (boot z -0.42) | 0.5211 vs 0.5119 (+0.0092): beats, noise (boot z +0.86) | 0.5196 vs 0.5144 (+0.0052): beats, noise (boot z +0.56) |
| class_prior | direction/mcc | 0.0265 vs 0.0000 (+0.0265): beats, noise (boot z +1.39) | 0.0424 vs 0.0000 (+0.0424): beats, noise (boot z +1.82) | 0.0391 vs 0.0000 (+0.0391): beats, noise (boot z +1.54) |
| class_prior | direction/auc | 0.5187 vs 0.5000 (+0.0187): beats, noise (boot z +1.65) | 0.5342 vs 0.5000 (+0.0342): beats (boot z +2.35) | 0.5300 vs 0.5000 (+0.0300): beats, noise (boot z +1.86) |
| class_prior | direction/brier | 0.2497 vs 0.2500 (+0.0004): beats, noise (DM z +0.66) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.35) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.33) |
| class_prior | direction/ece_pos | 0.0060 vs 0.0015 (-0.0045): does not beat, noise (boot z -0.85) | 0.0024 vs 0.0014 (-0.0010): does not beat, noise (boot z -0.17) | 0.0045 vs 0.0022 (-0.0023): does not beat, noise (boot z -0.37) |
| class_prior | direction/acc | 0.5133 vs 0.4994 (+0.0139): beats, noise (DM z +0.88) | 0.5215 vs 0.5041 (+0.0174): beats, noise (DM z +1.00) | 0.5196 vs 0.5022 (+0.0174): beats, noise (DM z +0.86) |
| class_prior | direction/bal_acc | 0.5133 vs 0.5000 (+0.0133): beats, noise (boot z +1.39) | 0.5211 vs 0.5000 (+0.0211): beats, noise (boot z +1.82) | 0.5196 vs 0.5000 (+0.0196): beats, noise (boot z +1.54) |
| zero_delta | delta/rmse | 155.39 vs 155.33 (-0.06, -0.04%): does not beat, noise (DM z -0.70) | 188.82 vs 188.86 (+0.04, +0.02%): beats, noise (DM z +0.52) | 216.72 vs 216.76 (+0.04, +0.02%): beats, noise (DM z +0.26) |
| zero_delta | delta/mae | 108.78 vs 108.76 (-0.02, -0.02%): does not beat, noise (DM z -0.29) | 132.31 vs 132.39 (+0.09, +0.06%): beats, noise (DM z +1.35) | 153.00 vs 153.19 (+0.19, +0.12%): beats, noise (DM z +1.39) |
| mean_delta | delta/rmse | 155.39 vs 155.33 (-0.06, -0.04%): does not beat, noise (DM z -0.70) | 188.82 vs 188.86 (+0.04, +0.02%): beats, noise (DM z +0.52) | 216.72 vs 216.76 (+0.05, +0.02%): beats, noise (DM z +0.26) |
| mean_delta | delta/mae | 108.78 vs 108.76 (-0.02, -0.02%): does not beat, noise (DM z -0.29) | 132.31 vs 132.39 (+0.08, +0.06%): beats, noise (DM z +1.35) | 153.00 vs 153.19 (+0.19, +0.12%): beats, noise (DM z +1.38) |
| const_var | variance/crps | 79.90 vs 81.35 (+1.46, +1.79%): beats (DM z +6.50) | 97.89 vs 99.04 (+1.16, +1.17%): beats (DM z +3.50) | 111.93 vs 113.83 (+1.90, +1.67%): beats (DM z +5.24) |
| const_var | variance/nll | 6.3892 vs 6.4797 (+0.0905): beats (DM z +4.99) | 6.6083 vs 6.6737 (+0.0654): beats (DM z +3.11) | 6.7415 vs 6.8097 (+0.0682): beats (DM z +2.88) |
| const_var | variance/pit_ks | 0.0418 vs 0.0395 (-0.0023): does not beat, noise (boot z -0.50) | 0.0486 vs 0.0423 (-0.0062): does not beat, noise (boot z -1.24) | 0.0346 vs 0.0396 (+0.0049): beats, noise (boot z +1.02) |
| const_var | variance/corr_var_err2_spearman | 0.3038 vs 0.0000 (+0.3038): beats (boot z +11.21) | 0.2612 vs 0.0000 (+0.2612): beats (boot z +9.57) | 0.2638 vs 0.0000 (+0.2638): beats (boot z +8.86) |
| rv_gauss | variance/crps | 79.90 vs 79.35 (-0.55, -0.69%): does not beat, significantly worse (DM z -3.10) | 97.89 vs 96.94 (-0.95, -0.97%): does not beat, significantly worse (DM z -3.31) | 111.93 vs 111.50 (-0.43, -0.39%): does not beat, noise (DM z -1.38) |
| rv_gauss | variance/nll | 6.3892 vs 6.4555 (+0.0663): beats (DM z +2.61) | 6.6083 vs 6.6668 (+0.0585): beats (DM z +2.01) | 6.7415 vs 6.8028 (+0.0613): beats (DM z +2.03) |
| rv_gauss | variance/pit_ks | 0.0418 vs 0.0231 (-0.0187): does not beat, significantly worse (boot z -2.42) | 0.0486 vs 0.0246 (-0.0240): does not beat, significantly worse (boot z -2.82) | 0.0346 vs 0.0249 (-0.0098): does not beat, noise (boot z -1.00) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3038 vs 0.3149 (-0.0111): does not beat, noise (boot z -1.10) | 0.2612 vs 0.2873 (-0.0261): does not beat, significantly worse (boot z -2.02) | 0.2638 vs 0.2917 (-0.0279): does not beat, significantly worse (boot z -2.07) |
| har | variance/crps | 79.90 vs 78.99 (-0.91, -1.15%): does not beat, significantly worse (DM z -5.55) | 97.89 vs 96.47 (-1.42, -1.47%): does not beat, significantly worse (DM z -5.34) | 111.93 vs 110.97 (-0.96, -0.86%): does not beat, significantly worse (DM z -3.28) |
| har | variance/nll | 6.3892 vs 6.4020 (+0.0128): beats, noise (DM z +0.68) | 6.6083 vs 6.6089 (+0.0006): beats, noise (DM z +0.03) | 6.7415 vs 6.7439 (+0.0024): beats, noise (DM z +0.12) |
| har | variance/pit_ks | 0.0418 vs 0.0172 (-0.0246): does not beat, significantly worse (boot z -4.00) | 0.0486 vs 0.0158 (-0.0327): does not beat, significantly worse (boot z -5.15) | 0.0346 vs 0.0166 (-0.0180): does not beat, significantly worse (boot z -2.40) |
| har | variance/corr_var_err2_spearman | 0.3038 vs 0.3264 (-0.0226): does not beat, significantly worse (boot z -2.27) | 0.2612 vs 0.2969 (-0.0357): does not beat, significantly worse (boot z -2.72) | 0.2638 vs 0.2963 (-0.0325): does not beat, significantly worse (boot z -2.36) |

## Backtest (costs included)

- n_trades: 409
- total_return: 0.0327
- sharpe_net: 3.3824
- sharpe_gross: 3.3824
- sortino: 4.7628
- max_drawdown: 0.0374
- hit_rate: 0.5795
- hit_rate_gross: 0.5795
- profit_factor: 1.0821
- avg_hold_bars: 12.2763
- exposure: 0.3381
- turnover: 825.0741
- fees_paid: 0.0000
- traded_notional: 8250432.8484
- breakeven_cost_bps: 0.7926
- gross_edge_per_trade_bps: 0.8222
- costs_paid: 0.0000
- gross_pnl: 326.9785
- net_pnl: 326.9785

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 33.0547, indicator 110.9272 (clip 20).
Clipped steps over the run: main 4.0000, indicator 13.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9061 / 50.7500 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.3674 / 11.3384 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.0765 / 3.9387 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.3947 / 21.5513 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 6.2503 / 31.2141 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 9.1278 / 9.3104 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 33.0547 / 110.9272 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 19.2060 / 30.5663 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 29.5802 / 34.9492 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3000.0000 / 3343.0000 / 3575.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 16.9122 / 39.0687 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3062.0000 / 3319.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.935 (corr skip/tower=0.357), h1=0.877 (corr skip/tower=0.356), h2=0.887 (corr skip/tower=0.426).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.125, long_above 0.5363, short_below 0.4779, median 0.5012. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.27% | +3.38 | +3.74% | 409 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.37% .. +8.06%) | +0.01% | +0.04 | | |

The random null enters at the strategy's rate (0.0416 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 75% of its seeds on net return, 68% on net Sharpe and 75% on gross return.
