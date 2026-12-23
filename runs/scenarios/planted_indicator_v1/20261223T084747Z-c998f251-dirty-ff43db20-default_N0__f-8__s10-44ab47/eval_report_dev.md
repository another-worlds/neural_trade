# Evaluation report - dev split - run `20261223T084747Z-c998f251-dirty-ff43db20-default_N0__f-8__s10-44ab47`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11210 | 11929 | 12336 |
| n_eff of the scored moves (n scored // bars ahead) | 1121 | 795 | 616 |
| true up-rate | 0.4977 | 0.5004 | 0.5000 |
| calls up (predicted up-rate) | 0.2535 | 0.3106 | 0.2588 |
| accuracy | 0.5021 | 0.5073 | 0.5010 |
| balanced accuracy | 0.5010 | 0.5074 | 0.5010 |
| precision (up) | 0.4996 | 0.5123 | 0.5019 |
| recall / sensitivity (up) | 0.2545 | 0.3180 | 0.2597 |
| specificity (down) | 0.7475 | 0.6968 | 0.7422 |
| F1 (up) | 0.3373 | 0.3924 | 0.3423 |
| MCC | 0.0023 | 0.0160 | 0.0022 |
| AUC | 0.4974 | 0.5000 | 0.5054 |
| AUC unmasked (every bar that moved, no deadband) | 0.4980 | 0.4976 | 0.5017 |
| Brier | 0.2500 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0023 | 0.0072 | 0.0009 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0023 | 0.0004 | 0.0000 |
| TP / FP / TN / FN | 1420 / 1422 / 4209 / 4159 | 1898 / 1807 / 4153 / 4071 | 1602 / 1590 / 4578 / 4566 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5246 | 0.4937 | 0.5015 |
| Gaussian readout of the raw heads: MCC | 0.0254 | 0.0316 | 0.0183 |
| Gaussian readout of the raw heads: AUC | 0.5190 | 0.5197 | 0.5121 |
| Gaussian readout of the raw heads: Brier | 0.2512 | 0.2521 | 0.2560 |
| Gaussian readout of the raw heads: ECE | 0.0288 | 0.0348 | 0.0596 |


**No usable direction signal on h0, h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 261.17 | 324.19 | 376.33 |
| RMSE ($), raw heads | 261.85 | 326.71 | 383.34 |
| RMSE ($), zero prediction | 261.17 | 324.19 | 376.33 |
| MAE ($), served | 189.19 | 235.82 | 275.31 |
| MAE ($), raw heads | 189.76 | 237.41 | 279.63 |
| MAE ($), zero prediction | 189.19 | 235.82 | 275.31 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0052 | -0.0156 | -0.0376 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0052 | -0.0156 | -0.0375 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0326 | 0.0026 | -0.0045 |
| corr, Spearman, raw heads | 0.0359 | 0.0162 | 0.0035 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 1.49 | -1.79 | -2.96 |
| mean realised ($) | 0.10 | 0.20 | 0.35 |
| share predicted up, raw heads | 0.5194 | 0.4895 | 0.4977 |
| share realised up | 0.4930 | 0.4981 | 0.4965 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 137.65 | 171.30 | 199.40 |
| CRPSS vs constant variance | 0.0213 | 0.0231 | 0.0245 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0301 | 0.0321 | 0.0339 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0263 | 0.0284 | 0.0300 |
| NLL | 6.9211 | 7.1424 | 7.3033 |
| PIT KS | 0.0244 | 0.0155 | 0.0238 |
| var / err^2 Spearman | 0.2844 | 0.2981 | 0.2816 |
| coverage of the 90% interval | 0.9049 | 0.9037 | 0.9034 |
| width of the 90% interval ($) | 846.82 | 1042.19 | 1205.86 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0182 | [-0.0486, 0.0189] | NOISE |
| h1 | -0.0279 | [-0.0620, 0.0090] | NOISE |
| h2 | 0.0089 | [-0.0260, 0.0553] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6463 | n/a (beta = 0: served delta is 0) | 0.6170 |
| abs(d h1) <= abs(d h2) | 0.7597 | n/a (beta = 0: served delta is 0) | 0.5987 |
| full chain h0 <= h1 <= h2 | 0.4806 | n/a (beta = 0: served delta is 0) | 0.3377 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5476 | 0.5759 | 0.6130 | 0.3060 |
| expected if the two signs were independent | 0.4904 | 0.5041 | 0.5011 | 0.2364 |

- P(up) unanimity (all three horizons call the same side): 0.7117

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0023 vs -0.0032 (+0.0055): beats, noise (boot z +0.72) | 0.0160 vs 0.0093 (+0.0067): beats, noise (boot z +0.78) | 0.0022 vs 0.0049 (-0.0027): does not beat, noise (boot z -0.21) |
| logreg_lags | direction/auc | 0.4974 vs 0.4976 (-0.0002): does not beat, noise (boot z -0.14) | 0.5000 vs 0.5012 (-0.0012): does not beat, noise (boot z -0.33) | 0.5054 vs 0.5004 (+0.0050): beats, noise (boot z +0.95) |
| logreg_lags | direction/brier | 0.2500 vs 0.2509 (+0.0009): beats, noise (DM z +1.49) | 0.2500 vs 0.2508 (+0.0008): beats, noise (DM z +1.09) | 0.2500 vs 0.2508 (+0.0008): beats, noise (DM z +0.96) |
| logreg_lags | direction/ece_pos | 0.0023 vs 0.0214 (+0.0191): beats, noise (boot z +1.75) | 0.0072 vs 0.0174 (+0.0102): beats, noise (boot z +0.81) | 0.0009 vs 0.0192 (+0.0183): beats, noise (boot z +1.54) |
| logreg_lags | direction/acc | 0.5021 vs 0.4993 (+0.0029): beats, noise (DM z +0.69) | 0.5073 vs 0.5041 (+0.0031): beats, noise (DM z +0.74) | 0.5010 vs 0.5022 (-0.0012): does not beat, noise (DM z -0.20) |
| logreg_lags | direction/bal_acc | 0.5010 vs 0.4985 (+0.0025): beats, noise (boot z +0.70) | 0.5074 vs 0.5043 (+0.0031): beats, noise (boot z +0.78) | 0.5010 vs 0.5022 (-0.0012): does not beat, noise (boot z -0.21) |
| contrarian | direction/mcc | 0.0023 vs -0.0136 (+0.0159): beats, noise (boot z +0.55) | 0.0160 vs 0.0166 (-0.0006): does not beat, noise (boot z -0.03) | 0.0022 vs 0.0020 (+0.0003): beats, noise (boot z +0.02) |
| contrarian | direction/auc | 0.4974 vs 0.4844 (+0.0129): beats, noise (boot z +0.70) | 0.5000 vs 0.5022 (-0.0023): does not beat, noise (boot z -0.16) | 0.5054 vs 0.4956 (+0.0098): beats, noise (boot z +1.02) |
| contrarian | direction/brier | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.75) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.44) | 0.2500 vs 0.2507 (+0.0007): beats, noise (DM z +0.96) |
| contrarian | direction/ece_pos | 0.0023 vs 0.0084 (+0.0061): beats, noise (boot z +0.77) | 0.0072 vs 0.0091 (+0.0018): beats, noise (boot z +0.20) | 0.0009 vs 0.0183 (+0.0173): beats, noise (boot z +1.52) |
| contrarian | direction/acc | 0.5021 vs 0.4994 (+0.0028): beats, noise (DM z +0.25) | 0.5073 vs 0.5066 (+0.0007): beats, noise (DM z +0.06) | 0.5010 vs 0.5009 (+0.0001): beats, noise (DM z +0.01) |
| contrarian | direction/bal_acc | 0.5010 vs 0.4973 (+0.0037): beats, noise (boot z +0.37) | 0.5074 vs 0.5068 (+0.0006): beats, noise (boot z +0.07) | 0.5010 vs 0.5009 (+0.0001): beats, noise (boot z +0.01) |
| class_prior | direction/mcc | 0.0023 vs 0.0000 (+0.0023): beats, noise (boot z +0.11) | 0.0160 vs 0.0000 (+0.0160): beats, noise (boot z +0.72) | 0.0022 vs 0.0000 (+0.0022): beats, noise (boot z +0.09) |
| class_prior | direction/auc | 0.4974 vs 0.5000 (-0.0026): does not beat, noise (boot z -0.20) | 0.5000 vs 0.5000 (-0.0000): does not beat, noise (boot z -0.00) | 0.5054 vs 0.5000 (+0.0054): beats, noise (boot z +0.32) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.11) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.33) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.30) |
| class_prior | direction/ece_pos | 0.0023 vs 0.0050 (+0.0027): beats, noise (boot z +0.39) | 0.0072 vs 0.0092 (+0.0020): beats, noise (boot z +0.22) | 0.0009 vs 0.0100 (+0.0091): beats, noise (boot z +0.99) |
| class_prior | direction/acc | 0.5021 vs 0.5023 (-0.0002): does not beat, noise (DM z -0.02) | 0.5073 vs 0.4996 (+0.0076): beats, noise (DM z +0.54) | 0.5010 vs 0.5000 (+0.0010): beats, noise (DM z +0.07) |
| class_prior | direction/bal_acc | 0.5010 vs 0.5000 (+0.0010): beats, noise (boot z +0.11) | 0.5074 vs 0.5000 (+0.0074): beats, noise (boot z +0.72) | 0.5010 vs 0.5000 (+0.0010): beats, noise (boot z +0.09) |
| zero_delta | delta/rmse | 261.17 vs 261.17 (+0.00, +0.00%): does not beat | 324.19 vs 324.19 (+0.00, +0.00%): does not beat | 376.33 vs 376.33 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 189.19 vs 189.19 (+0.00, +0.00%): does not beat | 235.82 vs 235.82 (+0.00, +0.00%): does not beat | 275.31 vs 275.31 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 261.17 vs 261.18 (+0.01, +0.00%): beats, noise (DM z +0.20) | 324.19 vs 324.21 (+0.02, +0.01%): beats, noise (DM z +0.21) | 376.33 vs 376.36 (+0.03, +0.01%): beats, noise (DM z +0.21) |
| mean_delta | delta/mae | 189.19 vs 189.17 (-0.02, -0.01%): does not beat, noise (DM z -0.40) | 235.82 vs 235.83 (+0.00, +0.00%): beats, noise (DM z +0.05) | 275.31 vs 275.32 (+0.00, +0.00%): beats, noise (DM z +0.02) |
| const_var | variance/crps | 137.65 vs 140.65 (+3.00, +2.13%): beats (DM z +5.85) | 171.30 vs 175.35 (+4.06, +2.31%): beats (DM z +7.12) | 199.40 vs 204.39 (+5.00, +2.45%): beats (DM z +6.36) |
| const_var | variance/nll | 6.9211 vs 7.1087 (+0.1876): beats (DM z +6.67) | 7.1424 vs 7.3429 (+0.2005): beats (DM z +6.73) | 7.3033 vs 7.4941 (+0.1907): beats (DM z +5.66) |
| const_var | variance/pit_ks | 0.0244 vs 0.0442 (+0.0198): beats, noise (boot z +1.75) | 0.0155 vs 0.0493 (+0.0338): beats (boot z +3.91) | 0.0238 vs 0.0530 (+0.0292): beats (boot z +4.59) |
| const_var | variance/corr_var_err2_spearman | 0.2844 vs 0.0000 (+0.2844): beats (boot z +11.77) | 0.2981 vs 0.0000 (+0.2981): beats (boot z +11.26) | 0.2816 vs 0.0000 (+0.2816): beats (boot z +9.74) |
| rv_gauss | variance/crps | 137.65 vs 136.95 (-0.70, -0.51%): does not beat, significantly worse (DM z -2.47) | 171.30 vs 170.36 (-0.93, -0.55%): does not beat, noise (DM z -1.86) | 199.40 vs 198.26 (-1.13, -0.57%): does not beat, noise (DM z -1.91) |
| rv_gauss | variance/nll | 6.9211 vs 6.9216 (+0.0005): beats, noise (DM z +0.05) | 7.1424 vs 7.1366 (-0.0058): does not beat, noise (DM z -0.39) | 7.3033 vs 7.2869 (-0.0164): does not beat, noise (DM z -1.12) |
| rv_gauss | variance/pit_ks | 0.0244 vs 0.0190 (-0.0053): does not beat, noise (boot z -0.78) | 0.0155 vs 0.0207 (+0.0052): beats, noise (boot z +1.13) | 0.0238 vs 0.0228 (-0.0010): does not beat, noise (boot z -0.28) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2844 vs 0.3120 (-0.0276): does not beat, significantly worse (boot z -3.16) | 0.2981 vs 0.3103 (-0.0123): does not beat, noise (boot z -1.18) | 0.2816 vs 0.3202 (-0.0386): does not beat, significantly worse (boot z -2.80) |
| har | variance/crps | 137.65 vs 136.42 (-1.23, -0.90%): does not beat, significantly worse (DM z -4.68) | 171.30 vs 169.72 (-1.58, -0.93%): does not beat, significantly worse (DM z -3.45) | 199.40 vs 197.47 (-1.93, -0.98%): does not beat, significantly worse (DM z -3.43) |
| har | variance/nll | 6.9211 vs 6.8917 (-0.0295): does not beat, significantly worse (DM z -3.27) | 7.1424 vs 7.1082 (-0.0342): does not beat, significantly worse (DM z -2.63) | 7.3033 vs 7.2576 (-0.0457): does not beat, significantly worse (DM z -2.88) |
| har | variance/pit_ks | 0.0244 vs 0.0126 (-0.0118): does not beat, significantly worse (boot z -3.27) | 0.0155 vs 0.0110 (-0.0045): does not beat, noise (boot z -1.12) | 0.0238 vs 0.0098 (-0.0140): does not beat, significantly worse (boot z -2.05) |
| har | variance/corr_var_err2_spearman | 0.2844 vs 0.3247 (-0.0403): does not beat, significantly worse (boot z -4.43) | 0.2981 vs 0.3248 (-0.0267): does not beat, significantly worse (boot z -2.69) | 0.2816 vs 0.3371 (-0.0555): does not beat, significantly worse (boot z -3.89) |

## Backtest (costs included)

- n_trades: 0
- total_return: 0.0000
- sharpe_net: 0.0000
- sharpe_gross: 0.0000
- sortino: 0.0000
- max_drawdown: 0.0000
- hit_rate: n/a
- hit_rate_gross: n/a
- profit_factor: n/a
- avg_hold_bars: 0.0000
- exposure: 0.0000
- turnover: 0.0000
- fees_paid: 0.0000
- traded_notional: 0.0000
- breakeven_cost_bps: n/a
- gross_edge_per_trade_bps: n/a
- costs_paid: 0.0000
- gross_pnl: 0.0000
- net_pnl: 0.0000

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 68.9604, indicator 78.0106 (clip 20).
Clipped steps over the run: main 5.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 23.8995 / 50.3584 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3021.0000 / 3361.0000 / 3586.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1406 / 2.0479 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3051.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.0136 / 3.2232 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3066.0000 / 3434.0000 / 3589.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.7799 / 17.8856 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3656.0000 / 4050.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.1751 / 11.1781 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3064.0000 / 3330.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 22.1715 / 19.1815 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3078.0000 / 3419.0000 / 3601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 13.4920 / 13.0876 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3137.0000 / 3514.0000 / 3702.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 68.9604 / 78.0106 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3033.0000 / 3303.0000 / 3596.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.935 (corr skip/tower=0.410), h1=0.831 (corr skip/tower=0.387), h2=0.783 (corr skip/tower=0.484).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.659, long_above 0.5000, short_below 0.5000, median 0.5000. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.00% | +0.00 | +0.00% | 0 |
| buy and hold | +0.07% | +0.30 | +8.66% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |

No random null: the strategy made no trade (or the scenario set random_seeds to 0).
