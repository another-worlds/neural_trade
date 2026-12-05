# Evaluation report - dev split - run `20261205T182033Z-c72b368d-d09ddca7-control__f-4__s0-faf2cd`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5409 | 0.5915 | 0.4861 |
| accuracy | 0.5215 | 0.5229 | 0.5197 |
| balanced accuracy | 0.5222 | 0.5227 | 0.5198 |
| precision (up) | 0.5130 | 0.5201 | 0.5216 |
| recall / sensitivity (up) | 0.5634 | 0.6142 | 0.5058 |
| specificity (down) | 0.4809 | 0.4313 | 0.5337 |
| F1 (up) | 0.5370 | 0.5632 | 0.5136 |
| MCC | 0.0444 | 0.0462 | 0.0396 |
| AUC | 0.5292 | 0.5349 | 0.5286 |
| AUC unmasked (every bar that moved, no deadband) | 0.5231 | 0.5344 | 0.5306 |
| Brier | 0.2495 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0114 | 0.0144 | 0.0101 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2461 / 2336 / 2164 / 1907 | 3010 / 2777 / 2106 / 1891 | 2621 / 2404 / 2752 / 2561 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2417 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | -0.0093 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5096 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0082 |
| Gaussian readout of the raw heads: calls up | 0.0584 | 0.1869 | 0.2417 |
| Gaussian readout of the raw heads: MCC | 0.0095 | 0.0329 | -0.0093 |
| Gaussian readout of the raw heads: AUC | 0.5250 | 0.5331 | 0.5096 |
| Gaussian readout of the raw heads: Brier | 0.2511 | 0.2501 | 0.2539 |
| Gaussian readout of the raw heads: ECE | 0.0391 | 0.0332 | 0.0589 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.47 | 123.54 |
| RMSE ($), raw heads | 88.33 | 107.69 | 124.77 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.72 |
| MAE ($), raw heads | 60.99 | 74.42 | 86.91 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0000 |
| skill vs zero, raw heads | -0.0090 | -0.0041 | -0.0202 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0002 |
| EV, raw heads | 0.0012 | 0.0023 | -0.0118 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0421 | 0.0572 | 0.0163 |
| corr, Spearman, raw heads | 0.0320 | 0.0565 | 0.0164 |
| mean predicted ($), served | 0.00 | 0.00 | -0.60 |
| mean predicted ($), raw heads | -7.76 | -6.98 | -9.13 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.0607 | 0.1941 | 0.2524 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0652 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.94 | 55.22 | 63.83 |
| CRPSS vs constant variance | 0.0513 | 0.0462 | 0.0424 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.7884 | 5.9986 | 6.1519 |
| PIT KS | 0.0631 | 0.0646 | 0.0689 |
| var / err^2 Spearman | 0.3451 | 0.3200 | 0.3250 |
| coverage of the 90% interval | 0.8930 | 0.8931 | 0.8956 |
| width of the 90% interval ($) | 264.29 | 329.73 | 381.72 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0209 | [-0.0081, 0.0473] | NOISE |
| h1 | 0.0327 | [0.0020, 0.0613] | WORKS |
| h2 | 0.0249 | [-0.0111, 0.0596] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.065) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5060 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7688 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.3755 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4772 | 0.5081 | 0.6428 | 0.3400 |
| expected if the two signs were independent | 0.4418 | 0.4279 | 0.4943 | 0.2639 |

- P(up) unanimity (all three horizons call the same side): 0.7936

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0444 vs 0.0405 (+0.0040): beats, noise (boot z +0.60) | 0.0462 vs 0.0507 (-0.0044): does not beat, noise (boot z -0.50) | 0.0396 vs 0.0409 (-0.0013): does not beat, noise (boot z -0.14) |
| logreg_lags | direction/auc | 0.5292 vs 0.5252 (+0.0040): beats, noise (boot z +1.94) | 0.5349 vs 0.5308 (+0.0042): beats, noise (boot z +1.42) | 0.5286 vs 0.5261 (+0.0025): beats, noise (boot z +0.53) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.03) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.48) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.25) |
| logreg_lags | direction/ece_pos | 0.0114 vs 0.0108 (-0.0007): does not beat, noise (boot z -0.10) | 0.0144 vs 0.0098 (-0.0046): does not beat, noise (boot z -0.87) | 0.0101 vs 0.0047 (-0.0054): does not beat, noise (boot z -1.08) |
| logreg_lags | direction/acc | 0.5215 vs 0.5201 (+0.0015): beats, noise (DM z +0.41) | 0.5229 vs 0.5253 (-0.0025): does not beat, noise (DM z -0.49) | 0.5197 vs 0.5204 (-0.0007): does not beat, noise (DM z -0.13) |
| logreg_lags | direction/bal_acc | 0.5222 vs 0.5202 (+0.0019): beats, noise (boot z +0.58) | 0.5227 vs 0.5253 (-0.0026): does not beat, noise (boot z -0.59) | 0.5198 vs 0.5204 (-0.0007): does not beat, noise (boot z -0.14) |
| contrarian | direction/mcc | 0.0444 vs 0.0385 (+0.0059): beats, noise (boot z +0.46) | 0.0462 vs 0.0359 (+0.0103): beats, noise (boot z +0.71) | 0.0396 vs 0.0339 (+0.0057): beats, noise (boot z +0.34) |
| contrarian | direction/auc | 0.5292 vs 0.5223 (+0.0069): beats, noise (boot z +1.19) | 0.5349 vs 0.5263 (+0.0087): beats, noise (boot z +1.37) | 0.5286 vs 0.5240 (+0.0046): beats, noise (boot z +0.50) |
| contrarian | direction/brier | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +0.82) | 0.2495 vs 0.2494 (-0.0000): does not beat, noise (DM z -0.10) | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.01) |
| contrarian | direction/ece_pos | 0.0114 vs 0.0104 (-0.0010): does not beat, noise (boot z -0.15) | 0.0144 vs 0.0039 (-0.0105): does not beat, noise (boot z -1.38) | 0.0101 vs 0.0028 (-0.0073): does not beat, noise (boot z -1.09) |
| contrarian | direction/acc | 0.5215 vs 0.5192 (+0.0024): beats, noise (DM z +0.33) | 0.5229 vs 0.5180 (+0.0049): beats, noise (DM z +0.61) | 0.5197 vs 0.5168 (+0.0029): beats, noise (DM z +0.33) |
| contrarian | direction/bal_acc | 0.5222 vs 0.5193 (+0.0029): beats, noise (boot z +0.45) | 0.5227 vs 0.5180 (+0.0048): beats, noise (boot z +0.66) | 0.5198 vs 0.5169 (+0.0029): beats, noise (boot z +0.34) |
| class_prior | direction/mcc | 0.0444 vs 0.0000 (+0.0444): beats (boot z +1.99) | 0.0462 vs 0.0000 (+0.0462): beats (boot z +2.03) | 0.0396 vs 0.0000 (+0.0396): beats, noise (boot z +1.62) |
| class_prior | direction/auc | 0.5292 vs 0.5000 (+0.0292): beats (boot z +2.12) | 0.5349 vs 0.5000 (+0.0349): beats (boot z +2.44) | 0.5286 vs 0.5000 (+0.0286): beats, noise (boot z +1.86) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.60) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.82) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.41) |
| class_prior | direction/ece_pos | 0.0114 vs 0.0078 (-0.0036): does not beat, noise (boot z -0.45) | 0.0144 vs 0.0001 (-0.0143): does not beat, noise (boot z -1.51) | 0.0101 vs 0.0019 (-0.0081): does not beat, noise (boot z -1.04) |
| class_prior | direction/acc | 0.5215 vs 0.4926 (+0.0290): beats, noise (DM z +1.73) | 0.5229 vs 0.5009 (+0.0220): beats, noise (DM z +1.29) | 0.5197 vs 0.4987 (+0.0210): beats, noise (DM z +0.99) |
| class_prior | direction/bal_acc | 0.5222 vs 0.5000 (+0.0222): beats (boot z +1.99) | 0.5227 vs 0.5000 (+0.0227): beats (boot z +2.03) | 0.5198 vs 0.5000 (+0.0198): beats, noise (boot z +1.62) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.54 vs 123.54 (-0.00, -0.00%): does not beat, noise (DM z -0.02) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.72 vs 85.71 (-0.00, -0.01%): does not beat, noise (DM z -0.16) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.54 vs 123.58 (+0.04, +0.03%): beats, noise (DM z +0.92) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.72 vs 85.74 (+0.02, +0.02%): beats, noise (DM z +0.52) |
| const_var | variance/crps | 44.94 vs 47.37 (+2.43, +5.13%): beats (DM z +14.72) | 55.22 vs 57.89 (+2.68, +4.62%): beats (DM z +12.53) | 63.83 vs 66.66 (+2.83, +4.24%): beats (DM z +11.37) |
| const_var | variance/nll | 5.7884 vs 5.9261 (+0.1377): beats (DM z +10.52) | 5.9986 vs 6.1233 (+0.1247): beats (DM z +8.94) | 6.1519 vs 6.2611 (+0.1092): beats (DM z +7.92) |
| const_var | variance/pit_ks | 0.0631 vs 0.1063 (+0.0432): beats (boot z +8.79) | 0.0646 vs 0.1055 (+0.0409): beats (boot z +9.40) | 0.0689 vs 0.1009 (+0.0320): beats (boot z +8.53) |
| const_var | variance/corr_var_err2_spearman | 0.3451 vs 0.0000 (+0.3451): beats (boot z +13.22) | 0.3200 vs 0.0000 (+0.3200): beats (boot z +11.41) | 0.3250 vs 0.0000 (+0.3250): beats (boot z +10.76) |
| rv_gauss | variance/crps | 44.94 vs 44.59 (-0.35, -0.78%): does not beat, significantly worse (DM z -3.08) | 55.22 vs 54.83 (-0.38, -0.70%): does not beat, significantly worse (DM z -2.27) | 63.83 vs 63.32 (-0.52, -0.82%): does not beat, significantly worse (DM z -2.20) |
| rv_gauss | variance/nll | 5.7884 vs 5.8784 (+0.0900): beats (DM z +2.23) | 5.9986 vs 6.0907 (+0.0922): beats (DM z +1.97) | 6.1519 vs 6.2328 (+0.0809): beats, noise (DM z +1.66) |
| rv_gauss | variance/pit_ks | 0.0631 vs 0.0261 (-0.0371): does not beat, significantly worse (boot z -4.45) | 0.0646 vs 0.0267 (-0.0379): does not beat, significantly worse (boot z -4.27) | 0.0689 vs 0.0246 (-0.0443): does not beat, significantly worse (boot z -4.67) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3451 vs 0.3373 (+0.0078): beats, noise (boot z +1.03) | 0.3200 vs 0.3188 (+0.0013): beats, noise (boot z +0.14) | 0.3250 vs 0.3207 (+0.0043): beats, noise (boot z +0.40) |
| har | variance/crps | 44.94 vs 44.28 (-0.66, -1.49%): does not beat, significantly worse (DM z -6.89) | 55.22 vs 54.40 (-0.81, -1.49%): does not beat, significantly worse (DM z -6.04) | 63.83 vs 62.77 (-1.07, -1.70%): does not beat, significantly worse (DM z -6.02) |
| har | variance/nll | 5.7884 vs 5.7795 (-0.0089): does not beat, noise (DM z -0.59) | 5.9986 vs 5.9815 (-0.0171): does not beat, noise (DM z -1.11) | 6.1519 vs 6.1226 (-0.0293): does not beat, noise (DM z -1.72) |
| har | variance/pit_ks | 0.0631 vs 0.0172 (-0.0460): does not beat, significantly worse (boot z -9.21) | 0.0646 vs 0.0166 (-0.0480): does not beat, significantly worse (boot z -9.49) | 0.0689 vs 0.0214 (-0.0475): does not beat, significantly worse (boot z -9.55) |
| har | variance/corr_var_err2_spearman | 0.3451 vs 0.3574 (-0.0122): does not beat, noise (boot z -1.59) | 0.3200 vs 0.3401 (-0.0200): does not beat, significantly worse (boot z -2.15) | 0.3250 vs 0.3431 (-0.0182): does not beat, noise (boot z -1.77) |

## Backtest (costs included)

- n_trades: 434
- total_return: 0.0361
- sharpe_net: 5.8377
- sharpe_gross: 5.8377
- sortino: 8.0167
- max_drawdown: 0.0360
- hit_rate: 0.6452
- hit_rate_gross: 0.6452
- profit_factor: 1.1308
- avg_hold_bars: 9.5876
- exposure: 0.2802
- turnover: 879.2375
- fees_paid: 0.0000
- traded_notional: 8792340.4678
- breakeven_cost_bps: 0.8203
- gross_edge_per_trade_bps: 0.8313
- costs_paid: 0.0000
- gross_pnl: 360.6069
- net_pnl: 360.6069

## Training health

6 epoch(s). Pre-clip gradient norm maximum over the run: main 31.3229, indicator 83.4815 (clip 20).
Clipped steps over the run: main 3.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3229 / 4.2711 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.8766 / 5.4883 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.7643 / 8.9280 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.4500 / 32.2610 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 26.4986 / 56.2159 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 22.5247 / 83.4815 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.978 (corr skip/tower=0.190), h1=0.989 (corr skip/tower=0.158), h2=0.967 (corr skip/tower=0.049).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8744, long_above 0.5150, short_below 0.4834, median 0.5003. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.61% | +5.84 | +3.60% | 434 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.35% .. +4.45%) | -0.10% | -0.14 | | |

The random null enters at the strategy's rate (0.0406 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 89% of its seeds on net return, 86% on net Sharpe and 89% on gross return.
