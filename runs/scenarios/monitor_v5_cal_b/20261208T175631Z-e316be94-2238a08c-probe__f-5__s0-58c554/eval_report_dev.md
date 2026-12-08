# Evaluation report - dev split - run `20261208T175631Z-e316be94-2238a08c-probe__f-5__s0-58c554`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12037 | 12397 | 12743 |
| n_eff of the scored moves (n scored // bars ahead) | 1203 | 826 | 637 |
| true up-rate | 0.4614 | 0.4599 | 0.4567 |
| calls up (predicted up-rate) | 0.6214 | 0.6197 | 0.6576 |
| accuracy | 0.5093 | 0.5043 | 0.5000 |
| balanced accuracy | 0.5188 | 0.5140 | 0.5137 |
| precision (up) | 0.4765 | 0.4712 | 0.4671 |
| recall / sensitivity (up) | 0.6417 | 0.6349 | 0.6725 |
| specificity (down) | 0.3960 | 0.3931 | 0.3549 |
| F1 (up) | 0.5469 | 0.5409 | 0.5513 |
| MCC | 0.0387 | 0.0287 | 0.0288 |
| AUC | 0.5280 | 0.5276 | 0.5296 |
| AUC unmasked (every bar that moved, no deadband) | 0.5261 | 0.5279 | 0.5298 |
| Brier | 0.2505 | 0.2503 | 0.2505 |
| ECE (positive class) | 0.0525 | 0.0530 | 0.0569 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0386 | 0.0401 | 0.0433 |
| TP / FP / TN / FN | 3564 / 3916 / 2567 / 1990 | 3620 / 4063 / 2632 / 2082 | 3914 / 4466 / 2457 / 1906 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.5480 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0267 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5179 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2499 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0415 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6338 | 0.5480 | 0.6183 |
| Gaussian readout of the raw heads: MCC | 0.0138 | 0.0267 | 0.0151 |
| Gaussian readout of the raw heads: AUC | 0.5143 | 0.5179 | 0.5133 |
| Gaussian readout of the raw heads: Brier | 0.2535 | 0.2513 | 0.2556 |
| Gaussian readout of the raw heads: ECE | 0.0603 | 0.0476 | 0.0714 |

beta = 0 for h0, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 176.99 | 215.13 | 247.49 |
| RMSE ($), raw heads | 177.50 | 215.65 | 249.32 |
| RMSE ($), zero prediction | 176.99 | 215.16 | 247.49 |
| MAE ($), served | 126.96 | 154.59 | 178.61 |
| MAE ($), raw heads | 127.50 | 154.97 | 180.29 |
| MAE ($), zero prediction | 126.96 | 154.67 | 178.61 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0003 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0058 | -0.0045 | -0.0149 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0005 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0025 | -0.0036 | -0.0095 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0291 | 0.0233 | 0.0169 |
| corr, Spearman, raw heads | 0.0323 | 0.0316 | 0.0274 |
| mean predicted ($), served | 0.00 | 0.37 | 0.00 |
| mean predicted ($), raw heads | 5.14 | 1.68 | 8.51 |
| mean realised ($) | -7.53 | -11.29 | -15.06 |
| share predicted up, raw heads | 0.6499 | 0.5519 | 0.6203 |
| share realised up | 0.4647 | 0.4664 | 0.4646 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.2181 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 92.38 | 113.21 | 131.09 |
| CRPSS vs constant variance | 0.0175 | 0.0152 | 0.0123 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0174 | 0.0162 | 0.0140 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0197 | 0.0208 | 0.0196 |
| NLL | 6.5951 | 6.7981 | 6.9537 |
| PIT KS | 0.0367 | 0.0380 | 0.0443 |
| var / err^2 Spearman | 0.2737 | 0.2670 | 0.2563 |
| coverage of the 90% interval | 0.9086 | 0.9085 | 0.9057 |
| width of the 90% interval ($) | 567.09 | 699.02 | 798.26 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0128 | [-0.0205, 0.0397] | NOISE |
| h1 | 0.0275 | [-0.0079, 0.0551] | NOISE |
| h2 | 0.0110 | [-0.0212, 0.0420] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.218 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6047 | n/a (beta = 0: served delta is 0) | 0.5932 |
| abs(d h1) <= abs(d h2) | 0.7871 | n/a (beta = 0: served delta is 0) | 0.5813 |
| full chain h0 <= h1 <= h2 | 0.4380 | n/a (beta = 0: served delta is 0) | 0.3141 |

beta = 0 for h0, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6183 | 0.6468 | 0.6800 | 0.4890 |
| expected if the two signs were independent | 0.5350 | 0.5120 | 0.5373 | 0.3726 |

- P(up) unanimity (all three horizons call the same side): 0.8868

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0387 vs 0.0446 (-0.0059): does not beat, noise (boot z -0.87) | 0.0287 vs 0.0304 (-0.0017): does not beat, noise (boot z -0.20) | 0.0288 vs 0.0389 (-0.0101): does not beat, noise (boot z -1.05) |
| logreg_lags | direction/auc | 0.5280 vs 0.5280 (+0.0000): beats, noise (boot z +0.01) | 0.5276 vs 0.5316 (-0.0040): does not beat, noise (boot z -1.27) | 0.5296 vs 0.5353 (-0.0057): does not beat, noise (boot z -1.35) |
| logreg_lags | direction/brier | 0.2505 vs 0.2513 (+0.0008): beats (DM z +2.04) | 0.2503 vs 0.2511 (+0.0007): beats, noise (DM z +1.41) | 0.2505 vs 0.2514 (+0.0009): beats, noise (DM z +1.38) |
| logreg_lags | direction/ece_pos | 0.0525 vs 0.0572 (+0.0047): beats, noise (boot z +1.35) | 0.0530 vs 0.0621 (+0.0091): beats (boot z +2.41) | 0.0569 vs 0.0659 (+0.0090): beats (boot z +3.01) |
| logreg_lags | direction/acc | 0.5093 vs 0.5172 (-0.0078): does not beat, significantly worse (DM z -1.99) | 0.5043 vs 0.5084 (-0.0041): does not beat, noise (DM z -0.95) | 0.5000 vs 0.5084 (-0.0085): does not beat, noise (DM z -1.71) |
| logreg_lags | direction/bal_acc | 0.5188 vs 0.5222 (-0.0034): does not beat, noise (boot z -1.01) | 0.5140 vs 0.5150 (-0.0011): does not beat, noise (boot z -0.26) | 0.5137 vs 0.5190 (-0.0053): does not beat, noise (boot z -1.13) |
| contrarian | direction/mcc | 0.0387 vs 0.0334 (+0.0053): beats, noise (boot z +0.31) | 0.0287 vs 0.0359 (-0.0072): does not beat, noise (boot z -0.47) | 0.0288 vs 0.0452 (-0.0164): does not beat, noise (boot z -1.13) |
| contrarian | direction/auc | 0.5280 vs 0.5248 (+0.0032): beats, noise (boot z +0.33) | 0.5276 vs 0.5247 (+0.0029): beats, noise (boot z +0.37) | 0.5296 vs 0.5283 (+0.0014): beats, noise (boot z +0.18) |
| contrarian | direction/brier | 0.2505 vs 0.2503 (-0.0002): does not beat, noise (DM z -0.33) | 0.2503 vs 0.2509 (+0.0005): beats, noise (DM z +0.92) | 0.2505 vs 0.2513 (+0.0008): beats, noise (DM z +1.30) |
| contrarian | direction/ece_pos | 0.0525 vs 0.0465 (-0.0060): does not beat, significantly worse (boot z -2.48) | 0.0530 vs 0.0534 (+0.0004): beats, noise (boot z +0.12) | 0.0569 vs 0.0583 (+0.0014): beats, noise (boot z +0.41) |
| contrarian | direction/acc | 0.5093 vs 0.5123 (-0.0029): does not beat, noise (DM z -0.34) | 0.5043 vs 0.5140 (-0.0097): does not beat, noise (DM z -1.18) | 0.5000 vs 0.5162 (-0.0162): does not beat, significantly worse (DM z -2.04) |
| contrarian | direction/bal_acc | 0.5188 vs 0.5166 (+0.0022): beats, noise (boot z +0.26) | 0.5140 vs 0.5179 (-0.0039): does not beat, noise (boot z -0.53) | 0.5137 vs 0.5225 (-0.0087): does not beat, noise (boot z -1.24) |
| class_prior | direction/mcc | 0.0387 vs 0.0000 (+0.0387): beats, noise (boot z +1.88) | 0.0287 vs 0.0000 (+0.0287): beats, noise (boot z +1.25) | 0.0288 vs 0.0000 (+0.0288): beats, noise (boot z +1.15) |
| class_prior | direction/auc | 0.5280 vs 0.5000 (+0.0280): beats (boot z +2.27) | 0.5276 vs 0.5000 (+0.0276): beats, noise (boot z +1.88) | 0.5296 vs 0.5000 (+0.0296): beats, noise (boot z +1.86) |
| class_prior | direction/brier | 0.2505 vs 0.2501 (-0.0004): does not beat, noise (DM z -0.48) | 0.2503 vs 0.2501 (-0.0003): does not beat, noise (DM z -0.31) | 0.2505 vs 0.2503 (-0.0002): does not beat, noise (DM z -0.21) |
| class_prior | direction/ece_pos | 0.0525 vs 0.0397 (-0.0128): does not beat, significantly worse (boot z -4.22) | 0.0530 vs 0.0407 (-0.0123): does not beat, significantly worse (boot z -3.77) | 0.0569 vs 0.0461 (-0.0108): does not beat, significantly worse (boot z -3.80) |
| class_prior | direction/acc | 0.5093 vs 0.4614 (+0.0479): beats (DM z +3.79) | 0.5043 vs 0.4599 (+0.0444): beats (DM z +3.03) | 0.5000 vs 0.4567 (+0.0432): beats (DM z +2.92) |
| class_prior | direction/bal_acc | 0.5188 vs 0.5000 (+0.0188): beats, noise (boot z +1.88) | 0.5140 vs 0.5000 (+0.0140): beats, noise (boot z +1.25) | 0.5137 vs 0.5000 (+0.0137): beats, noise (boot z +1.15) |
| zero_delta | delta/rmse | 176.99 vs 176.99 (+0.00, +0.00%): does not beat | 215.13 vs 215.16 (+0.04, +0.02%): beats, noise (DM z +0.32) | 247.49 vs 247.49 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 126.96 vs 126.96 (+0.00, +0.00%): does not beat | 154.59 vs 154.67 (+0.08, +0.05%): beats, noise (DM z +0.89) | 178.61 vs 178.61 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 176.99 vs 177.03 (+0.04, +0.02%): beats, noise (DM z +1.94) | 215.13 vs 215.24 (+0.11, +0.05%): beats, noise (DM z +0.93) | 247.49 vs 247.61 (+0.12, +0.05%): beats, noise (DM z +1.96) |
| mean_delta | delta/mae | 126.96 vs 127.03 (+0.07, +0.05%): beats (DM z +3.76) | 154.59 vs 154.77 (+0.18, +0.11%): beats, noise (DM z +1.95) | 178.61 vs 178.75 (+0.14, +0.08%): beats (DM z +2.74) |
| const_var | variance/crps | 92.38 vs 94.03 (+1.65, +1.75%): beats (DM z +9.01) | 113.21 vs 114.96 (+1.75, +1.52%): beats (DM z +7.69) | 131.09 vs 132.73 (+1.64, +1.23%): beats (DM z +7.46) |
| const_var | variance/nll | 6.5951 vs 6.6982 (+0.1031): beats (DM z +4.06) | 6.7981 vs 6.8900 (+0.0920): beats (DM z +4.03) | 6.9537 vs 7.0321 (+0.0784): beats (DM z +4.03) |
| const_var | variance/pit_ks | 0.0367 vs 0.0413 (+0.0047): beats, noise (boot z +1.10) | 0.0380 vs 0.0453 (+0.0073): beats, noise (boot z +1.66) | 0.0443 vs 0.0478 (+0.0035): beats, noise (boot z +1.38) |
| const_var | variance/corr_var_err2_spearman | 0.2737 vs 0.0000 (+0.2737): beats (boot z +12.08) | 0.2670 vs 0.0000 (+0.2670): beats (boot z +10.34) | 0.2563 vs 0.0000 (+0.2563): beats (boot z +9.17) |
| rv_gauss | variance/crps | 92.38 vs 92.18 (-0.20, -0.22%): does not beat, noise (DM z -1.07) | 113.21 vs 112.57 (-0.64, -0.57%): does not beat, significantly worse (DM z -1.99) | 131.09 vs 130.13 (-0.96, -0.74%): does not beat, significantly worse (DM z -2.07) |
| rv_gauss | variance/nll | 6.5951 vs 6.5920 (-0.0031): does not beat, noise (DM z -0.21) | 6.7981 vs 6.7902 (-0.0079): does not beat, noise (DM z -0.39) | 6.9537 vs 6.9394 (-0.0143): does not beat, noise (DM z -0.51) |
| rv_gauss | variance/pit_ks | 0.0367 vs 0.0370 (+0.0003): beats, noise (boot z +0.15) | 0.0380 vs 0.0371 (-0.0009): does not beat, noise (boot z -0.35) | 0.0443 vs 0.0414 (-0.0029): does not beat, noise (boot z -0.59) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2737 vs 0.2781 (-0.0044): does not beat, noise (boot z -0.54) | 0.2670 vs 0.2749 (-0.0079): does not beat, noise (boot z -0.77) | 0.2563 vs 0.2564 (-0.0001): does not beat, noise (boot z -0.01) |
| har | variance/crps | 92.38 vs 92.39 (+0.01, +0.01%): beats, noise (DM z +0.06) | 113.21 vs 113.10 (-0.11, -0.10%): does not beat, noise (DM z -0.49) | 131.09 vs 130.87 (-0.22, -0.17%): does not beat, noise (DM z -0.70) |
| har | variance/nll | 6.5951 vs 6.6347 (+0.0396): beats (DM z +2.55) | 6.7981 vs 6.8439 (+0.0458): beats (DM z +1.98) | 6.9537 vs 6.9945 (+0.0408): beats, noise (DM z +1.49) |
| har | variance/pit_ks | 0.0367 vs 0.0510 (+0.0144): beats (boot z +3.12) | 0.0380 vs 0.0561 (+0.0181): beats (boot z +3.22) | 0.0443 vs 0.0615 (+0.0172): beats (boot z +3.93) |
| har | variance/corr_var_err2_spearman | 0.2737 vs 0.2776 (-0.0040): does not beat, noise (boot z -0.37) | 0.2670 vs 0.2713 (-0.0042): does not beat, noise (boot z -0.33) | 0.2563 vs 0.2530 (+0.0033): beats, noise (boot z +0.24) |

## Backtest (costs included)

- n_trades: 765
- total_return: 0.0061
- sharpe_net: 0.6680
- sharpe_gross: 0.6680
- sortino: 0.9412
- max_drawdown: 0.0764
- hit_rate: 0.5725
- hit_rate_gross: 0.5725
- profit_factor: 1.0066
- avg_hold_bars: 11.3399
- exposure: 0.5841
- turnover: 1497.1354
- fees_paid: 0.0000
- traded_notional: 14969985.8911
- breakeven_cost_bps: 0.0816
- gross_edge_per_trade_bps: 0.1296
- costs_paid: 0.0000
- gross_pnl: 61.1087
- net_pnl: 61.1087

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 43.5498, indicator 371.8235 (clip 20).
Clipped steps over the run: main 10.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.5761 / 7.4268 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3455.0000 / 3751.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.9806 / 2.6629 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3442.0000 / 3729.0000 / 3868.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.9551 / 8.0018 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3432.0000 / 3742.0000 / 3893.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 16.0165 / 18.5488 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4118.0000 / 4456.0000 / 4710.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 19.8665 / 45.7786 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3464.0000 / 3746.0000 / 3919.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 28.4418 / 53.8965 | 6.0000 / 3.0000 | 14.0% / 7.0% | 0.0000 | 3493.0000 / 3745.0000 / 3960.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 43.5498 / 108.9775 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3548.0000 / 3804.0000 / 3977.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.4197 / 371.8235 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3419.0000 / 3711.0000 / 3886.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.946 (corr skip/tower=0.143), h1=0.941 (corr skip/tower=-0.022), h2=0.938 (corr skip/tower=-0.035).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-31T21:57:00 .. 2026-06-11T05:27:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5511, long_above 0.5308, short_below 0.4830, median 0.5043. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.61% | +0.67 | +7.64% | 765 |
| buy and hold | -15.27% | -8.60 | +20.26% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -11.45% .. +14.19%) | +0.08% | +0.08 | | |

The random null enters at the strategy's rate (0.1239 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 53% of its seeds on net return, 53% on net Sharpe and 53% on gross return.
