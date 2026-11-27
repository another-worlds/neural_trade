# Evaluation report - dev split - run `20261127T211821Z-e3f02624-25002e7e-chan_norm__f-4__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9661 | 10585 | 11185 |
| n_eff of the scored moves (n scored // bars ahead) | 966 | 705 | 559 |
| true up-rate | 0.5153 | 0.5130 | 0.5123 |
| calls up (predicted up-rate) | 0.5512 | 0.7029 | 0.5618 |
| accuracy | 0.5188 | 0.5142 | 0.5290 |
| balanced accuracy | 0.5172 | 0.5090 | 0.5275 |
| precision (up) | 0.5309 | 0.5194 | 0.5368 |
| recall / sensitivity (up) | 0.5679 | 0.7116 | 0.5887 |
| specificity (down) | 0.4666 | 0.3063 | 0.4664 |
| F1 (up) | 0.5488 | 0.6005 | 0.5615 |
| MCC | 0.0346 | 0.0196 | 0.0554 |
| AUC | 0.5113 | 0.5203 | 0.5291 |
| Brier | 0.2500 | 0.2500 | 0.2496 |
| ECE (positive class) | 0.0146 | 0.0142 | 0.0150 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0130 | 0.0123 |
| TP / FP / TN / FN | 2827 / 2498 / 2185 / 2151 | 3864 / 3576 / 1579 / 1566 | 3373 / 2911 / 2544 / 2357 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.6793 | 0.7216 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0205 | 0.0296 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5303 | 0.5251 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2500 | 0.2498 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0138 | 0.0153 |
| Gaussian readout of the raw heads: calls up | 0.5433 | 0.6793 | 0.7216 |
| Gaussian readout of the raw heads: MCC | 0.0214 | 0.0205 | 0.0296 |
| Gaussian readout of the raw heads: AUC | 0.5188 | 0.5303 | 0.5251 |
| Gaussian readout of the raw heads: Brier | 0.2516 | 0.2514 | 0.2547 |
| Gaussian readout of the raw heads: ECE | 0.0368 | 0.0466 | 0.0575 |


**No usable direction signal on h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 99.89 | 121.41 | 139.56 |
| RMSE ($), raw heads | 100.78 | 123.24 | 143.70 |
| RMSE ($), zero prediction | 99.89 | 121.41 | 139.61 |
| MAE ($), served | 69.09 | 84.32 | 97.53 |
| MAE ($), raw heads | 69.91 | 85.74 | 100.69 |
| MAE ($), zero prediction | 69.09 | 84.32 | 97.56 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0000 | 0.0007 |
| skill vs zero, raw heads | -0.0179 | -0.0305 | -0.0594 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0000 | 0.0003 |
| EV, raw heads | -0.0187 | -0.0303 | -0.0532 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0256 | 0.0001 | 0.0178 |
| corr, Spearman, raw heads | 0.0131 | 0.0228 | 0.0273 |
| mean predicted ($), served | 0.00 | 0.06 | 0.79 |
| mean predicted ($), raw heads | 2.80 | 8.81 | 17.97 |
| mean realised ($) | 2.81 | 4.21 | 5.58 |
| share predicted up, raw heads | 0.5695 | 0.6910 | 0.7164 |
| share realised up | 0.5072 | 0.5078 | 0.5115 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0066 | 0.0441 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.65 | 62.12 | 71.76 |
| CRPSS vs constant variance | 0.0218 | 0.0314 | 0.0292 |
| NLL | 5.9716 | 6.1524 | 6.2875 |
| PIT KS | 0.0780 | 0.0667 | 0.0715 |
| var / err^2 Spearman | 0.2969 | 0.3186 | 0.3329 |
| coverage of the 90% interval | 0.9106 | 0.9110 | 0.9133 |
| width of the 90% interval ($) | 312.56 | 389.68 | 453.58 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0094 | [-0.0434, 0.0296] | NOISE |
| h1 | 0.0234 | [-0.0100, 0.0577] | NOISE |
| h2 | 0.0082 | [-0.0205, 0.0385] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.007 / h2 0.044) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6714 | n/a (beta = 0: served delta is 0) | 0.5939 |
| abs(d h1) <= abs(d h2) | 0.7123 | 0.9652 | 0.5769 |
| full chain h0 <= h1 <= h2 | 0.4571 | n/a (beta = 0: served delta is 0) | 0.3065 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6246 | 0.6712 | 0.6539 | 0.3279 |
| expected if the two signs were independent | 0.5066 | 0.5841 | 0.5361 | 0.2091 |

- P(up) unanimity (all three horizons call the same side): 0.4931

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0346 vs 0.0700 (-0.0354): does not beat, noise (boot z -1.58) | 0.0196 vs 0.0515 (-0.0319): does not beat, noise (boot z -1.53) | 0.0554 vs 0.0546 (+0.0009): beats, noise (boot z +0.03) |
| logreg_lags | direction/auc | 0.5113 vs 0.5389 (-0.0276): does not beat, significantly worse (boot z -2.12) | 0.5203 vs 0.5280 (-0.0077): does not beat, noise (boot z -0.63) | 0.5291 vs 0.5276 (+0.0015): beats, noise (boot z +0.09) |
| logreg_lags | direction/brier | 0.2500 vs 0.2489 (-0.0012): does not beat, noise (DM z -1.51) | 0.2500 vs 0.2497 (-0.0003): does not beat, noise (DM z -0.26) | 0.2496 vs 0.2497 (+0.0000): beats, noise (DM z +0.05) |
| logreg_lags | direction/ece_pos | 0.0146 vs 0.0138 (-0.0008): does not beat, noise (boot z -0.10) | 0.0142 vs 0.0075 (-0.0066): does not beat, noise (boot z -0.76) | 0.0150 vs 0.0078 (-0.0073): does not beat, noise (boot z -0.81) |
| logreg_lags | direction/acc | 0.5188 vs 0.5375 (-0.0187): does not beat, noise (DM z -1.68) | 0.5142 vs 0.5282 (-0.0140): does not beat, noise (DM z -1.48) | 0.5290 vs 0.5294 (-0.0004): does not beat, noise (DM z -0.03) |
| logreg_lags | direction/bal_acc | 0.5172 vs 0.5342 (-0.0169): does not beat, noise (boot z -1.54) | 0.5090 vs 0.5249 (-0.0160): does not beat, noise (boot z -1.60) | 0.5275 vs 0.5266 (+0.0009): beats, noise (boot z +0.08) |
| class_prior | direction/mcc | 0.0346 vs 0.0000 (+0.0346): beats, noise (boot z +1.61) | 0.0196 vs 0.0000 (+0.0196): beats, noise (boot z +0.86) | 0.0554 vs 0.0000 (+0.0554): beats (boot z +2.53) |
| class_prior | direction/auc | 0.5113 vs 0.5000 (+0.0113): beats, noise (boot z +0.84) | 0.5203 vs 0.5000 (+0.0203): beats, noise (boot z +1.41) | 0.5291 vs 0.5000 (+0.0291): beats (boot z +2.02) |
| class_prior | direction/brier | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.76) | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.53) | 0.2496 vs 0.2499 (+0.0002): beats, noise (DM z +0.41) |
| class_prior | direction/ece_pos | 0.0146 vs 0.0072 (-0.0074): does not beat, noise (boot z -0.93) | 0.0142 vs 0.0033 (-0.0108): does not beat, noise (boot z -1.13) | 0.0150 vs 0.0033 (-0.0117): does not beat, noise (boot z -1.27) |
| class_prior | direction/acc | 0.5188 vs 0.5153 (+0.0035): beats, noise (DM z +0.22) | 0.5142 vs 0.5130 (+0.0012): beats, noise (DM z +0.09) | 0.5290 vs 0.5123 (+0.0167): beats, noise (DM z +0.86) |
| class_prior | direction/bal_acc | 0.5172 vs 0.5000 (+0.0172): beats, noise (boot z +1.61) | 0.5090 vs 0.5000 (+0.0090): beats, noise (boot z +0.87) | 0.5275 vs 0.5000 (+0.0275): beats (boot z +2.53) |
| zero_delta | delta/rmse | 99.89 vs 99.89 (+0.00, +0.00%): does not beat | 121.41 vs 121.41 (+0.00, +0.00%): beats, noise (DM z +0.47) | 139.56 vs 139.61 (+0.05, +0.03%): beats, noise (DM z +0.84) |
| zero_delta | delta/mae | 69.09 vs 69.09 (+0.00, +0.00%): does not beat | 84.32 vs 84.32 (+0.00, +0.00%): beats, noise (DM z +0.64) | 97.53 vs 97.56 (+0.03, +0.03%): beats, noise (DM z +0.78) |
| mean_delta | delta/rmse | 99.89 vs 99.88 (-0.01, -0.01%): does not beat, noise (DM z -1.12) | 121.41 vs 121.39 (-0.02, -0.02%): does not beat, noise (DM z -1.09) | 139.56 vs 139.58 (+0.02, +0.01%): beats, noise (DM z +0.36) |
| mean_delta | delta/mae | 69.09 vs 69.09 (-0.00, -0.01%): does not beat, noise (DM z -0.60) | 84.32 vs 84.31 (-0.01, -0.01%): does not beat, noise (DM z -0.36) | 97.53 vs 97.55 (+0.01, +0.01%): beats, noise (DM z +0.41) |
| const_var | variance/crps | 51.65 vs 52.80 (+1.15, +2.18%): beats (DM z +6.99) | 62.12 vs 64.13 (+2.01, +3.14%): beats (DM z +8.70) | 71.76 vs 73.92 (+2.16, +2.92%): beats (DM z +6.55) |
| const_var | variance/nll | 5.9716 vs 6.0313 (+0.0596): beats (DM z +3.35) | 6.1524 vs 6.2260 (+0.0737): beats (DM z +3.01) | 6.2875 vs 6.3652 (+0.0777): beats (DM z +2.55) |
| const_var | variance/pit_ks | 0.0780 vs 0.0900 (+0.0120): beats (boot z +2.89) | 0.0667 vs 0.0892 (+0.0225): beats (boot z +3.73) | 0.0715 vs 0.0876 (+0.0161): beats (boot z +2.59) |
| const_var | variance/corr_var_err2_spearman | 0.2969 vs 0.0000 (+0.2969): beats (boot z +11.90) | 0.3186 vs 0.0000 (+0.3186): beats (boot z +11.54) | 0.3329 vs 0.0000 (+0.3329): beats (boot z +11.77) |

## Backtest (costs included)

- n_trades: 521
- total_return: 0.0040
- sharpe_net: 0.6659
- sharpe_gross: 0.6659
- sortino: 0.9235
- max_drawdown: 0.0458
- hit_rate: 0.5221
- hit_rate_gross: 0.5221
- profit_factor: 1.0114
- avg_hold_bars: 10.7332
- exposure: 0.3765
- turnover: 1017.1906
- fees_paid: 0.0000
- traded_notional: 10171858.7718
- breakeven_cost_bps: 0.0794
- gross_edge_per_trade_bps: 0.0957
- costs_paid: 0.0000
- gross_pnl: 40.3793
- net_pnl: 40.3793

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 35.0897, indicator 54.1409 (clip 20).
Clipped steps over the run: main 3.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 35.0897 / 10.2977 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3036.0000 / 3357.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.1917 / 22.2417 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3004.0000 / 3407.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.7915 / 5.5986 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3065.0000 / 3395.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.2278 / 31.2671 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3570.0000 / 4067.0000 / 4315.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.7001 / 17.5657 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3059.0000 / 3392.0000 / 3620.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.2937 / 14.6359 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2984.0000 / 3353.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 18.3641 / 23.7621 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3141.0000 / 3535.0000 / 3747.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 18.7729 / 34.9569 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3042.0000 / 3356.0000 / 3590.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 24.3889 / 54.1409 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3026.0000 / 3308.0000 / 3559.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.276 (corr skip/tower=-0.936), h1=0.803 (corr skip/tower=0.025), h2=0.218 (corr skip/tower=-0.727).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-01T20:30:00 .. 2026-07-12T04:00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8506, long_above 0.5137, short_below 0.4894, median 0.5015. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.40% | +0.67 | +4.58% | 521 |
| buy and hold | +7.06% | +6.46 | +4.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.91% .. +3.23%) | -0.87% | -1.25 | | |

The random null enters at the strategy's rate (0.0563 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 64% of its seeds on net return, 64% on net Sharpe and 64% on gross return.
