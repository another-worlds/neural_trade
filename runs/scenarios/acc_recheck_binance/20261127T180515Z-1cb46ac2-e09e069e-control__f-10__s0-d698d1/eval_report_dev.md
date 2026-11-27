# Evaluation report - dev split - run `20261127T180515Z-1cb46ac2-e09e069e-control__f-10__s0-d698d1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.2363 | 0.4789 | 0.4321 |
| accuracy | 0.4964 | 0.5208 | 0.5072 |
| balanced accuracy | 0.5012 | 0.5213 | 0.5089 |
| precision (up) | 0.5117 | 0.5339 | 0.5228 |
| recall / sensitivity (up) | 0.2375 | 0.4997 | 0.4408 |
| specificity (down) | 0.7649 | 0.5428 | 0.5770 |
| F1 (up) | 0.3244 | 0.5162 | 0.4783 |
| MCC | 0.0028 | 0.0426 | 0.0180 |
| AUC | 0.4903 | 0.5346 | 0.5034 |
| Brier | 0.2500 | 0.2494 | 0.2500 |
| ECE (positive class) | 0.0093 | 0.0126 | 0.0126 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 1047 / 999 / 3251 / 3362 | 2482 / 2167 / 2573 / 2485 | 2325 / 2122 / 2895 / 2950 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7075 | 0.5145 | 0.7396 |
| Gaussian readout of the raw heads: MCC | 0.0187 | 0.0196 | 0.0113 |
| Gaussian readout of the raw heads: AUC | 0.5167 | 0.5130 | 0.5118 |
| Gaussian readout of the raw heads: Brier | 0.2516 | 0.2537 | 0.2580 |
| Gaussian readout of the raw heads: ECE | 0.0307 | 0.0486 | 0.0708 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.30 | 154.43 | 178.57 |
| RMSE ($), raw heads | 126.14 | 155.48 | 180.41 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.32 | 101.69 | 118.17 |
| MAE ($), raw heads | 83.34 | 103.32 | 121.59 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0134 | -0.0138 | -0.0207 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0123 | -0.0138 | -0.0185 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0049 | 0.0226 | 0.0292 |
| corr, Spearman, raw heads | 0.0183 | 0.0195 | 0.0244 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 8.06 | -0.06 | 16.15 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.7423 | 0.5365 | 0.7587 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.86 | 76.25 | 89.02 |
| CRPSS vs constant variance | 0.1391 | 0.1464 | 0.1388 |
| NLL | 6.1621 | 6.3344 | 6.4946 |
| PIT KS | 0.1016 | 0.0737 | 0.0814 |
| var / err^2 Spearman | 0.3152 | 0.2947 | 0.2859 |
| coverage of the 90% interval | 0.8914 | 0.8849 | 0.8774 |
| width of the 90% interval ($) | 345.92 | 419.80 | 477.65 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0234 | [-0.0552, 0.0100] | NOISE |
| h1 | 0.0368 | [0.0069, 0.0669] | WORKS |
| h2 | -0.0155 | [-0.0478, 0.0183] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5808 | n/a (beta = 0: served delta is 0) | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.7447 | n/a (beta = 0: served delta is 0) | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.3433 | n/a (beta = 0: served delta is 0) | 0.3277 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4093 | 0.5813 | 0.5693 | 0.2133 |
| expected if the two signs were independent | 0.3637 | 0.4989 | 0.4614 | 0.1380 |

- P(up) unanimity (all three horizons call the same side): 0.4715

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0028 vs 0.0008 (+0.0021): beats, noise (boot z +0.07) | 0.0426 vs 0.0176 (+0.0249): beats, noise (boot z +1.11) | 0.0180 vs 0.0411 (-0.0231): does not beat, noise (boot z -0.79) |
| logreg_lags | direction/auc | 0.4903 vs 0.5127 (-0.0225): does not beat, noise (boot z -1.16) | 0.5346 vs 0.5147 (+0.0199): beats, noise (boot z +1.52) | 0.5034 vs 0.5271 (-0.0237): does not beat, noise (boot z -1.21) |
| logreg_lags | direction/brier | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.40) | 0.2494 vs 0.2498 (+0.0004): beats, noise (DM z +1.07) | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -1.09) |
| logreg_lags | direction/ece_pos | 0.0093 vs 0.0173 (+0.0081): beats, noise (boot z +1.04) | 0.0126 vs 0.0174 (+0.0048): beats, noise (boot z +0.56) | 0.0126 vs 0.0170 (+0.0045): beats, noise (boot z +0.61) |
| logreg_lags | direction/acc | 0.4964 vs 0.4986 (-0.0022): does not beat, noise (DM z -0.16) | 0.5208 vs 0.5060 (+0.0147): beats, noise (DM z +1.35) | 0.5072 vs 0.5179 (-0.0107): does not beat, noise (DM z -0.77) |
| logreg_lags | direction/bal_acc | 0.5012 vs 0.5004 (+0.0008): beats, noise (boot z +0.06) | 0.5213 vs 0.5086 (+0.0127): beats, noise (boot z +1.14) | 0.5089 vs 0.5202 (-0.0113): does not beat, noise (boot z -0.78) |
| class_prior | direction/mcc | 0.0028 vs 0.0000 (+0.0028): beats, noise (boot z +0.13) | 0.0426 vs 0.0000 (+0.0426): beats, noise (boot z +1.88) | 0.0180 vs 0.0000 (+0.0180): beats, noise (boot z +0.80) |
| class_prior | direction/auc | 0.4903 vs 0.5000 (-0.0097): does not beat, noise (boot z -0.68) | 0.5346 vs 0.5000 (+0.0346): beats (boot z +2.46) | 0.5034 vs 0.5000 (+0.0034): beats, noise (boot z +0.23) |
| class_prior | direction/brier | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.76) | 0.2494 vs 0.2501 (+0.0007): beats (DM z +2.30) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.80) |
| class_prior | direction/ece_pos | 0.0093 vs 0.0131 (+0.0038): beats, noise (boot z +0.71) | 0.0126 vs 0.0150 (+0.0024): beats, noise (boot z +0.30) | 0.0126 vs 0.0157 (+0.0031): beats, noise (boot z +0.44) |
| class_prior | direction/acc | 0.4964 vs 0.4908 (+0.0055): beats, noise (DM z +0.51) | 0.5208 vs 0.4883 (+0.0325): beats, noise (DM z +1.68) | 0.5072 vs 0.4875 (+0.0197): beats, noise (DM z +1.05) |
| class_prior | direction/bal_acc | 0.5012 vs 0.5000 (+0.0012): beats, noise (boot z +0.13) | 0.5213 vs 0.5000 (+0.0213): beats, noise (boot z +1.88) | 0.5089 vs 0.5000 (+0.0089): beats, noise (boot z +0.80) |
| zero_delta | delta/rmse | 125.30 vs 125.30 (+0.00, +0.00%): does not beat | 154.43 vs 154.43 (+0.00, +0.00%): does not beat | 178.57 vs 178.57 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 82.32 vs 82.32 (+0.00, +0.00%): does not beat | 101.69 vs 101.69 (+0.00, +0.00%): does not beat | 118.17 vs 118.17 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 125.30 vs 125.37 (+0.07, +0.05%): beats, noise (DM z +1.33) | 154.43 vs 154.55 (+0.12, +0.08%): beats, noise (DM z +1.36) | 178.57 vs 178.76 (+0.19, +0.11%): beats, noise (DM z +1.38) |
| mean_delta | delta/mae | 82.32 vs 82.39 (+0.07, +0.08%): beats, noise (DM z +1.62) | 101.69 vs 101.77 (+0.08, +0.08%): beats, noise (DM z +1.07) | 118.17 vs 118.30 (+0.13, +0.11%): beats, noise (DM z +1.11) |
| const_var | variance/crps | 62.86 vs 73.01 (+10.16, +13.91%): beats (DM z +29.96) | 76.25 vs 89.33 (+13.08, +14.64%): beats (DM z +22.01) | 89.02 vs 103.37 (+14.35, +13.88%): beats (DM z +18.44) |
| const_var | variance/nll | 6.1621 vs 6.4391 (+0.2770): beats (DM z +17.07) | 6.3344 vs 6.6337 (+0.2993): beats (DM z +10.63) | 6.4946 vs 6.7746 (+0.2799): beats (DM z +9.46) |
| const_var | variance/pit_ks | 0.1016 vs 0.1872 (+0.0856): beats (boot z +17.27) | 0.0737 vs 0.1888 (+0.1150): beats (boot z +17.69) | 0.0814 vs 0.1889 (+0.1075): beats (boot z +16.46) |
| const_var | variance/corr_var_err2_spearman | 0.3152 vs 0.0000 (+0.3152): beats (boot z +12.82) | 0.2947 vs 0.0000 (+0.2947): beats (boot z +10.86) | 0.2859 vs 0.0000 (+0.2859): beats (boot z +10.11) |

## Backtest (costs included)

- n_trades: 543
- total_return: -0.0195
- sharpe_net: -3.1294
- sharpe_gross: -3.1294
- sortino: -4.2809
- max_drawdown: 0.0379
- hit_rate: 0.5727
- hit_rate_gross: 0.5727
- profit_factor: 0.9312
- avg_hold_bars: 9.6335
- exposure: 0.3522
- turnover: 1069.0357
- fees_paid: 0.0000
- traded_notional: 10690330.7856
- breakeven_cost_bps: -0.3644
- gross_edge_per_trade_bps: -0.3499
- costs_paid: 0.0000
- gross_pnl: -194.7729
- net_pnl: -194.7729

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 237.8510, indicator 362.4118 (clip 20).
Clipped steps over the run: main 36.0000, indicator 41.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 39.0587 / 86.7011 | 3.0000 / 2.0000 | 7.0% / 4.7% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 12.3531 / 5.9765 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.6905 / 15.7501 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 28.3484 / 57.6447 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.0166 / 47.8392 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3556.0000 / 3857.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.6758 / 86.4033 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3642.0000 / 3841.0000 / 4029.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.1537 / 26.9307 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3744.0000 / 4002.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 237.8510 / 362.4118 | 5.0000 / 7.0000 | 11.6% / 16.3% | 0.0000 | 3617.0000 / 3836.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 23.6069 / 72.4527 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 3601.0000 / 3922.0000 / 4037.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 33.1480 / 93.4943 | 11.0000 / 8.0000 | 25.6% / 18.6% | 0.0000 | 3583.0000 / 3851.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 62.3738 / 162.6664 | 12.0000 / 8.0000 | 27.9% / 18.6% | 0.0000 | 3640.0000 / 3928.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.468 (corr skip/tower=-0.940), h1=0.624 (corr skip/tower=-0.111), h2=0.667 (corr skip/tower=-0.704).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.384, long_above 0.5143, short_below 0.4825, median 0.4991. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.95% | -3.13 | +3.79% | 543 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.12% .. +5.53%) | +0.02% | +0.03 | | |

The random null enters at the strategy's rate (0.0564 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 31% of its seeds on net return, 32% on net Sharpe and 31% on gross return.
