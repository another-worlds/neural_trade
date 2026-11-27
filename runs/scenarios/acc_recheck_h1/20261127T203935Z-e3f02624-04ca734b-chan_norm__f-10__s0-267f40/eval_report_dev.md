# Evaluation report - dev split - run `20261127T203935Z-e3f02624-04ca734b-chan_norm__f-10__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.6918 | 0.6768 | 0.8832 |
| accuracy | 0.5047 | 0.5338 | 0.5098 |
| balanced accuracy | 0.5012 | 0.5297 | 0.5002 |
| precision (up) | 0.5100 | 0.5336 | 0.5127 |
| recall / sensitivity (up) | 0.6929 | 0.7059 | 0.8834 |
| specificity (down) | 0.3094 | 0.3536 | 0.1170 |
| F1 (up) | 0.5876 | 0.6078 | 0.6488 |
| MCC | 0.0025 | 0.0635 | 0.0006 |
| AUC | 0.4982 | 0.5406 | 0.5202 |
| Brier | 0.2500 | 0.2486 | 0.2497 |
| ECE (positive class) | 0.0088 | 0.0095 | 0.0037 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 3055 / 2935 / 1315 / 1354 | 3506 / 3064 / 1676 / 1461 | 4660 / 4430 / 587 / 615 |
| Gaussian readout: calls up | 0.7635 | n/a (beta = 0: readout is the constant 0.5) | 0.7868 |
| Gaussian readout: MCC | 0.0249 | n/a (beta = 0: readout is the constant 0.5) | 0.0282 |
| Gaussian readout: AUC | 0.5294 | n/a (beta = 0: readout is the constant 0.5) | 0.5417 |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | 0.0152 | n/a (beta = 0: readout is the constant 0.5) | 0.0187 |
| Gaussian readout of the raw heads: calls up | 0.7635 | 0.7509 | 0.7868 |
| Gaussian readout of the raw heads: MCC | 0.0249 | 0.0354 | 0.0282 |
| Gaussian readout of the raw heads: AUC | 0.5294 | 0.5258 | 0.5417 |
| Gaussian readout of the raw heads: Brier | 0.2548 | 0.2542 | 0.2581 |
| Gaussian readout of the raw heads: ECE | 0.0674 | 0.0581 | 0.0915 |

beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.30 | 154.43 | 178.57 |
| RMSE ($), raw heads | 127.19 | 155.80 | 182.10 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.32 | 101.69 | 118.17 |
| MAE ($), raw heads | 84.95 | 103.92 | 123.57 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0000 | n/a (beta = 0: served delta is 0) | 0.0000 |
| skill vs zero, raw heads | -0.0304 | -0.0179 | -0.0398 |
| EV, served | 0.0000 | n/a (beta = 0: served delta is 0) | 0.0000 |
| EV, raw heads | -0.0199 | -0.0155 | -0.0277 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0396 | 0.0484 | 0.0505 |
| corr, Spearman, raw heads | 0.0434 | 0.0348 | 0.0596 |
| mean predicted ($), served | 0.03 | 0.00 | 0.02 |
| mean predicted ($), raw heads | 16.10 | 13.21 | 26.41 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.7835 | 0.7449 | 0.8025 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0021 | 0.0000 | 0.0008 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.13 | 75.97 | 88.54 |
| CRPSS vs constant variance | 0.1353 | 0.1495 | 0.1435 |
| NLL | 6.1808 | 6.3249 | 6.4947 |
| PIT KS | 0.1045 | 0.0757 | 0.0767 |
| var / err^2 Spearman | 0.2550 | 0.3102 | 0.2913 |
| coverage of the 90% interval | 0.8913 | 0.8849 | 0.8774 |
| width of the 90% interval ($) | 345.87 | 419.80 | 477.69 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0058 | [-0.0437, 0.0339] | NOISE |
| h1 | 0.0460 | [0.0074, 0.0857] | WORKS |
| h2 | 0.0342 | [-0.0039, 0.0724] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.002 / h1 0.000 / h2 0.001) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4798 | n/a (beta = 0: served delta is 0) | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.7786 | n/a (beta = 0: served delta is 0) | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.3066 | n/a (beta = 0: served delta is 0) | 0.3277 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7113 | 0.6485 | 0.8385 | 0.4398 |
| expected if the two signs were independent | 0.6023 | 0.5902 | 0.7350 | 0.3270 |

- P(up) unanimity (all three horizons call the same side): 0.4969

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0025 vs 0.0008 (+0.0017): beats, noise (boot z +0.05) | 0.0635 vs 0.0176 (+0.0459): beats, noise (boot z +1.48) | 0.0006 vs 0.0411 (-0.0405): does not beat, noise (boot z -1.20) |
| logreg_lags | direction/auc | 0.4982 vs 0.5127 (-0.0146): does not beat, noise (boot z -0.64) | 0.5406 vs 0.5147 (+0.0259): beats, noise (boot z +1.46) | 0.5202 vs 0.5271 (-0.0069): does not beat, noise (boot z -0.31) |
| logreg_lags | direction/brier | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.40) | 0.2486 vs 0.2498 (+0.0012): beats, noise (DM z +1.40) | 0.2497 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.32) |
| logreg_lags | direction/ece_pos | 0.0088 vs 0.0173 (+0.0085): beats, noise (boot z +1.10) | 0.0095 vs 0.0174 (+0.0078): beats, noise (boot z +0.72) | 0.0037 vs 0.0170 (+0.0133): beats, noise (boot z +1.26) |
| logreg_lags | direction/acc | 0.5047 vs 0.4986 (+0.0061): beats, noise (DM z +0.34) | 0.5338 vs 0.5060 (+0.0278): beats, noise (DM z +1.63) | 0.5098 vs 0.5179 (-0.0081): does not beat, noise (DM z -0.36) |
| logreg_lags | direction/bal_acc | 0.5012 vs 0.5004 (+0.0008): beats, noise (boot z +0.05) | 0.5297 vs 0.5086 (+0.0211): beats, noise (boot z +1.42) | 0.5002 vs 0.5202 (-0.0200): does not beat, noise (boot z -1.40) |
| class_prior | direction/mcc | 0.0025 vs 0.0000 (+0.0025): beats, noise (boot z +0.12) | 0.0635 vs 0.0000 (+0.0635): beats (boot z +2.54) | 0.0006 vs 0.0000 (+0.0006): beats, noise (boot z +0.03) |
| class_prior | direction/auc | 0.4982 vs 0.5000 (-0.0018): does not beat, noise (boot z -0.13) | 0.5406 vs 0.5000 (+0.0406): beats (boot z +2.62) | 0.5202 vs 0.5000 (+0.0202): beats, noise (boot z +1.37) |
| class_prior | direction/brier | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.68) | 0.2486 vs 0.2501 (+0.0015): beats, noise (DM z +1.68) | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +0.84) |
| class_prior | direction/ece_pos | 0.0088 vs 0.0131 (+0.0042): beats, noise (boot z +0.76) | 0.0095 vs 0.0150 (+0.0054): beats, noise (boot z +0.48) | 0.0037 vs 0.0157 (+0.0120): beats, noise (boot z +1.08) |
| class_prior | direction/acc | 0.5047 vs 0.4908 (+0.0139): beats, noise (DM z +0.62) | 0.5338 vs 0.4883 (+0.0455): beats, noise (DM z +1.79) | 0.5098 vs 0.4875 (+0.0223): beats, noise (DM z +0.69) |
| class_prior | direction/bal_acc | 0.5012 vs 0.5000 (+0.0012): beats, noise (boot z +0.12) | 0.5297 vs 0.5000 (+0.0297): beats (boot z +2.54) | 0.5002 vs 0.5000 (+0.0002): beats, noise (boot z +0.03) |
| zero_delta | delta/rmse | 125.30 vs 125.30 (+0.00, +0.00%): beats (DM z +1.99) | 154.43 vs 154.43 (+0.00, +0.00%): does not beat | 178.57 vs 178.57 (+0.00, +0.00%): beats, noise (DM z +1.79) |
| zero_delta | delta/mae | 82.32 vs 82.32 (+0.00, +0.00%): beats (DM z +2.58) | 101.69 vs 101.69 (+0.00, +0.00%): does not beat | 118.17 vs 118.17 (+0.00, +0.00%): beats, noise (DM z +1.55) |
| mean_delta | delta/rmse | 125.30 vs 125.37 (+0.07, +0.06%): beats, noise (DM z +1.36) | 154.43 vs 154.55 (+0.12, +0.08%): beats, noise (DM z +1.36) | 178.57 vs 178.76 (+0.19, +0.11%): beats, noise (DM z +1.39) |
| mean_delta | delta/mae | 82.32 vs 82.39 (+0.07, +0.09%): beats, noise (DM z +1.66) | 101.69 vs 101.77 (+0.08, +0.08%): beats, noise (DM z +1.07) | 118.17 vs 118.30 (+0.13, +0.11%): beats, noise (DM z +1.12) |
| const_var | variance/crps | 63.13 vs 73.01 (+9.88, +13.53%): beats (DM z +32.27) | 75.97 vs 89.33 (+13.35, +14.95%): beats (DM z +22.71) | 88.54 vs 103.37 (+14.83, +14.35%): beats (DM z +19.10) |
| const_var | variance/nll | 6.1808 vs 6.4391 (+0.2583): beats (DM z +15.01) | 6.3249 vs 6.6337 (+0.3089): beats (DM z +11.02) | 6.4947 vs 6.7746 (+0.2799): beats (DM z +8.88) |
| const_var | variance/pit_ks | 0.1045 vs 0.1872 (+0.0827): beats (boot z +19.48) | 0.0757 vs 0.1888 (+0.1131): beats (boot z +20.14) | 0.0767 vs 0.1889 (+0.1122): beats (boot z +20.62) |
| const_var | variance/corr_var_err2_spearman | 0.2550 vs 0.0000 (+0.2550): beats (boot z +9.56) | 0.3102 vs 0.0000 (+0.3102): beats (boot z +10.87) | 0.2913 vs 0.0000 (+0.2913): beats (boot z +10.07) |

## Backtest (costs included)

- n_trades: 569
- total_return: 0.0148
- sharpe_net: 2.6756
- sharpe_gross: 2.6756
- sortino: 3.7759
- max_drawdown: 0.0277
- hit_rate: 0.5431
- hit_rate_gross: 0.5431
- profit_factor: 1.0569
- avg_hold_bars: 11.2759
- exposure: 0.4320
- turnover: 1136.2323
- fees_paid: 0.0000
- traded_notional: 11362303.4497
- breakeven_cost_bps: 0.2613
- gross_edge_per_trade_bps: 0.2687
- costs_paid: 0.0000
- gross_pnl: 148.4733
- net_pnl: 148.4733

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 56.7549, indicator 117.6372 (clip 20).
Clipped steps over the run: main 7.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 34.8704 / 3.7959 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.4537 / 3.2066 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.1622 / 3.6564 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.0130 / 4.6026 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 24.9818 / 54.4535 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3556.0000 / 3857.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.2250 / 13.5976 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3642.0000 / 3841.0000 / 4029.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 35.2984 / 117.6372 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3744.0000 / 4002.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 16.2177 / 22.5071 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3617.0000 / 3836.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 56.7549 / 91.1015 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3601.0000 / 3922.0000 / 4037.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.384 (corr skip/tower=-0.904), h1=0.597 (corr skip/tower=-0.133), h2=0.547 (corr skip/tower=-0.775).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3522, long_above 0.5166, short_below 0.4936, median 0.5055. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.48% | +2.68 | +2.77% | 569 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.37% .. +6.11%) | -0.10% | -0.20 | | |

The random null enters at the strategy's rate (0.0675 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 66% of its seeds on net return, 67% on net Sharpe and 66% on gross return.
