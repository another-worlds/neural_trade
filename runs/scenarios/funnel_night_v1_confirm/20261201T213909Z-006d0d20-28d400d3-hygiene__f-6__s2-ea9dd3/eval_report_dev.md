# Evaluation report - dev split - run `20261201T213909Z-006d0d20-28d400d3-hygiene__f-6__s2-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8416 | 9439 | 10135 |
| n_eff of the scored moves (n scored // bars ahead) | 841 | 629 | 506 |
| true up-rate | 0.4958 | 0.4925 | 0.4926 |
| calls up (predicted up-rate) | 0.5739 | 0.5723 | 0.5569 |
| accuracy | 0.5239 | 0.5155 | 0.5308 |
| balanced accuracy | 0.5245 | 0.5166 | 0.5317 |
| precision (up) | 0.5172 | 0.5070 | 0.5211 |
| recall / sensitivity (up) | 0.5986 | 0.5892 | 0.5890 |
| specificity (down) | 0.4504 | 0.4441 | 0.4743 |
| F1 (up) | 0.5549 | 0.5450 | 0.5530 |
| MCC | 0.0495 | 0.0336 | 0.0638 |
| AUC | 0.5331 | 0.5266 | 0.5374 |
| Brier | 0.2492 | 0.2495 | 0.2493 |
| ECE (positive class) | 0.0096 | 0.0108 | 0.0190 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0042 | 0.0075 | 0.0074 |
| TP / FP / TN / FN | 2498 / 2332 / 1911 / 1675 | 2739 / 2663 / 2127 / 1910 | 2941 / 2703 / 2439 / 2052 |
| Gaussian readout: calls up | 0.8429 | n/a (beta = 0: readout is the constant 0.5) | 0.8959 |
| Gaussian readout: MCC | 0.0245 | n/a (beta = 0: readout is the constant 0.5) | 0.0037 |
| Gaussian readout: AUC | 0.5239 | n/a (beta = 0: readout is the constant 0.5) | 0.5215 |
| Gaussian readout: Brier | 0.2499 | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | 0.0114 | n/a (beta = 0: readout is the constant 0.5) | 0.0166 |
| Gaussian readout of the raw heads: calls up | 0.8429 | 0.8816 | 0.8959 |
| Gaussian readout of the raw heads: MCC | 0.0245 | -0.0153 | 0.0037 |
| Gaussian readout of the raw heads: AUC | 0.5239 | 0.5059 | 0.5215 |
| Gaussian readout of the raw heads: Brier | 0.2512 | 0.2576 | 0.2555 |
| Gaussian readout of the raw heads: ECE | 0.0367 | 0.0824 | 0.0727 |

beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 102.23 | 124.13 | 141.53 |
| RMSE ($), raw heads | 102.53 | 125.40 | 142.67 |
| RMSE ($), zero prediction | 102.23 | 124.13 | 141.53 |
| MAE ($), served | 67.03 | 82.29 | 95.10 |
| MAE ($), raw heads | 67.42 | 83.64 | 96.27 |
| MAE ($), zero prediction | 67.02 | 82.29 | 95.11 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0001 | n/a (beta = 0: served delta is 0) | -0.0001 |
| skill vs zero, raw heads | -0.0059 | -0.0206 | -0.0162 |
| EV, served | 0.0009 | n/a (beta = 0: served delta is 0) | 0.0011 |
| EV, raw heads | 0.0003 | -0.0047 | 0.0011 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0360 | 0.0201 | 0.0487 |
| corr, Spearman, raw heads | 0.0280 | 0.0162 | 0.0340 |
| mean predicted ($), served | 1.37 | 0.00 | 2.17 |
| mean predicted ($), raw heads | 6.16 | 12.71 | 14.77 |
| mean realised ($) | -2.19 | -3.30 | -4.34 |
| share predicted up, raw heads | 0.8489 | 0.8836 | 0.9016 |
| share realised up | 0.4918 | 0.4926 | 0.4983 |
| shrink beta (served = beta x raw, fit on cal) | 0.2224 | 0.0000 | 0.1471 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 50.50 | 61.33 | 70.84 |
| CRPSS vs constant variance | 0.0940 | 0.0991 | 0.0940 |
| NLL | 5.9237 | 6.1167 | 6.2646 |
| PIT KS | 0.0861 | 0.0585 | 0.0700 |
| var / err^2 Spearman | 0.2958 | 0.2830 | 0.2661 |
| coverage of the 90% interval | 0.8968 | 0.8921 | 0.8890 |
| width of the 90% interval ($) | 302.66 | 367.90 | 418.50 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0098 | [-0.0362, 0.0526] | NOISE |
| h1 | 0.0189 | [-0.0261, 0.0656] | NOISE |
| h2 | 0.0166 | [-0.0291, 0.0653] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.222 / h1 0.000 / h2 0.147) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8140 | n/a (beta = 0: served delta is 0) | 0.6010 |
| abs(d h1) <= abs(d h2) | 0.5792 | n/a (beta = 0: served delta is 0) | 0.5814 |
| full chain h0 <= h1 <= h2 | 0.4271 | n/a (beta = 0: served delta is 0) | 0.3140 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5635 | 0.6053 | 0.5699 | 0.4150 |
| expected if the two signs were independent | 0.5487 | 0.5448 | 0.5304 | 0.3814 |

- P(up) unanimity (all three horizons call the same side): 0.8686

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0495 vs 0.0487 (+0.0008): beats, noise (boot z +0.07) | 0.0336 vs 0.0355 (-0.0020): does not beat, noise (boot z -0.12) | 0.0638 vs 0.0510 (+0.0127): beats, noise (boot z +0.88) |
| logreg_lags | direction/auc | 0.5331 vs 0.5319 (+0.0012): beats, noise (boot z +0.74) | 0.5266 vs 0.5258 (+0.0008): beats, noise (boot z +0.29) | 0.5374 vs 0.5346 (+0.0028): beats, noise (boot z +1.13) |
| logreg_lags | direction/brier | 0.2492 vs 0.2491 (-0.0001): does not beat, noise (DM z -0.28) | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.02) | 0.2493 vs 0.2492 (-0.0001): does not beat, noise (DM z -0.21) |
| logreg_lags | direction/ece_pos | 0.0096 vs 0.0054 (-0.0042): does not beat, noise (boot z -0.81) | 0.0108 vs 0.0077 (-0.0031): does not beat, noise (boot z -0.52) | 0.0190 vs 0.0084 (-0.0106): does not beat, noise (boot z -1.22) |
| logreg_lags | direction/acc | 0.5239 vs 0.5245 (-0.0006): does not beat, noise (DM z -0.10) | 0.5155 vs 0.5186 (-0.0031): does not beat, noise (DM z -0.35) | 0.5308 vs 0.5262 (+0.0046): beats, noise (DM z +0.57) |
| logreg_lags | direction/bal_acc | 0.5245 vs 0.5243 (+0.0002): beats, noise (boot z +0.03) | 0.5166 vs 0.5176 (-0.0010): does not beat, noise (boot z -0.13) | 0.5317 vs 0.5254 (+0.0063): beats, noise (boot z +0.88) |
| class_prior | direction/mcc | 0.0495 vs 0.0000 (+0.0495): beats, noise (boot z +1.96) | 0.0336 vs 0.0000 (+0.0336): beats, noise (boot z +1.28) | 0.0638 vs 0.0000 (+0.0638): beats (boot z +2.27) |
| class_prior | direction/auc | 0.5331 vs 0.5000 (+0.0331): beats (boot z +2.21) | 0.5266 vs 0.5000 (+0.0266): beats, noise (boot z +1.63) | 0.5374 vs 0.5000 (+0.0374): beats (boot z +2.10) |
| class_prior | direction/brier | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.43) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.82) | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +1.31) |
| class_prior | direction/ece_pos | 0.0096 vs 0.0014 (-0.0082): does not beat, noise (boot z -1.19) | 0.0108 vs 0.0054 (-0.0053): does not beat, noise (boot z -0.89) | 0.0190 vs 0.0085 (-0.0105): does not beat, noise (boot z -1.03) |
| class_prior | direction/acc | 0.5239 vs 0.5042 (+0.0197): beats, noise (DM z +0.95) | 0.5155 vs 0.5075 (+0.0081): beats, noise (DM z +0.35) | 0.5308 vs 0.4926 (+0.0382): beats, noise (DM z +1.81) |
| class_prior | direction/bal_acc | 0.5245 vs 0.5000 (+0.0245): beats, noise (boot z +1.96) | 0.5166 vs 0.5000 (+0.0166): beats, noise (boot z +1.29) | 0.5317 vs 0.5000 (+0.0317): beats (boot z +2.27) |
| zero_delta | delta/rmse | 102.23 vs 102.23 (+0.01, +0.01%): beats, noise (DM z +0.10) | 124.13 vs 124.13 (+0.00, +0.00%): does not beat | 141.53 vs 141.53 (-0.01, -0.01%): does not beat, noise (DM z -0.09) |
| zero_delta | delta/mae | 67.03 vs 67.02 (-0.01, -0.02%): does not beat, noise (DM z -0.34) | 82.29 vs 82.29 (+0.00, +0.00%): does not beat | 95.10 vs 95.11 (+0.01, +0.01%): beats, noise (DM z +0.16) |
| mean_delta | delta/rmse | 102.23 vs 102.24 (+0.01, +0.01%): beats, noise (DM z +0.28) | 124.13 vs 124.15 (+0.02, +0.01%): beats, noise (DM z +1.02) | 141.53 vs 141.55 (+0.02, +0.01%): beats, noise (DM z +0.22) |
| mean_delta | delta/mae | 67.03 vs 67.03 (-0.01, -0.01%): does not beat, noise (DM z -0.17) | 82.29 vs 82.30 (+0.01, +0.01%): beats, noise (DM z +0.72) | 95.10 vs 95.12 (+0.02, +0.02%): beats, noise (DM z +0.33) |
| const_var | variance/crps | 50.50 vs 55.74 (+5.24, +9.40%): beats (DM z +25.08) | 61.33 vs 68.08 (+6.74, +9.91%): beats (DM z +18.17) | 70.84 vs 78.19 (+7.35, +9.40%): beats (DM z +15.18) |
| const_var | variance/nll | 5.9237 vs 6.1318 (+0.2082): beats (DM z +13.58) | 6.1167 vs 6.3275 (+0.2108): beats (DM z +8.25) | 6.2646 vs 6.4611 (+0.1965): beats (DM z +7.10) |
| const_var | variance/pit_ks | 0.0861 vs 0.1567 (+0.0706): beats (boot z +16.33) | 0.0585 vs 0.1561 (+0.0976): beats (boot z +17.95) | 0.0700 vs 0.1556 (+0.0856): beats (boot z +14.23) |
| const_var | variance/corr_var_err2_spearman | 0.2958 vs 0.0000 (+0.2958): beats (boot z +11.58) | 0.2830 vs 0.0000 (+0.2830): beats (boot z +10.01) | 0.2661 vs 0.0000 (+0.2661): beats (boot z +8.80) |

## Backtest (costs included)

- n_trades: 296
- total_return: 0.0516
- sharpe_net: 8.1717
- sharpe_gross: 8.1717
- sortino: 11.5941
- max_drawdown: 0.0183
- hit_rate: 0.5743
- hit_rate_gross: 0.5743
- profit_factor: 1.2318
- avg_hold_bars: 13.0811
- exposure: 0.2608
- turnover: 608.1760
- fees_paid: 0.0000
- traded_notional: 6081840.0050
- breakeven_cost_bps: 1.6952
- gross_edge_per_trade_bps: 1.7225
- costs_paid: 0.0000
- gross_pnl: 515.5032
- net_pnl: 515.5032

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 204.3648, indicator 417.4552 (clip 20).
Clipped steps over the run: main 9.0000, indicator 13.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 36.7632 / 11.5687 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3586.0000 / 3847.0000 / 4033.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.6953 / 3.5114 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3576.0000 / 3840.0000 / 4020.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.9604 / 6.8501 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3548.0000 / 3823.0000 / 4004.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 84.0555 / 121.9577 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 4281.0000 / 4609.0000 / 4859.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.9974 / 17.0434 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3606.0000 / 3842.0000 / 4032.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.6319 / 75.4985 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3581.0000 / 3850.0000 / 4042.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 27.8480 / 40.7606 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3685.0000 / 3969.0000 / 4166.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 204.3648 / 417.4552 | 5.0000 / 5.0000 | 11.6% / 11.6% | 0.0000 | 3560.0000 / 3833.0000 / 3980.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.008 (corr skip/tower=-0.205), h1=0.978 (corr skip/tower=0.048), h2=0.990 (corr skip/tower=-0.001).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-21T14:26:00 .. 2026-05-31T21:56:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4147, long_above 0.5204, short_below 0.4804, median 0.5011. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.16% | +8.17 | +1.83% | 296 |
| buy and hold | -3.96% | -4.43 | +7.03% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.26% .. +3.65%) | -0.26% | -0.54 | | |

The random null enters at the strategy's rate (0.0270 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 94% on net Sharpe and 98% on gross return.
