# Evaluation report - dev split - run `20261201T181243Z-006d0d20-5baaf598-hygiene__f-7__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9950 | 10794 | 11303 |
| n_eff of the scored moves (n scored // bars ahead) | 995 | 719 | 565 |
| true up-rate | 0.5172 | 0.5207 | 0.5198 |
| calls up (predicted up-rate) | 0.4406 | 0.4076 | 0.3491 |
| accuracy | 0.5204 | 0.5270 | 0.5280 |
| balanced accuracy | 0.5225 | 0.5308 | 0.5340 |
| precision (up) | 0.5427 | 0.5584 | 0.5684 |
| recall / sensitivity (up) | 0.4623 | 0.4372 | 0.3818 |
| specificity (down) | 0.5826 | 0.6245 | 0.6863 |
| F1 (up) | 0.4993 | 0.4904 | 0.4568 |
| MCC | 0.0452 | 0.0627 | 0.0713 |
| AUC | 0.5311 | 0.5383 | 0.5417 |
| Brier | 0.2496 | 0.2497 | 0.2494 |
| ECE (positive class) | 0.0215 | 0.0285 | 0.0301 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0172 | 0.0207 | 0.0198 |
| TP / FP / TN / FN | 2379 / 2005 / 2799 / 2767 | 2457 / 1943 / 3231 / 3163 | 2243 / 1703 / 3725 / 3632 |
| Gaussian readout: calls up | 0.1649 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0053 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5072 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2501 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0193 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.1649 | 0.4422 | 0.2819 |
| Gaussian readout of the raw heads: MCC | -0.0053 | -0.0191 | 0.0264 |
| Gaussian readout of the raw heads: AUC | 0.5072 | 0.4899 | 0.5216 |
| Gaussian readout of the raw heads: Brier | 0.2553 | 0.2543 | 0.2564 |
| Gaussian readout of the raw heads: ECE | 0.0692 | 0.0555 | 0.0705 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 124.94 | 153.35 | 177.09 |
| RMSE ($), raw heads | 125.94 | 154.22 | 179.22 |
| RMSE ($), zero prediction | 124.94 | 153.35 | 177.09 |
| MAE ($), served | 85.94 | 105.70 | 122.06 |
| MAE ($), raw heads | 87.13 | 106.59 | 124.42 |
| MAE ($), zero prediction | 85.93 | 105.70 | 122.06 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0160 | -0.0114 | -0.0243 |
| EV, served | 0.0002 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0058 | -0.0108 | -0.0142 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0215 | 0.0063 | 0.0310 |
| corr, Spearman, raw heads | -0.0098 | -0.0156 | 0.0247 |
| mean predicted ($), served | -0.49 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -10.23 | -1.39 | -13.28 |
| mean realised ($) | 2.68 | 3.99 | 5.24 |
| share predicted up, raw heads | 0.1644 | 0.4443 | 0.2640 |
| share realised up | 0.5113 | 0.5193 | 0.5196 |
| shrink beta (served = beta x raw, fit on cal) | 0.0475 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.22 | 77.69 | 89.97 |
| CRPSS vs constant variance | 0.1526 | 0.1498 | 0.1460 |
| NLL | 6.1677 | 6.3956 | 6.5436 |
| PIT KS | 0.0522 | 0.0427 | 0.0524 |
| var / err^2 Spearman | 0.3140 | 0.3006 | 0.3005 |
| coverage of the 90% interval | 0.9057 | 0.9049 | 0.9040 |
| width of the 90% interval ($) | 392.95 | 486.19 | 562.36 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0283 | [-0.0051, 0.0636] | NOISE |
| h1 | 0.0288 | [-0.0084, 0.0681] | NOISE |
| h2 | 0.0151 | [-0.0180, 0.0485] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.048 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4290 | n/a (beta = 0: served delta is 0) | 0.5972 |
| abs(d h1) <= abs(d h2) | 0.7886 | n/a (beta = 0: served delta is 0) | 0.5736 |
| full chain h0 <= h1 <= h2 | 0.2683 | n/a (beta = 0: served delta is 0) | 0.3075 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5742 | 0.5757 | 0.6783 | 0.3522 |
| expected if the two signs were independent | 0.5499 | 0.5107 | 0.5755 | 0.2891 |

- P(up) unanimity (all three horizons call the same side): 0.8043

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0452 vs 0.0527 (-0.0075): does not beat, noise (boot z -0.60) | 0.0627 vs 0.0799 (-0.0172): does not beat, noise (boot z -1.24) | 0.0713 vs 0.0776 (-0.0063): does not beat, noise (boot z -0.47) |
| logreg_lags | direction/auc | 0.5311 vs 0.5297 (+0.0014): beats, noise (boot z +0.43) | 0.5383 vs 0.5412 (-0.0029): does not beat, noise (boot z -0.96) | 0.5417 vs 0.5441 (-0.0024): does not beat, noise (boot z -0.75) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.31) | 0.2497 vs 0.2496 (-0.0001): does not beat, noise (DM z -0.23) | 0.2494 vs 0.2495 (+0.0001): beats, noise (DM z +0.15) |
| logreg_lags | direction/ece_pos | 0.0215 vs 0.0246 (+0.0031): beats, noise (boot z +0.57) | 0.0285 vs 0.0294 (+0.0009): beats, noise (boot z +0.19) | 0.0301 vs 0.0312 (+0.0011): beats, noise (boot z +0.31) |
| logreg_lags | direction/acc | 0.5204 vs 0.5148 (+0.0056): beats, noise (DM z +0.70) | 0.5270 vs 0.5245 (+0.0025): beats, noise (DM z +0.31) | 0.5280 vs 0.5198 (+0.0082): beats, noise (DM z +1.02) |
| logreg_lags | direction/bal_acc | 0.5225 vs 0.5231 (-0.0006): does not beat, noise (boot z -0.10) | 0.5308 vs 0.5347 (-0.0039): does not beat, noise (boot z -0.58) | 0.5340 vs 0.5314 (+0.0026): beats, noise (boot z +0.40) |
| class_prior | direction/mcc | 0.0452 vs 0.0000 (+0.0452): beats (boot z +1.99) | 0.0627 vs 0.0000 (+0.0627): beats (boot z +2.79) | 0.0713 vs 0.0000 (+0.0713): beats (boot z +3.19) |
| class_prior | direction/auc | 0.5311 vs 0.5000 (+0.0311): beats (boot z +2.25) | 0.5383 vs 0.5000 (+0.0383): beats (boot z +2.54) | 0.5417 vs 0.5000 (+0.0417): beats (boot z +2.83) |
| class_prior | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats, noise (DM z +0.64) | 0.2497 vs 0.2503 (+0.0005): beats, noise (DM z +0.59) | 0.2494 vs 0.2503 (+0.0009): beats, noise (DM z +1.10) |
| class_prior | direction/ece_pos | 0.0215 vs 0.0225 (+0.0009): beats, noise (boot z +0.16) | 0.0285 vs 0.0268 (-0.0016): does not beat, noise (boot z -0.31) | 0.0301 vs 0.0260 (-0.0040): does not beat, noise (boot z -0.72) |
| class_prior | direction/acc | 0.5204 vs 0.4828 (+0.0376): beats (DM z +2.40) | 0.5270 vs 0.4793 (+0.0476): beats (DM z +2.98) | 0.5280 vs 0.4802 (+0.0478): beats (DM z +3.19) |
| class_prior | direction/bal_acc | 0.5225 vs 0.5000 (+0.0225): beats (boot z +1.99) | 0.5308 vs 0.5000 (+0.0308): beats (boot z +2.79) | 0.5340 vs 0.5000 (+0.0340): beats (boot z +3.17) |
| zero_delta | delta/rmse | 124.94 vs 124.94 (+0.00, +0.00%): beats, noise (DM z +0.01) | 153.35 vs 153.35 (+0.00, +0.00%): does not beat | 177.09 vs 177.09 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 85.94 vs 85.93 (-0.01, -0.01%): does not beat, noise (DM z -0.87) | 105.70 vs 105.70 (+0.00, +0.00%): does not beat | 122.06 vs 122.06 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 124.94 vs 125.18 (+0.24, +0.19%): beats (DM z +1.99) | 153.35 vs 153.79 (+0.44, +0.29%): beats, noise (DM z +1.84) | 177.09 vs 177.76 (+0.67, +0.38%): beats, noise (DM z +1.84) |
| mean_delta | delta/mae | 85.94 vs 86.21 (+0.27, +0.31%): beats (DM z +2.65) | 105.70 vs 106.28 (+0.58, +0.54%): beats (DM z +2.93) | 122.06 vs 122.89 (+0.84, +0.68%): beats (DM z +2.84) |
| const_var | variance/crps | 63.22 vs 74.59 (+11.38, +15.26%): beats (DM z +26.68) | 77.69 vs 91.38 (+13.69, +14.98%): beats (DM z +21.08) | 89.97 vs 105.35 (+15.38, +14.60%): beats (DM z +18.75) |
| const_var | variance/nll | 6.1677 vs 6.4531 (+0.2853): beats (DM z +7.36) | 6.3956 vs 6.6533 (+0.2577): beats (DM z +4.57) | 6.5436 vs 6.7937 (+0.2501): beats (DM z +4.10) |
| const_var | variance/pit_ks | 0.0522 vs 0.1888 (+0.1366): beats (boot z +22.36) | 0.0427 vs 0.1882 (+0.1455): beats (boot z +16.94) | 0.0524 vs 0.1886 (+0.1362): beats (boot z +15.35) |
| const_var | variance/corr_var_err2_spearman | 0.3140 vs 0.0000 (+0.3140): beats (boot z +12.89) | 0.3006 vs 0.0000 (+0.3006): beats (boot z +10.99) | 0.3005 vs 0.0000 (+0.3005): beats (boot z +10.32) |

## Backtest (costs included)

- n_trades: 450
- total_return: 0.1193
- sharpe_net: 13.4385
- sharpe_gross: 13.4385
- sortino: 18.7008
- max_drawdown: 0.0352
- hit_rate: 0.6356
- hit_rate_gross: 0.6356
- profit_factor: 1.3069
- avg_hold_bars: 10.7533
- exposure: 0.3258
- turnover: 959.7784
- fees_paid: 0.0000
- traded_notional: 9598383.5002
- breakeven_cost_bps: 2.4866
- gross_edge_per_trade_bps: 2.5329
- costs_paid: 0.0000
- gross_pnl: 1193.3559
- net_pnl: 1193.3559

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 48.0105, indicator 129.8146 (clip 20).
Clipped steps over the run: main 8.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.0955 / 5.8791 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3978.0000 / 4192.0000 / 4309.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.1938 / 13.8890 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3943.0000 / 4166.0000 / 4276.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.0711 / 8.7163 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3971.0000 / 4181.0000 / 4290.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.5350 / 15.3716 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4805.0000 / 4994.0000 / 5165.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 21.6453 / 52.7349 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3967.0000 / 4197.0000 / 4299.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.3031 / 28.3655 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4017.0000 / 4209.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 48.0105 / 129.8146 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 4179.0000 / 4356.0000 / 4462.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 34.2554 / 57.8783 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3953.0000 / 4154.0000 / 4285.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 20.8147 / 61.9576 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3978.0000 / 4169.0000 / 4314.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.861 (corr skip/tower=0.503), h1=0.857 (corr skip/tower=0.136), h2=0.846 (corr skip/tower=0.094).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2772, long_above 0.5353, short_below 0.4604, median 0.4946. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +11.93% | +13.44 | +3.52% | 450 |
| buy and hold | +5.54% | +4.90 | +5.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.09% .. +5.68%) | +0.19% | +0.32 | | |

The random null enters at the strategy's rate (0.0449 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 99% on net Sharpe and 100% on gross return.
