# Evaluation report - dev split - run `20261201T211356Z-006d0d20-f4449142-hygiene__f-7__s1-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9069 | 10113 | 10763 |
| n_eff of the scored moves (n scored // bars ahead) | 906 | 674 | 538 |
| true up-rate | 0.5144 | 0.5153 | 0.5136 |
| calls up (predicted up-rate) | 0.3535 | 0.3890 | 0.2784 |
| accuracy | 0.5266 | 0.5219 | 0.5195 |
| balanced accuracy | 0.5309 | 0.5253 | 0.5255 |
| precision (up) | 0.5580 | 0.5478 | 0.5594 |
| recall / sensitivity (up) | 0.3835 | 0.4135 | 0.3032 |
| specificity (down) | 0.6782 | 0.6371 | 0.7479 |
| F1 (up) | 0.4546 | 0.4713 | 0.3932 |
| MCC | 0.0645 | 0.0519 | 0.0569 |
| AUC | 0.5434 | 0.5405 | 0.5401 |
| Brier | 0.2490 | 0.2489 | 0.2491 |
| ECE (positive class) | 0.0182 | 0.0173 | 0.0210 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0144 | 0.0153 | 0.0136 |
| TP / FP / TN / FN | 1789 / 1417 / 2987 / 2876 | 2155 / 1779 / 3123 / 3056 | 1676 / 1320 / 3915 / 3852 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.5948 | 0.4036 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0442 | 0.0341 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5251 | 0.5282 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2495 | 0.2499 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0158 | 0.0140 |
| Gaussian readout of the raw heads: calls up | 0.5443 | 0.5948 | 0.4036 |
| Gaussian readout of the raw heads: MCC | 0.0066 | 0.0442 | 0.0341 |
| Gaussian readout of the raw heads: AUC | 0.5071 | 0.5251 | 0.5282 |
| Gaussian readout of the raw heads: Brier | 0.2512 | 0.2506 | 0.2521 |
| Gaussian readout of the raw heads: ECE | 0.0309 | 0.0230 | 0.0449 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 115.76 | 141.96 | 162.94 |
| RMSE ($), raw heads | 116.29 | 142.62 | 164.40 |
| RMSE ($), zero prediction | 115.76 | 142.07 | 162.99 |
| MAE ($), served | 77.81 | 96.39 | 111.52 |
| MAE ($), raw heads | 78.34 | 97.05 | 113.31 |
| MAE ($), zero prediction | 77.81 | 96.49 | 111.55 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0016 | 0.0005 |
| skill vs zero, raw heads | -0.0091 | -0.0078 | -0.0174 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0016 | 0.0005 |
| EV, raw heads | -0.0089 | -0.0068 | -0.0170 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0045 | 0.0436 | 0.0461 |
| corr, Spearman, raw heads | 0.0100 | 0.0338 | 0.0396 |
| mean predicted ($), served | 0.00 | 0.95 | -0.08 |
| mean predicted ($), raw heads | 2.21 | 5.18 | -2.42 |
| mean realised ($) | 0.47 | 0.73 | 1.03 |
| share predicted up, raw heads | 0.5317 | 0.5841 | 0.3934 |
| share realised up | 0.5131 | 0.5086 | 0.5132 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.1840 | 0.0343 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 58.95 | 72.45 | 84.33 |
| CRPSS vs constant variance | 0.0904 | 0.0917 | 0.0813 |
| NLL | 6.0987 | 6.2976 | 6.4601 |
| PIT KS | 0.0858 | 0.0752 | 0.0891 |
| var / err^2 Spearman | 0.3166 | 0.2887 | 0.2850 |
| coverage of the 90% interval | 0.8929 | 0.8906 | 0.8884 |
| width of the 90% interval ($) | 345.90 | 428.50 | 494.94 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0312 | [-0.0093, 0.0697] | NOISE |
| h1 | 0.0388 | [-0.0049, 0.0804] | NOISE |
| h2 | 0.0452 | [0.0002, 0.0908] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.184 / h2 0.034) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7039 | n/a (beta = 0: served delta is 0) | 0.6004 |
| abs(d h1) <= abs(d h2) | 0.7249 | 0.1329 | 0.5755 |
| full chain h0 <= h1 <= h2 | 0.4770 | n/a (beta = 0: served delta is 0) | 0.3114 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5312 | 0.5315 | 0.6494 | 0.3583 |
| expected if the two signs were independent | 0.4881 | 0.4758 | 0.5533 | 0.2968 |

- P(up) unanimity (all three horizons call the same side): 0.8619

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0645 vs 0.0594 (+0.0051): beats, noise (boot z +0.56) | 0.0519 vs 0.0448 (+0.0071): beats, noise (boot z +0.50) | 0.0569 vs 0.0618 (-0.0049): does not beat, noise (boot z -0.40) |
| logreg_lags | direction/auc | 0.5434 vs 0.5461 (-0.0027): does not beat, noise (boot z -0.95) | 0.5405 vs 0.5450 (-0.0046): does not beat, noise (boot z -1.26) | 0.5401 vs 0.5451 (-0.0049): does not beat, noise (boot z -1.25) |
| logreg_lags | direction/brier | 0.2490 vs 0.2491 (+0.0001): beats, noise (DM z +0.48) | 0.2489 vs 0.2492 (+0.0003): beats, noise (DM z +1.05) | 0.2491 vs 0.2493 (+0.0002): beats, noise (DM z +0.57) |
| logreg_lags | direction/ece_pos | 0.0182 vs 0.0228 (+0.0046): beats, noise (boot z +0.91) | 0.0173 vs 0.0262 (+0.0089): beats, noise (boot z +1.37) | 0.0210 vs 0.0289 (+0.0079): beats, noise (boot z +1.38) |
| logreg_lags | direction/acc | 0.5266 vs 0.5197 (+0.0069): beats, noise (DM z +1.39) | 0.5219 vs 0.5114 (+0.0105): beats, noise (DM z +1.26) | 0.5195 vs 0.5163 (+0.0032): beats, noise (DM z +0.55) |
| logreg_lags | direction/bal_acc | 0.5309 vs 0.5264 (+0.0045): beats, noise (boot z +1.04) | 0.5253 vs 0.5193 (+0.0061): beats, noise (boot z +0.88) | 0.5255 vs 0.5246 (+0.0009): beats, noise (boot z +0.17) |
| class_prior | direction/mcc | 0.0645 vs 0.0000 (+0.0645): beats (boot z +2.57) | 0.0519 vs 0.0000 (+0.0519): beats, noise (boot z +1.95) | 0.0569 vs 0.0000 (+0.0569): beats (boot z +2.02) |
| class_prior | direction/auc | 0.5434 vs 0.5000 (+0.0434): beats (boot z +2.81) | 0.5405 vs 0.5000 (+0.0405): beats (boot z +2.45) | 0.5401 vs 0.5000 (+0.0401): beats (boot z +2.34) |
| class_prior | direction/brier | 0.2490 vs 0.2499 (+0.0009): beats, noise (DM z +1.64) | 0.2489 vs 0.2499 (+0.0011): beats, noise (DM z +1.63) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.36) |
| class_prior | direction/ece_pos | 0.0182 vs 0.0117 (-0.0065): does not beat, noise (boot z -1.02) | 0.0173 vs 0.0127 (-0.0046): does not beat, noise (boot z -0.80) | 0.0210 vs 0.0133 (-0.0077): does not beat, noise (boot z -1.33) |
| class_prior | direction/acc | 0.5266 vs 0.5144 (+0.0122): beats, noise (DM z +0.58) | 0.5219 vs 0.5153 (+0.0066): beats, noise (DM z +0.29) | 0.5195 vs 0.5136 (+0.0059): beats, noise (DM z +0.21) |
| class_prior | direction/bal_acc | 0.5309 vs 0.5000 (+0.0309): beats (boot z +2.58) | 0.5253 vs 0.5000 (+0.0253): beats (boot z +1.96) | 0.5255 vs 0.5000 (+0.0255): beats (boot z +2.04) |
| zero_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): does not beat | 141.96 vs 142.07 (+0.11, +0.08%): beats, noise (DM z +1.16) | 162.94 vs 162.99 (+0.04, +0.03%): beats, noise (DM z +1.40) |
| zero_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): does not beat | 96.39 vs 96.49 (+0.10, +0.11%): beats, noise (DM z +1.40) | 111.52 vs 111.55 (+0.03, +0.03%): beats, noise (DM z +1.38) |
| mean_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): beats, noise (DM z +0.18) | 141.96 vs 142.07 (+0.11, +0.08%): beats, noise (DM z +1.16) | 162.94 vs 162.99 (+0.04, +0.03%): beats, noise (DM z +1.43) |
| mean_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): beats, noise (DM z +1.42) | 96.39 vs 96.49 (+0.10, +0.11%): beats, noise (DM z +1.41) | 111.52 vs 111.56 (+0.04, +0.03%): beats, noise (DM z +1.58) |
| const_var | variance/crps | 58.95 vs 64.81 (+5.86, +9.04%): beats (DM z +23.77) | 72.45 vs 79.77 (+7.32, +9.17%): beats (DM z +17.72) | 84.33 vs 91.79 (+7.46, +8.13%): beats (DM z +15.46) |
| const_var | variance/nll | 6.0987 vs 6.2818 (+0.1830): beats (DM z +13.71) | 6.2976 vs 6.4835 (+0.1859): beats (DM z +9.67) | 6.4601 vs 6.6214 (+0.1613): beats (DM z +8.79) |
| const_var | variance/pit_ks | 0.0858 vs 0.1504 (+0.0646): beats (boot z +20.20) | 0.0752 vs 0.1487 (+0.0735): beats (boot z +19.29) | 0.0891 vs 0.1489 (+0.0598): beats (boot z +16.23) |
| const_var | variance/corr_var_err2_spearman | 0.3166 vs 0.0000 (+0.3166): beats (boot z +13.33) | 0.2887 vs 0.0000 (+0.2887): beats (boot z +10.42) | 0.2850 vs 0.0000 (+0.2850): beats (boot z +9.54) |

## Backtest (costs included)

- n_trades: 392
- total_return: 0.0364
- sharpe_net: 5.3538
- sharpe_gross: 5.3538
- sortino: 7.5351
- max_drawdown: 0.0249
- hit_rate: 0.5434
- hit_rate_gross: 0.5434
- profit_factor: 1.1335
- avg_hold_bars: 12.9005
- exposure: 0.3405
- turnover: 798.5664
- fees_paid: 0.0000
- traded_notional: 7985616.1599
- breakeven_cost_bps: 0.9128
- gross_edge_per_trade_bps: 0.9343
- costs_paid: 0.0000
- gross_pnl: 364.4505
- net_pnl: 364.4505

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 21.2555, indicator 49.5609 (clip 20).
Clipped steps over the run: main 2.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 14.2372 / 3.2270 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3906.0000 / 4128.0000 / 4273.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0843 / 1.4715 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3943.0000 / 4149.0000 / 4260.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.8906 / 6.1791 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3863.0000 / 4144.0000 / 4233.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.2519 / 14.6940 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4664.0000 / 4976.0000 / 5131.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.0433 / 18.1006 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3882.0000 / 4128.0000 / 4259.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.2059 / 24.8652 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3889.0000 / 4104.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 21.2555 / 26.6125 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 4063.0000 / 4269.0000 / 4484.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 20.4356 / 49.5609 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3891.0000 / 4129.0000 / 4268.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 18.6401 / 20.9151 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3878.0000 / 4116.0000 / 4252.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.977 (corr skip/tower=0.336), h1=0.901 (corr skip/tower=0.315), h2=0.847 (corr skip/tower=0.295).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-20T15:53:00 .. 2026-04-30T23:23:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5179, long_above 0.5201, short_below 0.4732, median 0.4923. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.64% | +5.35 | +2.49% | 392 |
| buy and hold | +0.99% | +1.18 | +5.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.11% .. +5.67%) | -0.51% | -0.86 | | |

The random null enters at the strategy's rate (0.0400 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 88% of its seeds on net return, 82% on net Sharpe and 88% on gross return.
