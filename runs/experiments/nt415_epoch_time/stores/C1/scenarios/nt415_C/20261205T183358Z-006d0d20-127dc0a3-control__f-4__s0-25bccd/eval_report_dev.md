# Evaluation report - dev split - run `20261205T183358Z-006d0d20-127dc0a3-control__f-4__s0-25bccd`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5397 | 0.5875 | 0.4843 |
| accuracy | 0.5226 | 0.5244 | 0.5190 |
| balanced accuracy | 0.5231 | 0.5243 | 0.5190 |
| precision (up) | 0.5140 | 0.5216 | 0.5209 |
| recall / sensitivity (up) | 0.5632 | 0.6117 | 0.5033 |
| specificity (down) | 0.4831 | 0.4368 | 0.5347 |
| F1 (up) | 0.5375 | 0.5631 | 0.5119 |
| MCC | 0.0464 | 0.0493 | 0.0380 |
| AUC | 0.5291 | 0.5350 | 0.5282 |
| Brier | 0.2495 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0125 | 0.0159 | 0.0092 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2460 / 2326 / 2174 / 1908 | 2998 / 2750 / 2133 / 1903 | 2608 / 2399 / 2757 / 2574 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2365 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | -0.0021 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5103 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0061 |
| Gaussian readout of the raw heads: calls up | 0.0832 | 0.2047 | 0.2365 |
| Gaussian readout of the raw heads: MCC | 0.0184 | 0.0454 | -0.0021 |
| Gaussian readout of the raw heads: AUC | 0.5262 | 0.5374 | 0.5103 |
| Gaussian readout of the raw heads: Brier | 0.2507 | 0.2499 | 0.2535 |
| Gaussian readout of the raw heads: ECE | 0.0329 | 0.0320 | 0.0548 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.47 | 123.53 |
| RMSE ($), raw heads | 88.20 | 107.66 | 124.60 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.72 |
| MAE ($), raw heads | 60.90 | 74.35 | 86.85 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0001 |
| skill vs zero, raw heads | -0.0060 | -0.0036 | -0.0173 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0004 |
| EV, raw heads | 0.0024 | 0.0027 | -0.0095 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0504 | 0.0604 | 0.0250 |
| corr, Spearman, raw heads | 0.0414 | 0.0633 | 0.0195 |
| mean predicted ($), served | 0.00 | 0.00 | -0.74 |
| mean predicted ($), raw heads | -6.89 | -6.90 | -8.76 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.0801 | 0.2254 | 0.2467 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0843 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.96 | 55.25 | 63.86 |
| CRPSS vs constant variance | 0.0509 | 0.0456 | 0.0421 |
| NLL | 5.7883 | 5.9992 | 6.1520 |
| PIT KS | 0.0642 | 0.0670 | 0.0710 |
| var / err^2 Spearman | 0.3466 | 0.3216 | 0.3267 |
| coverage of the 90% interval | 0.8930 | 0.8931 | 0.8957 |
| width of the 90% interval ($) | 264.29 | 329.73 | 381.69 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0169 | [-0.0146, 0.0453] | NOISE |
| h1 | 0.0326 | [0.0020, 0.0614] | WORKS |
| h2 | 0.0238 | [-0.0111, 0.0583] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.084) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5556 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7688 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.4056 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4797 | 0.5345 | 0.6253 | 0.3411 |
| expected if the two signs were independent | 0.4455 | 0.4376 | 0.4955 | 0.2666 |

- P(up) unanimity (all three horizons call the same side): 0.7911

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0464 vs 0.0405 (+0.0060): beats, noise (boot z +0.89) | 0.0493 vs 0.0507 (-0.0014): does not beat, noise (boot z -0.16) | 0.0380 vs 0.0409 (-0.0029): does not beat, noise (boot z -0.30) |
| logreg_lags | direction/auc | 0.5291 vs 0.5252 (+0.0039): beats, noise (boot z +1.84) | 0.5350 vs 0.5308 (+0.0042): beats, noise (boot z +1.43) | 0.5282 vs 0.5261 (+0.0021): beats, noise (boot z +0.44) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.03) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.46) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.21) |
| logreg_lags | direction/ece_pos | 0.0125 vs 0.0108 (-0.0017): does not beat, noise (boot z -0.25) | 0.0159 vs 0.0098 (-0.0061): does not beat, noise (boot z -1.06) | 0.0092 vs 0.0047 (-0.0045): does not beat, noise (boot z -1.00) |
| logreg_lags | direction/acc | 0.5226 vs 0.5201 (+0.0025): beats, noise (DM z +0.71) | 0.5244 vs 0.5253 (-0.0009): does not beat, noise (DM z -0.19) | 0.5190 vs 0.5204 (-0.0015): does not beat, noise (DM z -0.28) |
| logreg_lags | direction/bal_acc | 0.5231 vs 0.5202 (+0.0029): beats, noise (boot z +0.87) | 0.5243 vs 0.5253 (-0.0010): does not beat, noise (boot z -0.24) | 0.5190 vs 0.5204 (-0.0014): does not beat, noise (boot z -0.30) |
| class_prior | direction/mcc | 0.0464 vs 0.0000 (+0.0464): beats (boot z +2.08) | 0.0493 vs 0.0000 (+0.0493): beats (boot z +2.19) | 0.0380 vs 0.0000 (+0.0380): beats, noise (boot z +1.57) |
| class_prior | direction/auc | 0.5291 vs 0.5000 (+0.0291): beats (boot z +2.12) | 0.5350 vs 0.5000 (+0.0350): beats (boot z +2.45) | 0.5282 vs 0.5000 (+0.0282): beats, noise (boot z +1.84) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.62) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.84) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.45) |
| class_prior | direction/ece_pos | 0.0125 vs 0.0078 (-0.0047): does not beat, noise (boot z -0.56) | 0.0159 vs 0.0001 (-0.0158): does not beat, noise (boot z -1.60) | 0.0092 vs 0.0019 (-0.0072): does not beat, noise (boot z -0.99) |
| class_prior | direction/acc | 0.5226 vs 0.4926 (+0.0300): beats, noise (DM z +1.79) | 0.5244 vs 0.5009 (+0.0235): beats, noise (DM z +1.38) | 0.5190 vs 0.4987 (+0.0202): beats, noise (DM z +0.96) |
| class_prior | direction/bal_acc | 0.5231 vs 0.5000 (+0.0231): beats (boot z +2.08) | 0.5243 vs 0.5000 (+0.0243): beats (boot z +2.19) | 0.5190 vs 0.5000 (+0.0190): beats, noise (boot z +1.57) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.53 vs 123.54 (+0.01, +0.01%): beats, noise (DM z +0.19) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.72 vs 85.71 (-0.01, -0.01%): does not beat, noise (DM z -0.17) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.53 vs 123.58 (+0.05, +0.04%): beats, noise (DM z +0.98) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.72 vs 85.74 (+0.02, +0.02%): beats, noise (DM z +0.44) |
| const_var | variance/crps | 44.96 vs 47.37 (+2.41, +5.09%): beats (DM z +14.33) | 55.25 vs 57.89 (+2.64, +4.56%): beats (DM z +12.39) | 63.86 vs 66.66 (+2.80, +4.21%): beats (DM z +11.24) |
| const_var | variance/nll | 5.7883 vs 5.9261 (+0.1378): beats (DM z +10.52) | 5.9992 vs 6.1233 (+0.1241): beats (DM z +9.02) | 6.1520 vs 6.2611 (+0.1091): beats (DM z +7.96) |
| const_var | variance/pit_ks | 0.0642 vs 0.1063 (+0.0421): beats (boot z +8.48) | 0.0670 vs 0.1055 (+0.0386): beats (boot z +9.00) | 0.0710 vs 0.1009 (+0.0299): beats (boot z +7.81) |
| const_var | variance/corr_var_err2_spearman | 0.3466 vs 0.0000 (+0.3466): beats (boot z +13.30) | 0.3216 vs 0.0000 (+0.3216): beats (boot z +11.47) | 0.3267 vs 0.0000 (+0.3267): beats (boot z +10.83) |

## Backtest (costs included)

- n_trades: 435
- total_return: 0.0378
- sharpe_net: 6.1322
- sharpe_gross: 6.1322
- sortino: 8.4350
- max_drawdown: 0.0371
- hit_rate: 0.6483
- hit_rate_gross: 0.6483
- profit_factor: 1.1367
- avg_hold_bars: 9.4943
- exposure: 0.2781
- turnover: 881.0252
- fees_paid: 0.0000
- traded_notional: 8810206.8725
- breakeven_cost_bps: 0.8580
- gross_edge_per_trade_bps: 0.8682
- costs_paid: 0.0000
- gross_pnl: 377.9682
- net_pnl: 377.9682

## Training health

6 epoch(s). Pre-clip gradient norm maximum over the run: main 31.3229, indicator 85.3858 (clip 20).
Clipped steps over the run: main 2.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3229 / 16.4593 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6796 / 1.8263 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.0430 / 28.5339 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 15.6986 / 85.3858 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 20.7675 / 34.5223 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.9893 / 28.8381 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.975 (corr skip/tower=0.211), h1=0.992 (corr skip/tower=0.098), h2=0.961 (corr skip/tower=0.041).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8814, long_above 0.5150, short_below 0.4835, median 0.5002. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.78% | +6.13 | +3.71% | 435 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.49% .. +4.29%) | -0.02% | +0.02 | | |

The random null enters at the strategy's rate (0.0406 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 89% of its seeds on net return, 88% on net Sharpe and 89% on gross return.
