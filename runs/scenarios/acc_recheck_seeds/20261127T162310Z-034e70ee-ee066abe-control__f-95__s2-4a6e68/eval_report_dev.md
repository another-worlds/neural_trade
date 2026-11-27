# Evaluation report - dev split - run `20261127T162310Z-034e70ee-ee066abe-control__f-95__s2-4a6e68`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10047 | 10743 | 11232 |
| n_eff of the scored moves (n scored // bars ahead) | 1004 | 716 | 561 |
| true up-rate | 0.5088 | 0.5070 | 0.5105 |
| calls up (predicted up-rate) | 0.4319 | 0.5057 | 0.4205 |
| accuracy | 0.5210 | 0.5405 | 0.5227 |
| balanced accuracy | 0.5222 | 0.5405 | 0.5244 |
| precision (up) | 0.5345 | 0.5470 | 0.5395 |
| recall / sensitivity (up) | 0.4536 | 0.5456 | 0.4444 |
| specificity (down) | 0.5907 | 0.5353 | 0.6044 |
| F1 (up) | 0.4907 | 0.5463 | 0.4873 |
| MCC | 0.0447 | 0.0809 | 0.0494 |
| AUC | 0.5238 | 0.5523 | 0.5264 |
| Brier | 0.2499 | 0.2497 | 0.2497 |
| ECE (positive class) | 0.0104 | 0.0383 | 0.0135 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0088 | 0.0070 | 0.0105 |
| TP / FP / TN / FN | 2319 / 2020 / 2915 / 2793 | 2972 / 2461 / 2835 / 2475 | 2548 / 2175 / 3323 / 3186 |
| Gaussian readout: calls up | 0.5256 | 0.4308 | 0.4119 |
| Gaussian readout: MCC | -0.0112 | 0.0115 | -0.0181 |
| Gaussian readout: AUC | 0.4991 | 0.5141 | 0.5004 |
| Gaussian readout: Brier | 0.2510 | 0.2500 | 0.2510 |
| Gaussian readout: ECE | 0.0225 | 0.0141 | 0.0327 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 45.64 | 55.69 | 63.67 |
| RMSE ($), raw heads | 46.04 | 56.50 | 64.83 |
| RMSE ($), zero prediction | 45.63 | 55.69 | 63.66 |
| MAE ($), served | 28.83 | 35.15 | 40.53 |
| MAE ($), raw heads | 29.23 | 35.96 | 41.92 |
| MAE ($), zero prediction | 28.77 | 35.11 | 40.44 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0003 | 0.0000 | -0.0004 |
| skill vs zero, raw heads | -0.0180 | -0.0292 | -0.0372 |
| EV, served | -0.0005 | 0.0000 | -0.0004 |
| EV, raw heads | -0.0181 | -0.0290 | -0.0371 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0119 | 0.0161 | 0.0134 |
| corr, Spearman, raw heads | -0.0042 | 0.0079 | 0.0002 |
| mean predicted ($), served | 0.29 | -0.03 | -0.04 |
| mean predicted ($), raw heads | 1.14 | -0.18 | -0.21 |
| mean realised ($) | 0.71 | 1.07 | 1.42 |
| share predicted up, raw heads | 0.5213 | 0.4283 | 0.4030 |
| share realised up | 0.4979 | 0.4947 | 0.4994 |
| shrink beta (served = beta x raw, fit on cal) | 0.2536 | 0.1645 | 0.1773 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 21.86 | 26.98 | 30.95 |
| CRPSS vs constant variance | 0.0213 | 0.0126 | 0.0172 |
| NLL | 5.5632 | 5.8898 | 5.9098 |
| PIT KS | 0.0617 | 0.0845 | 0.0702 |
| var / err^2 Spearman | 0.2479 | 0.2449 | 0.2564 |
| coverage of the 90% interval | 0.9077 | 0.9103 | 0.9128 |
| width of the 90% interval ($) | 138.42 | 172.44 | 203.58 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0056 | [-0.0218, 0.0383] | NOISE |
| h1 | 0.0372 | [0.0090, 0.0639] | WORKS |
| h2 | 0.0133 | [-0.0132, 0.0415] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.254 / h1 0.165 / h2 0.177) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8247 | 0.6853 | 0.6071 |
| abs(d h1) <= abs(d h2) | 0.7599 | 0.7981 | 0.5872 |
| full chain h0 <= h1 <= h2 | 0.6161 | 0.5383 | 0.3254 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6801 | 0.5990 | 0.6738 | 0.2827 |
| expected if the two signs were independent | 0.4968 | 0.5008 | 0.5155 | 0.1490 |

- P(up) unanimity (all three horizons call the same side): 0.3338

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0447 vs 0.0878 (-0.0431): does not beat, noise (boot z -1.64) | 0.0809 vs 0.1036 (-0.0227): does not beat, noise (boot z -1.09) | 0.0494 vs 0.0915 (-0.0421): does not beat, noise (boot z -1.92) |
| logreg_lags | direction/auc | 0.5238 vs 0.5646 (-0.0409): does not beat, significantly worse (boot z -2.50) | 0.5523 vs 0.5749 (-0.0226): does not beat, noise (boot z -1.85) | 0.5264 vs 0.5760 (-0.0495): does not beat, significantly worse (boot z -3.57) |
| logreg_lags | direction/brier | 0.2499 vs 0.2478 (-0.0021): does not beat, noise (DM z -1.51) | 0.2497 vs 0.2466 (-0.0031): does not beat, significantly worse (DM z -1.98) | 0.2497 vs 0.2460 (-0.0037): does not beat, significantly worse (DM z -2.27) |
| logreg_lags | direction/ece_pos | 0.0104 vs 0.0151 (+0.0046): beats, noise (boot z +0.46) | 0.0383 vs 0.0181 (-0.0202): does not beat, noise (boot z -1.78) | 0.0135 vs 0.0083 (-0.0052): does not beat, noise (boot z -0.44) |
| logreg_lags | direction/acc | 0.5210 vs 0.5446 (-0.0237): does not beat, noise (DM z -1.54) | 0.5405 vs 0.5521 (-0.0115): does not beat, noise (DM z -1.04) | 0.5227 vs 0.5468 (-0.0241): does not beat, noise (DM z -1.78) |
| logreg_lags | direction/bal_acc | 0.5222 vs 0.5422 (-0.0201): does not beat, noise (boot z -1.56) | 0.5405 vs 0.5505 (-0.0101): does not beat, noise (boot z -0.98) | 0.5244 vs 0.5439 (-0.0195): does not beat, noise (boot z -1.83) |
| class_prior | direction/mcc | 0.0447 vs 0.0000 (+0.0447): beats (boot z +2.24) | 0.0809 vs 0.0000 (+0.0809): beats (boot z +4.45) | 0.0494 vs 0.0000 (+0.0494): beats (boot z +2.69) |
| class_prior | direction/auc | 0.5238 vs 0.5000 (+0.0238): beats, noise (boot z +1.78) | 0.5523 vs 0.5000 (+0.0523): beats (boot z +4.30) | 0.5264 vs 0.5000 (+0.0264): beats (boot z +2.23) |
| class_prior | direction/brier | 0.2499 vs 0.2499 (+0.0000): beats, noise (DM z +0.07) | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +1.15) | 0.2497 vs 0.2499 (+0.0002): beats, noise (DM z +0.41) |
| class_prior | direction/ece_pos | 0.0104 vs 0.0002 (-0.0102): does not beat, noise (boot z -1.35) | 0.0383 vs 0.0002 (-0.0381): does not beat, significantly worse (boot z -3.07) | 0.0135 vs 0.0011 (-0.0124): does not beat, noise (boot z -1.42) |
| class_prior | direction/acc | 0.5210 vs 0.5088 (+0.0121): beats, noise (DM z +0.67) | 0.5405 vs 0.5070 (+0.0335): beats, noise (DM z +1.93) | 0.5227 vs 0.5105 (+0.0122): beats, noise (DM z +0.58) |
| class_prior | direction/bal_acc | 0.5222 vs 0.5000 (+0.0222): beats (boot z +2.25) | 0.5405 vs 0.5000 (+0.0405): beats (boot z +4.45) | 0.5244 vs 0.5000 (+0.0244): beats (boot z +2.69) |
| zero_delta | delta/rmse | 45.64 vs 45.63 (-0.01, -0.02%): does not beat, noise (DM z -0.10) | 55.69 vs 55.69 (+0.00, +0.00%): beats, noise (DM z +0.01) | 63.67 vs 63.66 (-0.01, -0.02%): does not beat, noise (DM z -0.10) |
| zero_delta | delta/mae | 28.83 vs 28.77 (-0.06, -0.19%): does not beat, noise (DM z -1.76) | 35.15 vs 35.11 (-0.04, -0.10%): does not beat, noise (DM z -1.01) | 40.53 vs 40.44 (-0.09, -0.22%): does not beat, noise (DM z -1.74) |
| mean_delta | delta/rmse | 45.64 vs 45.63 (-0.01, -0.03%): does not beat, noise (DM z -0.17) | 55.69 vs 55.68 (-0.01, -0.01%): does not beat, noise (DM z -0.10) | 63.67 vs 63.64 (-0.03, -0.04%): does not beat, noise (DM z -0.22) |
| mean_delta | delta/mae | 28.83 vs 28.77 (-0.05, -0.19%): does not beat, noise (DM z -1.72) | 35.15 vs 35.12 (-0.03, -0.08%): does not beat, noise (DM z -0.74) | 40.53 vs 40.44 (-0.09, -0.22%): does not beat, noise (DM z -1.54) |
| const_var | variance/crps | 21.86 vs 22.33 (+0.47, +2.13%): beats (DM z +6.71) | 26.98 vs 27.32 (+0.35, +1.26%): beats (DM z +3.49) | 30.95 vs 31.49 (+0.54, +1.72%): beats (DM z +4.14) |
| const_var | variance/nll | 5.5632 vs 6.2119 (+0.6488): beats (DM z +3.79) | 5.8898 vs 6.3726 (+0.4829): beats (DM z +2.71) | 5.9098 vs 6.4597 (+0.5499): beats (DM z +3.04) |
| const_var | variance/pit_ks | 0.0617 vs 0.0879 (+0.0262): beats (boot z +5.29) | 0.0845 vs 0.0814 (-0.0031): does not beat, noise (boot z -0.66) | 0.0702 vs 0.0786 (+0.0084): beats, noise (boot z +1.72) |
| const_var | variance/corr_var_err2_spearman | 0.2479 vs 0.0000 (+0.2479): beats (boot z +9.94) | 0.2449 vs 0.0000 (+0.2449): beats (boot z +8.94) | 0.2564 vs 0.0000 (+0.2564): beats (boot z +8.79) |

## Backtest (costs included)

- n_trades: 736
- total_return: -0.0104
- sharpe_net: -0.9258
- sharpe_gross: -0.9258
- sortino: -1.3427
- max_drawdown: 0.0811
- hit_rate: 0.4878
- hit_rate_gross: 0.4878
- profit_factor: 0.9804
- avg_hold_bars: 8.4769
- exposure: 0.4201
- turnover: 1463.9310
- fees_paid: 0.0000
- traded_notional: 14639910.0999
- breakeven_cost_bps: -0.1427
- gross_edge_per_trade_bps: -0.1201
- costs_paid: 0.0000
- gross_pnl: -104.4255
- net_pnl: -104.4255

## Training health

13 epoch(s). Pre-clip gradient norm maximum over the run: main 181.5935, indicator 687.7695 (clip 20).
Clipped steps over the run: main 48.0000, indicator 46.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 72.5604 / 207.7230 | 2.0000 / 1.0000 | 6.9% / 3.4% | 0.0000 | 1525.0000 / 1732.0000 / 1873.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.2026 / 1.6619 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2055.0000 / 2424.0000 / 2535.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.7970 / 19.4141 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2032.0000 / 2290.0000 / 2513.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 57.4481 / 347.0649 | 2.0000 / 2.0000 | 6.9% / 6.9% | 0.0000 | 2051.0000 / 2319.0000 / 2487.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.7700 / 4.7965 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1988.0000 / 2290.0000 / 2470.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 36.1366 / 76.5353 | 1.0000 / 2.0000 | 3.4% / 6.9% | 0.0000 | 2017.0000 / 2316.0000 / 2488.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 87.5112 / 667.5032 | 2.0000 / 3.0000 | 6.9% / 10.3% | 0.0000 | 2039.0000 / 2332.0000 / 2523.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 25.3635 / 49.5317 | 1.0000 / 2.0000 | 3.4% / 6.9% | 0.0000 | 1994.0000 / 2305.0000 / 2510.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 28.6853 / 42.9893 | 2.0000 / 4.0000 | 6.9% / 13.8% | 0.0000 | 1630.0000 / 1881.0000 / 2045.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 45.9883 / 72.3521 | 6.0000 / 7.0000 | 20.7% / 24.1% | 0.0000 | 1518.0000 / 1811.0000 / 1924.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 39.2967 / 55.1150 | 7.0000 / 7.0000 | 24.1% / 24.1% | 0.0000 | 1531.0000 / 1755.0000 / 1914.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 181.5935 / 687.7695 | 12.0000 / 8.0000 | 41.4% / 27.6% | 0.0000 | 2041.0000 / 2352.0000 / 2526.0000 | 0.0000 / 0.0000 / 0.0000 |
| 12 | 86.0138 / 66.0075 | 13.0000 / 10.0000 | 44.8% / 34.5% | 0.0000 | 2026.0000 / 2314.0000 / 2504.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.726 (corr skip/tower=-0.492), h1=1.132 (corr skip/tower=-0.654), h2=0.508 (corr skip/tower=-0.337).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -95 (TimeSeriesSplit fold 6, 96 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-01-23T10:13:00 .. 2023-02-02T17:43:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5974, long_above 0.5085, short_below 0.4921, median 0.5004. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.04% | -0.93 | +8.11% | 736 |
| buy and hold | +4.56% | +3.67 | +5.61% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.53% .. +9.15%) | +0.38% | +0.47 | | |

The random null enters at the strategy's rate (0.0855 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 42% of its seeds on net return, 42% on net Sharpe and 42% on gross return.
