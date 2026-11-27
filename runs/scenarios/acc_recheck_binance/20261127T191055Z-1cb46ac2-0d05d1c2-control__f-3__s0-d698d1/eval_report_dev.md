# Evaluation report - dev split - run `20261127T191055Z-1cb46ac2-0d05d1c2-control__f-3__s0-d698d1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7013 | 7937 | 8590 |
| n_eff of the scored moves (n scored // bars ahead) | 701 | 529 | 429 |
| true up-rate | 0.4939 | 0.4989 | 0.4960 |
| calls up (predicted up-rate) | 0.1400 | 0.3786 | 0.2158 |
| accuracy | 0.4995 | 0.5183 | 0.4870 |
| balanced accuracy | 0.4951 | 0.5181 | 0.4847 |
| precision (up) | 0.4766 | 0.5228 | 0.4606 |
| recall / sensitivity (up) | 0.1351 | 0.3967 | 0.2004 |
| specificity (down) | 0.8552 | 0.6394 | 0.7690 |
| F1 (up) | 0.2105 | 0.4511 | 0.2793 |
| MCC | -0.0140 | 0.0373 | -0.0372 |
| AUC | 0.4660 | 0.5332 | 0.4753 |
| Brier | 0.2506 | 0.2494 | 0.2507 |
| ECE (positive class) | 0.0104 | 0.0045 | 0.0259 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0061 | 0.0011 | 0.0040 |
| TP / FP / TN / FN | 468 / 514 / 3035 / 2996 | 1571 / 1434 / 2543 / 2389 | 854 / 1000 / 3329 / 3407 |
| Gaussian readout: calls up | 0.2480 | 0.2598 | 0.2339 |
| Gaussian readout: MCC | -0.0403 | -0.0355 | -0.0410 |
| Gaussian readout: AUC | 0.4767 | 0.4759 | 0.4672 |
| Gaussian readout: Brier | 0.2505 | 0.2506 | 0.2503 |
| Gaussian readout: ECE | 0.0237 | 0.0238 | 0.0203 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 65.37 | 79.50 | 91.02 |
| RMSE ($), raw heads | 67.22 | 83.54 | 98.73 |
| RMSE ($), zero prediction | 65.27 | 79.36 | 90.94 |
| MAE ($), served | 44.42 | 54.24 | 62.62 |
| MAE ($), raw heads | 46.19 | 57.34 | 69.29 |
| MAE ($), zero prediction | 44.35 | 54.18 | 62.58 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0028 | -0.0033 | -0.0017 |
| skill vs zero, raw heads | -0.0605 | -0.1080 | -0.1786 |
| EV, served | -0.0023 | -0.0028 | -0.0012 |
| EV, raw heads | -0.0473 | -0.0849 | -0.1277 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0367 | -0.0464 | -0.0380 |
| corr, Spearman, raw heads | -0.0305 | -0.0304 | -0.0365 |
| mean predicted ($), served | -0.88 | -1.04 | -0.82 |
| mean predicted ($), raw heads | -6.72 | -10.90 | -18.97 |
| mean realised ($) | 0.81 | 1.22 | 1.63 |
| share predicted up, raw heads | 0.2650 | 0.2751 | 0.2375 |
| share realised up | 0.4876 | 0.4843 | 0.4882 |
| shrink beta (served = beta x raw, fit on cal) | 0.1302 | 0.0954 | 0.0432 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 34.87 | 41.81 | 48.51 |
| CRPSS vs constant variance | 0.1781 | 0.1914 | 0.1835 |
| NLL | 5.5964 | 5.7618 | 5.9103 |
| PIT KS | 0.1162 | 0.1006 | 0.1087 |
| var / err^2 Spearman | 0.2514 | 0.2767 | 0.2861 |
| coverage of the 90% interval | 0.8862 | 0.8869 | 0.8830 |
| width of the 90% interval ($) | 200.50 | 250.68 | 290.14 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0369 | [-0.0755, 0.0075] | NOISE |
| h1 | 0.0457 | [0.0037, 0.0881] | WORKS |
| h2 | 0.0014 | [-0.0416, 0.0436] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.130 / h1 0.095 / h2 0.043) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6553 | 0.4607 | 0.6042 |
| abs(d h1) <= abs(d h2) | 0.8230 | 0.3623 | 0.5874 |
| full chain h0 <= h1 <= h2 | 0.5139 | 0.0754 | 0.3289 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7914 | 0.7507 | 0.8183 | 0.5397 |
| expected if the two signs were independent | 0.6804 | 0.5278 | 0.6562 | 0.3380 |

- P(up) unanimity (all three horizons call the same side): 0.5517

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0140 vs 0.0427 (-0.0567): does not beat, noise (boot z -1.82) | 0.0373 vs 0.0643 (-0.0271): does not beat, noise (boot z -0.81) | -0.0372 vs 0.0604 (-0.0976): does not beat, significantly worse (boot z -3.05) |
| logreg_lags | direction/auc | 0.4660 vs 0.5309 (-0.0649): does not beat, significantly worse (boot z -2.74) | 0.5332 vs 0.5389 (-0.0057): does not beat, noise (boot z -0.30) | 0.4753 vs 0.5381 (-0.0628): does not beat, significantly worse (boot z -2.72) |
| logreg_lags | direction/brier | 0.2506 vs 0.2494 (-0.0012): does not beat, significantly worse (DM z -2.53) | 0.2494 vs 0.2494 (+0.0001): beats, noise (DM z +0.08) | 0.2507 vs 0.2494 (-0.0013): does not beat, significantly worse (DM z -2.01) |
| logreg_lags | direction/ece_pos | 0.0104 vs 0.0078 (-0.0026): does not beat, noise (boot z -0.34) | 0.0045 vs 0.0174 (+0.0129): beats, noise (boot z +1.37) | 0.0259 vs 0.0148 (-0.0110): does not beat, noise (boot z -1.06) |
| logreg_lags | direction/acc | 0.4995 vs 0.5180 (-0.0185): does not beat, noise (DM z -1.69) | 0.5183 vs 0.5156 (+0.0028): beats, noise (DM z +0.16) | 0.4870 vs 0.5186 (-0.0317): does not beat, significantly worse (DM z -2.50) |
| logreg_lags | direction/bal_acc | 0.4951 vs 0.5133 (-0.0182): does not beat, noise (boot z -1.75) | 0.5181 vs 0.5146 (+0.0035): beats, noise (boot z +0.25) | 0.4847 vs 0.5152 (-0.0305): does not beat, significantly worse (boot z -2.66) |
| class_prior | direction/mcc | -0.0140 vs 0.0000 (-0.0140): does not beat, noise (boot z -0.54) | 0.0373 vs 0.0000 (+0.0373): beats, noise (boot z +1.35) | -0.0372 vs 0.0000 (-0.0372): does not beat, noise (boot z -1.46) |
| class_prior | direction/auc | 0.4660 vs 0.5000 (-0.0340): does not beat, noise (boot z -1.93) | 0.5332 vs 0.5000 (+0.0332): beats, noise (boot z +1.83) | 0.4753 vs 0.5000 (-0.0247): does not beat, noise (boot z -1.37) |
| class_prior | direction/brier | 0.2506 vs 0.2500 (-0.0005): does not beat, noise (DM z -1.65) | 0.2494 vs 0.2502 (+0.0008): beats, noise (DM z +1.27) | 0.2507 vs 0.2502 (-0.0005): does not beat, noise (DM z -1.14) |
| class_prior | direction/ece_pos | 0.0104 vs 0.0092 (-0.0011): does not beat, noise (boot z -0.17) | 0.0045 vs 0.0150 (+0.0105): beats, noise (boot z +0.95) | 0.0259 vs 0.0129 (-0.0130): does not beat, noise (boot z -1.35) |
| class_prior | direction/acc | 0.4995 vs 0.5061 (-0.0066): does not beat, noise (DM z -0.68) | 0.5183 vs 0.5011 (+0.0173): beats, noise (DM z +0.94) | 0.4870 vs 0.5040 (-0.0170): does not beat, noise (DM z -1.33) |
| class_prior | direction/bal_acc | 0.4951 vs 0.5000 (-0.0049): does not beat, noise (boot z -0.54) | 0.5181 vs 0.5000 (+0.0181): beats, noise (boot z +1.35) | 0.4847 vs 0.5000 (-0.0153): does not beat, noise (boot z -1.46) |
| zero_delta | delta/rmse | 65.37 vs 65.27 (-0.09, -0.14%): does not beat, significantly worse (DM z -1.97) | 79.50 vs 79.36 (-0.13, -0.17%): does not beat, noise (DM z -1.79) | 91.02 vs 90.94 (-0.08, -0.08%): does not beat, noise (DM z -1.47) |
| zero_delta | delta/mae | 44.42 vs 44.35 (-0.07, -0.16%): does not beat, significantly worse (DM z -2.04) | 54.24 vs 54.18 (-0.07, -0.13%): does not beat, noise (DM z -1.44) | 62.62 vs 62.58 (-0.04, -0.06%): does not beat, noise (DM z -1.10) |
| mean_delta | delta/rmse | 65.37 vs 65.39 (+0.02, +0.03%): beats, noise (DM z +0.32) | 79.50 vs 79.57 (+0.07, +0.09%): beats, noise (DM z +0.71) | 91.02 vs 91.26 (+0.25, +0.27%): beats, noise (DM z +1.46) |
| mean_delta | delta/mae | 44.42 vs 44.41 (-0.01, -0.02%): does not beat, noise (DM z -0.19) | 54.24 vs 54.25 (+0.00, +0.01%): beats, noise (DM z +0.05) | 62.62 vs 62.73 (+0.11, +0.17%): beats, noise (DM z +0.72) |
| const_var | variance/crps | 34.87 vs 42.43 (+7.56, +17.81%): beats (DM z +33.19) | 41.81 vs 51.70 (+9.89, +19.14%): beats (DM z +25.80) | 48.51 vs 59.42 (+10.90, +18.35%): beats (DM z +23.04) |
| const_var | variance/nll | 5.5964 vs 5.9299 (+0.3335): beats (DM z +23.45) | 5.7618 vs 6.1252 (+0.3634): beats (DM z +15.92) | 5.9103 vs 6.2634 (+0.3531): beats (DM z +16.23) |
| const_var | variance/pit_ks | 0.1162 vs 0.2107 (+0.0945): beats (boot z +20.17) | 0.1006 vs 0.2125 (+0.1119): beats (boot z +18.04) | 0.1087 vs 0.2136 (+0.1049): beats (boot z +13.22) |
| const_var | variance/corr_var_err2_spearman | 0.2514 vs 0.0000 (+0.2514): beats (boot z +9.27) | 0.2767 vs 0.0000 (+0.2767): beats (boot z +10.09) | 0.2861 vs 0.0000 (+0.2861): beats (boot z +10.14) |

## Backtest (costs included)

- n_trades: 640
- total_return: -0.0247
- sharpe_net: -5.9472
- sharpe_gross: -5.9472
- sortino: -8.1107
- max_drawdown: 0.0411
- hit_rate: 0.5250
- hit_rate_gross: 0.5250
- profit_factor: 0.8890
- avg_hold_bars: 9.5125
- exposure: 0.4100
- turnover: 1271.3463
- fees_paid: 0.0000
- traded_notional: 12713929.2173
- breakeven_cost_bps: -0.3879
- gross_edge_per_trade_bps: -0.3855
- costs_paid: 0.0000
- gross_pnl: -246.5772
- net_pnl: -246.5772

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 820.5089, indicator 1828.3907 (clip 20).
Clipped steps over the run: main 50.0000, indicator 64.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 41.1342 / 106.5115 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3443.0000 / 3694.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 6.2428 / 3.1520 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3504.0000 / 3774.0000 / 3906.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 15.5101 / 33.8533 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3479.0000 / 3729.0000 / 3899.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.7723 / 9.7286 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4141.0000 / 4442.0000 / 4658.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.1967 / 31.1970 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3445.0000 / 3779.0000 / 3950.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.6389 / 30.2248 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3468.0000 / 3743.0000 / 3917.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.5020 / 34.5910 | 1.0000 / 7.0000 | 2.3% / 16.3% | 0.0000 | 3601.0000 / 3877.0000 / 4055.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 237.6794 / 283.3167 | 7.0000 / 8.0000 | 16.3% / 18.6% | 0.0000 | 3484.0000 / 3757.0000 / 3929.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 820.5089 / 1828.3907 | 14.0000 / 14.0000 | 32.6% / 32.6% | 0.0000 | 3462.0000 / 3727.0000 / 3867.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 106.0586 / 47.5788 | 6.0000 / 8.0000 | 14.0% / 18.6% | 0.0000 | 3444.0000 / 3702.0000 / 3881.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 48.9198 / 94.8901 | 10.0000 / 13.0000 | 23.3% / 30.2% | 0.0000 | 3464.0000 / 3760.0000 / 3952.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 54.1961 / 71.7269 | 11.0000 / 9.0000 | 25.6% / 20.9% | 0.0000 | 3478.0000 / 3749.0000 / 3950.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.661 (corr skip/tower=-0.890), h1=0.309 (corr skip/tower=-0.098), h2=0.237 (corr skip/tower=-0.626).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-01T19:03:00 .. 2026-08-12T02:33:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3253, long_above 0.5057, short_below 0.4799, median 0.4925. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -2.47% | -5.95 | +4.11% | 640 |
| buy and hold | +2.01% | +3.06 | +3.30% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.99% .. +3.78%) | -0.07% | -0.16 | | |

The random null enters at the strategy's rate (0.0730 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 19% of its seeds on net return, 18% on net Sharpe and 19% on gross return.
