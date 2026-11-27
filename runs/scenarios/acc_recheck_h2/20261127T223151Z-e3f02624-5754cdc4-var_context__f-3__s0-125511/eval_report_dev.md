# Evaluation report - dev split - run `20261127T223151Z-e3f02624-5754cdc4-var_context__f-3__s0-125511`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7013 | 7937 | 8590 |
| n_eff of the scored moves (n scored // bars ahead) | 701 | 529 | 429 |
| true up-rate | 0.4939 | 0.4989 | 0.4960 |
| calls up (predicted up-rate) | 0.6974 | 0.6453 | 0.3981 |
| accuracy | 0.4917 | 0.5469 | 0.4960 |
| balanced accuracy | 0.4941 | 0.5472 | 0.4952 |
| precision (up) | 0.4897 | 0.5355 | 0.4901 |
| recall / sensitivity (up) | 0.6914 | 0.6927 | 0.3933 |
| specificity (down) | 0.2967 | 0.4018 | 0.5971 |
| F1 (up) | 0.5733 | 0.6041 | 0.4364 |
| MCC | -0.0130 | 0.0988 | -0.0097 |
| AUC | 0.4954 | 0.5578 | 0.4945 |
| Brier | 0.2500 | 0.2491 | 0.2502 |
| ECE (positive class) | 0.0085 | 0.0369 | 0.0134 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0061 | 0.0011 | 0.0040 |
| TP / FP / TN / FN | 2395 / 2496 / 1053 / 1069 | 2743 / 2379 / 1598 / 1217 | 1676 / 1744 / 2585 / 2585 |
| Gaussian readout: calls up | 0.4954 | n/a (beta = 0: readout is the constant 0.5) | 0.2856 |
| Gaussian readout: MCC | -0.0097 | n/a (beta = 0: readout is the constant 0.5) | -0.0040 |
| Gaussian readout: AUC | 0.4933 | n/a (beta = 0: readout is the constant 0.5) | 0.4797 |
| Gaussian readout: Brier | 0.2501 | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | 0.0093 | n/a (beta = 0: readout is the constant 0.5) | 0.0037 |
| Gaussian readout of the raw heads: calls up | 0.4954 | 0.4940 | 0.2856 |
| Gaussian readout of the raw heads: MCC | -0.0097 | -0.0032 | -0.0040 |
| Gaussian readout of the raw heads: AUC | 0.4933 | 0.4969 | 0.4797 |
| Gaussian readout of the raw heads: Brier | 0.2524 | 0.2523 | 0.2595 |
| Gaussian readout of the raw heads: ECE | 0.0380 | 0.0372 | 0.0722 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 65.27 | 79.36 | 90.94 |
| RMSE ($), raw heads | 65.54 | 79.85 | 93.77 |
| RMSE ($), zero prediction | 65.27 | 79.36 | 90.94 |
| MAE ($), served | 44.38 | 54.18 | 62.58 |
| MAE ($), raw heads | 44.96 | 54.97 | 65.56 |
| MAE ($), zero prediction | 44.35 | 54.18 | 62.58 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0001 | n/a (beta = 0: served delta is 0) | -0.0000 |
| skill vs zero, raw heads | -0.0083 | -0.0122 | -0.0632 |
| EV, served | 0.0001 | n/a (beta = 0: served delta is 0) | -0.0000 |
| EV, raw heads | -0.0084 | -0.0121 | -0.0497 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0102 | 0.0196 | -0.0001 |
| corr, Spearman, raw heads | -0.0067 | 0.0024 | -0.0062 |
| mean predicted ($), served | 0.17 | 0.00 | -0.05 |
| mean predicted ($), raw heads | 1.24 | -0.30 | -9.03 |
| mean realised ($) | 0.81 | 1.22 | 1.63 |
| share predicted up, raw heads | 0.5282 | 0.5342 | 0.3102 |
| share realised up | 0.4876 | 0.4843 | 0.4882 |
| shrink beta (served = beta x raw, fit on cal) | 0.1375 | 0.0000 | 0.0059 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 34.58 | 42.76 | 48.74 |
| CRPSS vs constant variance | 0.1849 | 0.1730 | 0.1796 |
| NLL | 5.5684 | 5.7898 | 5.9124 |
| PIT KS | 0.1218 | 0.1354 | 0.1251 |
| var / err^2 Spearman | 0.3978 | 0.3856 | 0.3849 |
| coverage of the 90% interval | 0.8867 | 0.8874 | 0.8832 |
| width of the 90% interval ($) | 200.31 | 250.29 | 289.86 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0112 | [-0.0430, 0.0259] | NOISE |
| h1 | 0.0406 | [0.0035, 0.0795] | WORKS |
| h2 | 0.0060 | [-0.0341, 0.0432] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.138 / h1 0.000 / h2 0.006) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6721 | n/a (beta = 0: served delta is 0) | 0.6042 |
| abs(d h1) <= abs(d h2) | 0.8206 | n/a (beta = 0: served delta is 0) | 0.5874 |
| full chain h0 <= h1 <= h2 | 0.5416 | n/a (beta = 0: served delta is 0) | 0.3289 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6204 | 0.6523 | 0.7099 | 0.3118 |
| expected if the two signs were independent | 0.5080 | 0.5140 | 0.5515 | 0.1778 |

- P(up) unanimity (all three horizons call the same side): 0.3800

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0130 vs 0.0427 (-0.0557): does not beat, noise (boot z -1.82) | 0.0988 vs 0.0643 (+0.0344): beats, noise (boot z +1.05) | -0.0097 vs 0.0604 (-0.0701): does not beat, significantly worse (boot z -2.23) |
| logreg_lags | direction/auc | 0.4954 vs 0.5309 (-0.0354): does not beat, noise (boot z -1.62) | 0.5578 vs 0.5389 (+0.0189): beats, noise (boot z +1.08) | 0.4945 vs 0.5381 (-0.0436): does not beat, noise (boot z -1.95) |
| logreg_lags | direction/brier | 0.2500 vs 0.2494 (-0.0006): does not beat, noise (DM z -1.17) | 0.2491 vs 0.2494 (+0.0004): beats, noise (DM z +0.41) | 0.2502 vs 0.2494 (-0.0008): does not beat, noise (DM z -0.98) |
| logreg_lags | direction/ece_pos | 0.0085 vs 0.0078 (-0.0007): does not beat, noise (boot z -0.06) | 0.0369 vs 0.0174 (-0.0195): does not beat, noise (boot z -1.31) | 0.0134 vs 0.0148 (+0.0015): beats, noise (boot z +0.13) |
| logreg_lags | direction/acc | 0.4917 vs 0.5180 (-0.0264): does not beat, noise (DM z -1.17) | 0.5469 vs 0.5156 (+0.0314): beats, noise (DM z +1.26) | 0.4960 vs 0.5186 (-0.0226): does not beat, noise (DM z -1.24) |
| logreg_lags | direction/bal_acc | 0.4941 vs 0.5133 (-0.0192): does not beat, noise (boot z -1.54) | 0.5472 vs 0.5146 (+0.0326): beats (boot z +2.44) | 0.4952 vs 0.5152 (-0.0200): does not beat, noise (boot z -1.52) |
| class_prior | direction/mcc | -0.0130 vs 0.0000 (-0.0130): does not beat, noise (boot z -0.52) | 0.0988 vs 0.0000 (+0.0988): beats (boot z +3.72) | -0.0097 vs 0.0000 (-0.0097): does not beat, noise (boot z -0.37) |
| class_prior | direction/auc | 0.4954 vs 0.5000 (-0.0046): does not beat, noise (boot z -0.28) | 0.5578 vs 0.5000 (+0.0578): beats (boot z +3.33) | 0.4945 vs 0.5000 (-0.0055): does not beat, noise (boot z -0.33) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.10) | 0.2491 vs 0.2502 (+0.0011): beats, noise (DM z +1.47) | 0.2502 vs 0.2502 (-0.0000): does not beat, noise (DM z -0.02) |
| class_prior | direction/ece_pos | 0.0085 vs 0.0092 (+0.0008): beats, noise (boot z +0.06) | 0.0369 vs 0.0150 (-0.0219): does not beat, noise (boot z -1.42) | 0.0134 vs 0.0129 (-0.0005): does not beat, noise (boot z -0.04) |
| class_prior | direction/acc | 0.4917 vs 0.5061 (-0.0144): does not beat, noise (DM z -0.59) | 0.5469 vs 0.5011 (+0.0459): beats, noise (DM z +1.77) | 0.4960 vs 0.5040 (-0.0079): does not beat, noise (DM z -0.41) |
| class_prior | direction/bal_acc | 0.4941 vs 0.5000 (-0.0059): does not beat, noise (boot z -0.52) | 0.5472 vs 0.5000 (+0.0472): beats (boot z +3.70) | 0.4952 vs 0.5000 (-0.0048): does not beat, noise (boot z -0.37) |
| zero_delta | delta/rmse | 65.27 vs 65.27 (+0.00, +0.01%): beats, noise (DM z +0.26) | 79.36 vs 79.36 (+0.00, +0.00%): does not beat | 90.94 vs 90.94 (-0.00, -0.00%): does not beat, noise (DM z -0.26) |
| zero_delta | delta/mae | 44.38 vs 44.35 (-0.03, -0.06%): does not beat, noise (DM z -1.71) | 54.18 vs 54.18 (+0.00, +0.00%): does not beat | 62.58 vs 62.58 (+0.00, +0.00%): beats, noise (DM z +0.14) |
| mean_delta | delta/rmse | 65.27 vs 65.39 (+0.12, +0.18%): beats, noise (DM z +1.52) | 79.36 vs 79.57 (+0.21, +0.26%): beats, noise (DM z +1.59) | 90.94 vs 91.26 (+0.32, +0.35%): beats, noise (DM z +1.64) |
| mean_delta | delta/mae | 44.38 vs 44.41 (+0.03, +0.07%): beats, noise (DM z +0.46) | 54.18 vs 54.25 (+0.07, +0.13%): beats, noise (DM z +0.65) | 62.58 vs 62.73 (+0.15, +0.23%): beats, noise (DM z +0.88) |
| const_var | variance/crps | 34.58 vs 42.43 (+7.84, +18.49%): beats (DM z +32.47) | 42.76 vs 51.70 (+8.94, +17.30%): beats (DM z +26.10) | 48.74 vs 59.42 (+10.67, +17.96%): beats (DM z +23.96) |
| const_var | variance/nll | 5.5684 vs 5.9299 (+0.3615): beats (DM z +22.04) | 5.7898 vs 6.1252 (+0.3354): beats (DM z +19.17) | 5.9124 vs 6.2634 (+0.3510): beats (DM z +18.61) |
| const_var | variance/pit_ks | 0.1218 vs 0.2107 (+0.0889): beats (boot z +13.57) | 0.1354 vs 0.2125 (+0.0771): beats (boot z +13.27) | 0.1251 vs 0.2136 (+0.0885): beats (boot z +13.35) |
| const_var | variance/corr_var_err2_spearman | 0.3978 vs 0.0000 (+0.3978): beats (boot z +14.42) | 0.3856 vs 0.0000 (+0.3856): beats (boot z +13.39) | 0.3849 vs 0.0000 (+0.3849): beats (boot z +13.57) |

## Backtest (costs included)

- n_trades: 528
- total_return: 0.0505
- sharpe_net: 11.4188
- sharpe_gross: 11.4188
- sortino: 16.5950
- max_drawdown: 0.0189
- hit_rate: 0.5758
- hit_rate_gross: 0.5758
- profit_factor: 1.2703
- avg_hold_bars: 9.7879
- exposure: 0.3480
- turnover: 1073.2127
- fees_paid: 0.0000
- traded_notional: 10732024.2425
- breakeven_cost_bps: 0.9414
- gross_edge_per_trade_bps: 0.9402
- costs_paid: 0.0000
- gross_pnl: 505.1682
- net_pnl: 505.1682

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 41.1375, indicator 131.9305 (clip 20).
Clipped steps over the run: main 34.0000, indicator 34.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 41.1375 / 33.7410 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3443.0000 / 3694.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 10.7830 / 29.5954 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3504.0000 / 3774.0000 / 3906.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 16.0713 / 131.9305 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3479.0000 / 3729.0000 / 3899.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.4524 / 10.2032 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4141.0000 / 4442.0000 / 4658.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.5857 / 43.2382 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3445.0000 / 3779.0000 / 3950.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 25.5351 / 85.9008 | 2.0000 / 7.0000 | 4.7% / 16.3% | 0.0000 | 3468.0000 / 3743.0000 / 3917.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 32.0017 / 94.3266 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3601.0000 / 3877.0000 / 4055.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.2327 / 53.9731 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3484.0000 / 3757.0000 / 3929.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 31.9835 / 130.8954 | 16.0000 / 9.0000 | 37.2% / 20.9% | 0.0000 | 3462.0000 / 3727.0000 / 3867.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 36.9706 / 61.5928 | 11.0000 / 5.0000 | 25.6% / 11.6% | 0.0000 | 3444.0000 / 3702.0000 / 3881.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.981 (corr skip/tower=-0.900), h1=0.517 (corr skip/tower=-0.121), h2=0.480 (corr skip/tower=-0.628).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-01T19:03:00 .. 2026-08-12T02:33:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.501, long_above 0.5131, short_below 0.4877, median 0.5006. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.05% | +11.42 | +1.89% | 528 |
| buy and hold | +2.01% | +3.06 | +3.30% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.05% .. +3.74%) | -0.02% | -0.06 | | |

The random null enters at the strategy's rate (0.0545 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 99% of its seeds on net return, 99% on net Sharpe and 99% on gross return.
