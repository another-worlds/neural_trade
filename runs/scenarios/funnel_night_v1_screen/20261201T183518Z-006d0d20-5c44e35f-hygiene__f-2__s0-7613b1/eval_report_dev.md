# Evaluation report - dev split - run `20261201T183518Z-006d0d20-5c44e35f-hygiene__f-2__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4104 | 0.3894 | 0.3793 |
| accuracy | 0.5158 | 0.5018 | 0.4891 |
| balanced accuracy | 0.5173 | 0.5052 | 0.4928 |
| precision (up) | 0.5293 | 0.5219 | 0.5056 |
| recall / sensitivity (up) | 0.4274 | 0.3944 | 0.3723 |
| specificity (down) | 0.6072 | 0.6159 | 0.6133 |
| F1 (up) | 0.4729 | 0.4493 | 0.4288 |
| MCC | 0.0351 | 0.0106 | -0.0149 |
| AUC | 0.5229 | 0.5071 | 0.5053 |
| Brier | 0.2502 | 0.2513 | 0.2510 |
| ECE (positive class) | 0.0173 | 0.0252 | 0.0307 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 1940 / 1725 / 2666 / 2599 | 1994 / 1827 / 2930 / 3062 | 1973 / 1929 / 3059 / 3327 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2712 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0239 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5135 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0195 |
| Gaussian readout of the raw heads: calls up | 0.4282 | 0.3386 | 0.2712 |
| Gaussian readout of the raw heads: MCC | 0.0345 | 0.0215 | 0.0239 |
| Gaussian readout of the raw heads: AUC | 0.5231 | 0.5088 | 0.5135 |
| Gaussian readout of the raw heads: Brier | 0.2507 | 0.2554 | 0.2557 |
| Gaussian readout of the raw heads: ECE | 0.0253 | 0.0538 | 0.0591 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.21 | 156.48 | 181.64 |
| RMSE ($), raw heads | 128.63 | 157.85 | 183.43 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.60 | 114.16 |
| MAE ($), raw heads | 81.77 | 99.44 | 115.28 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0008 |
| skill vs zero, raw heads | -0.0065 | -0.0175 | -0.0205 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0001 |
| EV, raw heads | -0.0058 | -0.0107 | -0.0093 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0004 | 0.0121 | 0.0118 |
| corr, Spearman, raw heads | 0.0301 | 0.0126 | 0.0171 |
| mean predicted ($), served | 0.00 | 0.00 | -1.22 |
| mean predicted ($), raw heads | -0.90 | -6.90 | -10.74 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.4440 | 0.3821 | 0.3118 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.1135 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.37 | 73.19 | 84.94 |
| CRPSS vs constant variance | 0.0334 | 0.0312 | 0.0304 |
| NLL | 6.1326 | 6.3442 | 6.5312 |
| PIT KS | 0.0239 | 0.0296 | 0.0368 |
| var / err^2 Spearman | 0.4068 | 0.3930 | 0.3970 |
| coverage of the 90% interval | 0.8970 | 0.8995 | 0.8969 |
| width of the 90% interval ($) | 358.84 | 439.25 | 507.42 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0112 | [-0.0277, 0.0485] | NOISE |
| h1 | 0.0125 | [-0.0288, 0.0538] | NOISE |
| h2 | 0.0362 | [-0.0039, 0.0768] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.113) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7488 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.6842 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.4940 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6179 | 0.6785 | 0.7048 | 0.4443 |
| expected if the two signs were independent | 0.5012 | 0.5103 | 0.5217 | 0.2980 |

- P(up) unanimity (all three horizons call the same side): 0.8276

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0351 vs 0.0716 (-0.0364): does not beat, significantly worse (boot z -2.52) | 0.0106 vs 0.0301 (-0.0195): does not beat, noise (boot z -1.27) | -0.0149 vs 0.0353 (-0.0502): does not beat, significantly worse (boot z -3.20) |
| logreg_lags | direction/auc | 0.5229 vs 0.5394 (-0.0166): does not beat, significantly worse (boot z -2.59) | 0.5071 vs 0.5258 (-0.0187): does not beat, significantly worse (boot z -2.30) | 0.5053 vs 0.5259 (-0.0206): does not beat, significantly worse (boot z -2.26) |
| logreg_lags | direction/brier | 0.2502 vs 0.2496 (-0.0005): does not beat, noise (DM z -1.82) | 0.2513 vs 0.2506 (-0.0007): does not beat, noise (DM z -1.56) | 0.2510 vs 0.2503 (-0.0007): does not beat, noise (DM z -1.67) |
| logreg_lags | direction/ece_pos | 0.0173 vs 0.0195 (+0.0022): beats, noise (boot z +0.23) | 0.0252 vs 0.0182 (-0.0071): does not beat, noise (boot z -1.05) | 0.0307 vs 0.0182 (-0.0125): does not beat, noise (boot z -1.08) |
| logreg_lags | direction/acc | 0.5158 vs 0.5352 (-0.0194): does not beat, significantly worse (DM z -2.78) | 0.5018 vs 0.5161 (-0.0143): does not beat, noise (DM z -1.67) | 0.4891 vs 0.5183 (-0.0292): does not beat, significantly worse (DM z -3.06) |
| logreg_lags | direction/bal_acc | 0.5173 vs 0.5357 (-0.0184): does not beat, significantly worse (boot z -2.57) | 0.5052 vs 0.5150 (-0.0098): does not beat, noise (boot z -1.30) | 0.4928 vs 0.5176 (-0.0249): does not beat, significantly worse (boot z -3.23) |
| class_prior | direction/mcc | 0.0351 vs 0.0000 (+0.0351): beats, noise (boot z +1.48) | 0.0106 vs 0.0000 (+0.0106): beats, noise (boot z +0.38) | -0.0149 vs 0.0000 (-0.0149): does not beat, noise (boot z -0.50) |
| class_prior | direction/auc | 0.5229 vs 0.5000 (+0.0229): beats, noise (boot z +1.45) | 0.5071 vs 0.5000 (+0.0071): beats, noise (boot z +0.37) | 0.5053 vs 0.5000 (+0.0053): beats, noise (boot z +0.26) |
| class_prior | direction/brier | 0.2502 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.16) | 0.2513 vs 0.2500 (-0.0013): does not beat, noise (DM z -1.23) | 0.2510 vs 0.2500 (-0.0010): does not beat, noise (DM z -1.01) |
| class_prior | direction/ece_pos | 0.0173 vs 0.0100 (-0.0073): does not beat, noise (boot z -1.39) | 0.0252 vs 0.0146 (-0.0107): does not beat, noise (boot z -1.43) | 0.0307 vs 0.0152 (-0.0155): does not beat, noise (boot z -1.39) |
| class_prior | direction/acc | 0.5158 vs 0.4917 (+0.0241): beats, noise (DM z +1.55) | 0.5018 vs 0.5152 (-0.0135): does not beat, noise (DM z -0.58) | 0.4891 vs 0.4848 (+0.0043): beats, noise (DM z +0.23) |
| class_prior | direction/bal_acc | 0.5173 vs 0.5000 (+0.0173): beats, noise (boot z +1.48) | 0.5052 vs 0.5000 (+0.0052): beats, noise (boot z +0.38) | 0.4928 vs 0.5000 (-0.0072): does not beat, noise (boot z -0.50) |
| zero_delta | delta/rmse | 128.21 vs 128.21 (+0.00, +0.00%): does not beat | 156.48 vs 156.48 (+0.00, +0.00%): does not beat | 181.64 vs 181.57 (-0.07, -0.04%): does not beat, noise (DM z -0.74) |
| zero_delta | delta/mae | 81.64 vs 81.64 (+0.00, +0.00%): does not beat | 98.60 vs 98.60 (+0.00, +0.00%): does not beat | 114.16 vs 114.19 (+0.03, +0.03%): beats, noise (DM z +0.46) |
| mean_delta | delta/rmse | 128.21 vs 128.19 (-0.02, -0.02%): does not beat, noise (DM z -1.83) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.84) | 181.64 vs 181.51 (-0.14, -0.08%): does not beat, noise (DM z -1.10) |
| mean_delta | delta/mae | 81.64 vs 81.63 (-0.01, -0.01%): does not beat, noise (DM z -0.49) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 114.16 vs 114.18 (+0.03, +0.02%): beats, noise (DM z +0.29) |
| const_var | variance/crps | 60.37 vs 62.45 (+2.08, +3.34%): beats (DM z +12.25) | 73.19 vs 75.54 (+2.35, +3.12%): beats (DM z +10.03) | 84.94 vs 87.60 (+2.66, +3.04%): beats (DM z +8.40) |
| const_var | variance/nll | 6.1326 vs 6.4307 (+0.2981): beats (DM z +5.28) | 6.3442 vs 6.6279 (+0.2837): beats (DM z +4.54) | 6.5312 vs 6.7843 (+0.2531): beats (DM z +4.06) |
| const_var | variance/pit_ks | 0.0239 vs 0.0348 (+0.0110): beats, noise (boot z +1.95) | 0.0296 vs 0.0428 (+0.0133): beats (boot z +2.68) | 0.0368 vs 0.0450 (+0.0083): beats, noise (boot z +1.52) |
| const_var | variance/corr_var_err2_spearman | 0.4068 vs 0.0000 (+0.4068): beats (boot z +14.55) | 0.3930 vs 0.0000 (+0.3930): beats (boot z +13.01) | 0.3970 vs 0.0000 (+0.3970): beats (boot z +12.66) |

## Backtest (costs included)

- n_trades: 587
- total_return: -0.0547
- sharpe_net: -6.9937
- sharpe_gross: -6.9937
- sortino: -9.4398
- max_drawdown: 0.0772
- hit_rate: 0.5434
- hit_rate_gross: 0.5434
- profit_factor: 0.8736
- avg_hold_bars: 10.6746
- exposure: 0.4220
- turnover: 1139.8492
- fees_paid: 0.0000
- traded_notional: 11398772.1585
- breakeven_cost_bps: -0.9603
- gross_edge_per_trade_bps: -0.9400
- costs_paid: 0.0000
- gross_pnl: -547.2935
- net_pnl: -547.2935

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 68.4079, indicator 126.8340 (clip 20).
Clipped steps over the run: main 10.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8694 / 14.4182 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6541 / 3.4331 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.5893 / 4.9398 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 24.0705 / 43.0296 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 21.8394 / 29.3399 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.7626 / 29.3821 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 68.4079 / 111.2066 | 4.0000 / 4.0000 | 9.3% / 9.3% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 33.6316 / 126.8340 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.891 (corr skip/tower=0.602), h1=0.846 (corr skip/tower=0.608), h2=0.874 (corr skip/tower=0.570).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.162, long_above 0.5185, short_below 0.4649, median 0.4961. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -5.47% | -6.99 | +7.72% | 587 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.75% .. +7.01%) | -0.46% | -0.68 | | |

The random null enters at the strategy's rate (0.0684 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 12% of its seeds on net return, 14% on net Sharpe and 12% on gross return.
