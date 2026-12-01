# Evaluation report - dev split - run `20261201T165713Z-006d0d20-c0d0bded-control__f-3__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.8013 | 0.3193 | 0.4636 |
| accuracy | 0.5038 | 0.5063 | 0.5012 |
| balanced accuracy | 0.4897 | 0.5165 | 0.5034 |
| precision (up) | 0.5169 | 0.5539 | 0.5344 |
| recall / sensitivity (up) | 0.7915 | 0.3349 | 0.4668 |
| specificity (down) | 0.1879 | 0.6981 | 0.5400 |
| F1 (up) | 0.6254 | 0.4174 | 0.4983 |
| MCC | -0.0259 | 0.0354 | 0.0068 |
| AUC | 0.5031 | 0.5162 | 0.5078 |
| Brier | 0.2500 | 0.2522 | 0.2500 |
| ECE (positive class) | 0.0232 | 0.0474 | 0.0307 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 3192 / 2983 / 690 / 841 | 1536 / 1237 / 2861 / 3050 | 2333 / 2033 / 2387 / 2665 |
| Gaussian readout: calls up | 0.7318 | 0.4315 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0107 | -0.0269 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4922 | 0.4820 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | 0.2504 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0233 | 0.0305 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7318 | 0.4315 | 0.7135 |
| Gaussian readout of the raw heads: MCC | -0.0107 | -0.0269 | -0.0410 |
| Gaussian readout of the raw heads: AUC | 0.4922 | 0.4820 | 0.4895 |
| Gaussian readout of the raw heads: Brier | 0.2504 | 0.2515 | 0.2506 |
| Gaussian readout of the raw heads: ECE | 0.0181 | 0.0352 | 0.0448 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.62 | 160.60 | 185.74 |
| RMSE ($), raw heads | 132.76 | 161.33 | 186.33 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.44 | 86.16 | 100.08 |
| MAE ($), raw heads | 70.83 | 86.47 | 101.14 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0000 | -0.0036 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0022 | -0.0127 | -0.0064 |
| EV, served | -0.0000 | -0.0030 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0047 | -0.0110 | -0.0126 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0301 | -0.0690 | -0.0329 |
| corr, Spearman, raw heads | 0.0034 | -0.0342 | -0.0135 |
| mean predicted ($), served | 0.02 | -0.56 | 0.00 |
| mean predicted ($), raw heads | 3.12 | -1.65 | 7.66 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.8191 | 0.4639 | 0.7806 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.0073 | 0.3383 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 56.39 | 67.94 | 79.02 |
| CRPSS vs constant variance | 0.0987 | 0.1097 | 0.1071 |
| NLL | 6.0377 | 6.2117 | 6.3516 |
| PIT KS | 0.1361 | 0.1260 | 0.1348 |
| var / err^2 Spearman | 0.4850 | 0.4781 | 0.5093 |
| coverage of the 90% interval | 0.8966 | 0.9025 | 0.9015 |
| width of the 90% interval ($) | 331.61 | 415.62 | 484.77 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0266 | [-0.0089, 0.0637] | NOISE |
| h1 | 0.0015 | [-0.0370, 0.0380] | NOISE |
| h2 | 0.0133 | [-0.0168, 0.0438] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.007 / h1 0.338 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.2982 | 0.9631 | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.8051 | n/a (beta = 0: served delta is 0) | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.1413 | n/a (beta = 0: served delta is 0) | 0.3343 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6420 | 0.5284 | 0.4035 | 0.1508 |
| expected if the two signs were independent | 0.6452 | 0.5106 | 0.4332 | 0.1543 |

- P(up) unanimity (all three horizons call the same side): 0.2203

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0259 vs 0.0415 (-0.0674): does not beat, significantly worse (boot z -2.25) | 0.0354 vs 0.0396 (-0.0042): does not beat, noise (boot z -0.15) | 0.0068 vs 0.0503 (-0.0434): does not beat, noise (boot z -1.38) |
| logreg_lags | direction/auc | 0.5031 vs 0.5137 (-0.0106): does not beat, noise (boot z -0.43) | 0.5162 vs 0.5180 (-0.0018): does not beat, noise (boot z -0.11) | 0.5078 vs 0.5112 (-0.0034): does not beat, noise (boot z -0.15) |
| logreg_lags | direction/brier | 0.2500 vs 0.2521 (+0.0021): beats (DM z +2.06) | 0.2522 vs 0.2524 (+0.0002): beats, noise (DM z +0.17) | 0.2500 vs 0.2532 (+0.0032): beats (DM z +2.08) |
| logreg_lags | direction/ece_pos | 0.0232 vs 0.0499 (+0.0267): beats (boot z +3.41) | 0.0474 vs 0.0571 (+0.0097): beats (boot z +2.70) | 0.0307 vs 0.0621 (+0.0314): beats (boot z +4.60) |
| logreg_lags | direction/acc | 0.5038 vs 0.4922 (+0.0115): beats, noise (DM z +0.47) | 0.5063 vs 0.4870 (+0.0193): beats, noise (DM z +1.40) | 0.5012 vs 0.4868 (+0.0143): beats, noise (DM z +0.72) |
| logreg_lags | direction/bal_acc | 0.4897 vs 0.5116 (-0.0219): does not beat, significantly worse (boot z -2.03) | 0.5165 vs 0.5107 (+0.0059): beats, noise (boot z +0.52) | 0.5034 vs 0.5131 (-0.0097): does not beat, noise (boot z -0.77) |
| class_prior | direction/mcc | -0.0259 vs 0.0000 (-0.0259): does not beat, noise (boot z -1.17) | 0.0354 vs 0.0000 (+0.0354): beats, noise (boot z +1.55) | 0.0068 vs 0.0000 (+0.0068): beats, noise (boot z +0.29) |
| class_prior | direction/auc | 0.5031 vs 0.5000 (+0.0031): beats, noise (boot z +0.20) | 0.5162 vs 0.5000 (+0.0162): beats, noise (boot z +1.17) | 0.5078 vs 0.5000 (+0.0078): beats, noise (boot z +0.52) |
| class_prior | direction/brier | 0.2500 vs 0.2513 (+0.0013): beats (DM z +2.27) | 0.2522 vs 0.2515 (-0.0007): does not beat, noise (DM z -0.67) | 0.2500 vs 0.2518 (+0.0018): beats (DM z +2.24) |
| class_prior | direction/ece_pos | 0.0232 vs 0.0427 (+0.0195): beats (boot z +2.68) | 0.0474 vs 0.0482 (+0.0008): beats, noise (boot z +0.26) | 0.0307 vs 0.0523 (+0.0216): beats (boot z +3.45) |
| class_prior | direction/acc | 0.5038 vs 0.4766 (+0.0271): beats, noise (DM z +1.08) | 0.5063 vs 0.4719 (+0.0344): beats (DM z +2.29) | 0.5012 vs 0.4693 (+0.0319): beats, noise (DM z +1.53) |
| class_prior | direction/bal_acc | 0.4897 vs 0.5000 (-0.0103): does not beat, noise (boot z -1.16) | 0.5165 vs 0.5000 (+0.0165): beats, noise (boot z +1.55) | 0.5034 vs 0.5000 (+0.0034): beats, noise (boot z +0.29) |
| zero_delta | delta/rmse | 132.62 vs 132.62 (+0.00, +0.00%): beats, noise (DM z +0.15) | 160.60 vs 160.32 (-0.29, -0.18%): does not beat, noise (DM z -1.73) | 185.74 vs 185.74 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 70.44 vs 70.44 (-0.00, -0.00%): does not beat, noise (DM z -0.28) | 86.16 vs 86.07 (-0.09, -0.11%): does not beat, noise (DM z -1.44) | 100.08 vs 100.08 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 132.62 vs 132.88 (+0.26, +0.20%): beats (DM z +3.36) | 160.60 vs 160.80 (+0.20, +0.13%): beats, noise (DM z +1.77) | 185.74 vs 186.49 (+0.75, +0.40%): beats (DM z +3.23) |
| mean_delta | delta/mae | 70.44 vs 70.68 (+0.24, +0.35%): beats (DM z +3.61) | 86.16 vs 86.42 (+0.26, +0.30%): beats (DM z +2.17) | 100.08 vs 100.60 (+0.52, +0.52%): beats (DM z +2.76) |
| const_var | variance/crps | 56.39 vs 62.57 (+6.18, +9.87%): beats (DM z +28.89) | 67.94 vs 76.32 (+8.37, +10.97%): beats (DM z +23.94) | 79.02 vs 88.50 (+9.48, +10.71%): beats (DM z +20.50) |
| const_var | variance/nll | 6.0377 vs 6.3116 (+0.2739): beats (DM z +9.32) | 6.2117 vs 6.5037 (+0.2920): beats (DM z +12.80) | 6.3516 vs 6.6512 (+0.2996): beats (DM z +8.03) |
| const_var | variance/pit_ks | 0.1361 vs 0.1940 (+0.0579): beats (boot z +16.19) | 0.1260 vs 0.1981 (+0.0721): beats (boot z +14.24) | 0.1348 vs 0.2031 (+0.0683): beats (boot z +14.38) |
| const_var | variance/corr_var_err2_spearman | 0.4850 vs 0.0000 (+0.4850): beats (boot z +17.09) | 0.4781 vs 0.0000 (+0.4781): beats (boot z +16.42) | 0.5093 vs 0.0000 (+0.5093): beats (boot z +18.59) |

## Backtest (costs included)

- n_trades: 810
- total_return: 0.0041
- sharpe_net: 0.6043
- sharpe_gross: 0.6043
- sortino: 0.8360
- max_drawdown: 0.0608
- hit_rate: 0.5741
- hit_rate_gross: 0.5741
- profit_factor: 1.0079
- avg_hold_bars: 8.2086
- exposure: 0.4478
- turnover: 1625.2862
- fees_paid: 0.0000
- traded_notional: 16254286.2919
- breakeven_cost_bps: 0.0504
- gross_edge_per_trade_bps: 0.0701
- costs_paid: 0.0000
- gross_pnl: 40.9584
- net_pnl: 40.9584

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 165.0647, indicator 507.8452 (clip 20).
Clipped steps over the run: main 15.0000, indicator 30.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 41.3479 / 10.2649 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3754.0000 / 3966.0000 / 4150.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.7596 / 4.6834 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3704.0000 / 3953.0000 / 4090.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.6701 / 7.7247 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3730.0000 / 3961.0000 / 4105.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.4936 / 45.2492 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4493.0000 / 4780.0000 / 4958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.1907 / 6.7355 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3671.0000 / 3942.0000 / 4112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 26.5150 / 108.3187 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3718.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 9.6326 / 50.0213 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3847.0000 / 4129.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 165.0647 / 507.8452 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3651.0000 / 3964.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 38.4145 / 326.9879 | 4.0000 / 10.0000 | 9.3% / 23.3% | 0.0000 | 3725.0000 / 4010.0000 / 4119.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 28.9099 / 136.1603 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3715.0000 / 3986.0000 / 4147.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 37.0348 / 73.4689 | 5.0000 / 10.0000 | 11.6% / 23.3% | 0.0000 | 3671.0000 / 3927.0000 / 4063.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.149 (corr skip/tower=-0.935), h1=0.617 (corr skip/tower=-0.051), h2=0.788 (corr skip/tower=-0.735).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3954, long_above 0.5200, short_below 0.4493, median 0.4878. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.41% | +0.60 | +6.08% | 810 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.08% .. +10.19%) | +0.52% | +0.58 | | |

The random null enters at the strategy's rate (0.0988 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 54% of its seeds on net return, 53% on net Sharpe and 54% on gross return.
