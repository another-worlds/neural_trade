# Evaluation report - dev split - run `20261201T212031Z-006d0d20-15cf82d8-hygiene__f-7__s2-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9069 | 10113 | 10763 |
| n_eff of the scored moves (n scored // bars ahead) | 906 | 674 | 538 |
| true up-rate | 0.5144 | 0.5153 | 0.5136 |
| calls up (predicted up-rate) | 0.2983 | 0.3357 | 0.2157 |
| accuracy | 0.5078 | 0.5147 | 0.5182 |
| balanced accuracy | 0.5136 | 0.5197 | 0.5259 |
| precision (up) | 0.5372 | 0.5446 | 0.5736 |
| recall / sensitivity (up) | 0.3115 | 0.3548 | 0.2410 |
| specificity (down) | 0.7157 | 0.6846 | 0.8109 |
| F1 (up) | 0.3943 | 0.4297 | 0.3394 |
| MCC | 0.0297 | 0.0417 | 0.0630 |
| AUC | 0.5355 | 0.5354 | 0.5285 |
| Brier | 0.2494 | 0.2493 | 0.2500 |
| ECE (positive class) | 0.0195 | 0.0184 | 0.0181 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0144 | 0.0153 | 0.0136 |
| TP / FP / TN / FN | 1453 / 1252 / 3152 / 3212 | 1849 / 1546 / 3356 / 3362 | 1332 / 990 / 4245 / 4196 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5047 | 0.4462 | 0.5153 |
| Gaussian readout of the raw heads: MCC | -0.0072 | 0.0203 | 0.0039 |
| Gaussian readout of the raw heads: AUC | 0.4959 | 0.5140 | 0.5115 |
| Gaussian readout of the raw heads: Brier | 0.2543 | 0.2603 | 0.2612 |
| Gaussian readout of the raw heads: ECE | 0.0533 | 0.0764 | 0.0904 |


**No usable direction signal on h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 115.76 | 142.07 | 162.99 |
| RMSE ($), raw heads | 116.22 | 143.06 | 165.15 |
| RMSE ($), zero prediction | 115.76 | 142.07 | 162.99 |
| MAE ($), served | 77.81 | 96.49 | 111.55 |
| MAE ($), raw heads | 78.85 | 99.23 | 115.49 |
| MAE ($), zero prediction | 77.81 | 96.49 | 111.55 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0080 | -0.0140 | -0.0267 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0080 | -0.0132 | -0.0266 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0312 | 0.0599 | 0.0542 |
| corr, Spearman, raw heads | 0.0067 | 0.0304 | 0.0300 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 1.42 | -3.25 | 3.14 |
| mean realised ($) | 0.47 | 0.73 | 1.03 |
| share predicted up, raw heads | 0.4997 | 0.4493 | 0.5180 |
| share realised up | 0.5131 | 0.5086 | 0.5132 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 58.26 | 71.96 | 83.12 |
| CRPSS vs constant variance | 0.1011 | 0.0980 | 0.0944 |
| NLL | 6.0851 | 6.3102 | 6.4433 |
| PIT KS | 0.0643 | 0.0517 | 0.0528 |
| var / err^2 Spearman | 0.3061 | 0.2752 | 0.2696 |
| coverage of the 90% interval | 0.8929 | 0.8898 | 0.8882 |
| width of the 90% interval ($) | 345.90 | 428.21 | 494.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0473 | [0.0057, 0.0868] | WORKS |
| h1 | 0.0405 | [-0.0030, 0.0787] | NOISE |
| h2 | 0.0087 | [-0.0380, 0.0540] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7918 | n/a (beta = 0: served delta is 0) | 0.6004 |
| abs(d h1) <= abs(d h2) | 0.7017 | n/a (beta = 0: served delta is 0) | 0.5755 |
| full chain h0 <= h1 <= h2 | 0.5225 | n/a (beta = 0: served delta is 0) | 0.3114 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5511 | 0.6000 | 0.6257 | 0.4133 |
| expected if the two signs were independent | 0.5001 | 0.5195 | 0.4893 | 0.3268 |

- P(up) unanimity (all three horizons call the same side): 0.8259

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0297 vs 0.0594 (-0.0297): does not beat, significantly worse (boot z -2.39) | 0.0417 vs 0.0448 (-0.0030): does not beat, noise (boot z -0.19) | 0.0630 vs 0.0618 (+0.0012): beats, noise (boot z +0.06) |
| logreg_lags | direction/auc | 0.5355 vs 0.5461 (-0.0106): does not beat, noise (boot z -1.34) | 0.5354 vs 0.5450 (-0.0097): does not beat, noise (boot z -1.41) | 0.5285 vs 0.5451 (-0.0166): does not beat, noise (boot z -1.24) |
| logreg_lags | direction/brier | 0.2494 vs 0.2491 (-0.0003): does not beat, noise (DM z -1.13) | 0.2493 vs 0.2492 (-0.0001): does not beat, noise (DM z -0.29) | 0.2500 vs 0.2493 (-0.0007): does not beat, noise (DM z -0.82) |
| logreg_lags | direction/ece_pos | 0.0195 vs 0.0228 (+0.0033): beats, noise (boot z +1.06) | 0.0184 vs 0.0262 (+0.0079): beats, noise (boot z +1.21) | 0.0181 vs 0.0289 (+0.0107): beats, noise (boot z +0.70) |
| logreg_lags | direction/acc | 0.5078 vs 0.5197 (-0.0119): does not beat, significantly worse (DM z -2.10) | 0.5147 vs 0.5114 (+0.0033): beats, noise (DM z +0.43) | 0.5182 vs 0.5163 (+0.0019): beats, noise (DM z +0.24) |
| logreg_lags | direction/bal_acc | 0.5136 vs 0.5264 (-0.0128): does not beat, significantly worse (boot z -2.28) | 0.5197 vs 0.5193 (+0.0005): beats, noise (boot z +0.06) | 0.5259 vs 0.5246 (+0.0013): beats, noise (boot z +0.17) |
| class_prior | direction/mcc | 0.0297 vs 0.0000 (+0.0297): beats, noise (boot z +1.20) | 0.0417 vs 0.0000 (+0.0417): beats, noise (boot z +1.56) | 0.0630 vs 0.0000 (+0.0630): beats (boot z +2.41) |
| class_prior | direction/auc | 0.5355 vs 0.5000 (+0.0355): beats (boot z +2.27) | 0.5354 vs 0.5000 (+0.0354): beats (boot z +2.23) | 0.5285 vs 0.5000 (+0.0285): beats, noise (boot z +1.72) |
| class_prior | direction/brier | 0.2494 vs 0.2499 (+0.0006): beats, noise (DM z +1.26) | 0.2493 vs 0.2499 (+0.0007): beats, noise (DM z +1.56) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.62) |
| class_prior | direction/ece_pos | 0.0195 vs 0.0117 (-0.0078): does not beat, significantly worse (boot z -1.99) | 0.0184 vs 0.0127 (-0.0057): does not beat, noise (boot z -1.02) | 0.0181 vs 0.0133 (-0.0048): does not beat, noise (boot z -0.38) |
| class_prior | direction/acc | 0.5078 vs 0.5144 (-0.0066): does not beat, noise (DM z -0.30) | 0.5147 vs 0.5153 (-0.0006): does not beat, noise (DM z -0.02) | 0.5182 vs 0.5136 (+0.0046): beats, noise (DM z +0.16) |
| class_prior | direction/bal_acc | 0.5136 vs 0.5000 (+0.0136): beats, noise (boot z +1.21) | 0.5197 vs 0.5000 (+0.0197): beats, noise (boot z +1.56) | 0.5259 vs 0.5000 (+0.0259): beats (boot z +2.41) |
| zero_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): does not beat | 142.07 vs 142.07 (+0.00, +0.00%): does not beat | 162.99 vs 162.99 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): does not beat | 96.49 vs 96.49 (+0.00, +0.00%): does not beat | 111.55 vs 111.55 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): beats, noise (DM z +0.18) | 142.07 vs 142.07 (+0.00, +0.00%): beats, noise (DM z +0.20) | 162.99 vs 162.99 (+0.00, +0.00%): beats, noise (DM z +0.21) |
| mean_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): beats, noise (DM z +1.42) | 96.49 vs 96.49 (+0.00, +0.00%): beats, noise (DM z +0.81) | 111.55 vs 111.56 (+0.00, +0.00%): beats, noise (DM z +1.07) |
| const_var | variance/crps | 58.26 vs 64.81 (+6.55, +10.11%): beats (DM z +22.10) | 71.96 vs 79.77 (+7.82, +9.80%): beats (DM z +15.73) | 83.12 vs 91.79 (+8.66, +9.44%): beats (DM z +13.79) |
| const_var | variance/nll | 6.0851 vs 6.2818 (+0.1967): beats (DM z +9.35) | 6.3102 vs 6.4835 (+0.1733): beats (DM z +5.23) | 6.4433 vs 6.6214 (+0.1781): beats (DM z +5.53) |
| const_var | variance/pit_ks | 0.0643 vs 0.1504 (+0.0862): beats (boot z +19.27) | 0.0517 vs 0.1487 (+0.0970): beats (boot z +16.73) | 0.0528 vs 0.1489 (+0.0961): beats (boot z +16.77) |
| const_var | variance/corr_var_err2_spearman | 0.3061 vs 0.0000 (+0.3061): beats (boot z +12.60) | 0.2752 vs 0.0000 (+0.2752): beats (boot z +10.02) | 0.2696 vs 0.0000 (+0.2696): beats (boot z +9.25) |

## Backtest (costs included)

- n_trades: 394
- total_return: 0.0555
- sharpe_net: 8.1407
- sharpe_gross: 8.1407
- sortino: 11.4917
- max_drawdown: 0.0257
- hit_rate: 0.5838
- hit_rate_gross: 0.5838
- profit_factor: 1.2152
- avg_hold_bars: 12.8274
- exposure: 0.3403
- turnover: 806.7531
- fees_paid: 0.0000
- traded_notional: 8067406.3339
- breakeven_cost_bps: 1.3765
- gross_edge_per_trade_bps: 1.3919
- costs_paid: 0.0000
- gross_pnl: 555.2235
- net_pnl: 555.2235

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 134.8199, indicator 402.3199 (clip 20).
Clipped steps over the run: main 11.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 77.6929 / 49.0967 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3878.0000 / 4151.0000 / 4264.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.8008 / 2.6569 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3850.0000 / 4089.0000 / 4252.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.7078 / 8.5276 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3860.0000 / 4181.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.1491 / 14.1234 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4707.0000 / 4953.0000 / 5095.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.8096 / 17.5796 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3888.0000 / 4110.0000 / 4233.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.7092 / 21.4867 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3929.0000 / 4145.0000 / 4299.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 25.9237 / 40.5493 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 4073.0000 / 4288.0000 / 4433.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 134.8199 / 195.3270 | 3.0000 / 2.0000 | 7.0% / 4.7% | 0.0000 | 3933.0000 / 4179.0000 / 4306.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 103.2781 / 402.3199 | 6.0000 / 7.0000 | 14.0% / 16.3% | 0.0000 | 3891.0000 / 4144.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.736 (corr skip/tower=0.230), h1=0.854 (corr skip/tower=0.109), h2=0.616 (corr skip/tower=0.143).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-20T15:53:00 .. 2026-04-30T23:23:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3996, long_above 0.5126, short_below 0.4806, median 0.4934. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.55% | +8.14 | +2.57% | 394 |
| buy and hold | +0.99% | +1.18 | +5.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.36% .. +5.52%) | -0.50% | -0.85 | | |

The random null enters at the strategy's rate (0.0402 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 95% of its seeds on net return, 92% on net Sharpe and 95% on gross return.
