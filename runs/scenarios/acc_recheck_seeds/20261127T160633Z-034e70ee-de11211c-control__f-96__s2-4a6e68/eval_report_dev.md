# Evaluation report - dev split - run `20261127T160633Z-034e70ee-de11211c-control__f-96__s2-4a6e68`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10701 | 11457 | 11840 |
| n_eff of the scored moves (n scored // bars ahead) | 1070 | 763 | 592 |
| true up-rate | 0.5381 | 0.5412 | 0.5428 |
| calls up (predicted up-rate) | 0.4534 | 0.5479 | 0.2777 |
| accuracy | 0.5070 | 0.5272 | 0.4974 |
| balanced accuracy | 0.5106 | 0.5234 | 0.5165 |
| precision (up) | 0.5497 | 0.5624 | 0.5724 |
| recall / sensitivity (up) | 0.4632 | 0.5694 | 0.2928 |
| specificity (down) | 0.5580 | 0.4775 | 0.7403 |
| F1 (up) | 0.5027 | 0.5658 | 0.3874 |
| MCC | 0.0212 | 0.0469 | 0.0368 |
| AUC | 0.5213 | 0.5276 | 0.5329 |
| Brier | 0.2500 | 0.2507 | 0.2500 |
| ECE (positive class) | 0.0381 | 0.0451 | 0.0429 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0381 | 0.0412 | 0.0428 |
| TP / FP / TN / FN | 2667 / 2185 / 2758 / 3091 | 3530 / 2747 / 2510 / 2670 | 1882 / 1406 / 4007 / 4545 |
| Gaussian readout: calls up | 0.5205 | n/a (beta = 0: readout is the constant 0.5) | 0.5832 |
| Gaussian readout: MCC | 0.0243 | n/a (beta = 0: readout is the constant 0.5) | 0.0323 |
| Gaussian readout: AUC | 0.5158 | n/a (beta = 0: readout is the constant 0.5) | 0.5145 |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | 0.2499 |
| Gaussian readout: ECE | 0.0381 | n/a (beta = 0: readout is the constant 0.5) | 0.0423 |
| Gaussian readout of the raw heads: calls up | 0.5205 | 0.4744 | 0.5832 |
| Gaussian readout of the raw heads: MCC | 0.0243 | 0.0277 | 0.0323 |
| Gaussian readout of the raw heads: AUC | 0.5158 | 0.5143 | 0.5145 |
| Gaussian readout of the raw heads: Brier | 0.2555 | 0.2611 | 0.2626 |
| Gaussian readout of the raw heads: ECE | 0.0576 | 0.0847 | 0.0862 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 53.79 | 65.65 | 76.27 |
| RMSE ($), raw heads | 54.15 | 66.09 | 76.81 |
| RMSE ($), zero prediction | 53.79 | 65.65 | 76.27 |
| MAE ($), served | 31.90 | 39.54 | 45.91 |
| MAE ($), raw heads | 32.14 | 40.10 | 46.57 |
| MAE ($), zero prediction | 31.90 | 39.54 | 45.92 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0001 | n/a (beta = 0: served delta is 0) | 0.0003 |
| skill vs zero, raw heads | -0.0135 | -0.0135 | -0.0140 |
| EV, served | -0.0000 | n/a (beta = 0: served delta is 0) | 0.0001 |
| EV, raw heads | -0.0119 | -0.0137 | -0.0162 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0164 | 0.0087 | 0.0128 |
| corr, Spearman, raw heads | 0.0094 | 0.0177 | 0.0131 |
| mean predicted ($), served | -0.01 | 0.00 | 0.07 |
| mean predicted ($), raw heads | -0.76 | 0.09 | 1.38 |
| mean realised ($) | 2.61 | 3.92 | 5.24 |
| share predicted up, raw heads | 0.5237 | 0.4691 | 0.5870 |
| share realised up | 0.5262 | 0.5317 | 0.5289 |
| shrink beta (served = beta x raw, fit on cal) | 0.0117 | 0.0000 | 0.0506 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 24.62 | 30.77 | 35.70 |
| CRPSS vs constant variance | 0.0072 | 0.0008 | 0.0026 |
| NLL | 6.0925 | 6.4353 | 6.6081 |
| PIT KS | 0.0843 | 0.0936 | 0.0893 |
| var / err^2 Spearman | 0.2114 | 0.1716 | 0.2148 |
| coverage of the 90% interval | 0.9316 | 0.9337 | 0.9331 |
| width of the 90% interval ($) | 171.97 | 217.87 | 257.97 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0298 | [-0.0005, 0.0576] | NOISE |
| h1 | 0.0208 | [-0.0076, 0.0485] | NOISE |
| h2 | 0.0055 | [-0.0191, 0.0316] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.012 / h1 0.000 / h2 0.051) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6806 | n/a (beta = 0: served delta is 0) | 0.6136 |
| abs(d h1) <= abs(d h2) | 0.7125 | n/a (beta = 0: served delta is 0) | 0.5890 |
| full chain h0 <= h1 <= h2 | 0.4482 | n/a (beta = 0: served delta is 0) | 0.3253 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5646 | 0.7051 | 0.4810 | 0.1823 |
| expected if the two signs were independent | 0.4979 | 0.4972 | 0.4612 | 0.1096 |

- P(up) unanimity (all three horizons call the same side): 0.2431

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0212 vs 0.0451 (-0.0240): does not beat, noise (boot z -0.75) | 0.0469 vs 0.0522 (-0.0054): does not beat, noise (boot z -0.27) | 0.0368 vs 0.0519 (-0.0151): does not beat, noise (boot z -0.54) |
| logreg_lags | direction/auc | 0.5213 vs 0.5317 (-0.0104): does not beat, noise (boot z -0.51) | 0.5276 vs 0.5327 (-0.0051): does not beat, noise (boot z -0.53) | 0.5329 vs 0.5366 (-0.0037): does not beat, noise (boot z -0.22) |
| logreg_lags | direction/brier | 0.2500 vs 0.2535 (+0.0035): beats, noise (DM z +1.67) | 0.2507 vs 0.2535 (+0.0028): beats, noise (DM z +1.66) | 0.2500 vs 0.2522 (+0.0022): beats, noise (DM z +0.88) |
| logreg_lags | direction/ece_pos | 0.0381 vs 0.0381 (-0.0001): does not beat, noise (boot z -0.01) | 0.0451 vs 0.0453 (+0.0002): beats, noise (boot z +0.03) | 0.0429 vs 0.0445 (+0.0016): beats, noise (boot z +0.17) |
| logreg_lags | direction/acc | 0.5070 vs 0.5300 (-0.0231): does not beat, noise (DM z -1.38) | 0.5272 vs 0.5360 (-0.0088): does not beat, noise (DM z -0.86) | 0.4974 vs 0.5375 (-0.0401): does not beat, significantly worse (DM z -2.22) |
| logreg_lags | direction/bal_acc | 0.5106 vs 0.5221 (-0.0116): does not beat, noise (boot z -0.73) | 0.5234 vs 0.5253 (-0.0019): does not beat, noise (boot z -0.19) | 0.5165 vs 0.5248 (-0.0083): does not beat, noise (boot z -0.63) |
| class_prior | direction/mcc | 0.0212 vs 0.0000 (+0.0212): beats, noise (boot z +1.07) | 0.0469 vs 0.0000 (+0.0469): beats (boot z +2.24) | 0.0368 vs 0.0000 (+0.0368): beats (boot z +2.35) |
| class_prior | direction/auc | 0.5213 vs 0.5000 (+0.0213): beats, noise (boot z +1.75) | 0.5276 vs 0.5000 (+0.0276): beats (boot z +1.96) | 0.5329 vs 0.5000 (+0.0329): beats (boot z +3.34) |
| class_prior | direction/brier | 0.2500 vs 0.2494 (-0.0006): does not beat, significantly worse (DM z -2.65) | 0.2507 vs 0.2491 (-0.0016): does not beat, noise (DM z -1.63) | 0.2500 vs 0.2489 (-0.0011): does not beat, significantly worse (DM z -2.22) |
| class_prior | direction/ece_pos | 0.0381 vs 0.0286 (-0.0096): does not beat, significantly worse (boot z -5.84) | 0.0451 vs 0.0280 (-0.0170): does not beat, significantly worse (boot z -4.08) | 0.0429 vs 0.0278 (-0.0152): does not beat, significantly worse (boot z -10.14) |
| class_prior | direction/acc | 0.5070 vs 0.5381 (-0.0311): does not beat, noise (DM z -1.80) | 0.5272 vs 0.5412 (-0.0140): does not beat, noise (DM z -0.83) | 0.4974 vs 0.5428 (-0.0454): does not beat, noise (DM z -1.85) |
| class_prior | direction/bal_acc | 0.5106 vs 0.5000 (+0.0106): beats, noise (boot z +1.07) | 0.5234 vs 0.5000 (+0.0234): beats (boot z +2.24) | 0.5165 vs 0.5000 (+0.0165): beats (boot z +2.35) |
| zero_delta | delta/rmse | 53.79 vs 53.79 (-0.00, -0.00%): does not beat, noise (DM z -0.68) | 65.65 vs 65.65 (+0.00, +0.00%): does not beat | 76.27 vs 76.27 (+0.01, +0.01%): beats, noise (DM z +0.60) |
| zero_delta | delta/mae | 31.90 vs 31.90 (-0.00, -0.00%): does not beat, noise (DM z -0.30) | 39.54 vs 39.54 (+0.00, +0.00%): does not beat | 45.91 vs 45.92 (+0.00, +0.01%): beats, noise (DM z +0.26) |
| mean_delta | delta/rmse | 53.79 vs 53.75 (-0.04, -0.07%): does not beat, noise (DM z -1.67) | 65.65 vs 65.59 (-0.06, -0.10%): does not beat, noise (DM z -1.69) | 76.27 vs 76.18 (-0.09, -0.12%): does not beat, noise (DM z -1.56) |
| mean_delta | delta/mae | 31.90 vs 31.86 (-0.05, -0.14%): does not beat, significantly worse (DM z -2.64) | 39.54 vs 39.46 (-0.08, -0.19%): does not beat, significantly worse (DM z -2.48) | 45.91 vs 45.83 (-0.08, -0.18%): does not beat, noise (DM z -1.79) |
| const_var | variance/crps | 24.62 vs 24.80 (+0.18, +0.72%): beats (DM z +3.82) | 30.77 vs 30.79 (+0.02, +0.08%): beats, noise (DM z +0.44) | 35.70 vs 35.80 (+0.09, +0.26%): beats, noise (DM z +1.17) |
| const_var | variance/nll | 6.0925 vs 6.4212 (+0.3286): beats (DM z +2.07) | 6.4353 vs 6.5631 (+0.1277): beats, noise (DM z +0.85) | 6.6081 vs 6.6903 (+0.0822): beats, noise (DM z +0.62) |
| const_var | variance/pit_ks | 0.0843 vs 0.0754 (-0.0089): does not beat, significantly worse (boot z -2.53) | 0.0936 vs 0.0767 (-0.0169): does not beat, significantly worse (boot z -5.07) | 0.0893 vs 0.0747 (-0.0146): does not beat, significantly worse (boot z -3.73) |
| const_var | variance/corr_var_err2_spearman | 0.2114 vs 0.0000 (+0.2114): beats (boot z +8.22) | 0.1716 vs 0.0000 (+0.1716): beats (boot z +6.64) | 0.2148 vs 0.0000 (+0.2148): beats (boot z +7.82) |

## Backtest (costs included)

- n_trades: 1409
- total_return: 0.1118
- sharpe_net: 7.8974
- sharpe_gross: 7.8974
- sortino: 11.4752
- max_drawdown: 0.0616
- hit_rate: 0.4847
- hit_rate_gross: 0.4847
- profit_factor: 1.1122
- avg_hold_bars: 7.6011
- exposure: 0.7212
- turnover: 3025.9280
- fees_paid: 0.0000
- traded_notional: 30260943.3804
- breakeven_cost_bps: 0.7386
- gross_edge_per_trade_bps: 0.7745
- costs_paid: 0.0000
- gross_pnl: 1117.5063
- net_pnl: 1117.5063

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 45.3619, indicator 768.6453 (clip 20).
Clipped steps over the run: main 13.0000, indicator 20.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 45.3619 / 38.2639 | 2.0000 / 3.0000 | 14.3% / 21.4% | 0.0000 | 1149.0000 / 1267.0000 / 1381.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.5527 / 4.2775 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1140.0000 / 1291.0000 / 1364.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.5418 / 10.8552 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1663.0000 / 1914.0000 / 2049.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 4.0860 / 5.2798 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1147.0000 / 1286.0000 / 1388.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.1236 / 26.3412 | 0.0000 / 1.0000 | 0.0% / 7.1% | 0.0000 | 1150.0000 / 1288.0000 / 1403.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 7.5614 / 12.3354 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1120.0000 / 1273.0000 / 1380.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 23.2373 / 32.9364 | 1.0000 / 1.0000 | 7.1% / 7.1% | 0.0000 | 1185.0000 / 1302.0000 / 1400.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 31.0970 / 768.6453 | 1.0000 / 2.0000 | 7.1% / 14.3% | 0.0000 | 1683.0000 / 1926.0000 / 2038.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 33.0248 / 89.5040 | 2.0000 / 1.0000 | 14.3% / 7.1% | 0.0000 | 1188.0000 / 1334.0000 / 1420.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 36.9634 / 41.1678 | 1.0000 / 2.0000 | 7.1% / 14.3% | 0.0000 | 1136.0000 / 1285.0000 / 1392.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 32.9599 / 37.9314 | 2.0000 / 3.0000 | 14.3% / 21.4% | 0.0000 | 1098.0000 / 1271.0000 / 1430.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 31.6711 / 101.5431 | 4.0000 / 7.0000 | 28.6% / 50.0% | 0.0000 | 1134.0000 / 1286.0000 / 1351.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.940 (corr skip/tower=-0.544), h1=1.139 (corr skip/tower=-0.624), h2=0.849 (corr skip/tower=-0.427).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -96 (TimeSeriesSplit fold 5, 96 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-01-13T02:42:00 .. 2023-01-23T10:12:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6132, long_above 0.5048, short_below 0.4867, median 0.4945. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +11.18% | +7.90 | +6.16% | 1409 |
| buy and hold | +20.64% | +11.65 | +5.41% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -12.76% .. +15.16%) | +0.69% | +0.49 | | |

The random null enters at the strategy's rate (0.3403 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 88% of its seeds on net return, 88% on net Sharpe and 88% on gross return.
