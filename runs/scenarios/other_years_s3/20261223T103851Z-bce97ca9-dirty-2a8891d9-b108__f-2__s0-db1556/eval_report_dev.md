# Evaluation report - dev split - run `20261223T103851Z-bce97ca9-dirty-2a8891d9-b108__f-2__s0-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12464 | 12959 | 13125 |
| n_eff of the scored moves (n scored // bars ahead) | 1246 | 863 | 656 |
| true up-rate | 0.4923 | 0.4939 | 0.4953 |
| calls up (predicted up-rate) | 0.3892 | 0.3601 | 0.3561 |
| accuracy | 0.5152 | 0.5151 | 0.5201 |
| balanced accuracy | 0.5135 | 0.5134 | 0.5187 |
| precision (up) | 0.5096 | 0.5125 | 0.5216 |
| recall / sensitivity (up) | 0.4029 | 0.3737 | 0.3750 |
| specificity (down) | 0.6241 | 0.6531 | 0.6624 |
| F1 (up) | 0.4500 | 0.4322 | 0.4363 |
| MCC | 0.0276 | 0.0279 | 0.0391 |
| AUC | 0.5345 | 0.5322 | 0.5383 |
| AUC unmasked (every bar that moved, no deadband) | 0.5290 | 0.5312 | 0.5340 |
| Brier | 0.2490 | 0.2490 | 0.2488 |
| ECE (positive class) | 0.0069 | 0.0046 | 0.0009 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0077 | 0.0061 | 0.0047 |
| TP / FP / TN / FN | 2472 / 2379 / 3949 / 3664 | 2392 / 2275 / 4283 / 4009 | 2438 / 2236 / 4388 / 4063 |
| Gaussian readout: calls up | 0.3538 | 0.3147 | 0.3352 |
| Gaussian readout: MCC | 0.0114 | 0.0341 | 0.0254 |
| Gaussian readout: AUC | 0.5064 | 0.5163 | 0.5107 |
| Gaussian readout: Brier | 0.2500 | 0.2497 | 0.2501 |
| Gaussian readout: ECE | 0.0133 | 0.0062 | 0.0111 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 179.98 | 215.42 | 246.15 |
| RMSE ($), raw heads | 181.88 | 220.95 | 252.69 |
| RMSE ($), zero prediction | 179.77 | 215.33 | 246.07 |
| MAE ($), served | 129.19 | 155.67 | 179.45 |
| MAE ($), raw heads | 130.60 | 159.93 | 185.42 |
| MAE ($), zero prediction | 129.20 | 155.76 | 179.33 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0023 | -0.0008 | -0.0007 |
| skill vs zero, raw heads | -0.0237 | -0.0528 | -0.0546 |
| EV, served | -0.0024 | -0.0009 | -0.0007 |
| EV, raw heads | -0.0231 | -0.0467 | -0.0510 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0049 | -0.0057 | 0.0235 |
| corr, Spearman, raw heads | -0.0045 | 0.0169 | 0.0143 |
| mean predicted ($), served | -1.83 | -2.28 | -4.18 |
| mean predicted ($), raw heads | -6.07 | -19.06 | -17.63 |
| mean realised ($) | -1.41 | -2.01 | -2.70 |
| share predicted up, raw heads | 0.3508 | 0.3097 | 0.3315 |
| share realised up | 0.4923 | 0.4953 | 0.4942 |
| shrink beta (served = beta x raw, fit on cal) | 0.3004 | 0.1196 | 0.2371 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 94.24 | 113.66 | 131.13 |
| CRPSS vs constant variance | 0.0360 | 0.0383 | 0.0363 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0359 | 0.0361 | 0.0339 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0303 | 0.0302 | 0.0277 |
| NLL | 6.5891 | 6.7760 | 6.9046 |
| PIT KS | 0.0153 | 0.0164 | 0.0288 |
| var / err^2 Spearman | 0.1845 | 0.1755 | 0.1801 |
| coverage of the 90% interval | 0.9071 | 0.9082 | 0.9024 |
| width of the 90% interval ($) | 587.46 | 716.23 | 827.65 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0536 | [0.0207, 0.0869] | WORKS |
| h1 | 0.0553 | [0.0173, 0.0942] | WORKS |
| h2 | 0.0599 | [0.0146, 0.1010] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.300 / h1 0.120 / h2 0.237) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8416 | 0.2885 | 0.5837 |
| abs(d h1) <= abs(d h2) | 0.7356 | 0.9304 | 0.5656 |
| full chain h0 <= h1 <= h2 | 0.5969 | 0.2497 | 0.2916 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6116 | 0.6852 | 0.7078 | 0.5342 |
| expected if the two signs were independent | 0.5355 | 0.5572 | 0.5509 | 0.4154 |

- P(up) unanimity (all three horizons call the same side): 0.8528

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0276 vs 0.0352 (-0.0076): does not beat, noise (boot z -0.59) | 0.0279 vs 0.0438 (-0.0159): does not beat, noise (boot z -1.00) | 0.0391 vs 0.0522 (-0.0130): does not beat, noise (boot z -0.63) |
| logreg_lags | direction/auc | 0.5345 vs 0.5359 (-0.0013): does not beat, noise (boot z -0.72) | 0.5322 vs 0.5332 (-0.0011): does not beat, noise (boot z -0.48) | 0.5383 vs 0.5404 (-0.0021): does not beat, noise (boot z -0.46) |
| logreg_lags | direction/brier | 0.2490 vs 0.2489 (-0.0001): does not beat, noise (DM z -0.28) | 0.2490 vs 0.2491 (+0.0000): beats, noise (DM z +0.09) | 0.2488 vs 0.2488 (+0.0000): beats, noise (DM z +0.01) |
| logreg_lags | direction/ece_pos | 0.0069 vs 0.0087 (+0.0017): beats, noise (boot z +0.21) | 0.0046 vs 0.0144 (+0.0098): beats, noise (boot z +0.91) | 0.0009 vs 0.0181 (+0.0173): beats, noise (boot z +1.41) |
| logreg_lags | direction/acc | 0.5152 vs 0.5189 (-0.0038): does not beat, noise (DM z -0.57) | 0.5151 vs 0.5211 (-0.0060): does not beat, noise (DM z -0.73) | 0.5201 vs 0.5228 (-0.0027): does not beat, noise (DM z -0.26) |
| logreg_lags | direction/bal_acc | 0.5135 vs 0.5147 (-0.0013): does not beat, noise (boot z -0.22) | 0.5134 vs 0.5174 (-0.0041): does not beat, noise (boot z -0.57) | 0.5187 vs 0.5198 (-0.0010): does not beat, noise (boot z -0.12) |
| contrarian | direction/mcc | 0.0276 vs -0.0510 (+0.0786): beats (boot z +2.80) | 0.0279 vs 0.0610 (-0.0331): does not beat, noise (boot z -1.41) | 0.0391 vs 0.0656 (-0.0264): does not beat, noise (boot z -1.09) |
| contrarian | direction/auc | 0.5345 vs 0.4609 (+0.0736): beats (boot z +4.44) | 0.5322 vs 0.5543 (-0.0221): does not beat, noise (boot z -1.46) | 0.5383 vs 0.5655 (-0.0272): does not beat, noise (boot z -1.89) |
| contrarian | direction/brier | 0.2490 vs 0.2501 (+0.0011): beats, noise (DM z +1.96) | 0.2490 vs 0.2491 (+0.0001): beats, noise (DM z +0.20) | 0.2488 vs 0.2482 (-0.0006): does not beat, noise (DM z -1.22) |
| contrarian | direction/ece_pos | 0.0069 vs 0.0272 (+0.0202): beats, noise (boot z +1.93) | 0.0046 vs 0.0232 (+0.0186): beats, noise (boot z +1.71) | 0.0009 vs 0.0208 (+0.0200): beats, noise (boot z +1.81) |
| contrarian | direction/acc | 0.5152 vs 0.4738 (+0.0414): beats (DM z +2.77) | 0.5151 vs 0.5301 (-0.0150): does not beat, noise (DM z -1.37) | 0.5201 vs 0.5330 (-0.0130): does not beat, noise (DM z -1.17) |
| contrarian | direction/bal_acc | 0.5135 vs 0.4772 (+0.0362): beats (boot z +2.74) | 0.5134 vs 0.5275 (-0.0141): does not beat, noise (boot z -1.29) | 0.5187 vs 0.5320 (-0.0133): does not beat, noise (boot z -1.14) |
| class_prior | direction/mcc | 0.0276 vs 0.0000 (+0.0276): beats, noise (boot z +1.41) | 0.0279 vs 0.0000 (+0.0279): beats, noise (boot z +1.28) | 0.0391 vs 0.0000 (+0.0391): beats, noise (boot z +1.59) |
| class_prior | direction/auc | 0.5345 vs 0.5000 (+0.0345): beats (boot z +2.91) | 0.5322 vs 0.5000 (+0.0322): beats (boot z +2.36) | 0.5383 vs 0.5000 (+0.0383): beats (boot z +2.47) |
| class_prior | direction/brier | 0.2490 vs 0.2500 (+0.0010): beats, noise (DM z +1.81) | 0.2490 vs 0.2500 (+0.0009): beats, noise (DM z +1.74) | 0.2488 vs 0.2500 (+0.0012): beats, noise (DM z +1.87) |
| class_prior | direction/ece_pos | 0.0069 vs 0.0083 (+0.0014): beats, noise (boot z +0.19) | 0.0046 vs 0.0022 (-0.0025): does not beat, noise (boot z -0.42) | 0.0009 vs 0.0010 (+0.0001): beats, noise (boot z +0.02) |
| class_prior | direction/acc | 0.5152 vs 0.4923 (+0.0229): beats, noise (DM z +1.40) | 0.5151 vs 0.5061 (+0.0090): beats, noise (DM z +0.65) | 0.5201 vs 0.5047 (+0.0154): beats, noise (DM z +0.96) |
| class_prior | direction/bal_acc | 0.5135 vs 0.5000 (+0.0135): beats, noise (boot z +1.41) | 0.5134 vs 0.5000 (+0.0134): beats, noise (boot z +1.28) | 0.5187 vs 0.5000 (+0.0187): beats, noise (boot z +1.60) |
| zero_delta | delta/rmse | 179.98 vs 179.77 (-0.21, -0.12%): does not beat, noise (DM z -1.27) | 215.42 vs 215.33 (-0.09, -0.04%): does not beat, noise (DM z -0.58) | 246.15 vs 246.07 (-0.08, -0.03%): does not beat, noise (DM z -0.20) |
| zero_delta | delta/mae | 129.19 vs 129.20 (+0.01, +0.01%): beats, noise (DM z +0.10) | 155.67 vs 155.76 (+0.09, +0.06%): beats, noise (DM z +0.73) | 179.45 vs 179.33 (-0.12, -0.07%): does not beat, noise (DM z -0.37) |
| mean_delta | delta/rmse | 179.98 vs 179.77 (-0.20, -0.11%): does not beat, noise (DM z -1.21) | 215.42 vs 215.35 (-0.08, -0.04%): does not beat, noise (DM z -0.48) | 246.15 vs 246.09 (-0.06, -0.02%): does not beat, noise (DM z -0.15) |
| mean_delta | delta/mae | 129.19 vs 129.21 (+0.03, +0.02%): beats, noise (DM z +0.18) | 155.67 vs 155.77 (+0.10, +0.07%): beats, noise (DM z +0.76) | 179.45 vs 179.35 (-0.10, -0.06%): does not beat, noise (DM z -0.30) |
| const_var | variance/crps | 94.24 vs 97.76 (+3.52, +3.60%): beats (DM z +10.71) | 113.66 vs 118.19 (+4.53, +3.83%): beats (DM z +9.31) | 131.13 vs 136.07 (+4.94, +3.63%): beats (DM z +7.92) |
| const_var | variance/nll | 6.5891 vs 6.6392 (+0.0501): beats (DM z +2.61) | 6.7760 vs 6.8272 (+0.0513): beats (DM z +2.38) | 6.9046 vs 6.9651 (+0.0605): beats (DM z +3.08) |
| const_var | variance/pit_ks | 0.0153 vs 0.0918 (+0.0765): beats (boot z +13.57) | 0.0164 vs 0.0982 (+0.0817): beats (boot z +13.77) | 0.0288 vs 0.0927 (+0.0639): beats (boot z +8.99) |
| const_var | variance/corr_var_err2_spearman | 0.1845 vs 0.0000 (+0.1845): beats (boot z +8.81) | 0.1755 vs 0.0000 (+0.1755): beats (boot z +7.72) | 0.1801 vs 0.0000 (+0.1801): beats (boot z +7.22) |
| rv_gauss | variance/crps | 94.24 vs 94.79 (+0.56, +0.59%): beats (DM z +3.12) | 113.66 vs 114.62 (+0.96, +0.84%): beats (DM z +4.12) | 131.13 vs 132.29 (+1.17, +0.88%): beats (DM z +3.16) |
| rv_gauss | variance/nll | 6.5891 vs 6.6113 (+0.0222): beats, noise (DM z +1.75) | 6.7760 vs 6.8095 (+0.0335): beats (DM z +2.56) | 6.9046 vs 6.9600 (+0.0554): beats (DM z +3.31) |
| rv_gauss | variance/pit_ks | 0.0153 vs 0.0234 (+0.0081): beats, noise (boot z +1.66) | 0.0164 vs 0.0261 (+0.0097): beats, noise (boot z +1.70) | 0.0288 vs 0.0241 (-0.0048): does not beat, noise (boot z -0.52) |
| rv_gauss | variance/corr_var_err2_spearman | 0.1845 vs 0.1620 (+0.0224): beats, noise (boot z +1.87) | 0.1755 vs 0.1415 (+0.0341): beats (boot z +2.73) | 0.1801 vs 0.1285 (+0.0516): beats (boot z +3.67) |
| har | variance/crps | 94.24 vs 94.25 (+0.01, +0.01%): beats, noise (DM z +0.09) | 113.66 vs 113.92 (+0.26, +0.23%): beats, noise (DM z +1.34) | 131.13 vs 131.45 (+0.33, +0.25%): beats, noise (DM z +1.14) |
| har | variance/nll | 6.5891 vs 6.5666 (-0.0225): does not beat, significantly worse (DM z -2.07) | 6.7760 vs 6.7646 (-0.0114): does not beat, noise (DM z -1.07) | 6.9046 vs 6.9115 (+0.0070): beats, noise (DM z +0.72) |
| har | variance/pit_ks | 0.0153 vs 0.0254 (+0.0101): beats (boot z +2.45) | 0.0164 vs 0.0289 (+0.0125): beats (boot z +2.91) | 0.0288 vs 0.0271 (-0.0017): does not beat, noise (boot z -0.25) |
| har | variance/corr_var_err2_spearman | 0.1845 vs 0.1946 (-0.0101): does not beat, noise (boot z -0.83) | 0.1755 vs 0.1774 (-0.0018): does not beat, noise (boot z -0.12) | 0.1801 vs 0.1599 (+0.0202): beats, noise (boot z +1.26) |

## Backtest (costs included)

- n_trades: 293
- total_return: 0.0227
- sharpe_net: 1.8424
- sharpe_gross: 1.8424
- sortino: 2.5693
- max_drawdown: 0.0848
- hit_rate: 0.5392
- hit_rate_gross: 0.5392
- profit_factor: 1.0461
- avg_hold_bars: 13.6143
- exposure: 0.2686
- turnover: 611.0917
- fees_paid: 0.0000
- traded_notional: 6110685.2314
- breakeven_cost_bps: 0.7434
- gross_edge_per_trade_bps: 0.8628
- costs_paid: 0.0000
- gross_pnl: 227.1277
- net_pnl: 227.1277

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 150.3690, indicator 277.5312 (clip 20).
Clipped steps over the run: main 17.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 150.3690 / 132.1514 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 4618.0000 / 4734.0000 / 4776.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.2065 / 9.2100 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4616.0000 / 4752.0000 / 4784.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.9154 / 12.9529 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4631.0000 / 4730.0000 / 4774.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.1157 / 72.3883 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 5583.0000 / 5647.0000 / 5756.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 40.6429 / 35.3472 | 6.0000 / 3.0000 | 14.0% / 7.0% | 0.0000 | 4604.0000 / 4720.0000 / 4791.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 68.6090 / 277.5312 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 4632.0000 / 4698.0000 / 4787.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 27.1269 / 74.4224 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 4849.0000 / 4921.0000 / 4965.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 27.0201 / 50.4551 | 4.0000 / 3.0000 | 9.3% / 7.0% | 0.0000 | 4621.0000 / 4750.0000 / 4769.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.968 (corr skip/tower=0.184), h1=0.971 (corr skip/tower=0.165), h2=0.879 (corr skip/tower=0.372).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2021-03-18T19:48:00 .. 2021-03-29T03:18:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5859, long_above 0.5325, short_below 0.4634, median 0.4935. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.27% | +1.84 | +8.48% | 293 |
| buy and hold | -4.21% | -1.51 | +15.79% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.24% .. +10.90%) | +0.02% | +0.03 | | |

The random null enters at the strategy's rate (0.0270 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 63% of its seeds on net return, 63% on net Sharpe and 63% on gross return.
