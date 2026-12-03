# Evaluation report - dev split - run `20261203T153645Z-31e4106a-f4bc6c8b-noprobe__f-10__s0-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5886 | 0.6977 | 0.6793 |
| accuracy | 0.5200 | 0.5274 | 0.5326 |
| balanced accuracy | 0.5184 | 0.5227 | 0.5282 |
| precision (up) | 0.5248 | 0.5280 | 0.5333 |
| recall / sensitivity (up) | 0.6067 | 0.7200 | 0.7067 |
| specificity (down) | 0.4301 | 0.3255 | 0.3496 |
| F1 (up) | 0.5628 | 0.6092 | 0.6079 |
| MCC | 0.0374 | 0.0495 | 0.0603 |
| AUC | 0.5210 | 0.5287 | 0.5401 |
| AUC unmasked (every bar that moved, no deadband) | 0.5193 | 0.5198 | 0.5286 |
| Brier | 0.2496 | 0.2495 | 0.2491 |
| ECE (positive class) | 0.0105 | 0.0166 | 0.0209 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2675 / 2422 / 1828 / 1734 | 3576 / 3197 / 1543 / 1391 | 3728 / 3263 / 1754 / 1547 |
| Gaussian readout: calls up | 0.8346 | 0.7962 | 0.7877 |
| Gaussian readout: MCC | 0.0231 | 0.0359 | 0.0361 |
| Gaussian readout: AUC | 0.5249 | 0.5307 | 0.5193 |
| Gaussian readout: Brier | 0.2498 | 0.2494 | 0.2498 |
| Gaussian readout: ECE | 0.0105 | 0.0111 | 0.0163 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.27 | 154.33 | 178.53 |
| RMSE ($), raw heads | 127.05 | 155.87 | 183.75 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.28 | 101.65 | 118.15 |
| MAE ($), raw heads | 85.15 | 104.26 | 125.58 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0005 | 0.0012 | 0.0005 |
| skill vs zero, raw heads | -0.0282 | -0.0188 | -0.0588 |
| EV, served | 0.0002 | 0.0006 | -0.0001 |
| EV, raw heads | -0.0138 | -0.0122 | -0.0374 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0174 | 0.0267 | 0.0028 |
| corr, Spearman, raw heads | 0.0233 | 0.0252 | 0.0114 |
| mean predicted ($), served | 0.89 | 2.23 | 1.77 |
| mean predicted ($), raw heads | 18.22 | 17.65 | 32.67 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.8720 | 0.8269 | 0.8159 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0488 | 0.1266 | 0.0543 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.13 | 76.33 | 89.84 |
| CRPSS vs constant variance | 0.1490 | 0.1455 | 0.1309 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1434 | 6.3399 | 6.5195 |
| PIT KS | 0.0943 | 0.0828 | 0.1043 |
| var / err^2 Spearman | 0.3508 | 0.3358 | 0.3354 |
| coverage of the 90% interval | 0.8919 | 0.8848 | 0.8788 |
| width of the 90% interval ($) | 346.41 | 418.65 | 477.98 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0085 | [-0.0250, 0.0430] | NOISE |
| h1 | -0.0077 | [-0.0488, 0.0254] | NOISE |
| h2 | 0.0121 | [-0.0351, 0.0501] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.049 / h1 0.127 / h2 0.054) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5772 | 0.9459 | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.8309 | 0.2621 | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.4732 | 0.2204 | 0.3277 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6565 | 0.7677 | 0.7783 | 0.5943 |
| expected if the two signs were independent | 0.5932 | 0.6489 | 0.6277 | 0.4851 |

- P(up) unanimity (all three horizons call the same side): 0.8137

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0374 vs 0.0008 (+0.0367): beats (boot z +2.34) | 0.0495 vs 0.0176 (+0.0319): beats, noise (boot z +1.35) | 0.0603 vs 0.0411 (+0.0192): beats, noise (boot z +0.73) |
| logreg_lags | direction/auc | 0.5210 vs 0.5127 (+0.0082): beats, noise (boot z +1.85) | 0.5287 vs 0.5147 (+0.0140): beats (boot z +2.01) | 0.5401 vs 0.5271 (+0.0131): beats, noise (boot z +1.39) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.98) | 0.2495 vs 0.2498 (+0.0004): beats, noise (DM z +1.13) | 0.2491 vs 0.2495 (+0.0003): beats, noise (DM z +1.04) |
| logreg_lags | direction/ece_pos | 0.0105 vs 0.0173 (+0.0068): beats, noise (boot z +0.61) | 0.0166 vs 0.0174 (+0.0008): beats, noise (boot z +0.08) | 0.0209 vs 0.0170 (-0.0038): does not beat, noise (boot z -0.39) |
| logreg_lags | direction/acc | 0.5200 vs 0.4986 (+0.0215): beats (DM z +2.29) | 0.5274 vs 0.5060 (+0.0213): beats, noise (DM z +1.44) | 0.5326 vs 0.5179 (+0.0148): beats, noise (DM z +0.95) |
| logreg_lags | direction/bal_acc | 0.5184 vs 0.5004 (+0.0180): beats (boot z +2.36) | 0.5227 vs 0.5086 (+0.0141): beats, noise (boot z +1.26) | 0.5282 vs 0.5202 (+0.0080): beats, noise (boot z +0.63) |
| contrarian | direction/mcc | 0.0374 vs 0.0009 (+0.0365): beats, noise (boot z +1.76) | 0.0495 vs 0.0099 (+0.0396): beats, noise (boot z +1.49) | 0.0603 vs 0.0239 (+0.0365): beats, noise (boot z +1.24) |
| contrarian | direction/auc | 0.5210 vs 0.5048 (+0.0162): beats, noise (boot z +1.88) | 0.5287 vs 0.5139 (+0.0148): beats, noise (boot z +1.63) | 0.5401 vs 0.5316 (+0.0086): beats, noise (boot z +0.79) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.44) | 0.2495 vs 0.2499 (+0.0005): beats, noise (DM z +1.32) | 0.2491 vs 0.2494 (+0.0002): beats, noise (DM z +0.61) |
| contrarian | direction/ece_pos | 0.0105 vs 0.0150 (+0.0045): beats, noise (boot z +0.43) | 0.0166 vs 0.0169 (+0.0003): beats, noise (boot z +0.03) | 0.0209 vs 0.0167 (-0.0042): does not beat, noise (boot z -0.38) |
| contrarian | direction/acc | 0.5200 vs 0.4976 (+0.0224): beats, noise (DM z +1.83) | 0.5274 vs 0.5015 (+0.0259): beats, noise (DM z +1.57) | 0.5326 vs 0.5075 (+0.0252): beats, noise (DM z +1.37) |
| contrarian | direction/bal_acc | 0.5184 vs 0.5004 (+0.0180): beats, noise (boot z +1.80) | 0.5227 vs 0.5048 (+0.0180): beats, noise (boot z +1.44) | 0.5282 vs 0.5114 (+0.0168): beats, noise (boot z +1.21) |
| class_prior | direction/mcc | 0.0374 vs 0.0000 (+0.0374): beats, noise (boot z +1.62) | 0.0495 vs 0.0000 (+0.0495): beats (boot z +2.08) | 0.0603 vs 0.0000 (+0.0603): beats (boot z +2.17) |
| class_prior | direction/auc | 0.5210 vs 0.5000 (+0.0210): beats, noise (boot z +1.47) | 0.5287 vs 0.5000 (+0.0287): beats, noise (boot z +1.90) | 0.5401 vs 0.5000 (+0.0401): beats (boot z +2.38) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.43) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.50) | 0.2491 vs 0.2501 (+0.0009): beats, noise (DM z +1.86) |
| class_prior | direction/ece_pos | 0.0105 vs 0.0131 (+0.0026): beats, noise (boot z +0.34) | 0.0166 vs 0.0150 (-0.0016): does not beat, noise (boot z -0.18) | 0.0209 vs 0.0157 (-0.0052): does not beat, noise (boot z -0.47) |
| class_prior | direction/acc | 0.5200 vs 0.4908 (+0.0292): beats, noise (DM z +1.44) | 0.5274 vs 0.4883 (+0.0390): beats, noise (DM z +1.51) | 0.5326 vs 0.4875 (+0.0452): beats, noise (DM z +1.63) |
| class_prior | direction/bal_acc | 0.5184 vs 0.5000 (+0.0184): beats, noise (boot z +1.62) | 0.5227 vs 0.5000 (+0.0227): beats (boot z +2.09) | 0.5282 vs 0.5000 (+0.0282): beats (boot z +2.17) |
| zero_delta | delta/rmse | 125.27 vs 125.30 (+0.03, +0.02%): beats, noise (DM z +1.29) | 154.33 vs 154.43 (+0.10, +0.06%): beats, noise (DM z +1.07) | 178.53 vs 178.57 (+0.04, +0.03%): beats, noise (DM z +0.65) |
| zero_delta | delta/mae | 82.28 vs 82.32 (+0.04, +0.04%): beats, noise (DM z +1.50) | 101.65 vs 101.69 (+0.04, +0.04%): beats, noise (DM z +0.52) | 118.15 vs 118.17 (+0.02, +0.02%): beats, noise (DM z +0.29) |
| mean_delta | delta/rmse | 125.27 vs 125.37 (+0.10, +0.08%): beats, noise (DM z +1.51) | 154.33 vs 154.55 (+0.22, +0.14%): beats, noise (DM z +1.44) | 178.53 vs 178.76 (+0.23, +0.13%): beats, noise (DM z +1.28) |
| mean_delta | delta/mae | 82.28 vs 82.39 (+0.11, +0.13%): beats, noise (DM z +1.67) | 101.65 vs 101.77 (+0.12, +0.12%): beats, noise (DM z +0.86) | 118.15 vs 118.30 (+0.15, +0.13%): beats, noise (DM z +0.87) |
| const_var | variance/crps | 62.13 vs 73.01 (+10.88, +14.90%): beats (DM z +32.58) | 76.33 vs 89.33 (+13.00, +14.55%): beats (DM z +23.45) | 89.84 vs 103.37 (+13.53, +13.09%): beats (DM z +22.08) |
| const_var | variance/nll | 6.1434 vs 6.4391 (+0.2957): beats (DM z +15.56) | 6.3399 vs 6.6337 (+0.2938): beats (DM z +11.95) | 6.5195 vs 6.7746 (+0.2551): beats (DM z +12.59) |
| const_var | variance/pit_ks | 0.0943 vs 0.1872 (+0.0929): beats (boot z +20.24) | 0.0828 vs 0.1888 (+0.1060): beats (boot z +14.25) | 0.1043 vs 0.1889 (+0.0845): beats (boot z +17.42) |
| const_var | variance/corr_var_err2_spearman | 0.3508 vs 0.0000 (+0.3508): beats (boot z +13.04) | 0.3358 vs 0.0000 (+0.3358): beats (boot z +11.50) | 0.3354 vs 0.0000 (+0.3354): beats (boot z +11.05) |
| rv_gauss | variance/crps | 62.13 vs 60.31 (-1.82, -3.02%): does not beat, significantly worse (DM z -8.48) | 76.33 vs 74.73 (-1.60, -2.14%): does not beat, significantly worse (DM z -5.17) | 89.84 vs 87.11 (-2.73, -3.13%): does not beat, significantly worse (DM z -6.03) |
| rv_gauss | variance/nll | 6.1434 vs 6.1853 (+0.0419): beats, noise (DM z +1.08) | 6.3399 vs 6.4271 (+0.0872): beats, noise (DM z +1.96) | 6.5195 vs 6.5912 (+0.0717): beats, noise (DM z +1.36) |
| rv_gauss | variance/pit_ks | 0.0943 vs 0.0285 (-0.0658): does not beat, significantly worse (boot z -7.54) | 0.0828 vs 0.0362 (-0.0466): does not beat, significantly worse (boot z -4.32) | 0.1043 vs 0.0405 (-0.0638): does not beat, significantly worse (boot z -5.60) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3508 vs 0.3612 (-0.0104): does not beat, noise (boot z -1.33) | 0.3358 vs 0.3506 (-0.0148): does not beat, noise (boot z -1.61) | 0.3354 vs 0.3413 (-0.0059): does not beat, noise (boot z -0.64) |
| har | variance/crps | 62.13 vs 60.06 (-2.07, -3.45%): does not beat, significantly worse (DM z -9.72) | 76.33 vs 74.29 (-2.03, -2.74%): does not beat, significantly worse (DM z -6.65) | 89.84 vs 86.52 (-3.32, -3.83%): does not beat, significantly worse (DM z -7.87) |
| har | variance/nll | 6.1434 vs 6.1874 (+0.0440): beats, noise (DM z +0.85) | 6.3399 vs 6.3925 (+0.0526): beats, noise (DM z +1.06) | 6.5195 vs 6.5343 (+0.0149): beats, noise (DM z +0.28) |
| har | variance/pit_ks | 0.0943 vs 0.0277 (-0.0666): does not beat, significantly worse (boot z -7.57) | 0.0828 vs 0.0310 (-0.0518): does not beat, significantly worse (boot z -4.85) | 0.1043 vs 0.0331 (-0.0713): does not beat, significantly worse (boot z -6.36) |
| har | variance/corr_var_err2_spearman | 0.3508 vs 0.3674 (-0.0166): does not beat, significantly worse (boot z -2.46) | 0.3358 vs 0.3568 (-0.0210): does not beat, significantly worse (boot z -2.30) | 0.3354 vs 0.3464 (-0.0110): does not beat, noise (boot z -1.16) |

## Backtest (costs included)

- n_trades: 401
- total_return: -0.0017
- sharpe_net: -0.1528
- sharpe_gross: -0.1528
- sortino: -0.2102
- max_drawdown: 0.0335
- hit_rate: 0.5910
- hit_rate_gross: 0.5910
- profit_factor: 0.9938
- avg_hold_bars: 10.4589
- exposure: 0.2824
- turnover: 807.9234
- fees_paid: 0.0000
- traded_notional: 8079119.9243
- breakeven_cost_bps: -0.0420
- gross_edge_per_trade_bps: -0.0247
- costs_paid: 0.0000
- gross_pnl: -16.9537
- net_pnl: -16.9537

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.3105, indicator 181.6200 (clip 20).
Clipped steps over the run: main 2.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9597 / 14.3171 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.5205 / 3.9349 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.4013 / 14.4414 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.3914 / 3.4904 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.6009 / 181.6200 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3556.0000 / 3857.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.0101 / 17.4544 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3642.0000 / 3841.0000 / 4029.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 31.3105 / 119.7758 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3744.0000 / 4002.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 19.0984 / 41.3980 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3617.0000 / 3836.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.981 (corr skip/tower=0.410), h1=0.958 (corr skip/tower=0.300), h2=0.944 (corr skip/tower=0.384).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4686, long_above 0.5161, short_below 0.4828, median 0.5036. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.17% | -0.15 | +3.35% | 401 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.47% .. +3.99%) | +0.02% | +0.03 | | |

The random null enters at the strategy's rate (0.0376 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 44% of its seeds on net return, 44% on net Sharpe and 44% on gross return.
