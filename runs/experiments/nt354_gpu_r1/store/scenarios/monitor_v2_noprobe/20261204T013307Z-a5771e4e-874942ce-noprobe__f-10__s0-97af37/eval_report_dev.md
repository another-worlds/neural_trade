# Evaluation report - dev split - run `20261204T013307Z-a5771e4e-874942ce-noprobe__f-10__s0-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5859 | 0.7038 | 0.6840 |
| accuracy | 0.5207 | 0.5277 | 0.5300 |
| balanced accuracy | 0.5192 | 0.5229 | 0.5254 |
| precision (up) | 0.5255 | 0.5280 | 0.5311 |
| recall / sensitivity (up) | 0.6047 | 0.7262 | 0.7088 |
| specificity (down) | 0.4336 | 0.3196 | 0.3420 |
| F1 (up) | 0.5623 | 0.6114 | 0.6072 |
| MCC | 0.0389 | 0.0502 | 0.0547 |
| AUC | 0.5208 | 0.5282 | 0.5393 |
| AUC unmasked (every bar that moved, no deadband) | 0.5191 | 0.5195 | 0.5279 |
| Brier | 0.2496 | 0.2495 | 0.2492 |
| ECE (positive class) | 0.0112 | 0.0168 | 0.0182 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2666 / 2407 / 1843 / 1743 | 3607 / 3225 / 1515 / 1360 | 3739 / 3301 / 1716 / 1536 |
| Gaussian readout: calls up | 0.8277 | 0.7861 | 0.7846 |
| Gaussian readout: MCC | 0.0237 | 0.0238 | 0.0266 |
| Gaussian readout: AUC | 0.5246 | 0.5282 | 0.5165 |
| Gaussian readout: Brier | 0.2499 | 0.2495 | 0.2498 |
| Gaussian readout: ECE | 0.0130 | 0.0065 | 0.0131 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.29 | 154.32 | 178.54 |
| RMSE ($), raw heads | 126.89 | 155.57 | 183.73 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.30 | 101.66 | 118.16 |
| MAE ($), raw heads | 84.87 | 103.83 | 125.46 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0002 | 0.0013 | 0.0004 |
| skill vs zero, raw heads | -0.0255 | -0.0148 | -0.0585 |
| EV, served | 0.0001 | 0.0008 | -0.0001 |
| EV, raw heads | -0.0134 | -0.0106 | -0.0389 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0168 | 0.0296 | 0.0000 |
| corr, Spearman, raw heads | 0.0239 | 0.0224 | 0.0083 |
| mean predicted ($), served | 0.41 | 2.06 | 1.53 |
| mean predicted ($), raw heads | 17.03 | 15.33 | 31.59 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.8667 | 0.8164 | 0.8104 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0238 | 0.1346 | 0.0484 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.24 | 76.51 | 89.91 |
| CRPSS vs constant variance | 0.1475 | 0.1434 | 0.1302 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1468 | 6.3440 | 6.5204 |
| PIT KS | 0.0970 | 0.0863 | 0.1055 |
| var / err^2 Spearman | 0.3489 | 0.3329 | 0.3347 |
| coverage of the 90% interval | 0.8923 | 0.8845 | 0.8789 |
| width of the 90% interval ($) | 346.26 | 418.43 | 477.94 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0056 | [-0.0291, 0.0395] | NOISE |
| h1 | -0.0078 | [-0.0488, 0.0255] | NOISE |
| h2 | 0.0154 | [-0.0310, 0.0539] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.024 / h1 0.135 / h2 0.048) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5202 | 0.9739 | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.8360 | 0.1940 | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.4211 | 0.1718 | 0.3277 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6538 | 0.7714 | 0.7777 | 0.5891 |
| expected if the two signs were independent | 0.5893 | 0.6476 | 0.6290 | 0.4799 |

- P(up) unanimity (all three horizons call the same side): 0.8079

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0389 vs 0.0008 (+0.0381): beats (boot z +2.45) | 0.0502 vs 0.0176 (+0.0325): beats, noise (boot z +1.34) | 0.0547 vs 0.0411 (+0.0136): beats, noise (boot z +0.51) |
| logreg_lags | direction/auc | 0.5208 vs 0.5127 (+0.0081): beats, noise (boot z +1.83) | 0.5282 vs 0.5147 (+0.0135): beats, noise (boot z +1.91) | 0.5393 vs 0.5271 (+0.0123): beats, noise (boot z +1.30) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.96) | 0.2495 vs 0.2498 (+0.0004): beats, noise (DM z +1.10) | 0.2492 vs 0.2495 (+0.0003): beats, noise (DM z +1.00) |
| logreg_lags | direction/ece_pos | 0.0112 vs 0.0173 (+0.0061): beats, noise (boot z +0.53) | 0.0168 vs 0.0174 (+0.0006): beats, noise (boot z +0.06) | 0.0182 vs 0.0170 (-0.0012): does not beat, noise (boot z -0.13) |
| logreg_lags | direction/acc | 0.5207 vs 0.4986 (+0.0222): beats (DM z +2.38) | 0.5277 vs 0.5060 (+0.0216): beats, noise (DM z +1.43) | 0.5300 vs 0.5179 (+0.0121): beats, noise (DM z +0.77) |
| logreg_lags | direction/bal_acc | 0.5192 vs 0.5004 (+0.0188): beats (boot z +2.47) | 0.5229 vs 0.5086 (+0.0143): beats, noise (boot z +1.26) | 0.5254 vs 0.5202 (+0.0052): beats, noise (boot z +0.41) |
| contrarian | direction/mcc | 0.0389 vs 0.0009 (+0.0380): beats, noise (boot z +1.83) | 0.0502 vs 0.0099 (+0.0403): beats, noise (boot z +1.50) | 0.0547 vs 0.0239 (+0.0308): beats, noise (boot z +1.04) |
| contrarian | direction/auc | 0.5208 vs 0.5048 (+0.0160): beats, noise (boot z +1.87) | 0.5282 vs 0.5139 (+0.0143): beats, noise (boot z +1.58) | 0.5393 vs 0.5316 (+0.0078): beats, noise (boot z +0.72) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.43) | 0.2495 vs 0.2499 (+0.0004): beats, noise (DM z +1.30) | 0.2492 vs 0.2494 (+0.0002): beats, noise (DM z +0.59) |
| contrarian | direction/ece_pos | 0.0112 vs 0.0150 (+0.0037): beats, noise (boot z +0.35) | 0.0168 vs 0.0169 (+0.0001): beats, noise (boot z +0.01) | 0.0182 vs 0.0167 (-0.0015): does not beat, noise (boot z -0.15) |
| contrarian | direction/acc | 0.5207 vs 0.4976 (+0.0231): beats, noise (DM z +1.90) | 0.5277 vs 0.5015 (+0.0262): beats, noise (DM z +1.56) | 0.5300 vs 0.5075 (+0.0225): beats, noise (DM z +1.21) |
| contrarian | direction/bal_acc | 0.5192 vs 0.5004 (+0.0187): beats, noise (boot z +1.87) | 0.5229 vs 0.5048 (+0.0182): beats, noise (boot z +1.44) | 0.5254 vs 0.5114 (+0.0141): beats, noise (boot z +1.01) |
| class_prior | direction/mcc | 0.0389 vs 0.0000 (+0.0389): beats, noise (boot z +1.70) | 0.0502 vs 0.0000 (+0.0502): beats (boot z +2.11) | 0.0547 vs 0.0000 (+0.0547): beats (boot z +1.96) |
| class_prior | direction/auc | 0.5208 vs 0.5000 (+0.0208): beats, noise (boot z +1.46) | 0.5282 vs 0.5000 (+0.0282): beats, noise (boot z +1.86) | 0.5393 vs 0.5000 (+0.0393): beats (boot z +2.33) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.43) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.47) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +1.83) |
| class_prior | direction/ece_pos | 0.0112 vs 0.0131 (+0.0018): beats, noise (boot z +0.23) | 0.0168 vs 0.0150 (-0.0018): does not beat, noise (boot z -0.19) | 0.0182 vs 0.0157 (-0.0025): does not beat, noise (boot z -0.25) |
| class_prior | direction/acc | 0.5207 vs 0.4908 (+0.0299): beats, noise (DM z +1.48) | 0.5277 vs 0.4883 (+0.0394): beats, noise (DM z +1.51) | 0.5300 vs 0.4875 (+0.0426): beats, noise (DM z +1.53) |
| class_prior | direction/bal_acc | 0.5192 vs 0.5000 (+0.0192): beats, noise (boot z +1.70) | 0.5229 vs 0.5000 (+0.0229): beats (boot z +2.12) | 0.5254 vs 0.5000 (+0.0254): beats (boot z +1.97) |
| zero_delta | delta/rmse | 125.29 vs 125.30 (+0.01, +0.01%): beats, noise (DM z +1.37) | 154.32 vs 154.43 (+0.10, +0.07%): beats, noise (DM z +1.12) | 178.54 vs 178.57 (+0.04, +0.02%): beats, noise (DM z +0.58) |
| zero_delta | delta/mae | 82.30 vs 82.32 (+0.02, +0.02%): beats, noise (DM z +1.60) | 101.66 vs 101.69 (+0.04, +0.03%): beats, noise (DM z +0.44) | 118.16 vs 118.17 (+0.01, +0.01%): beats, noise (DM z +0.19) |
| mean_delta | delta/rmse | 125.29 vs 125.37 (+0.08, +0.07%): beats, noise (DM z +1.47) | 154.32 vs 154.55 (+0.23, +0.15%): beats, noise (DM z +1.48) | 178.54 vs 178.76 (+0.22, +0.13%): beats, noise (DM z +1.27) |
| mean_delta | delta/mae | 82.30 vs 82.39 (+0.09, +0.11%): beats, noise (DM z +1.69) | 101.66 vs 101.77 (+0.12, +0.12%): beats, noise (DM z +0.82) | 118.16 vs 118.30 (+0.14, +0.12%): beats, noise (DM z +0.86) |
| const_var | variance/crps | 62.24 vs 73.01 (+10.77, +14.75%): beats (DM z +32.36) | 76.51 vs 89.33 (+12.81, +14.34%): beats (DM z +23.32) | 89.91 vs 103.37 (+13.46, +13.02%): beats (DM z +21.82) |
| const_var | variance/nll | 6.1468 vs 6.4391 (+0.2922): beats (DM z +15.54) | 6.3440 vs 6.6337 (+0.2898): beats (DM z +12.21) | 6.5204 vs 6.7746 (+0.2541): beats (DM z +12.53) |
| const_var | variance/pit_ks | 0.0970 vs 0.1872 (+0.0902): beats (boot z +22.66) | 0.0863 vs 0.1888 (+0.1024): beats (boot z +14.37) | 0.1055 vs 0.1889 (+0.0833): beats (boot z +17.85) |
| const_var | variance/corr_var_err2_spearman | 0.3489 vs 0.0000 (+0.3489): beats (boot z +12.93) | 0.3329 vs 0.0000 (+0.3329): beats (boot z +11.34) | 0.3347 vs 0.0000 (+0.3347): beats (boot z +11.07) |
| rv_gauss | variance/crps | 62.24 vs 60.31 (-1.93, -3.20%): does not beat, significantly worse (DM z -8.88) | 76.51 vs 74.73 (-1.79, -2.39%): does not beat, significantly worse (DM z -5.60) | 89.91 vs 87.11 (-2.80, -3.21%): does not beat, significantly worse (DM z -6.18) |
| rv_gauss | variance/nll | 6.1468 vs 6.1853 (+0.0385): beats, noise (DM z +0.98) | 6.3440 vs 6.4271 (+0.0832): beats, noise (DM z +1.83) | 6.5204 vs 6.5912 (+0.0708): beats, noise (DM z +1.34) |
| rv_gauss | variance/pit_ks | 0.0970 vs 0.0285 (-0.0686): does not beat, significantly worse (boot z -8.23) | 0.0863 vs 0.0362 (-0.0501): does not beat, significantly worse (boot z -4.72) | 0.1055 vs 0.0405 (-0.0650): does not beat, significantly worse (boot z -5.74) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3489 vs 0.3612 (-0.0123): does not beat, noise (boot z -1.53) | 0.3329 vs 0.3506 (-0.0177): does not beat, noise (boot z -1.86) | 0.3347 vs 0.3413 (-0.0066): does not beat, noise (boot z -0.74) |
| har | variance/crps | 62.24 vs 60.06 (-2.18, -3.63%): does not beat, significantly worse (DM z -10.09) | 76.51 vs 74.29 (-2.22, -2.99%): does not beat, significantly worse (DM z -7.07) | 89.91 vs 86.52 (-3.38, -3.91%): does not beat, significantly worse (DM z -8.00) |
| har | variance/nll | 6.1468 vs 6.1874 (+0.0405): beats, noise (DM z +0.78) | 6.3440 vs 6.3925 (+0.0486): beats, noise (DM z +0.96) | 6.5204 vs 6.5343 (+0.0139): beats, noise (DM z +0.27) |
| har | variance/pit_ks | 0.0970 vs 0.0277 (-0.0693): does not beat, significantly worse (boot z -8.26) | 0.0863 vs 0.0310 (-0.0553): does not beat, significantly worse (boot z -5.26) | 0.1055 vs 0.0331 (-0.0725): does not beat, significantly worse (boot z -6.50) |
| har | variance/corr_var_err2_spearman | 0.3489 vs 0.3674 (-0.0185): does not beat, significantly worse (boot z -2.68) | 0.3329 vs 0.3568 (-0.0239): does not beat, significantly worse (boot z -2.56) | 0.3347 vs 0.3464 (-0.0117): does not beat, noise (boot z -1.26) |

## Backtest (costs included)

- n_trades: 404
- total_return: 0.0088
- sharpe_net: 1.4859
- sharpe_gross: 1.4859
- sortino: 2.0583
- max_drawdown: 0.0289
- hit_rate: 0.5965
- hit_rate_gross: 0.5965
- profit_factor: 1.0327
- avg_hold_bars: 10.4010
- exposure: 0.2829
- turnover: 818.5101
- fees_paid: 0.0000
- traded_notional: 8185086.8912
- breakeven_cost_bps: 0.2145
- gross_edge_per_trade_bps: 0.2337
- costs_paid: 0.0000
- gross_pnl: 87.7979
- net_pnl: 87.7979

## Training health

4 epoch(s). Pre-clip gradient norm maximum over the run: main 30.9597, indicator 14.3171 (clip 20).
Clipped steps over the run: main 1.0000, indicator 0.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9597 / 14.3171 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.4123 / 1.0947 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.2286 / 2.4672 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.8213 / 11.8198 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.981 (corr skip/tower=0.398), h1=0.955 (corr skip/tower=0.274), h2=0.944 (corr skip/tower=0.372).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4733, long_above 0.5162, short_below 0.4828, median 0.5036. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.88% | +1.49 | +2.89% | 404 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.48% .. +3.90%) | +0.03% | +0.05 | | |

The random null enters at the strategy's rate (0.0379 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 58% of its seeds on net return, 55% on net Sharpe and 58% on gross return.
