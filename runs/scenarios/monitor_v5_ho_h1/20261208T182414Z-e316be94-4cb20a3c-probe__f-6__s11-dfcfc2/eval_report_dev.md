# Evaluation report - dev split - run `20261208T182414Z-e316be94-4cb20a3c-probe__f-6__s11-dfcfc2`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8785 | 9751 | 10467 |
| n_eff of the scored moves (n scored // bars ahead) | 878 | 650 | 523 |
| true up-rate | 0.4921 | 0.4918 | 0.4859 |
| calls up (predicted up-rate) | 0.1942 | 0.1804 | 0.1603 |
| accuracy | 0.5188 | 0.5251 | 0.5219 |
| balanced accuracy | 0.5140 | 0.5199 | 0.5124 |
| precision (up) | 0.5281 | 0.5469 | 0.5244 |
| recall / sensitivity (up) | 0.2084 | 0.2006 | 0.1730 |
| specificity (down) | 0.8196 | 0.8392 | 0.8517 |
| F1 (up) | 0.2989 | 0.2935 | 0.2602 |
| MCC | 0.0354 | 0.0517 | 0.0337 |
| AUC | 0.5077 | 0.5078 | 0.5010 |
| AUC unmasked (every bar that moved, no deadband) | 0.5058 | 0.5004 | 0.4950 |
| Brier | 0.2497 | 0.2497 | 0.2498 |
| ECE (positive class) | 0.0098 | 0.0167 | 0.0147 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0079 | 0.0082 | 0.0141 |
| TP / FP / TN / FN | 901 / 805 / 3657 / 3422 | 962 / 797 / 4158 / 3834 | 880 / 798 / 4583 / 4206 |
| Gaussian readout: calls up | 0.4650 | 0.5224 | 0.4172 |
| Gaussian readout: MCC | -0.0056 | 0.0351 | 0.0396 |
| Gaussian readout: AUC | 0.5022 | 0.5198 | 0.5218 |
| Gaussian readout: Brier | 0.2499 | 0.2497 | 0.2498 |
| Gaussian readout: ECE | 0.0202 | 0.0059 | 0.0075 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 105.72 | 127.91 | 146.43 |
| RMSE ($), raw heads | 106.10 | 128.88 | 148.65 |
| RMSE ($), zero prediction | 105.57 | 127.81 | 146.28 |
| MAE ($), served | 73.91 | 90.01 | 103.83 |
| MAE ($), raw heads | 74.10 | 90.74 | 105.75 |
| MAE ($), zero prediction | 73.92 | 90.03 | 103.82 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0027 | -0.0016 | -0.0021 |
| skill vs zero, raw heads | -0.0099 | -0.0168 | -0.0327 |
| EV, served | -0.0030 | -0.0019 | -0.0028 |
| EV, raw heads | -0.0104 | -0.0174 | -0.0335 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0120 | -0.0041 | -0.0053 |
| corr, Spearman, raw heads | 0.0014 | 0.0216 | 0.0257 |
| mean predicted ($), served | -0.94 | -0.57 | -1.91 |
| mean predicted ($), raw heads | -1.92 | -1.86 | -7.12 |
| mean realised ($) | -2.35 | -3.55 | -4.78 |
| share predicted up, raw heads | 0.4333 | 0.4814 | 0.3819 |
| share realised up | 0.4961 | 0.4951 | 0.4946 |
| shrink beta (served = beta x raw, fit on cal) | 0.4897 | 0.3074 | 0.2686 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 54.30 | 67.06 | 76.89 |
| CRPSS vs constant variance | 0.1213 | 0.1085 | 0.1093 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1307 | 0.1303 | 0.1293 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1281 | 0.1279 | 0.1268 |
| NLL | 5.9672 | 6.1997 | 6.3325 |
| PIT KS | 0.0533 | 0.0859 | 0.0816 |
| var / err^2 Spearman | 0.3183 | 0.3237 | 0.3232 |
| coverage of the 90% interval | 0.8987 | 0.9040 | 0.9067 |
| width of the 90% interval ($) | 320.55 | 398.98 | 459.99 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0080 | [-0.0555, 0.0419] | NOISE |
| h1 | -0.0128 | [-0.0651, 0.0468] | NOISE |
| h2 | -0.0049 | [-0.0552, 0.0524] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.490 / h1 0.307 / h2 0.269) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7352 | 0.5775 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.7706 | 0.7205 | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.5359 | 0.3747 | 0.3135 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6501 | 0.6445 | 0.7374 | 0.4441 |
| expected if the two signs were independent | 0.5457 | 0.5130 | 0.5860 | 0.3219 |

- P(up) unanimity (all three horizons call the same side): 0.9527

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0354 vs 0.0392 (-0.0038): does not beat, noise (boot z -0.47) | 0.0517 vs 0.0559 (-0.0042): does not beat, noise (boot z -0.48) | 0.0337 vs 0.0437 (-0.0101): does not beat, noise (boot z -1.02) |
| logreg_lags | direction/auc | 0.5077 vs 0.5057 (+0.0020): beats, noise (boot z +0.35) | 0.5078 vs 0.5075 (+0.0003): beats, noise (boot z +0.04) | 0.5010 vs 0.4939 (+0.0071): beats, noise (boot z +0.81) |
| logreg_lags | direction/brier | 0.2497 vs 0.2498 (+0.0001): beats, noise (DM z +0.18) | 0.2497 vs 0.2498 (+0.0001): beats, noise (DM z +0.16) | 0.2498 vs 0.2501 (+0.0003): beats, noise (DM z +0.35) |
| logreg_lags | direction/ece_pos | 0.0098 vs 0.0114 (+0.0015): beats, noise (boot z +0.12) | 0.0167 vs 0.0136 (-0.0030): does not beat, noise (boot z -0.20) | 0.0147 vs 0.0117 (-0.0029): does not beat, noise (boot z -0.17) |
| logreg_lags | direction/acc | 0.5188 vs 0.5200 (-0.0011): does not beat, noise (DM z -0.38) | 0.5251 vs 0.5260 (-0.0009): does not beat, noise (DM z -0.27) | 0.5219 vs 0.5252 (-0.0032): does not beat, noise (DM z -0.87) |
| logreg_lags | direction/bal_acc | 0.5140 vs 0.5148 (-0.0008): does not beat, noise (boot z -0.24) | 0.5199 vs 0.5204 (-0.0006): does not beat, noise (boot z -0.17) | 0.5124 vs 0.5148 (-0.0025): does not beat, noise (boot z -0.68) |
| contrarian | direction/mcc | 0.0354 vs 0.0369 (-0.0015): does not beat, noise (boot z -0.06) | 0.0517 vs 0.0544 (-0.0028): does not beat, noise (boot z -0.09) | 0.0337 vs 0.0342 (-0.0005): does not beat, noise (boot z -0.02) |
| contrarian | direction/auc | 0.5077 vs 0.5202 (-0.0124): does not beat, noise (boot z -0.84) | 0.5078 vs 0.5262 (-0.0184): does not beat, noise (boot z -1.11) | 0.5010 vs 0.5207 (-0.0197): does not beat, noise (boot z -1.00) |
| contrarian | direction/brier | 0.2497 vs 0.2496 (-0.0002): does not beat, noise (DM z -0.59) | 0.2497 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.57) | 0.2498 vs 0.2496 (-0.0002): does not beat, noise (DM z -0.52) |
| contrarian | direction/ece_pos | 0.0098 vs 0.0116 (+0.0017): beats, noise (boot z +0.22) | 0.0167 vs 0.0183 (+0.0016): beats, noise (boot z +0.16) | 0.0147 vs 0.0106 (-0.0041): does not beat, noise (boot z -0.50) |
| contrarian | direction/acc | 0.5188 vs 0.5199 (-0.0010): does not beat, noise (DM z -0.08) | 0.5251 vs 0.5284 (-0.0033): does not beat, noise (DM z -0.23) | 0.5219 vs 0.5204 (+0.0015): beats, noise (DM z +0.10) |
| contrarian | direction/bal_acc | 0.5140 vs 0.5178 (-0.0038): does not beat, noise (boot z -0.34) | 0.5199 vs 0.5265 (-0.0066): does not beat, noise (boot z -0.51) | 0.5124 vs 0.5164 (-0.0040): does not beat, noise (boot z -0.29) |
| class_prior | direction/mcc | 0.0354 vs 0.0000 (+0.0354): beats, noise (boot z +1.35) | 0.0517 vs 0.0000 (+0.0517): beats, noise (boot z +1.79) | 0.0337 vs 0.0000 (+0.0337): beats, noise (boot z +1.16) |
| class_prior | direction/auc | 0.5077 vs 0.5000 (+0.0077): beats, noise (boot z +0.52) | 0.5078 vs 0.5000 (+0.0078): beats, noise (boot z +0.47) | 0.5010 vs 0.5000 (+0.0010): beats, noise (boot z +0.05) |
| class_prior | direction/brier | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.94) | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.98) | 0.2498 vs 0.2499 (+0.0001): beats, noise (DM z +0.57) |
| class_prior | direction/ece_pos | 0.0098 vs 0.0049 (-0.0049): does not beat, noise (boot z -0.70) | 0.0167 vs 0.0048 (-0.0119): does not beat, noise (boot z -1.31) | 0.0147 vs 0.0096 (-0.0051): does not beat, noise (boot z -0.69) |
| class_prior | direction/acc | 0.5188 vs 0.5079 (+0.0109): beats, noise (DM z +0.95) | 0.5251 vs 0.5082 (+0.0169): beats, noise (DM z +1.37) | 0.5219 vs 0.5141 (+0.0078): beats, noise (DM z +0.65) |
| class_prior | direction/bal_acc | 0.5140 vs 0.5000 (+0.0140): beats, noise (boot z +1.36) | 0.5199 vs 0.5000 (+0.0199): beats, noise (boot z +1.80) | 0.5124 vs 0.5000 (+0.0124): beats, noise (boot z +1.17) |
| zero_delta | delta/rmse | 105.72 vs 105.57 (-0.14, -0.14%): does not beat, noise (DM z -0.84) | 127.91 vs 127.81 (-0.10, -0.08%): does not beat, noise (DM z -0.58) | 146.43 vs 146.28 (-0.15, -0.11%): does not beat, noise (DM z -0.61) |
| zero_delta | delta/mae | 73.91 vs 73.92 (+0.01, +0.01%): beats, noise (DM z +0.08) | 90.01 vs 90.03 (+0.02, +0.02%): beats, noise (DM z +0.17) | 103.83 vs 103.82 (-0.00, -0.00%): does not beat, noise (DM z -0.02) |
| mean_delta | delta/rmse | 105.72 vs 105.61 (-0.11, -0.10%): does not beat, noise (DM z -0.62) | 127.91 vs 127.88 (-0.04, -0.03%): does not beat, noise (DM z -0.21) | 146.43 vs 146.38 (-0.05, -0.04%): does not beat, noise (DM z -0.19) |
| mean_delta | delta/mae | 73.91 vs 73.94 (+0.03, +0.04%): beats, noise (DM z +0.26) | 90.01 vs 90.06 (+0.05, +0.06%): beats, noise (DM z +0.43) | 103.83 vs 103.88 (+0.05, +0.05%): beats, noise (DM z +0.24) |
| const_var | variance/crps | 54.30 vs 61.79 (+7.49, +12.13%): beats (DM z +23.65) | 67.06 vs 75.22 (+8.16, +10.85%): beats (DM z +21.68) | 76.89 vs 86.32 (+9.44, +10.93%): beats (DM z +18.39) |
| const_var | variance/nll | 5.9672 vs 6.2423 (+0.2751): beats (DM z +17.38) | 6.1997 vs 6.4396 (+0.2399): beats (DM z +19.41) | 6.3325 vs 6.5768 (+0.2443): beats (DM z +17.03) |
| const_var | variance/pit_ks | 0.0533 vs 0.1637 (+0.1104): beats (boot z +17.16) | 0.0859 vs 0.1641 (+0.0783): beats (boot z +16.81) | 0.0816 vs 0.1628 (+0.0812): beats (boot z +15.00) |
| const_var | variance/corr_var_err2_spearman | 0.3183 vs 0.0000 (+0.3183): beats (boot z +12.92) | 0.3237 vs 0.0000 (+0.3237): beats (boot z +12.36) | 0.3232 vs 0.0000 (+0.3232): beats (boot z +11.49) |
| rv_gauss | variance/crps | 54.30 vs 53.88 (-0.42, -0.78%): does not beat, significantly worse (DM z -2.86) | 67.06 vs 65.60 (-1.46, -2.23%): does not beat, significantly worse (DM z -5.99) | 76.89 vs 75.38 (-1.51, -2.00%): does not beat, significantly worse (DM z -4.60) |
| rv_gauss | variance/nll | 5.9672 vs 5.9938 (+0.0266): beats, noise (DM z +1.66) | 6.1997 vs 6.1850 (-0.0147): does not beat, noise (DM z -0.68) | 6.3325 vs 6.3189 (-0.0136): does not beat, noise (DM z -0.53) |
| rv_gauss | variance/pit_ks | 0.0533 vs 0.0281 (-0.0252): does not beat, significantly worse (boot z -2.95) | 0.0859 vs 0.0273 (-0.0586): does not beat, significantly worse (boot z -6.12) | 0.0816 vs 0.0260 (-0.0556): does not beat, significantly worse (boot z -4.96) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3183 vs 0.3419 (-0.0235): does not beat, significantly worse (boot z -2.35) | 0.3237 vs 0.3370 (-0.0133): does not beat, noise (boot z -1.69) | 0.3232 vs 0.3366 (-0.0134): does not beat, noise (boot z -1.07) |
| har | variance/crps | 54.30 vs 53.72 (-0.58, -1.08%): does not beat, significantly worse (DM z -4.25) | 67.06 vs 65.42 (-1.64, -2.51%): does not beat, significantly worse (DM z -7.41) | 76.89 vs 75.16 (-1.73, -2.30%): does not beat, significantly worse (DM z -6.00) |
| har | variance/nll | 5.9672 vs 5.9720 (+0.0049): beats, noise (DM z +0.35) | 6.1997 vs 6.1612 (-0.0384): does not beat, significantly worse (DM z -2.21) | 6.3325 vs 6.2917 (-0.0408): does not beat, significantly worse (DM z -2.16) |
| har | variance/pit_ks | 0.0533 vs 0.0227 (-0.0306): does not beat, significantly worse (boot z -3.88) | 0.0859 vs 0.0197 (-0.0662): does not beat, significantly worse (boot z -8.74) | 0.0816 vs 0.0177 (-0.0639): does not beat, significantly worse (boot z -7.40) |
| har | variance/corr_var_err2_spearman | 0.3183 vs 0.3518 (-0.0335): does not beat, significantly worse (boot z -3.02) | 0.3237 vs 0.3451 (-0.0214): does not beat, significantly worse (boot z -2.34) | 0.3232 vs 0.3482 (-0.0250): does not beat, noise (boot z -1.78) |

## Backtest (costs included)

- n_trades: 304
- total_return: 0.0182
- sharpe_net: 3.4652
- sharpe_gross: 3.4652
- sortino: 4.8328
- max_drawdown: 0.0218
- hit_rate: 0.5329
- hit_rate_gross: 0.5329
- profit_factor: 1.0928
- avg_hold_bars: 14.4145
- exposure: 0.2951
- turnover: 614.0688
- fees_paid: 0.0000
- traded_notional: 6141032.4024
- breakeven_cost_bps: 0.5943
- gross_edge_per_trade_bps: 0.6130
- costs_paid: 0.0000
- gross_pnl: 182.4662
- net_pnl: 182.4662

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 38.8250, indicator 260.1462 (clip 20).
Clipped steps over the run: main 4.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 38.8250 / 260.1462 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3868.0000 / 4088.0000 / 4266.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0890 / 1.3380 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3872.0000 / 4131.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.5889 / 4.7058 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3898.0000 / 4107.0000 / 4215.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.8628 / 6.1850 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4622.0000 / 4917.0000 / 5077.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.4948 / 6.2302 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3846.0000 / 4085.0000 / 4319.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.1918 / 12.1804 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3834.0000 / 4057.0000 / 4263.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 37.1295 / 47.3701 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 4024.0000 / 4257.0000 / 4434.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.4838 / 82.5267 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3879.0000 / 4088.0000 / 4279.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.858 (corr skip/tower=0.653), h1=0.857 (corr skip/tower=0.661), h2=0.755 (corr skip/tower=0.672).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-06T03:10:00 .. 2026-05-16T10:40:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.485, long_above 0.5029, short_below 0.4846, median 0.4922. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.82% | +3.47 | +2.18% | 304 |
| buy and hold | -4.33% | -5.13 | +6.24% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.87% .. +4.18%) | -0.36% | -0.80 | | |

The random null enters at the strategy's rate (0.0290 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 78% of its seeds on net return, 76% on net Sharpe and 78% on gross return.
