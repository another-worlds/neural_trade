# Evaluation report - dev split - run `20261204T072123Z-b8da0d32-32e4d871-default__f-10__s12-2107e4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9115 | 10071 | 10681 |
| n_eff of the scored moves (n scored // bars ahead) | 911 | 671 | 534 |
| true up-rate | 0.5015 | 0.5047 | 0.5078 |
| calls up (predicted up-rate) | 0.1248 | 0.1546 | 0.0751 |
| accuracy | 0.5051 | 0.4998 | 0.4916 |
| balanced accuracy | 0.5062 | 0.5030 | 0.4983 |
| precision (up) | 0.5264 | 0.5145 | 0.4963 |
| recall / sensitivity (up) | 0.1310 | 0.1576 | 0.0734 |
| specificity (down) | 0.8814 | 0.8484 | 0.9232 |
| F1 (up) | 0.2098 | 0.2413 | 0.1279 |
| MCC | 0.0188 | 0.0083 | -0.0066 |
| AUC | 0.5281 | 0.5149 | 0.5420 |
| AUC unmasked (every bar that moved, no deadband) | 0.5183 | 0.5134 | 0.5325 |
| Brier | 0.2499 | 0.2501 | 0.2500 |
| ECE (positive class) | 0.0135 | 0.0106 | 0.0146 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0015 | 0.0047 | 0.0078 |
| TP / FP / TN / FN | 599 / 539 / 4005 / 3972 | 801 / 756 / 4232 / 4282 | 398 / 404 / 4853 / 5026 |
| Gaussian readout: calls up | 0.5361 | 0.5247 | 0.5365 |
| Gaussian readout: MCC | 0.0102 | 0.0247 | 0.0267 |
| Gaussian readout: AUC | 0.5049 | 0.5141 | 0.5163 |
| Gaussian readout: Brier | 0.2500 | 0.2500 | 0.2499 |
| Gaussian readout: ECE | 0.0027 | 0.0096 | 0.0102 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 154.17 | 187.30 | 216.64 |
| RMSE ($), raw heads | 155.55 | 188.71 | 219.76 |
| RMSE ($), zero prediction | 154.12 | 187.26 | 216.51 |
| MAE ($), served | 99.05 | 121.58 | 139.60 |
| MAE ($), raw heads | 99.77 | 122.50 | 141.22 |
| MAE ($), zero prediction | 99.04 | 121.58 | 139.61 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0007 | -0.0004 | -0.0012 |
| skill vs zero, raw heads | -0.0186 | -0.0156 | -0.0302 |
| EV, served | -0.0007 | -0.0004 | -0.0012 |
| EV, raw heads | -0.0183 | -0.0157 | -0.0300 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0458 | -0.0248 | -0.0491 |
| corr, Spearman, raw heads | 0.0089 | 0.0155 | 0.0261 |
| mean predicted ($), served | 0.12 | -0.04 | 0.12 |
| mean predicted ($), raw heads | 1.56 | -0.55 | 1.42 |
| mean realised ($) | -1.79 | -2.65 | -3.51 |
| share predicted up, raw heads | 0.5458 | 0.5165 | 0.5193 |
| share realised up | 0.5001 | 0.5019 | 0.5048 |
| shrink beta (served = beta x raw, fit on cal) | 0.0756 | 0.0738 | 0.0830 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 73.63 | 90.08 | 104.05 |
| CRPSS vs constant variance | 0.1205 | 0.1196 | 0.1199 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1323 | 0.1321 | 0.1341 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1269 | 0.1250 | 0.1260 |
| NLL | 6.2659 | 6.4744 | 6.6194 |
| PIT KS | 0.0807 | 0.0761 | 0.0816 |
| var / err^2 Spearman | 0.4414 | 0.4483 | 0.4288 |
| coverage of the 90% interval | 0.8957 | 0.8974 | 0.8982 |
| width of the 90% interval ($) | 442.39 | 544.17 | 625.07 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0220 | [-0.0066, 0.0512] | NOISE |
| h1 | 0.0070 | [-0.0250, 0.0391] | NOISE |
| h2 | 0.0663 | [0.0276, 0.1105] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.076 / h1 0.074 / h2 0.083) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6333 | 0.6259 | 0.6026 |
| abs(d h1) <= abs(d h2) | 0.6274 | 0.6822 | 0.5748 |
| full chain h0 <= h1 <= h2 | 0.3538 | 0.3938 | 0.3160 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4885 | 0.5359 | 0.5284 | 0.2434 |
| expected if the two signs were independent | 0.4638 | 0.4884 | 0.4831 | 0.2117 |

- P(up) unanimity (all three horizons call the same side): 0.8247

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0188 vs 0.0100 (+0.0088): beats, noise (boot z +0.80) | 0.0083 vs -0.0274 (+0.0357): beats (boot z +2.24) | -0.0066 vs -0.0004 (-0.0062): does not beat, noise (boot z -0.55) |
| logreg_lags | direction/auc | 0.5281 vs 0.5096 (+0.0186): beats (boot z +3.11) | 0.5149 vs 0.5104 (+0.0045): beats, noise (boot z +0.74) | 0.5420 vs 0.5298 (+0.0122): beats, noise (boot z +1.80) |
| logreg_lags | direction/brier | 0.2499 vs 0.2502 (+0.0003): beats, noise (DM z +1.86) | 0.2501 vs 0.2504 (+0.0003): beats, noise (DM z +1.41) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.72) |
| logreg_lags | direction/ece_pos | 0.0135 vs 0.0130 (-0.0005): does not beat, noise (boot z -0.25) | 0.0106 vs 0.0246 (+0.0140): beats, noise (boot z +1.94) | 0.0146 vs 0.0197 (+0.0051): beats, noise (boot z +1.23) |
| logreg_lags | direction/acc | 0.5051 vs 0.5021 (+0.0030): beats, noise (DM z +0.81) | 0.4998 vs 0.4889 (+0.0108): beats, noise (DM z +1.96) | 0.4916 vs 0.4933 (-0.0017): does not beat, noise (DM z -0.57) |
| logreg_lags | direction/bal_acc | 0.5062 vs 0.5033 (+0.0030): beats, noise (boot z +0.82) | 0.5030 vs 0.4930 (+0.0100): beats (boot z +2.04) | 0.4983 vs 0.4999 (-0.0016): does not beat, noise (boot z -0.55) |
| contrarian | direction/mcc | 0.0188 vs 0.0104 (+0.0084): beats, noise (boot z +0.41) | 0.0083 vs -0.0334 (+0.0417): beats, noise (boot z +1.50) | -0.0066 vs 0.0075 (-0.0140): does not beat, noise (boot z -0.77) |
| contrarian | direction/auc | 0.5281 vs 0.5339 (-0.0057): does not beat, noise (boot z -0.35) | 0.5149 vs 0.5405 (-0.0255): does not beat, significantly worse (boot z -2.15) | 0.5420 vs 0.5578 (-0.0158): does not beat, noise (boot z -1.30) |
| contrarian | direction/brier | 0.2499 vs 0.2501 (+0.0002): beats, noise (DM z +0.86) | 0.2501 vs 0.2501 (+0.0001): beats, noise (DM z +0.31) | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.14) |
| contrarian | direction/ece_pos | 0.0135 vs 0.0148 (+0.0012): beats, noise (boot z +0.39) | 0.0106 vs 0.0234 (+0.0128): beats, noise (boot z +1.77) | 0.0146 vs 0.0202 (+0.0056): beats, noise (boot z +1.20) |
| contrarian | direction/acc | 0.5051 vs 0.4988 (+0.0063): beats, noise (DM z +0.89) | 0.4998 vs 0.4909 (+0.0088): beats, noise (DM z +1.19) | 0.4916 vs 0.4946 (-0.0030): does not beat, noise (DM z -0.70) |
| contrarian | direction/bal_acc | 0.5062 vs 0.5003 (+0.0059): beats, noise (boot z +0.92) | 0.5030 vs 0.4955 (+0.0076): beats, noise (boot z +1.22) | 0.4983 vs 0.5016 (-0.0034): does not beat, noise (boot z -0.77) |
| class_prior | direction/mcc | 0.0188 vs 0.0000 (+0.0188): beats, noise (boot z +0.96) | 0.0083 vs 0.0000 (+0.0083): beats, noise (boot z +0.47) | -0.0066 vs 0.0000 (-0.0066): does not beat, noise (boot z -0.25) |
| class_prior | direction/auc | 0.5281 vs 0.5000 (+0.0281): beats (boot z +2.55) | 0.5149 vs 0.5000 (+0.0149): beats, noise (boot z +1.13) | 0.5420 vs 0.5000 (+0.0420): beats (boot z +2.68) |
| class_prior | direction/brier | 0.2499 vs 0.2502 (+0.0003): beats, noise (DM z +1.14) | 0.2501 vs 0.2503 (+0.0003): beats, noise (DM z +0.84) | 0.2500 vs 0.2503 (+0.0004): beats, noise (DM z +1.42) |
| class_prior | direction/ece_pos | 0.0135 vs 0.0147 (+0.0012): beats, noise (boot z +0.38) | 0.0106 vs 0.0187 (+0.0080): beats, noise (boot z +1.31) | 0.0146 vs 0.0200 (+0.0054): beats, noise (boot z +0.88) |
| class_prior | direction/acc | 0.5051 vs 0.4985 (+0.0066): beats, noise (DM z +0.94) | 0.4998 vs 0.4953 (+0.0045): beats, noise (DM z +0.55) | 0.4916 vs 0.4922 (-0.0006): does not beat, noise (DM z -0.08) |
| class_prior | direction/bal_acc | 0.5062 vs 0.5000 (+0.0062): beats, noise (boot z +0.97) | 0.5030 vs 0.5000 (+0.0030): beats, noise (boot z +0.47) | 0.4983 vs 0.5000 (-0.0017): does not beat, noise (boot z -0.25) |
| zero_delta | delta/rmse | 154.17 vs 154.12 (-0.06, -0.04%): does not beat, noise (DM z -1.48) | 187.30 vs 187.26 (-0.04, -0.02%): does not beat, noise (DM z -1.10) | 216.64 vs 216.51 (-0.13, -0.06%): does not beat, noise (DM z -1.27) |
| zero_delta | delta/mae | 99.05 vs 99.04 (-0.01, -0.01%): does not beat, noise (DM z -0.49) | 121.58 vs 121.58 (+0.01, +0.01%): beats, noise (DM z +0.25) | 139.60 vs 139.61 (+0.00, +0.00%): beats, noise (DM z +0.05) |
| mean_delta | delta/rmse | 154.17 vs 154.16 (-0.02, -0.01%): does not beat, noise (DM z -0.10) | 187.30 vs 187.33 (+0.04, +0.02%): beats, noise (DM z +0.15) | 216.64 vs 216.63 (-0.01, -0.00%): does not beat, noise (DM z -0.02) |
| mean_delta | delta/mae | 99.05 vs 99.22 (+0.17, +0.17%): beats, noise (DM z +1.38) | 121.58 vs 121.89 (+0.31, +0.26%): beats, noise (DM z +1.50) | 139.60 vs 140.18 (+0.58, +0.41%): beats, noise (DM z +1.78) |
| const_var | variance/crps | 73.63 vs 83.72 (+10.08, +12.05%): beats (DM z +24.58) | 90.08 vs 102.32 (+12.24, +11.96%): beats (DM z +19.64) | 104.05 vs 118.22 (+14.17, +11.99%): beats (DM z +16.96) |
| const_var | variance/nll | 6.2659 vs 6.5480 (+0.2821): beats (DM z +12.62) | 6.4744 vs 6.7442 (+0.2699): beats (DM z +10.81) | 6.6194 vs 6.8901 (+0.2707): beats (DM z +9.59) |
| const_var | variance/pit_ks | 0.0807 vs 0.1607 (+0.0800): beats (boot z +8.58) | 0.0761 vs 0.1604 (+0.0843): beats (boot z +8.17) | 0.0816 vs 0.1680 (+0.0864): beats (boot z +6.74) |
| const_var | variance/corr_var_err2_spearman | 0.4414 vs 0.0000 (+0.4414): beats (boot z +19.15) | 0.4483 vs 0.0000 (+0.4483): beats (boot z +18.49) | 0.4288 vs 0.0000 (+0.4288): beats (boot z +16.05) |
| rv_gauss | variance/crps | 73.63 vs 73.10 (-0.54, -0.73%): does not beat, significantly worse (DM z -2.40) | 90.08 vs 89.54 (-0.54, -0.61%): does not beat, noise (DM z -1.65) | 104.05 vs 103.33 (-0.72, -0.70%): does not beat, noise (DM z -1.66) |
| rv_gauss | variance/nll | 6.2659 vs 6.3773 (+0.1114): beats (DM z +2.10) | 6.4744 vs 6.5799 (+0.1055): beats, noise (DM z +1.91) | 6.6194 vs 6.7277 (+0.1083): beats, noise (DM z +1.89) |
| rv_gauss | variance/pit_ks | 0.0807 vs 0.0247 (-0.0560): does not beat, significantly worse (boot z -7.32) | 0.0761 vs 0.0280 (-0.0481): does not beat, significantly worse (boot z -5.21) | 0.0816 vs 0.0262 (-0.0553): does not beat, significantly worse (boot z -5.58) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4414 vs 0.4341 (+0.0074): beats, noise (boot z +1.50) | 0.4483 vs 0.4331 (+0.0152): beats (boot z +2.57) | 0.4288 vs 0.4176 (+0.0112): beats, noise (boot z +1.55) |
| har | variance/crps | 73.63 vs 72.64 (-0.99, -1.36%): does not beat, significantly worse (DM z -4.84) | 90.08 vs 88.81 (-1.27, -1.43%): does not beat, significantly worse (DM z -4.22) | 104.05 vs 102.37 (-1.68, -1.64%): does not beat, significantly worse (DM z -4.26) |
| har | variance/nll | 6.2659 vs 6.2864 (+0.0205): beats, noise (DM z +0.72) | 6.4744 vs 6.4856 (+0.0112): beats, noise (DM z +0.31) | 6.6194 vs 6.6321 (+0.0127): beats, noise (DM z +0.32) |
| har | variance/pit_ks | 0.0807 vs 0.0186 (-0.0621): does not beat, significantly worse (boot z -9.50) | 0.0761 vs 0.0182 (-0.0579): does not beat, significantly worse (boot z -7.78) | 0.0816 vs 0.0182 (-0.0633): does not beat, significantly worse (boot z -7.78) |
| har | variance/corr_var_err2_spearman | 0.4414 vs 0.4514 (-0.0099): does not beat, noise (boot z -1.62) | 0.4483 vs 0.4507 (-0.0024): does not beat, noise (boot z -0.39) | 0.4288 vs 0.4380 (-0.0092): does not beat, noise (boot z -1.26) |

## Backtest (costs included)

- n_trades: 970
- total_return: 0.0087
- sharpe_net: 1.1266
- sharpe_gross: 1.1266
- sortino: 1.5456
- max_drawdown: 0.0551
- hit_rate: 0.5835
- hit_rate_gross: 0.5835
- profit_factor: 1.0163
- avg_hold_bars: 6.6474
- exposure: 0.4342
- turnover: 1931.6952
- fees_paid: 0.0000
- traded_notional: 19316630.7159
- breakeven_cost_bps: 0.0904
- gross_edge_per_trade_bps: 0.1031
- costs_paid: 0.0000
- gross_pnl: 87.2940
- net_pnl: 87.2940

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 89.9261, indicator 141.5577 (clip 20).
Clipped steps over the run: main 9.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 89.9261 / 24.4889 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3852.0000 / 4098.0000 / 4253.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.4471 / 3.5828 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3881.0000 / 4096.0000 / 4207.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.0790 / 20.7740 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3834.0000 / 4018.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 43.2023 / 141.5577 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 4663.0000 / 4897.0000 / 5052.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.9445 / 33.6712 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3939.0000 / 4045.0000 / 4198.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.5816 / 28.5437 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3851.0000 / 4099.0000 / 4226.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 36.3354 / 133.8965 | 4.0000 / 3.0000 | 9.3% / 7.0% | 0.0000 | 3986.0000 / 4230.0000 / 4390.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 32.1595 / 77.1699 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 3856.0000 / 4077.0000 / 4184.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.949 (corr skip/tower=-0.232), h1=0.823 (corr skip/tower=-0.045), h2=0.903 (corr skip/tower=0.072).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-12T16:29:00 .. 2026-01-22T23:59:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3043, long_above 0.4986, short_below 0.4846, median 0.4926. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.87% | +1.13 | +5.51% | 970 |
| buy and hold | -2.88% | -2.38 | +10.76% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.99% .. +6.90%) | -0.08% | -0.12 | | |

The random null enters at the strategy's rate (0.1154 per flat bar), holds 7 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 62% of its seeds on net return, 61% on net Sharpe and 62% on gross return.
