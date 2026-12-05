# Evaluation report - dev split - run `20261205T052733Z-c0d9ba12-7b8b9aab-control__f-10__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.1489 | 0.0412 | 0.0144 |
| accuracy | 0.5053 | 0.4941 | 0.4882 |
| balanced accuracy | 0.5095 | 0.5036 | 0.4993 |
| precision (up) | 0.5378 | 0.5539 | 0.4867 |
| recall / sensitivity (up) | 0.1583 | 0.0447 | 0.0137 |
| specificity (down) | 0.8607 | 0.9624 | 0.9849 |
| F1 (up) | 0.2446 | 0.0828 | 0.0267 |
| MCC | 0.0266 | 0.0181 | -0.0060 |
| AUC | 0.5202 | 0.5331 | 0.5496 |
| AUC unmasked (every bar that moved, no deadband) | 0.5136 | 0.5351 | 0.5430 |
| Brier | 0.2499 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0134 | 0.0103 | 0.0118 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 697 / 599 / 3700 / 3706 | 221 / 178 / 4562 / 4719 | 73 / 77 / 5013 / 5254 |
| Gaussian readout: calls up | 0.5869 | 0.5580 | 0.5832 |
| Gaussian readout: MCC | 0.0201 | 0.0165 | 0.0087 |
| Gaussian readout: AUC | 0.4974 | 0.4966 | 0.5029 |
| Gaussian readout: Brier | 0.2504 | 0.2503 | 0.2500 |
| Gaussian readout: ECE | 0.0020 | 0.0072 | 0.0104 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.83 | 172.82 | 197.42 |
| RMSE ($), raw heads | 145.20 | 175.77 | 201.21 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.97 | 113.99 | 131.32 |
| MAE ($), raw heads | 95.59 | 116.74 | 134.16 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0028 | -0.0034 | -0.0008 |
| skill vs zero, raw heads | -0.0364 | -0.0381 | -0.0395 |
| EV, served | -0.0030 | -0.0036 | -0.0008 |
| EV, raw heads | -0.0361 | -0.0384 | -0.0399 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0457 | -0.0543 | -0.0475 |
| corr, Spearman, raw heads | -0.0096 | -0.0128 | 0.0062 |
| mean predicted ($), served | 0.96 | 0.73 | 0.35 |
| mean predicted ($), raw heads | 5.64 | 4.09 | 6.82 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.6647 | 0.6179 | 0.6161 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.1692 | 0.1776 | 0.0511 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.73 | 85.24 | 98.54 |
| CRPSS vs constant variance | 0.1406 | 0.1354 | 0.1319 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1666 | 0.1631 | 0.1661 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1616 | 0.1579 | 0.1606 |
| NLL | 6.2169 | 6.4173 | 6.5838 |
| PIT KS | 0.0934 | 0.0963 | 0.0958 |
| var / err^2 Spearman | 0.4708 | 0.4762 | 0.4938 |
| coverage of the 90% interval | 0.8806 | 0.8828 | 0.8930 |
| width of the 90% interval ($) | 390.36 | 480.33 | 559.90 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0068 | [-0.0259, 0.0361] | NOISE |
| h1 | 0.0501 | [0.0088, 0.0881] | WORKS |
| h2 | 0.0947 | [0.0479, 0.1415] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.169 / h1 0.178 / h2 0.051) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6162 | 0.6521 | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.5957 | 0.1829 | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.3151 | 0.0638 | 0.3260 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3663 | 0.3726 | 0.3864 | 0.2147 |
| expected if the two signs were independent | 0.3753 | 0.3897 | 0.3867 | 0.2186 |

- P(up) unanimity (all three horizons call the same side): 0.8809

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0266 vs 0.0327 (-0.0061): does not beat, noise (boot z -0.53) | 0.0181 vs 0.0296 (-0.0115): does not beat, noise (boot z -1.36) | -0.0060 vs 0.0107 (-0.0166): does not beat, noise (boot z -1.18) |
| logreg_lags | direction/auc | 0.5202 vs 0.5254 (-0.0052): does not beat, noise (boot z -1.55) | 0.5331 vs 0.5321 (+0.0010): beats, noise (boot z +0.21) | 0.5496 vs 0.5523 (-0.0026): does not beat, noise (boot z -0.40) |
| logreg_lags | direction/brier | 0.2499 vs 0.2501 (+0.0002): beats, noise (DM z +0.68) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0134 vs 0.0225 (+0.0091): beats, noise (boot z +1.83) | 0.0103 vs 0.0291 (+0.0188): beats (boot z +1.96) | 0.0118 vs 0.0299 (+0.0181): beats (boot z +1.98) |
| logreg_lags | direction/acc | 0.5053 vs 0.5040 (+0.0013): beats, noise (DM z +0.31) | 0.4941 vs 0.4961 (-0.0020): does not beat, noise (DM z -1.23) | 0.4882 vs 0.4912 (-0.0030): does not beat, noise (DM z -1.06) |
| logreg_lags | direction/bal_acc | 0.5095 vs 0.5090 (+0.0005): beats, noise (boot z +0.12) | 0.5036 vs 0.5056 (-0.0020): does not beat, noise (boot z -1.22) | 0.4993 vs 0.5019 (-0.0026): does not beat, noise (boot z -1.04) |
| contrarian | direction/mcc | 0.0266 vs 0.0307 (-0.0041): does not beat, noise (boot z -0.17) | 0.0181 vs 0.0375 (-0.0194): does not beat, noise (boot z -0.94) | -0.0060 vs 0.0584 (-0.0644): does not beat, significantly worse (boot z -3.91) |
| contrarian | direction/auc | 0.5202 vs 0.5223 (-0.0020): does not beat, noise (boot z -0.17) | 0.5331 vs 0.5451 (-0.0120): does not beat, noise (boot z -1.20) | 0.5496 vs 0.5628 (-0.0132): does not beat, noise (boot z -0.90) |
| contrarian | direction/brier | 0.2499 vs 0.2502 (+0.0003): beats, noise (DM z +1.20) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.49) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.14) |
| contrarian | direction/ece_pos | 0.0134 vs 0.0223 (+0.0088): beats, noise (boot z +1.60) | 0.0103 vs 0.0277 (+0.0174): beats, noise (boot z +1.82) | 0.0118 vs 0.0277 (+0.0159): beats (boot z +2.07) |
| contrarian | direction/acc | 0.5053 vs 0.4964 (+0.0088): beats, noise (DM z +1.26) | 0.4941 vs 0.4923 (+0.0019): beats, noise (DM z +0.59) | 0.4882 vs 0.4949 (-0.0066): does not beat, significantly worse (DM z -2.70) |
| contrarian | direction/bal_acc | 0.5095 vs 0.5023 (+0.0071): beats, noise (boot z +1.09) | 0.5036 vs 0.5025 (+0.0011): beats, noise (boot z +0.37) | 0.4993 vs 0.5060 (-0.0067): does not beat, significantly worse (boot z -2.81) |
| class_prior | direction/mcc | 0.0266 vs 0.0000 (+0.0266): beats, noise (boot z +1.47) | 0.0181 vs 0.0000 (+0.0181): beats, noise (boot z +1.23) | -0.0060 vs 0.0000 (-0.0060): does not beat, noise (boot z -0.37) |
| class_prior | direction/auc | 0.5202 vs 0.5000 (+0.0202): beats, noise (boot z +1.88) | 0.5331 vs 0.5000 (+0.0331): beats (boot z +2.68) | 0.5496 vs 0.5000 (+0.0496): beats (boot z +3.10) |
| class_prior | direction/brier | 0.2499 vs 0.2504 (+0.0006): beats, noise (DM z +1.93) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0134 vs 0.0220 (+0.0086): beats, noise (boot z +1.50) | 0.0103 vs 0.0274 (+0.0170): beats, noise (boot z +1.75) | 0.0118 vs 0.0272 (+0.0155): beats, noise (boot z +1.83) |
| class_prior | direction/acc | 0.5053 vs 0.4940 (+0.0113): beats, noise (DM z +1.59) | 0.4941 vs 0.4897 (+0.0044): beats, noise (DM z +1.36) | 0.4882 vs 0.4886 (-0.0004): does not beat, noise (DM z -0.18) |
| class_prior | direction/bal_acc | 0.5095 vs 0.5000 (+0.0095): beats, noise (boot z +1.47) | 0.5036 vs 0.5000 (+0.0036): beats, noise (boot z +1.25) | 0.4993 vs 0.5000 (-0.0007): does not beat, noise (boot z -0.38) |
| zero_delta | delta/rmse | 142.83 vs 142.63 (-0.20, -0.14%): does not beat, significantly worse (DM z -1.98) | 172.82 vs 172.52 (-0.30, -0.17%): does not beat, noise (DM z -1.95) | 197.42 vs 197.34 (-0.07, -0.04%): does not beat, noise (DM z -1.21) |
| zero_delta | delta/mae | 92.97 vs 92.83 (-0.15, -0.16%): does not beat, significantly worse (DM z -1.99) | 113.99 vs 113.81 (-0.18, -0.15%): does not beat, noise (DM z -1.68) | 131.32 vs 131.31 (-0.01, -0.01%): does not beat, noise (DM z -0.36) |
| mean_delta | delta/rmse | 142.83 vs 142.87 (+0.05, +0.03%): beats, noise (DM z +0.30) | 172.82 vs 172.98 (+0.16, +0.09%): beats, noise (DM z +0.64) | 197.42 vs 198.05 (+0.63, +0.32%): beats, noise (DM z +1.61) |
| mean_delta | delta/mae | 92.97 vs 93.12 (+0.15, +0.16%): beats, noise (DM z +0.92) | 113.99 vs 114.38 (+0.39, +0.34%): beats, noise (DM z +1.46) | 131.32 vs 132.08 (+0.76, +0.58%): beats (DM z +2.14) |
| const_var | variance/crps | 69.73 vs 81.14 (+11.41, +14.06%): beats (DM z +26.92) | 85.24 vs 98.59 (+13.35, +13.54%): beats (DM z +20.92) | 98.54 vs 113.51 (+14.97, +13.19%): beats (DM z +19.70) |
| const_var | variance/nll | 6.2169 vs 6.5293 (+0.3124): beats (DM z +17.70) | 6.4173 vs 6.7201 (+0.3028): beats (DM z +15.45) | 6.5838 vs 6.8607 (+0.2769): beats (DM z +14.05) |
| const_var | variance/pit_ks | 0.0934 vs 0.1771 (+0.0837): beats (boot z +8.85) | 0.0963 vs 0.1768 (+0.0805): beats (boot z +6.86) | 0.0958 vs 0.1837 (+0.0879): beats (boot z +9.14) |
| const_var | variance/corr_var_err2_spearman | 0.4708 vs 0.0000 (+0.4708): beats (boot z +20.61) | 0.4762 vs 0.0000 (+0.4762): beats (boot z +19.75) | 0.4938 vs 0.0000 (+0.4938): beats (boot z +19.37) |
| rv_gauss | variance/crps | 69.73 vs 68.03 (-1.71, -2.51%): does not beat, significantly worse (DM z -7.65) | 85.24 vs 83.02 (-2.22, -2.67%): does not beat, significantly worse (DM z -6.74) | 98.54 vs 95.28 (-3.26, -3.42%): does not beat, significantly worse (DM z -6.89) |
| rv_gauss | variance/nll | 6.2169 vs 6.2109 (-0.0060): does not beat, noise (DM z -0.16) | 6.4173 vs 6.4079 (-0.0094): does not beat, noise (DM z -0.23) | 6.5838 vs 6.5370 (-0.0468): does not beat, noise (DM z -1.09) |
| rv_gauss | variance/pit_ks | 0.0934 vs 0.0317 (-0.0617): does not beat, significantly worse (boot z -6.69) | 0.0963 vs 0.0352 (-0.0611): does not beat, significantly worse (boot z -6.04) | 0.0958 vs 0.0321 (-0.0637): does not beat, significantly worse (boot z -5.46) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4708 vs 0.4709 (-0.0001): does not beat, noise (boot z -0.03) | 0.4762 vs 0.4708 (+0.0053): beats, noise (boot z +0.84) | 0.4938 vs 0.4833 (+0.0105): beats, noise (boot z +1.55) |
| har | variance/crps | 69.73 vs 67.62 (-2.11, -3.12%): does not beat, significantly worse (DM z -10.22) | 85.24 vs 82.51 (-2.73, -3.31%): does not beat, significantly worse (DM z -9.15) | 98.54 vs 94.65 (-3.89, -4.11%): does not beat, significantly worse (DM z -9.29) |
| har | variance/nll | 6.2169 vs 6.1640 (-0.0529): does not beat, significantly worse (DM z -2.03) | 6.4173 vs 6.3525 (-0.0648): does not beat, noise (DM z -1.91) | 6.5838 vs 6.4776 (-0.1062): does not beat, significantly worse (DM z -3.01) |
| har | variance/pit_ks | 0.0934 vs 0.0251 (-0.0683): does not beat, significantly worse (boot z -7.41) | 0.0963 vs 0.0237 (-0.0726): does not beat, significantly worse (boot z -6.81) | 0.0958 vs 0.0211 (-0.0747): does not beat, significantly worse (boot z -6.44) |
| har | variance/corr_var_err2_spearman | 0.4708 vs 0.4888 (-0.0180): does not beat, significantly worse (boot z -3.06) | 0.4762 vs 0.4863 (-0.0101): does not beat, noise (boot z -1.56) | 0.4938 vs 0.4975 (-0.0036): does not beat, noise (boot z -0.59) |

## Backtest (costs included)

- n_trades: 962
- total_return: -0.0096
- sharpe_net: -1.1147
- sharpe_gross: -1.1147
- sortino: -1.5411
- max_drawdown: 0.0545
- hit_rate: 0.5863
- hit_rate_gross: 0.5863
- profit_factor: 0.9796
- avg_hold_bars: 5.6455
- exposure: 0.3657
- turnover: 1929.0940
- fees_paid: 0.0000
- traded_notional: 19290809.4860
- breakeven_cost_bps: -0.0997
- gross_edge_per_trade_bps: -0.0904
- costs_paid: 0.0000
- gross_pnl: -96.1452
- net_pnl: -96.1452

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 56.2667, indicator 203.1733 (clip 20).
Clipped steps over the run: main 21.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8083 / 5.9243 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.9563 / 1.4748 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.5862 / 3.8345 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.1183 / 8.2172 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 56.2667 / 203.1733 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 26.3711 / 122.3645 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 31.8236 / 137.6096 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 28.4943 / 30.0502 | 14.0000 / 2.0000 | 32.6% / 4.7% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.951 (corr skip/tower=-0.012), h1=0.998 (corr skip/tower=-0.231), h2=0.999 (corr skip/tower=-0.343).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3674, long_above 0.5003, short_below 0.4850, median 0.4936. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.96% | -1.11 | +5.45% | 962 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.59% .. +5.63%) | -0.22% | -0.40 | | |

The random null enters at the strategy's rate (0.1021 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 44% of its seeds on net return, 45% on net Sharpe and 44% on gross return.
