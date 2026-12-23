# Evaluation report - dev split - run `20261223T114023Z-2e4981aa-dirty-e5ba896d-b119__f-2__s1-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11480 | 12054 | 12363 |
| n_eff of the scored moves (n scored // bars ahead) | 1148 | 803 | 618 |
| true up-rate | 0.4806 | 0.4825 | 0.4857 |
| calls up (predicted up-rate) | 0.1223 | 0.0280 | 0.0286 |
| accuracy | 0.5290 | 0.5183 | 0.5133 |
| balanced accuracy | 0.5144 | 0.5018 | 0.4998 |
| precision (up) | 0.5392 | 0.5148 | 0.4831 |
| recall / sensitivity (up) | 0.1372 | 0.0299 | 0.0285 |
| specificity (down) | 0.8915 | 0.9737 | 0.9712 |
| F1 (up) | 0.2188 | 0.0565 | 0.0538 |
| MCC | 0.0438 | 0.0110 | -0.0009 |
| AUC | 0.5471 | 0.5471 | 0.5642 |
| AUC unmasked (every bar that moved, no deadband) | 0.5425 | 0.5408 | 0.5547 |
| Brier | 0.2488 | 0.2490 | 0.2489 |
| ECE (positive class) | 0.0120 | 0.0052 | 0.0113 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0194 | 0.0175 | 0.0143 |
| TP / FP / TN / FN | 757 / 647 / 5316 / 4760 | 174 / 164 / 6074 / 5642 | 171 / 183 / 6175 / 5834 |
| Gaussian readout: calls up | 0.3826 | 0.4840 | 0.3735 |
| Gaussian readout: MCC | -0.0383 | 0.0007 | -0.0074 |
| Gaussian readout: AUC | 0.4722 | 0.5013 | 0.4979 |
| Gaussian readout: Brier | 0.2504 | 0.2501 | 0.2500 |
| Gaussian readout: ECE | 0.0202 | 0.0176 | 0.0121 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 75.98 | 92.16 | 105.37 |
| RMSE ($), raw heads | 82.03 | 100.25 | 121.19 |
| RMSE ($), zero prediction | 75.83 | 92.06 | 105.31 |
| MAE ($), served | 52.13 | 63.28 | 72.68 |
| MAE ($), raw heads | 57.80 | 71.15 | 87.95 |
| MAE ($), zero prediction | 51.99 | 63.20 | 72.62 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0038 | -0.0021 | -0.0012 |
| skill vs zero, raw heads | -0.1702 | -0.1857 | -0.3244 |
| EV, served | -0.0045 | -0.0023 | -0.0021 |
| EV, raw heads | -0.1676 | -0.1879 | -0.3148 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0395 | -0.0088 | -0.0164 |
| corr, Spearman, raw heads | -0.0399 | -0.0005 | -0.0076 |
| mean predicted ($), served | -0.79 | -0.27 | -1.06 |
| mean predicted ($), raw heads | -7.68 | -2.82 | -17.63 |
| mean realised ($) | -2.77 | -4.13 | -5.53 |
| share predicted up, raw heads | 0.3841 | 0.4810 | 0.3754 |
| share realised up | 0.4841 | 0.4862 | 0.4905 |
| shrink beta (served = beta x raw, fit on cal) | 0.1027 | 0.0952 | 0.0600 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 48.06 | 55.73 | 64.93 |
| CRPSS vs constant variance | 0.3098 | 0.3450 | 0.3378 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.4459 | 0.4463 | 0.4473 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.4404 | 0.4405 | 0.4415 |
| NLL | 6.0495 | 6.1708 | 6.3331 |
| PIT KS | 0.2083 | 0.1947 | 0.1992 |
| var / err^2 Spearman | 0.0875 | 0.0609 | 0.0763 |
| coverage of the 90% interval | 0.9086 | 0.9081 | 0.9085 |
| width of the 90% interval ($) | 242.98 | 295.74 | 345.69 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0521 | [0.0215, 0.0819] | WORKS |
| h1 | 0.0724 | [0.0287, 0.1126] | WORKS |
| h2 | 0.0888 | [0.0401, 0.1342] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.103 / h1 0.095 / h2 0.060) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6952 | 0.6573 | 0.5851 |
| abs(d h1) <= abs(d h2) | 0.7326 | 0.4431 | 0.5634 |
| full chain h0 <= h1 <= h2 | 0.4732 | 0.1992 | 0.2828 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6190 | 0.5261 | 0.6288 | 0.4185 |
| expected if the two signs were independent | 0.5884 | 0.5179 | 0.6177 | 0.4044 |

- P(up) unanimity (all three horizons call the same side): 0.8902

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0438 vs 0.0406 (+0.0032): beats, noise (boot z +0.20) | 0.0110 vs 0.0464 (-0.0354): does not beat, noise (boot z -1.59) | -0.0009 vs 0.0324 (-0.0333): does not beat, noise (boot z -1.45) |
| logreg_lags | direction/auc | 0.5471 vs 0.5633 (-0.0162): does not beat, noise (boot z -1.78) | 0.5471 vs 0.5733 (-0.0262): does not beat, noise (boot z -1.71) | 0.5642 vs 0.5686 (-0.0045): does not beat, noise (boot z -0.32) |
| logreg_lags | direction/brier | 0.2488 vs 0.2483 (-0.0005): does not beat, noise (DM z -1.43) | 0.2490 vs 0.2482 (-0.0009): does not beat, significantly worse (DM z -2.15) | 0.2489 vs 0.2485 (-0.0004): does not beat, noise (DM z -1.17) |
| logreg_lags | direction/ece_pos | 0.0120 vs 0.0050 (-0.0069): does not beat, noise (boot z -0.79) | 0.0052 vs 0.0058 (+0.0006): beats, noise (boot z +0.14) | 0.0113 vs 0.0102 (-0.0010): does not beat, noise (boot z -0.33) |
| logreg_lags | direction/acc | 0.5290 vs 0.5274 (+0.0016): beats, noise (DM z +0.33) | 0.5183 vs 0.5279 (-0.0095): does not beat, noise (DM z -1.56) | 0.5133 vs 0.5205 (-0.0072): does not beat, noise (DM z -1.37) |
| logreg_lags | direction/bal_acc | 0.5144 vs 0.5113 (+0.0030): beats, noise (boot z +0.62) | 0.5018 vs 0.5138 (-0.0120): does not beat, significantly worse (boot z -2.07) | 0.4998 vs 0.5082 (-0.0084): does not beat, noise (boot z -1.57) |
| contrarian | direction/mcc | 0.0438 vs -0.0086 (+0.0524): beats (boot z +2.64) | 0.0110 vs 0.0452 (-0.0342): does not beat, noise (boot z -1.41) | -0.0009 vs 0.0641 (-0.0650): does not beat, significantly worse (boot z -2.43) |
| contrarian | direction/auc | 0.5471 vs 0.5481 (-0.0010): does not beat, noise (boot z -0.08) | 0.5471 vs 0.5877 (-0.0407): does not beat, significantly worse (boot z -3.07) | 0.5642 vs 0.5841 (-0.0200): does not beat, noise (boot z -1.44) |
| contrarian | direction/brier | 0.2488 vs 0.2493 (+0.0005): beats (DM z +2.11) | 0.2490 vs 0.2484 (-0.0006): does not beat, noise (DM z -1.88) | 0.2489 vs 0.2482 (-0.0008): does not beat, noise (DM z -1.75) |
| contrarian | direction/ece_pos | 0.0120 vs 0.0025 (-0.0094): does not beat, noise (boot z -1.58) | 0.0052 vs 0.0109 (+0.0057): beats, noise (boot z +0.55) | 0.0113 vs 0.0150 (+0.0037): beats, noise (boot z +0.26) |
| contrarian | direction/acc | 0.5290 vs 0.5186 (+0.0105): beats, noise (DM z +1.82) | 0.5183 vs 0.5268 (-0.0085): does not beat, noise (DM z -1.52) | 0.5133 vs 0.5322 (-0.0189): does not beat, significantly worse (DM z -2.45) |
| contrarian | direction/bal_acc | 0.5144 vs 0.4994 (+0.0150): beats (boot z +2.85) | 0.5018 vs 0.5119 (-0.0101): does not beat, noise (boot z -1.84) | 0.4998 vs 0.5218 (-0.0219): does not beat, significantly worse (boot z -2.89) |
| class_prior | direction/mcc | 0.0438 vs 0.0000 (+0.0438): beats (boot z +2.57) | 0.0110 vs 0.0000 (+0.0110): beats, noise (boot z +0.57) | -0.0009 vs 0.0000 (-0.0009): does not beat, noise (boot z -0.04) |
| class_prior | direction/auc | 0.5471 vs 0.5000 (+0.0471): beats (boot z +4.04) | 0.5471 vs 0.5000 (+0.0471): beats (boot z +3.26) | 0.5642 vs 0.5000 (+0.0642): beats (boot z +3.99) |
| class_prior | direction/brier | 0.2488 vs 0.2496 (+0.0009): beats (DM z +3.13) | 0.2490 vs 0.2497 (+0.0007): beats (DM z +2.07) | 0.2489 vs 0.2498 (+0.0009): beats (DM z +2.10) |
| class_prior | direction/ece_pos | 0.0120 vs 0.0025 (-0.0094): does not beat, noise (boot z -1.65) | 0.0052 vs 0.0034 (-0.0018): does not beat, noise (boot z -0.23) | 0.0113 vs 0.0006 (-0.0107): does not beat, noise (boot z -1.12) |
| class_prior | direction/acc | 0.5290 vs 0.5194 (+0.0096): beats, noise (DM z +1.63) | 0.5183 vs 0.5175 (+0.0008): beats, noise (DM z +0.25) | 0.5133 vs 0.5143 (-0.0010): does not beat, noise (DM z -0.26) |
| class_prior | direction/bal_acc | 0.5144 vs 0.5000 (+0.0144): beats (boot z +2.61) | 0.5018 vs 0.5000 (+0.0018): beats, noise (boot z +0.57) | 0.4998 vs 0.5000 (-0.0002): does not beat, noise (boot z -0.04) |
| zero_delta | delta/rmse | 75.98 vs 75.83 (-0.14, -0.19%): does not beat, significantly worse (DM z -2.20) | 92.16 vs 92.06 (-0.10, -0.10%): does not beat, noise (DM z -1.13) | 105.37 vs 105.31 (-0.06, -0.06%): does not beat, noise (DM z -0.66) |
| zero_delta | delta/mae | 52.13 vs 51.99 (-0.14, -0.26%): does not beat, significantly worse (DM z -2.71) | 63.28 vs 63.20 (-0.08, -0.13%): does not beat, noise (DM z -1.10) | 72.68 vs 72.62 (-0.06, -0.08%): does not beat, noise (DM z -0.77) |
| mean_delta | delta/rmse | 75.98 vs 75.80 (-0.18, -0.23%): does not beat, noise (DM z -1.78) | 92.16 vs 92.00 (-0.15, -0.17%): does not beat, noise (DM z -0.80) | 105.37 vs 105.21 (-0.15, -0.15%): does not beat, noise (DM z -0.60) |
| mean_delta | delta/mae | 52.13 vs 51.99 (-0.14, -0.26%): does not beat, noise (DM z -1.57) | 63.28 vs 63.29 (+0.01, +0.01%): beats, noise (DM z +0.03) | 72.68 vs 72.86 (+0.18, +0.24%): beats, noise (DM z +0.84) |
| const_var | variance/crps | 48.06 vs 69.63 (+21.57, +30.98%): beats (DM z +76.94) | 55.73 vs 85.08 (+29.35, +34.50%): beats (DM z +59.20) | 64.93 vs 98.06 (+33.12, +33.78%): beats (DM z +53.15) |
| const_var | variance/nll | 6.0495 vs 6.5331 (+0.4836): beats (DM z +59.17) | 6.1708 vs 6.7339 (+0.5631): beats (DM z +45.09) | 6.3331 vs 6.8767 (+0.5436): beats (DM z +44.38) |
| const_var | variance/pit_ks | 0.2083 vs 0.2961 (+0.0877): beats (boot z +15.27) | 0.1947 vs 0.2994 (+0.1046): beats (boot z +13.84) | 0.1992 vs 0.2958 (+0.0965): beats (boot z +16.21) |
| const_var | variance/corr_var_err2_spearman | 0.0875 vs 0.0000 (+0.0875): beats (boot z +4.35) | 0.0609 vs 0.0000 (+0.0609): beats (boot z +3.10) | 0.0763 vs 0.0000 (+0.0763): beats (boot z +3.33) |
| rv_gauss | variance/crps | 48.06 vs 38.96 (-9.10, -23.35%): does not beat, significantly worse (DM z -29.02) | 55.73 vs 47.60 (-8.12, -17.07%): does not beat, significantly worse (DM z -20.87) | 64.93 vs 54.77 (-10.17, -18.56%): does not beat, significantly worse (DM z -18.99) |
| rv_gauss | variance/nll | 6.0495 vs 5.8315 (-0.2180): does not beat, significantly worse (DM z -4.01) | 6.1708 vs 6.0365 (-0.1343): does not beat, significantly worse (DM z -2.35) | 6.3331 vs 6.1751 (-0.1580): does not beat, significantly worse (DM z -2.48) |
| rv_gauss | variance/pit_ks | 0.2083 vs 0.0397 (-0.1686): does not beat, significantly worse (boot z -28.40) | 0.1947 vs 0.0413 (-0.1534): does not beat, significantly worse (boot z -24.46) | 0.1992 vs 0.0414 (-0.1578): does not beat, significantly worse (boot z -23.78) |
| rv_gauss | variance/corr_var_err2_spearman | 0.0875 vs 0.1063 (-0.0187): does not beat, noise (boot z -1.22) | 0.0609 vs 0.0816 (-0.0207): does not beat, noise (boot z -1.22) | 0.0763 vs 0.0804 (-0.0042): does not beat, noise (boot z -0.25) |
| har | variance/crps | 48.06 vs 38.58 (-9.48, -24.56%): does not beat, significantly worse (DM z -31.69) | 55.73 vs 47.11 (-8.62, -18.30%): does not beat, significantly worse (DM z -23.29) | 64.93 vs 54.19 (-10.74, -19.82%): does not beat, significantly worse (DM z -21.36) |
| har | variance/nll | 6.0495 vs 5.7705 (-0.2790): does not beat, significantly worse (DM z -6.40) | 6.1708 vs 5.9706 (-0.2003): does not beat, significantly worse (DM z -4.53) | 6.3331 vs 6.1065 (-0.2266): does not beat, significantly worse (DM z -4.66) |
| har | variance/pit_ks | 0.2083 vs 0.0455 (-0.1628): does not beat, significantly worse (boot z -36.02) | 0.1947 vs 0.0494 (-0.1453): does not beat, significantly worse (boot z -30.55) | 0.1992 vs 0.0528 (-0.1465): does not beat, significantly worse (boot z -30.18) |
| har | variance/corr_var_err2_spearman | 0.0875 vs 0.1197 (-0.0322): does not beat, significantly worse (boot z -2.34) | 0.0609 vs 0.0954 (-0.0345): does not beat, significantly worse (boot z -2.24) | 0.0763 vs 0.0918 (-0.0155): does not beat, noise (boot z -1.04) |

## Backtest (costs included)

- n_trades: 145
- total_return: 0.0814
- sharpe_net: 10.1131
- sharpe_gross: 10.1131
- sortino: 13.4795
- max_drawdown: 0.0196
- hit_rate: 0.6414
- hit_rate_gross: 0.6414
- profit_factor: 1.6315
- avg_hold_bars: 12.3034
- exposure: 0.1201
- turnover: 300.9521
- fees_paid: 0.0000
- traded_notional: 3009014.8380
- breakeven_cost_bps: 5.4136
- gross_edge_per_trade_bps: 5.4495
- costs_paid: 0.0000
- gross_pnl: 814.4755
- net_pnl: 814.4755

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 28.7062, indicator 79.3457 (clip 20).
Clipped steps over the run: main 1.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 14.1931 / 6.6576 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4542.0000 / 4643.0000 / 4675.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.3304 / 2.7401 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4432.0000 / 4637.0000 / 4668.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.9716 / 12.0065 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4465.0000 / 4598.0000 / 4683.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.4303 / 6.3978 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 5409.0000 / 5569.0000 / 5615.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.1698 / 12.5375 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4534.0000 / 4610.0000 / 4694.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.0624 / 37.7433 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4493.0000 / 4652.0000 / 4691.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 28.7062 / 78.7906 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 4617.0000 / 4819.0000 / 4853.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 18.4067 / 79.3457 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4463.0000 / 4593.0000 / 4669.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 15.6700 / 58.4668 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 4529.0000 / 4649.0000 / 4674.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 15.3281 / 12.1537 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4497.0000 / 4612.0000 / 4692.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.878 (corr skip/tower=-0.067), h1=0.720 (corr skip/tower=-0.050), h2=0.743 (corr skip/tower=-0.287).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2021-07-10T06:29:00 .. 2021-07-20T13:59:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3586, long_above 0.5105, short_below 0.4611, median 0.4828. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +8.14% | +10.11 | +1.96% | 145 |
| buy and hold | -12.37% | -7.57 | +15.23% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.40% .. +4.92%) | +0.19% | +0.38 | | |

The random null enters at the strategy's rate (0.0111 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 99% of its seeds on net return, 96% on net Sharpe and 99% on gross return.
