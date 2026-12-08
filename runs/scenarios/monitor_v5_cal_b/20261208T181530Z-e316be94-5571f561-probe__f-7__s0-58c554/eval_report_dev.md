# Evaluation report - dev split - run `20261208T181530Z-e316be94-5571f561-probe__f-7__s0-58c554`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9904 | 10749 | 11190 |
| n_eff of the scored moves (n scored // bars ahead) | 990 | 716 | 559 |
| true up-rate | 0.4979 | 0.4939 | 0.5013 |
| calls up (predicted up-rate) | 0.2852 | 0.2754 | 0.2277 |
| accuracy | 0.5206 | 0.5197 | 0.5032 |
| balanced accuracy | 0.5197 | 0.5169 | 0.5039 |
| precision (up) | 0.5324 | 0.5247 | 0.5098 |
| recall / sensitivity (up) | 0.3050 | 0.2925 | 0.2316 |
| specificity (down) | 0.7344 | 0.7414 | 0.7762 |
| F1 (up) | 0.3878 | 0.3756 | 0.3185 |
| MCC | 0.0436 | 0.0379 | 0.0093 |
| AUC | 0.5313 | 0.5255 | 0.5213 |
| AUC unmasked (every bar that moved, no deadband) | 0.5273 | 0.5234 | 0.5178 |
| Brier | 0.2501 | 0.2503 | 0.2506 |
| ECE (positive class) | 0.0173 | 0.0152 | 0.0286 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0021 | 0.0061 | 0.0013 |
| TP / FP / TN / FN | 1504 / 1321 / 3652 / 3427 | 1553 / 1407 / 4033 / 3756 | 1299 / 1249 / 4332 / 4310 |
| Gaussian readout: calls up | 0.2714 | 0.2184 | 0.2570 |
| Gaussian readout: MCC | 0.0194 | 0.0010 | 0.0231 |
| Gaussian readout: AUC | 0.5197 | 0.5100 | 0.5107 |
| Gaussian readout: Brier | 0.2499 | 0.2499 | 0.2500 |
| Gaussian readout: ECE | 0.0033 | 0.0099 | 0.0076 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.28 | 153.64 | 176.91 |
| RMSE ($), raw heads | 126.22 | 155.11 | 180.20 |
| RMSE ($), zero prediction | 125.18 | 153.33 | 176.76 |
| MAE ($), served | 84.49 | 103.91 | 119.54 |
| MAE ($), raw heads | 84.93 | 104.66 | 122.42 |
| MAE ($), zero prediction | 84.51 | 103.93 | 119.52 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0016 | -0.0041 | -0.0017 |
| skill vs zero, raw heads | -0.0167 | -0.0234 | -0.0393 |
| EV, served | -0.0011 | -0.0024 | -0.0007 |
| EV, raw heads | -0.0126 | -0.0154 | -0.0250 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0235 | -0.0161 | -0.0055 |
| corr, Spearman, raw heads | 0.0233 | 0.0119 | 0.0128 |
| mean predicted ($), served | -1.04 | -3.22 | -2.25 |
| mean predicted ($), raw heads | -5.46 | -9.91 | -15.94 |
| mean realised ($) | 3.05 | 4.55 | 6.11 |
| share predicted up, raw heads | 0.2778 | 0.2172 | 0.2409 |
| share realised up | 0.4955 | 0.4931 | 0.4966 |
| shrink beta (served = beta x raw, fit on cal) | 0.1899 | 0.3244 | 0.1410 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.65 | 77.76 | 89.76 |
| CRPSS vs constant variance | 0.1457 | 0.1493 | 0.1492 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1728 | 0.1705 | 0.1717 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1695 | 0.1675 | 0.1695 |
| NLL | 6.1442 | 6.3290 | 6.4779 |
| PIT KS | 0.0937 | 0.0854 | 0.0897 |
| var / err^2 Spearman | 0.3984 | 0.3854 | 0.3896 |
| coverage of the 90% interval | 0.8987 | 0.8992 | 0.8996 |
| width of the 90% interval ($) | 363.38 | 449.45 | 520.67 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0014 | [-0.0389, 0.0348] | NOISE |
| h1 | 0.0037 | [-0.0325, 0.0439] | NOISE |
| h2 | 0.0276 | [-0.0059, 0.0643] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.190 / h1 0.324 / h2 0.141) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7211 | 0.8591 | 0.5952 |
| abs(d h1) <= abs(d h2) | 0.7769 | 0.3839 | 0.5662 |
| full chain h0 <= h1 <= h2 | 0.5579 | 0.2837 | 0.3056 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7328 | 0.7597 | 0.7751 | 0.5716 |
| expected if the two signs were independent | 0.6089 | 0.6427 | 0.6519 | 0.4493 |

- P(up) unanimity (all three horizons call the same side): 0.8676

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0436 vs 0.0362 (+0.0074): beats, noise (boot z +1.14) | 0.0379 vs 0.0215 (+0.0164): beats (boot z +2.08) | 0.0093 vs 0.0162 (-0.0069): does not beat, noise (boot z -0.91) |
| logreg_lags | direction/auc | 0.5313 vs 0.5296 (+0.0017): beats, noise (boot z +0.77) | 0.5255 vs 0.5212 (+0.0043): beats, noise (boot z +0.88) | 0.5213 vs 0.5193 (+0.0020): beats, noise (boot z +0.41) |
| logreg_lags | direction/brier | 0.2501 vs 0.2495 (-0.0006): does not beat, noise (DM z -0.92) | 0.2503 vs 0.2497 (-0.0005): does not beat, noise (DM z -0.82) | 0.2506 vs 0.2500 (-0.0006): does not beat, noise (DM z -1.08) |
| logreg_lags | direction/ece_pos | 0.0173 vs 0.0078 (-0.0095): does not beat, noise (boot z -1.27) | 0.0152 vs 0.0064 (-0.0087): does not beat, noise (boot z -1.66) | 0.0286 vs 0.0132 (-0.0153): does not beat, significantly worse (boot z -2.16) |
| logreg_lags | direction/acc | 0.5206 vs 0.5168 (+0.0038): beats, noise (DM z +1.31) | 0.5197 vs 0.5123 (+0.0073): beats, noise (DM z +1.94) | 0.5032 vs 0.5060 (-0.0028): does not beat, noise (DM z -0.87) |
| logreg_lags | direction/bal_acc | 0.5197 vs 0.5157 (+0.0040): beats, noise (boot z +1.37) | 0.5169 vs 0.5090 (+0.0080): beats (boot z +2.27) | 0.5039 vs 0.5067 (-0.0028): does not beat, noise (boot z -0.89) |
| contrarian | direction/mcc | 0.0436 vs 0.0237 (+0.0199): beats, noise (boot z +1.28) | 0.0379 vs 0.0400 (-0.0021): does not beat, noise (boot z -0.15) | 0.0093 vs 0.0176 (-0.0083): does not beat, noise (boot z -0.50) |
| contrarian | direction/auc | 0.5313 vs 0.5228 (+0.0084): beats, noise (boot z +0.94) | 0.5255 vs 0.5341 (-0.0086): does not beat, noise (boot z -1.13) | 0.5213 vs 0.5191 (+0.0022): beats, noise (boot z +0.25) |
| contrarian | direction/brier | 0.2501 vs 0.2497 (-0.0005): does not beat, noise (DM z -0.54) | 0.2503 vs 0.2495 (-0.0008): does not beat, noise (DM z -0.98) | 0.2506 vs 0.2498 (-0.0008): does not beat, noise (DM z -0.97) |
| contrarian | direction/ece_pos | 0.0173 vs 0.0059 (-0.0114): does not beat, noise (boot z -1.56) | 0.0152 vs 0.0056 (-0.0096): does not beat, noise (boot z -0.94) | 0.0286 vs 0.0091 (-0.0195): does not beat, noise (boot z -1.85) |
| contrarian | direction/acc | 0.5206 vs 0.5110 (+0.0096): beats, noise (DM z +1.31) | 0.5197 vs 0.5201 (-0.0005): does not beat, noise (DM z -0.07) | 0.5032 vs 0.5068 (-0.0036): does not beat, noise (DM z -0.50) |
| contrarian | direction/bal_acc | 0.5197 vs 0.5098 (+0.0099): beats, noise (boot z +1.45) | 0.5169 vs 0.5169 (+0.0001): beats, noise (boot z +0.01) | 0.5039 vs 0.5075 (-0.0036): does not beat, noise (boot z -0.51) |
| class_prior | direction/mcc | 0.0436 vs 0.0000 (+0.0436): beats, noise (boot z +1.89) | 0.0379 vs 0.0000 (+0.0379): beats, noise (boot z +1.49) | 0.0093 vs 0.0000 (+0.0093): beats, noise (boot z +0.38) |
| class_prior | direction/auc | 0.5313 vs 0.5000 (+0.0313): beats (boot z +2.19) | 0.5255 vs 0.5000 (+0.0255): beats, noise (boot z +1.64) | 0.5213 vs 0.5000 (+0.0213): beats, noise (boot z +1.35) |
| class_prior | direction/brier | 0.2501 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.09) | 0.2503 vs 0.2500 (-0.0003): does not beat, noise (DM z -0.27) | 0.2506 vs 0.2501 (-0.0005): does not beat, noise (DM z -0.48) |
| class_prior | direction/ece_pos | 0.0173 vs 0.0046 (-0.0127): does not beat, noise (boot z -1.70) | 0.0152 vs 0.0019 (-0.0133): does not beat, noise (boot z -1.43) | 0.0286 vs 0.0076 (-0.0209): does not beat, noise (boot z -1.79) |
| class_prior | direction/acc | 0.5206 vs 0.5021 (+0.0185): beats, noise (DM z +1.49) | 0.5197 vs 0.5061 (+0.0136): beats, noise (DM z +0.99) | 0.5032 vs 0.4987 (+0.0045): beats, noise (DM z +0.35) |
| class_prior | direction/bal_acc | 0.5197 vs 0.5000 (+0.0197): beats, noise (boot z +1.91) | 0.5169 vs 0.5000 (+0.0169): beats, noise (boot z +1.50) | 0.5039 vs 0.5000 (+0.0039): beats, noise (boot z +0.38) |
| zero_delta | delta/rmse | 125.28 vs 125.18 (-0.10, -0.08%): does not beat, noise (DM z -1.30) | 153.64 vs 153.33 (-0.31, -0.20%): does not beat, noise (DM z -1.16) | 176.91 vs 176.76 (-0.15, -0.09%): does not beat, noise (DM z -0.98) |
| zero_delta | delta/mae | 84.49 vs 84.51 (+0.02, +0.03%): beats, noise (DM z +0.51) | 103.91 vs 103.93 (+0.01, +0.01%): beats, noise (DM z +0.09) | 119.54 vs 119.52 (-0.02, -0.02%): does not beat, noise (DM z -0.18) |
| mean_delta | delta/rmse | 125.28 vs 125.48 (+0.20, +0.16%): beats, noise (DM z +1.65) | 153.64 vs 153.88 (+0.24, +0.16%): beats, noise (DM z +0.92) | 176.91 vs 177.61 (+0.70, +0.39%): beats, noise (DM z +1.89) |
| mean_delta | delta/mae | 84.49 vs 84.69 (+0.20, +0.23%): beats, noise (DM z +1.79) | 103.91 vs 104.18 (+0.26, +0.25%): beats, noise (DM z +1.42) | 119.54 vs 120.03 (+0.49, +0.41%): beats, noise (DM z +1.67) |
| const_var | variance/crps | 63.65 vs 74.51 (+10.86, +14.57%): beats (DM z +27.15) | 77.76 vs 91.41 (+13.65, +14.93%): beats (DM z +20.09) | 89.76 vs 105.50 (+15.74, +14.92%): beats (DM z +18.58) |
| const_var | variance/nll | 6.1442 vs 6.4525 (+0.3083): beats (DM z +18.52) | 6.3290 vs 6.6528 (+0.3238): beats (DM z +12.27) | 6.4779 vs 6.7939 (+0.3161): beats (DM z +12.73) |
| const_var | variance/pit_ks | 0.0937 vs 0.1880 (+0.0943): beats (boot z +16.45) | 0.0854 vs 0.1936 (+0.1081): beats (boot z +17.09) | 0.0897 vs 0.1974 (+0.1077): beats (boot z +17.33) |
| const_var | variance/corr_var_err2_spearman | 0.3984 vs 0.0000 (+0.3984): beats (boot z +16.16) | 0.3854 vs 0.0000 (+0.3854): beats (boot z +13.90) | 0.3896 vs 0.0000 (+0.3896): beats (boot z +13.32) |
| rv_gauss | variance/crps | 63.65 vs 61.88 (-1.77, -2.86%): does not beat, significantly worse (DM z -8.72) | 77.76 vs 76.09 (-1.67, -2.19%): does not beat, significantly worse (DM z -5.85) | 89.76 vs 87.62 (-2.14, -2.44%): does not beat, significantly worse (DM z -6.09) |
| rv_gauss | variance/nll | 6.1442 vs 6.1562 (+0.0121): beats, noise (DM z +0.28) | 6.3290 vs 6.3579 (+0.0290): beats, noise (DM z +0.70) | 6.4779 vs 6.4922 (+0.0144): beats, noise (DM z +0.32) |
| rv_gauss | variance/pit_ks | 0.0937 vs 0.0274 (-0.0663): does not beat, significantly worse (boot z -8.12) | 0.0854 vs 0.0309 (-0.0546): does not beat, significantly worse (boot z -5.50) | 0.0897 vs 0.0309 (-0.0588): does not beat, significantly worse (boot z -5.40) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3984 vs 0.4010 (-0.0026): does not beat, noise (boot z -0.38) | 0.3854 vs 0.3986 (-0.0132): does not beat, noise (boot z -1.58) | 0.3896 vs 0.3986 (-0.0090): does not beat, noise (boot z -1.14) |
| har | variance/crps | 63.65 vs 61.63 (-2.02, -3.27%): does not beat, significantly worse (DM z -10.30) | 77.76 vs 75.82 (-1.94, -2.56%): does not beat, significantly worse (DM z -6.52) | 89.76 vs 87.38 (-2.38, -2.72%): does not beat, significantly worse (DM z -6.69) |
| har | variance/nll | 6.1442 vs 6.1023 (-0.0418): does not beat, noise (DM z -1.65) | 6.3290 vs 6.3066 (-0.0224): does not beat, noise (DM z -1.00) | 6.4779 vs 6.4489 (-0.0289): does not beat, noise (DM z -1.07) |
| har | variance/pit_ks | 0.0937 vs 0.0201 (-0.0736): does not beat, significantly worse (boot z -11.29) | 0.0854 vs 0.0205 (-0.0649): does not beat, significantly worse (boot z -7.28) | 0.0897 vs 0.0208 (-0.0689): does not beat, significantly worse (boot z -9.11) |
| har | variance/corr_var_err2_spearman | 0.3984 vs 0.4110 (-0.0126): does not beat, noise (boot z -1.85) | 0.3854 vs 0.4091 (-0.0237): does not beat, significantly worse (boot z -2.83) | 0.3896 vs 0.4076 (-0.0180): does not beat, significantly worse (boot z -2.01) |

## Backtest (costs included)

- n_trades: 386
- total_return: -0.0413
- sharpe_net: -4.7269
- sharpe_gross: -4.7269
- sortino: -6.3015
- max_drawdown: 0.0513
- hit_rate: 0.5674
- hit_rate_gross: 0.5674
- profit_factor: 0.8972
- avg_hold_bars: 11.8912
- exposure: 0.3091
- turnover: 761.2864
- fees_paid: 0.0000
- traded_notional: 7613146.7771
- breakeven_cost_bps: -1.0855
- gross_edge_per_trade_bps: -1.0604
- costs_paid: 0.0000
- gross_pnl: -413.2012
- net_pnl: -413.2012

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 48.1805, indicator 554.1991 (clip 20).
Clipped steps over the run: main 10.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.8526 / 16.7606 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3750.0000 / 3982.0000 / 4104.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.5691 / 2.8536 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3769.0000 / 3960.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.6558 / 40.4042 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3789.0000 / 3983.0000 / 4088.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 24.9776 / 146.3026 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 4541.0000 / 4801.0000 / 4937.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.2818 / 21.8898 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3753.0000 / 3993.0000 / 4144.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.0727 / 60.7444 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3754.0000 / 3975.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 33.5467 / 64.5840 | 6.0000 / 5.0000 | 14.0% / 11.6% | 0.0000 | 3929.0000 / 4148.0000 / 4263.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 48.1805 / 554.1991 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3747.0000 / 3966.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.983 (corr skip/tower=-0.076), h1=0.974 (corr skip/tower=-0.148), h2=0.994 (corr skip/tower=-0.204).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-31T00:51:00 .. 2026-04-10T08:21:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3757, long_above 0.5299, short_below 0.4423, median 0.4817. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -4.13% | -4.73 | +5.13% | 386 |
| buy and hold | +6.89% | +5.91 | +5.00% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.08% .. +6.34%) | +0.05% | +0.06 | | |

The random null enters at the strategy's rate (0.0376 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 13% of its seeds on net return, 18% on net Sharpe and 13% on gross return.
