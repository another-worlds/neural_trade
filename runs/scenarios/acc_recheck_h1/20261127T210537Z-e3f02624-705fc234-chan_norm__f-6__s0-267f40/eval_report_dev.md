# Evaluation report - dev split - run `20261127T210537Z-e3f02624-705fc234-chan_norm__f-6__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8505 | 9569 | 10243 |
| n_eff of the scored moves (n scored // bars ahead) | 850 | 637 | 512 |
| true up-rate | 0.5153 | 0.5144 | 0.5139 |
| calls up (predicted up-rate) | 0.7042 | 0.4349 | 0.4728 |
| accuracy | 0.4899 | 0.4973 | 0.5032 |
| balanced accuracy | 0.4837 | 0.4992 | 0.5039 |
| precision (up) | 0.5038 | 0.5135 | 0.5181 |
| recall / sensitivity (up) | 0.6883 | 0.4342 | 0.4766 |
| specificity (down) | 0.2790 | 0.5642 | 0.5312 |
| F1 (up) | 0.5818 | 0.4705 | 0.4965 |
| MCC | -0.0358 | -0.0016 | 0.0079 |
| AUC | 0.4802 | 0.5079 | 0.4983 |
| Brier | 0.2500 | 0.2502 | 0.2501 |
| ECE (positive class) | 0.0153 | 0.0253 | 0.0137 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0144 | 0.0139 |
| TP / FP / TN / FN | 3017 / 2972 / 1150 / 1366 | 2137 / 2025 / 2622 / 2785 | 2509 / 2334 / 2645 / 2755 |
| Gaussian readout: calls up | 0.7102 | 0.5554 | 0.6411 |
| Gaussian readout: MCC | 0.0043 | 0.0131 | 0.0188 |
| Gaussian readout: AUC | 0.5148 | 0.5119 | 0.5171 |
| Gaussian readout: Brier | 0.2497 | 0.2499 | 0.2497 |
| Gaussian readout: ECE | 0.0092 | 0.0132 | 0.0096 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 108.23 | 131.31 | 151.58 |
| RMSE ($), raw heads | 109.71 | 133.03 | 156.21 |
| RMSE ($), zero prediction | 108.31 | 131.35 | 151.65 |
| MAE ($), served | 72.27 | 88.13 | 101.70 |
| MAE ($), raw heads | 74.90 | 90.07 | 105.84 |
| MAE ($), zero prediction | 72.26 | 88.11 | 101.70 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0014 | 0.0007 | 0.0010 |
| skill vs zero, raw heads | -0.0260 | -0.0257 | -0.0610 |
| EV, served | 0.0009 | 0.0004 | 0.0002 |
| EV, raw heads | -0.0194 | -0.0269 | -0.0589 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0316 | 0.0205 | 0.0180 |
| corr, Spearman, raw heads | 0.0125 | 0.0159 | 0.0114 |
| mean predicted ($), served | 1.43 | 0.71 | 1.69 |
| mean predicted ($), raw heads | 12.35 | 5.12 | 15.31 |
| mean realised ($) | 3.02 | 4.50 | 5.99 |
| share predicted up, raw heads | 0.7430 | 0.5499 | 0.6285 |
| share realised up | 0.5035 | 0.5076 | 0.5087 |
| shrink beta (served = beta x raw, fit on cal) | 0.1158 | 0.1394 | 0.1101 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 54.22 | 64.87 | 74.83 |
| CRPSS vs constant variance | 0.1120 | 0.1283 | 0.1272 |
| NLL | 6.0119 | 6.1843 | 6.3445 |
| PIT KS | 0.0825 | 0.0609 | 0.0592 |
| var / err^2 Spearman | 0.3300 | 0.3495 | 0.3442 |
| coverage of the 90% interval | 0.8965 | 0.9060 | 0.9084 |
| width of the 90% interval ($) | 313.75 | 392.12 | 454.30 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0002 | [-0.0375, 0.0335] | NOISE |
| h1 | 0.0038 | [-0.0337, 0.0409] | NOISE |
| h2 | -0.0174 | [-0.0500, 0.0145] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.116 / h1 0.139 / h2 0.110) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5179 | 0.5893 | 0.5946 |
| abs(d h1) <= abs(d h2) | 0.7134 | 0.6242 | 0.5786 |
| full chain h0 <= h1 <= h2 | 0.3584 | 0.3472 | 0.3087 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6691 | 0.6464 | 0.6099 | 0.2926 |
| expected if the two signs were independent | 0.5831 | 0.4897 | 0.4826 | 0.1806 |

- P(up) unanimity (all three horizons call the same side): 0.4014

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0358 vs 0.0076 (-0.0433): does not beat, noise (boot z -1.27) | -0.0016 vs 0.0065 (-0.0081): does not beat, noise (boot z -0.34) | 0.0079 vs 0.0105 (-0.0026): does not beat, noise (boot z -0.07) |
| logreg_lags | direction/auc | 0.4802 vs 0.5037 (-0.0235): does not beat, noise (boot z -1.07) | 0.5079 vs 0.5056 (+0.0024): beats, noise (boot z +0.21) | 0.4983 vs 0.4938 (+0.0045): beats, noise (boot z +0.22) |
| logreg_lags | direction/brier | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +0.79) | 0.2502 vs 0.2506 (+0.0003): beats, noise (DM z +0.47) | 0.2501 vs 0.2510 (+0.0009): beats, noise (DM z +0.97) |
| logreg_lags | direction/ece_pos | 0.0153 vs 0.0307 (+0.0155): beats, noise (boot z +1.33) | 0.0253 vs 0.0311 (+0.0058): beats, noise (boot z +0.52) | 0.0137 vs 0.0333 (+0.0196): beats, noise (boot z +1.60) |
| logreg_lags | direction/acc | 0.4899 vs 0.4930 (-0.0031): does not beat, noise (DM z -0.15) | 0.4973 vs 0.4933 (+0.0041): beats, noise (DM z +0.30) | 0.5032 vs 0.4941 (+0.0091): beats, noise (DM z +0.49) |
| logreg_lags | direction/bal_acc | 0.4837 vs 0.5029 (-0.0192): does not beat, noise (boot z -1.34) | 0.4992 vs 0.5025 (-0.0033): does not beat, noise (boot z -0.31) | 0.5039 vs 0.5038 (+0.0002): beats, noise (boot z +0.01) |
| class_prior | direction/mcc | -0.0358 vs 0.0000 (-0.0358): does not beat, noise (boot z -1.59) | -0.0016 vs 0.0000 (-0.0016): does not beat, noise (boot z -0.06) | 0.0079 vs 0.0000 (+0.0079): beats, noise (boot z +0.33) |
| class_prior | direction/auc | 0.4802 vs 0.5000 (-0.0198): does not beat, noise (boot z -1.40) | 0.5079 vs 0.5000 (+0.0079): beats, noise (boot z +0.50) | 0.4983 vs 0.5000 (-0.0017): does not beat, noise (boot z -0.12) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.71) | 0.2502 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.30) | 0.2501 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.21) |
| class_prior | direction/ece_pos | 0.0153 vs 0.0160 (+0.0007): beats, noise (boot z +0.08) | 0.0253 vs 0.0148 (-0.0105): does not beat, noise (boot z -0.96) | 0.0137 vs 0.0152 (+0.0015): beats, noise (boot z +0.28) |
| class_prior | direction/acc | 0.4899 vs 0.4847 (+0.0053): beats, noise (DM z +0.24) | 0.4973 vs 0.4856 (+0.0117): beats, noise (DM z +0.60) | 0.5032 vs 0.4861 (+0.0171): beats, noise (DM z +0.81) |
| class_prior | direction/bal_acc | 0.4837 vs 0.5000 (-0.0163): does not beat, noise (boot z -1.59) | 0.4992 vs 0.5000 (-0.0008): does not beat, noise (boot z -0.06) | 0.5039 vs 0.5000 (+0.0039): beats, noise (boot z +0.33) |
| zero_delta | delta/rmse | 108.23 vs 108.31 (+0.08, +0.07%): beats, noise (DM z +1.28) | 131.31 vs 131.35 (+0.05, +0.04%): beats, noise (DM z +0.45) | 151.58 vs 151.65 (+0.07, +0.05%): beats, noise (DM z +0.45) |
| zero_delta | delta/mae | 72.27 vs 72.26 (-0.02, -0.02%): does not beat, noise (DM z -0.35) | 88.13 vs 88.11 (-0.02, -0.02%): does not beat, noise (DM z -0.22) | 101.70 vs 101.70 (-0.00, -0.00%): does not beat, noise (DM z -0.04) |
| mean_delta | delta/rmse | 108.23 vs 108.29 (+0.06, +0.06%): beats, noise (DM z +1.12) | 131.31 vs 131.32 (+0.02, +0.01%): beats, noise (DM z +0.15) | 151.58 vs 151.60 (+0.02, +0.02%): beats, noise (DM z +0.16) |
| mean_delta | delta/mae | 72.27 vs 72.25 (-0.02, -0.02%): does not beat, noise (DM z -0.44) | 88.13 vs 88.10 (-0.03, -0.03%): does not beat, noise (DM z -0.38) | 101.70 vs 101.68 (-0.02, -0.02%): does not beat, noise (DM z -0.21) |
| const_var | variance/crps | 54.22 vs 61.06 (+6.84, +11.20%): beats (DM z +26.58) | 64.87 vs 74.42 (+9.55, +12.83%): beats (DM z +20.85) | 74.83 vs 85.74 (+10.91, +12.72%): beats (DM z +17.75) |
| const_var | variance/nll | 6.0119 vs 6.2348 (+0.2228): beats (DM z +8.68) | 6.1843 vs 6.4328 (+0.2485): beats (DM z +5.31) | 6.3445 vs 6.5739 (+0.2294): beats (DM z +3.72) |
| const_var | variance/pit_ks | 0.0825 vs 0.1607 (+0.0782): beats (boot z +19.89) | 0.0609 vs 0.1645 (+0.1036): beats (boot z +18.26) | 0.0592 vs 0.1673 (+0.1081): beats (boot z +18.47) |
| const_var | variance/corr_var_err2_spearman | 0.3300 vs 0.0000 (+0.3300): beats (boot z +14.16) | 0.3495 vs 0.0000 (+0.3495): beats (boot z +13.72) | 0.3442 vs 0.0000 (+0.3442): beats (boot z +12.58) |

## Backtest (costs included)

- n_trades: 459
- total_return: -0.0613
- sharpe_net: -10.7501
- sharpe_gross: -10.7501
- sortino: -14.4454
- max_drawdown: 0.0670
- hit_rate: 0.4771
- hit_rate_gross: 0.4771
- profit_factor: 0.7813
- avg_hold_bars: 12.4902
- exposure: 0.3860
- turnover: 893.1232
- fees_paid: 0.0000
- traded_notional: 8931099.0229
- breakeven_cost_bps: -1.3737
- gross_edge_per_trade_bps: -1.3652
- costs_paid: 0.0000
- gross_pnl: -613.4380
- net_pnl: -613.4380

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 34.5657, indicator 135.0481 (clip 20).
Clipped steps over the run: main 3.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 34.5657 / 135.0481 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3836.0000 / 4080.0000 / 4216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0809 / 3.4132 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3802.0000 / 4098.0000 / 4211.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.5410 / 3.0934 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3856.0000 / 4101.0000 / 4257.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.0867 / 52.4465 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4595.0000 / 4952.0000 / 5112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.2338 / 15.4221 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3773.0000 / 4068.0000 / 4238.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.6344 / 77.1580 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3889.0000 / 4102.0000 / 4224.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.9022 / 18.1685 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3979.0000 / 4199.0000 / 4377.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 10.7258 / 12.0627 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3868.0000 / 4113.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 22.5907 / 15.1948 | 2.0000 / 0.0000 | 4.7% / 0.0% | 0.0000 | 3789.0000 / 4086.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.453 (corr skip/tower=-0.900), h1=0.288 (corr skip/tower=-0.219), h2=0.755 (corr skip/tower=-0.714).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-30T23:24:00 .. 2026-05-11T06:54:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3735, long_above 0.5210, short_below 0.4765, median 0.4978. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -6.13% | -10.75 | +6.70% | 459 |
| buy and hold | +5.91% | +6.71 | +4.32% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.75% .. +3.93%) | -0.32% | -0.60 | | |

The random null enters at the strategy's rate (0.0503 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 2% of its seeds on net return, 4% on net Sharpe and 2% on gross return.
