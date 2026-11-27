# Evaluation report - dev split - run `20261127T184925Z-1cb46ac2-000f8045-control__f-6__s0-d698d1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8505 | 9569 | 10243 |
| n_eff of the scored moves (n scored // bars ahead) | 850 | 637 | 512 |
| true up-rate | 0.5153 | 0.5144 | 0.5139 |
| calls up (predicted up-rate) | 0.3768 | 0.3636 | 0.3363 |
| accuracy | 0.4838 | 0.5091 | 0.4872 |
| balanced accuracy | 0.4876 | 0.5131 | 0.4917 |
| precision (up) | 0.4989 | 0.5323 | 0.5016 |
| recall / sensitivity (up) | 0.3648 | 0.3763 | 0.3283 |
| specificity (down) | 0.6104 | 0.6499 | 0.6552 |
| F1 (up) | 0.4215 | 0.4409 | 0.3968 |
| MCC | -0.0256 | 0.0272 | -0.0175 |
| AUC | 0.4871 | 0.5171 | 0.4890 |
| Brier | 0.2500 | 0.2498 | 0.2503 |
| ECE (positive class) | 0.0163 | 0.0188 | 0.0232 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0144 | 0.0139 |
| TP / FP / TN / FN | 1599 / 1606 / 2516 / 2784 | 1852 / 1627 / 3020 / 3070 | 1728 / 1717 / 3262 / 3536 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.2605 | 0.3077 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | -0.0244 | 0.0013 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.4840 | 0.4860 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2503 | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0223 | 0.0144 |
| Gaussian readout of the raw heads: calls up | 0.4243 | 0.2605 | 0.3077 |
| Gaussian readout of the raw heads: MCC | -0.0066 | -0.0244 | 0.0013 |
| Gaussian readout of the raw heads: AUC | 0.4992 | 0.4840 | 0.4860 |
| Gaussian readout of the raw heads: Brier | 0.2517 | 0.2619 | 0.2596 |
| Gaussian readout of the raw heads: ECE | 0.0336 | 0.0889 | 0.0732 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 108.31 | 131.40 | 151.65 |
| RMSE ($), raw heads | 108.62 | 134.71 | 154.97 |
| RMSE ($), zero prediction | 108.31 | 131.35 | 151.65 |
| MAE ($), served | 72.26 | 88.17 | 101.71 |
| MAE ($), raw heads | 72.88 | 92.42 | 106.11 |
| MAE ($), zero prediction | 72.26 | 88.11 | 101.70 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0007 | -0.0000 |
| skill vs zero, raw heads | -0.0058 | -0.0518 | -0.0442 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0001 | 0.0001 |
| EV, raw heads | -0.0050 | -0.0311 | -0.0296 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0211 | -0.0005 | 0.0156 |
| corr, Spearman, raw heads | 0.0010 | -0.0130 | -0.0128 |
| mean predicted ($), served | 0.00 | -0.96 | -0.18 |
| mean predicted ($), raw heads | -1.25 | -14.93 | -13.31 |
| mean realised ($) | 3.02 | 4.50 | 5.99 |
| share predicted up, raw heads | 0.3807 | 0.2239 | 0.2784 |
| share realised up | 0.5035 | 0.5076 | 0.5087 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0646 | 0.0133 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 56.69 | 67.83 | 78.53 |
| CRPSS vs constant variance | 0.0716 | 0.0886 | 0.0841 |
| NLL | 6.0956 | 6.2558 | 6.4108 |
| PIT KS | 0.1240 | 0.1146 | 0.1208 |
| var / err^2 Spearman | 0.2601 | 0.2450 | 0.2562 |
| coverage of the 90% interval | 0.8970 | 0.9036 | 0.9080 |
| width of the 90% interval ($) | 313.18 | 391.20 | 454.72 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0083 | [-0.0249, 0.0403] | NOISE |
| h1 | 0.0073 | [-0.0277, 0.0425] | NOISE |
| h2 | -0.0001 | [-0.0316, 0.0269] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.065 / h2 0.013) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8570 | n/a (beta = 0: served delta is 0) | 0.5946 |
| abs(d h1) <= abs(d h2) | 0.6204 | 0.0632 | 0.5786 |
| full chain h0 <= h1 <= h2 | 0.4868 | n/a (beta = 0: served delta is 0) | 0.3087 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7400 | 0.6985 | 0.7470 | 0.4543 |
| expected if the two signs were independent | 0.5409 | 0.5871 | 0.5900 | 0.2851 |

- P(up) unanimity (all three horizons call the same side): 0.5406

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0256 vs 0.0076 (-0.0331): does not beat, noise (boot z -1.14) | 0.0272 vs 0.0065 (+0.0207): beats, noise (boot z +0.90) | -0.0175 vs 0.0105 (-0.0281): does not beat, noise (boot z -1.01) |
| logreg_lags | direction/auc | 0.4871 vs 0.5037 (-0.0166): does not beat, noise (boot z -0.90) | 0.5171 vs 0.5056 (+0.0115): beats, noise (boot z +1.04) | 0.4890 vs 0.4938 (-0.0048): does not beat, noise (boot z -0.29) |
| logreg_lags | direction/brier | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +0.79) | 0.2498 vs 0.2506 (+0.0007): beats, noise (DM z +1.36) | 0.2503 vs 0.2510 (+0.0007): beats, noise (DM z +0.86) |
| logreg_lags | direction/ece_pos | 0.0163 vs 0.0307 (+0.0144): beats, noise (boot z +1.48) | 0.0188 vs 0.0311 (+0.0123): beats, noise (boot z +1.52) | 0.0232 vs 0.0333 (+0.0102): beats, noise (boot z +0.96) |
| logreg_lags | direction/acc | 0.4838 vs 0.4930 (-0.0092): does not beat, noise (DM z -0.66) | 0.5091 vs 0.4933 (+0.0159): beats, noise (DM z +1.32) | 0.4872 vs 0.4941 (-0.0069): does not beat, noise (DM z -0.54) |
| logreg_lags | direction/bal_acc | 0.4876 vs 0.5029 (-0.0153): does not beat, noise (boot z -1.20) | 0.5131 vs 0.5025 (+0.0106): beats, noise (boot z +1.08) | 0.4917 vs 0.5038 (-0.0121): does not beat, noise (boot z -1.12) |
| class_prior | direction/mcc | -0.0256 vs 0.0000 (-0.0256): does not beat, noise (boot z -1.09) | 0.0272 vs 0.0000 (+0.0272): beats, noise (boot z +1.15) | -0.0175 vs 0.0000 (-0.0175): does not beat, noise (boot z -0.79) |
| class_prior | direction/auc | 0.4871 vs 0.5000 (-0.0129): does not beat, noise (boot z -0.88) | 0.5171 vs 0.5000 (+0.0171): beats, noise (boot z +1.15) | 0.4890 vs 0.5000 (-0.0110): does not beat, noise (boot z -0.80) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.73) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.39) | 0.2503 vs 0.2500 (-0.0003): does not beat, noise (DM z -0.84) |
| class_prior | direction/ece_pos | 0.0163 vs 0.0160 (-0.0003): does not beat, noise (boot z -0.04) | 0.0188 vs 0.0148 (-0.0040): does not beat, noise (boot z -0.90) | 0.0232 vs 0.0152 (-0.0080): does not beat, noise (boot z -0.91) |
| class_prior | direction/acc | 0.4838 vs 0.4847 (-0.0008): does not beat, noise (DM z -0.05) | 0.5091 vs 0.4856 (+0.0235): beats, noise (DM z +1.38) | 0.4872 vs 0.4861 (+0.0011): beats, noise (DM z +0.07) |
| class_prior | direction/bal_acc | 0.4876 vs 0.5000 (-0.0124): does not beat, noise (boot z -1.08) | 0.5131 vs 0.5000 (+0.0131): beats, noise (boot z +1.15) | 0.4917 vs 0.5000 (-0.0083): does not beat, noise (boot z -0.79) |
| zero_delta | delta/rmse | 108.31 vs 108.31 (+0.00, +0.00%): does not beat | 131.40 vs 131.35 (-0.05, -0.03%): does not beat, noise (DM z -1.04) | 151.65 vs 151.65 (-0.00, -0.00%): does not beat, noise (DM z -0.13) |
| zero_delta | delta/mae | 72.26 vs 72.26 (+0.00, +0.00%): does not beat | 88.17 vs 88.11 (-0.06, -0.06%): does not beat, noise (DM z -1.43) | 101.71 vs 101.70 (-0.01, -0.01%): does not beat, noise (DM z -1.04) |
| mean_delta | delta/rmse | 108.31 vs 108.29 (-0.02, -0.02%): does not beat, noise (DM z -1.04) | 131.40 vs 131.32 (-0.08, -0.06%): does not beat, noise (DM z -1.27) | 151.65 vs 151.60 (-0.05, -0.03%): does not beat, noise (DM z -0.99) |
| mean_delta | delta/mae | 72.26 vs 72.25 (-0.00, -0.00%): does not beat, noise (DM z -0.09) | 88.17 vs 88.10 (-0.07, -0.08%): does not beat, noise (DM z -1.14) | 101.71 vs 101.68 (-0.03, -0.03%): does not beat, noise (DM z -0.60) |
| const_var | variance/crps | 56.69 vs 61.06 (+4.37, +7.16%): beats (DM z +27.67) | 67.83 vs 74.42 (+6.60, +8.86%): beats (DM z +22.15) | 78.53 vs 85.74 (+7.21, +8.41%): beats (DM z +19.89) |
| const_var | variance/nll | 6.0956 vs 6.2348 (+0.1392): beats (DM z +14.06) | 6.2558 vs 6.4328 (+0.1770): beats (DM z +13.25) | 6.4108 vs 6.5739 (+0.1631): beats (DM z +11.02) |
| const_var | variance/pit_ks | 0.1240 vs 0.1607 (+0.0366): beats (boot z +12.60) | 0.1146 vs 0.1645 (+0.0499): beats (boot z +9.69) | 0.1208 vs 0.1673 (+0.0465): beats (boot z +12.02) |
| const_var | variance/corr_var_err2_spearman | 0.2601 vs 0.0000 (+0.2601): beats (boot z +10.37) | 0.2450 vs 0.0000 (+0.2450): beats (boot z +8.72) | 0.2562 vs 0.0000 (+0.2562): beats (boot z +8.60) |

## Backtest (costs included)

- n_trades: 547
- total_return: -0.0446
- sharpe_net: -7.3985
- sharpe_gross: -7.3985
- sortino: -10.0038
- max_drawdown: 0.0504
- hit_rate: 0.4863
- hit_rate_gross: 0.4863
- profit_factor: 0.8564
- avg_hold_bars: 10.1974
- exposure: 0.3756
- turnover: 1060.0498
- fees_paid: 0.0000
- traded_notional: 10601375.5688
- breakeven_cost_bps: -0.8416
- gross_edge_per_trade_bps: -0.8216
- costs_paid: 0.0000
- gross_pnl: -446.1139
- net_pnl: -446.1139

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 324.8314, indicator 351.9329 (clip 20).
Clipped steps over the run: main 40.0000, indicator 46.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 41.4154 / 28.5008 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3836.0000 / 4080.0000 / 4216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.3054 / 20.1574 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3802.0000 / 4098.0000 / 4211.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.2867 / 9.6555 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3856.0000 / 4101.0000 / 4257.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.5212 / 19.7249 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4595.0000 / 4952.0000 / 5112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 17.1399 / 145.7096 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3773.0000 / 4068.0000 / 4238.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 39.6767 / 80.1833 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3889.0000 / 4102.0000 / 4224.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 35.8610 / 47.0063 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 3979.0000 / 4199.0000 / 4377.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 46.0223 / 165.8848 | 5.0000 / 8.0000 | 11.6% / 18.6% | 0.0000 | 3868.0000 / 4113.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 324.8314 / 351.9329 | 10.0000 / 8.0000 | 23.3% / 18.6% | 0.0000 | 3789.0000 / 4086.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 49.6607 / 160.5705 | 20.0000 / 15.0000 | 46.5% / 34.9% | 0.0000 | 3839.0000 / 4096.0000 / 4247.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.956 (corr skip/tower=-0.872), h1=0.453 (corr skip/tower=-0.005), h2=0.687 (corr skip/tower=-0.641).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-30T23:24:00 .. 2026-05-11T06:54:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5774, long_above 0.5141, short_below 0.4818, median 0.4943. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -4.46% | -7.40 | +5.04% | 547 |
| buy and hold | +5.91% | +6.71 | +4.32% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.21% .. +4.13%) | -0.20% | -0.35 | | |

The random null enters at the strategy's rate (0.0590 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 7% of its seeds on net return, 8% on net Sharpe and 7% on gross return.
