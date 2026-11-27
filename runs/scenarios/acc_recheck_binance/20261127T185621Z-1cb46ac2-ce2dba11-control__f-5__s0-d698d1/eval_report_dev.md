# Evaluation report - dev split - run `20261127T185621Z-1cb46ac2-ce2dba11-control__f-5__s0-d698d1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12037 | 12397 | 12743 |
| n_eff of the scored moves (n scored // bars ahead) | 1203 | 826 | 637 |
| true up-rate | 0.4614 | 0.4599 | 0.4567 |
| calls up (predicted up-rate) | 0.4824 | 0.6265 | 0.6322 |
| accuracy | 0.5093 | 0.5053 | 0.5033 |
| balanced accuracy | 0.5080 | 0.5155 | 0.5148 |
| precision (up) | 0.4696 | 0.4723 | 0.4683 |
| recall / sensitivity (up) | 0.4910 | 0.6433 | 0.6483 |
| specificity (down) | 0.5249 | 0.3878 | 0.3813 |
| F1 (up) | 0.4801 | 0.5447 | 0.5438 |
| MCC | 0.0159 | 0.0320 | 0.0306 |
| AUC | 0.5138 | 0.5281 | 0.5206 |
| Brier | 0.2499 | 0.2503 | 0.2501 |
| ECE (positive class) | 0.0388 | 0.0504 | 0.0478 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0386 | 0.0401 | 0.0433 |
| TP / FP / TN / FN | 2727 / 3080 / 3403 / 2827 | 3668 / 4099 / 2596 / 2034 | 3773 / 4283 / 2640 / 2047 |
| Gaussian readout: calls up | 0.5106 | 0.4946 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0501 | 0.0303 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5297 | 0.5238 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2499 | 0.2499 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0387 | 0.0402 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5106 | 0.4946 | 0.5463 |
| Gaussian readout of the raw heads: MCC | 0.0501 | 0.0303 | 0.0344 |
| Gaussian readout of the raw heads: AUC | 0.5297 | 0.5238 | 0.5254 |
| Gaussian readout of the raw heads: Brier | 0.2503 | 0.2557 | 0.2560 |
| Gaussian readout of the raw heads: ECE | 0.0435 | 0.0746 | 0.0809 |

beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 176.96 | 215.13 | 247.49 |
| RMSE ($), raw heads | 177.11 | 218.18 | 250.30 |
| RMSE ($), zero prediction | 176.99 | 215.16 | 247.49 |
| MAE ($), served | 126.94 | 154.63 | 178.61 |
| MAE ($), raw heads | 127.05 | 157.23 | 181.21 |
| MAE ($), zero prediction | 126.96 | 154.67 | 178.61 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0003 | 0.0003 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0014 | -0.0282 | -0.0228 |
| EV, served | 0.0003 | 0.0004 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0006 | -0.0261 | -0.0201 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0459 | 0.0335 | 0.0429 |
| corr, Spearman, raw heads | 0.0426 | 0.0327 | 0.0398 |
| mean predicted ($), served | 0.05 | 0.11 | 0.00 |
| mean predicted ($), raw heads | 1.41 | 3.85 | 4.86 |
| mean realised ($) | -7.53 | -11.29 | -15.06 |
| share predicted up, raw heads | 0.5003 | 0.4862 | 0.5445 |
| share realised up | 0.4647 | 0.4664 | 0.4646 |
| shrink beta (served = beta x raw, fit on cal) | 0.0369 | 0.0293 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 92.84 | 113.20 | 131.15 |
| CRPSS vs constant variance | 0.0127 | 0.0154 | 0.0119 |
| NLL | 6.5587 | 6.7528 | 6.9239 |
| PIT KS | 0.0455 | 0.0503 | 0.0498 |
| var / err^2 Spearman | 0.2206 | 0.2301 | 0.2008 |
| coverage of the 90% interval | 0.9091 | 0.9086 | 0.9057 |
| width of the 90% interval ($) | 566.78 | 698.13 | 798.26 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0023 | [-0.0243, 0.0275] | NOISE |
| h1 | 0.0076 | [-0.0217, 0.0358] | NOISE |
| h2 | -0.0112 | [-0.0415, 0.0177] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.037 / h1 0.029 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8618 | 0.7960 | 0.5932 |
| abs(d h1) <= abs(d h2) | 0.5613 | n/a (beta = 0: served delta is 0) | 0.5813 |
| full chain h0 <= h1 <= h2 | 0.4493 | n/a (beta = 0: served delta is 0) | 0.3141 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7178 | 0.6903 | 0.7804 | 0.4706 |
| expected if the two signs were independent | 0.5000 | 0.4966 | 0.5114 | 0.2455 |

- P(up) unanimity (all three horizons call the same side): 0.6113

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0159 vs 0.0446 (-0.0287): does not beat, noise (boot z -1.32) | 0.0320 vs 0.0304 (+0.0016): beats, noise (boot z +0.09) | 0.0306 vs 0.0389 (-0.0083): does not beat, noise (boot z -0.39) |
| logreg_lags | direction/auc | 0.5138 vs 0.5280 (-0.0142): does not beat, noise (boot z -0.96) | 0.5281 vs 0.5316 (-0.0035): does not beat, noise (boot z -0.31) | 0.5206 vs 0.5353 (-0.0147): does not beat, noise (boot z -1.11) |
| logreg_lags | direction/brier | 0.2499 vs 0.2513 (+0.0015): beats, noise (DM z +1.17) | 0.2503 vs 0.2511 (+0.0008): beats, noise (DM z +0.72) | 0.2501 vs 0.2514 (+0.0013): beats, noise (DM z +0.94) |
| logreg_lags | direction/ece_pos | 0.0388 vs 0.0572 (+0.0184): beats (boot z +3.47) | 0.0504 vs 0.0621 (+0.0118): beats (boot z +2.19) | 0.0478 vs 0.0659 (+0.0182): beats (boot z +3.90) |
| logreg_lags | direction/acc | 0.5093 vs 0.5172 (-0.0079): does not beat, noise (DM z -0.75) | 0.5053 vs 0.5084 (-0.0031): does not beat, noise (DM z -0.37) | 0.5033 vs 0.5084 (-0.0052): does not beat, noise (DM z -0.51) |
| logreg_lags | direction/bal_acc | 0.5080 vs 0.5222 (-0.0142): does not beat, noise (boot z -1.31) | 0.5155 vs 0.5150 (+0.0005): beats, noise (boot z +0.06) | 0.5148 vs 0.5190 (-0.0042): does not beat, noise (boot z -0.40) |
| class_prior | direction/mcc | 0.0159 vs 0.0000 (+0.0159): beats, noise (boot z +0.80) | 0.0320 vs 0.0000 (+0.0320): beats, noise (boot z +1.50) | 0.0306 vs 0.0000 (+0.0306): beats, noise (boot z +1.34) |
| class_prior | direction/auc | 0.5138 vs 0.5000 (+0.0138): beats, noise (boot z +1.08) | 0.5281 vs 0.5000 (+0.0281): beats (boot z +2.06) | 0.5206 vs 0.5000 (+0.0206): beats, noise (boot z +1.34) |
| class_prior | direction/brier | 0.2499 vs 0.2501 (+0.0002): beats, noise (DM z +0.66) | 0.2503 vs 0.2501 (-0.0002): does not beat, noise (DM z -0.36) | 0.2501 vs 0.2503 (+0.0001): beats, noise (DM z +0.45) |
| class_prior | direction/ece_pos | 0.0388 vs 0.0397 (+0.0008): beats, noise (boot z +1.02) | 0.0504 vs 0.0407 (-0.0096): does not beat, significantly worse (boot z -8.39) | 0.0478 vs 0.0461 (-0.0017): does not beat, significantly worse (boot z -2.44) |
| class_prior | direction/acc | 0.5093 vs 0.4614 (+0.0479): beats (DM z +3.22) | 0.5053 vs 0.4599 (+0.0453): beats (DM z +3.22) | 0.5033 vs 0.4567 (+0.0465): beats (DM z +3.08) |
| class_prior | direction/bal_acc | 0.5080 vs 0.5000 (+0.0080): beats, noise (boot z +0.80) | 0.5155 vs 0.5000 (+0.0155): beats, noise (boot z +1.50) | 0.5148 vs 0.5000 (+0.0148): beats, noise (boot z +1.34) |
| zero_delta | delta/rmse | 176.96 vs 176.99 (+0.03, +0.01%): beats, noise (DM z +1.75) | 215.13 vs 215.16 (+0.03, +0.01%): beats, noise (DM z +0.91) | 247.49 vs 247.49 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 126.94 vs 126.96 (+0.03, +0.02%): beats (DM z +2.37) | 154.63 vs 154.67 (+0.04, +0.03%): beats, noise (DM z +1.56) | 178.61 vs 178.61 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 176.96 vs 177.03 (+0.07, +0.04%): beats (DM z +2.93) | 215.13 vs 215.24 (+0.11, +0.05%): beats (DM z +2.42) | 247.49 vs 247.61 (+0.12, +0.05%): beats, noise (DM z +1.96) |
| mean_delta | delta/mae | 126.94 vs 127.03 (+0.10, +0.08%): beats (DM z +4.63) | 154.63 vs 154.77 (+0.14, +0.09%): beats (DM z +3.55) | 178.61 vs 178.75 (+0.14, +0.08%): beats (DM z +2.74) |
| const_var | variance/crps | 92.84 vs 94.03 (+1.19, +1.27%): beats (DM z +4.61) | 113.20 vs 114.96 (+1.77, +1.54%): beats (DM z +4.95) | 131.15 vs 132.73 (+1.57, +1.19%): beats (DM z +3.48) |
| const_var | variance/nll | 6.5587 vs 6.6982 (+0.1395): beats (DM z +5.45) | 6.7528 vs 6.8900 (+0.1372): beats (DM z +5.23) | 6.9239 vs 7.0321 (+0.1082): beats (DM z +4.01) |
| const_var | variance/pit_ks | 0.0455 vs 0.0413 (-0.0042): does not beat, noise (boot z -0.51) | 0.0503 vs 0.0453 (-0.0049): does not beat, noise (boot z -0.52) | 0.0498 vs 0.0478 (-0.0020): does not beat, noise (boot z -0.21) |
| const_var | variance/corr_var_err2_spearman | 0.2206 vs 0.0000 (+0.2206): beats (boot z +10.12) | 0.2301 vs 0.0000 (+0.2301): beats (boot z +9.10) | 0.2008 vs 0.0000 (+0.2008): beats (boot z +7.55) |

## Backtest (costs included)

- n_trades: 653
- total_return: -0.0961
- sharpe_net: -7.7038
- sharpe_gross: -7.7038
- sortino: -10.6072
- max_drawdown: 0.1223
- hit_rate: 0.5100
- hit_rate_gross: 0.5100
- profit_factor: 0.8612
- avg_hold_bars: 10.1087
- exposure: 0.4445
- turnover: 1220.8623
- fees_paid: 0.0000
- traded_notional: 12207997.3728
- breakeven_cost_bps: -1.5738
- gross_edge_per_trade_bps: -1.5065
- costs_paid: 0.0000
- gross_pnl: -960.6405
- net_pnl: -960.6405

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 587.5952, indicator 767.6970 (clip 20).
Clipped steps over the run: main 49.0000, indicator 57.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.0405 / 17.8208 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3455.0000 / 3751.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 6.0528 / 15.7042 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3442.0000 / 3729.0000 / 3868.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.2782 / 69.6900 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3432.0000 / 3742.0000 / 3893.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.2723 / 19.4297 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4118.0000 / 4456.0000 / 4710.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.7483 / 42.0668 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3464.0000 / 3746.0000 / 3919.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.2961 / 53.5628 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3493.0000 / 3745.0000 / 3960.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 19.1712 / 41.5387 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3548.0000 / 3804.0000 / 3977.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 51.0836 / 227.4701 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3419.0000 / 3711.0000 / 3886.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 92.7205 / 241.0227 | 6.0000 / 8.0000 | 14.0% / 18.6% | 0.0000 | 3451.0000 / 3707.0000 / 3867.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 104.6660 / 314.9181 | 6.0000 / 11.0000 | 14.0% / 25.6% | 0.0000 | 3447.0000 / 3711.0000 / 3888.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 587.5952 / 767.6970 | 18.0000 / 12.0000 | 41.9% / 27.9% | 0.0000 | 3382.0000 / 3710.0000 / 3921.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 168.3917 / 294.2917 | 17.0000 / 14.0000 | 39.5% / 32.6% | 0.0000 | 3417.0000 / 3748.0000 / 3883.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=-0.239 (corr skip/tower=-0.868), h1=0.137 (corr skip/tower=0.003), h2=0.036 (corr skip/tower=-0.562).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-31T21:57:00 .. 2026-06-11T05:27:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5463, long_above 0.5179, short_below 0.4828, median 0.4980. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -9.61% | -7.70 | +12.23% | 653 |
| buy and hold | -15.27% | -8.60 | +20.26% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -10.96% .. +11.76%) | +0.51% | +0.42 | | |

The random null enters at the strategy's rate (0.0792 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 8% of its seeds on net return, 8% on net Sharpe and 8% on gross return.
