# Evaluation report - dev split - run `20261201T192109Z-006d0d20-7388d87b-control__f-8__s2-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10177 | 11016 | 11567 |
| n_eff of the scored moves (n scored // bars ahead) | 1017 | 734 | 578 |
| true up-rate | 0.4884 | 0.4898 | 0.4923 |
| calls up (predicted up-rate) | 0.5039 | 0.3790 | 0.4191 |
| accuracy | 0.5346 | 0.5221 | 0.5126 |
| balanced accuracy | 0.5347 | 0.5196 | 0.5113 |
| precision (up) | 0.5228 | 0.5157 | 0.5058 |
| recall / sensitivity (up) | 0.5394 | 0.3990 | 0.4306 |
| specificity (down) | 0.5301 | 0.6402 | 0.5920 |
| F1 (up) | 0.5310 | 0.4499 | 0.4652 |
| MCC | 0.0695 | 0.0404 | 0.0230 |
| AUC | 0.5444 | 0.5261 | 0.5213 |
| Brier | 0.2494 | 0.2496 | 0.2496 |
| ECE (positive class) | 0.0218 | 0.0167 | 0.0057 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0116 | 0.0102 | 0.0077 |
| TP / FP / TN / FN | 2681 / 2447 / 2760 / 2289 | 2153 / 2022 / 3598 / 3243 | 2452 / 2396 / 3477 / 3242 |
| Gaussian readout: calls up | 0.4790 | 0.4502 | 0.6342 |
| Gaussian readout: MCC | 0.0658 | 0.0733 | 0.0538 |
| Gaussian readout: AUC | 0.5422 | 0.5453 | 0.5359 |
| Gaussian readout: Brier | 0.2494 | 0.2489 | 0.2494 |
| Gaussian readout: ECE | 0.0231 | 0.0222 | 0.0116 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 147.02 | 178.83 | 203.58 |
| RMSE ($), raw heads | 149.97 | 181.86 | 209.02 |
| RMSE ($), zero prediction | 146.86 | 178.61 | 203.27 |
| MAE ($), served | 91.02 | 111.68 | 128.89 |
| MAE ($), raw heads | 92.48 | 113.22 | 132.04 |
| MAE ($), zero prediction | 91.11 | 111.83 | 129.04 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0021 | -0.0025 | -0.0030 |
| skill vs zero, raw heads | -0.0428 | -0.0367 | -0.0573 |
| EV, served | -0.0020 | -0.0024 | -0.0024 |
| EV, raw heads | -0.0410 | -0.0364 | -0.0499 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0153 | -0.0092 | -0.0136 |
| corr, Spearman, raw heads | 0.0482 | 0.0559 | 0.0422 |
| mean predicted ($), served | 0.79 | 0.30 | 2.58 |
| mean predicted ($), raw heads | 4.66 | 1.34 | 14.57 |
| mean realised ($) | -1.74 | -2.55 | -3.36 |
| share predicted up, raw heads | 0.4506 | 0.4248 | 0.6214 |
| share realised up | 0.4942 | 0.4905 | 0.4920 |
| shrink beta (served = beta x raw, fit on cal) | 0.1694 | 0.2242 | 0.1769 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.12 | 84.88 | 98.35 |
| CRPSS vs constant variance | 0.1022 | 0.0988 | 0.0906 |
| NLL | 6.4771 | 6.7613 | 6.9078 |
| PIT KS | 0.0649 | 0.0509 | 0.0616 |
| var / err^2 Spearman | 0.2427 | 0.2380 | 0.2217 |
| coverage of the 90% interval | 0.8981 | 0.8964 | 0.8966 |
| width of the 90% interval ($) | 398.10 | 493.34 | 571.05 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0237 | [-0.0117, 0.0604] | NOISE |
| h1 | 0.0116 | [-0.0173, 0.0425] | NOISE |
| h2 | 0.0318 | [0.0010, 0.0594] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.169 / h1 0.224 / h2 0.177) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6923 | 0.8039 | 0.5916 |
| abs(d h1) <= abs(d h2) | 0.6047 | 0.4723 | 0.5686 |
| full chain h0 <= h1 <= h2 | 0.3561 | 0.3111 | 0.3030 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7696 | 0.6742 | 0.6251 | 0.3275 |
| expected if the two signs were independent | 0.5015 | 0.5208 | 0.4791 | 0.1689 |

- P(up) unanimity (all three horizons call the same side): 0.3904

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0695 vs 0.0858 (-0.0163): does not beat, noise (boot z -0.71) | 0.0404 vs 0.0813 (-0.0408): does not beat, significantly worse (boot z -2.07) | 0.0230 vs 0.0696 (-0.0467): does not beat, significantly worse (boot z -1.97) |
| logreg_lags | direction/auc | 0.5444 vs 0.5660 (-0.0215): does not beat, significantly worse (boot z -2.19) | 0.5261 vs 0.5574 (-0.0312): does not beat, significantly worse (boot z -2.52) | 0.5213 vs 0.5612 (-0.0399): does not beat, significantly worse (boot z -2.74) |
| logreg_lags | direction/brier | 0.2494 vs 0.2481 (-0.0013): does not beat, significantly worse (DM z -2.20) | 0.2496 vs 0.2481 (-0.0015): does not beat, significantly worse (DM z -2.84) | 0.2496 vs 0.2483 (-0.0013): does not beat, significantly worse (DM z -2.55) |
| logreg_lags | direction/ece_pos | 0.0218 vs 0.0234 (+0.0015): beats, noise (boot z +0.17) | 0.0167 vs 0.0198 (+0.0031): beats, noise (boot z +0.39) | 0.0057 vs 0.0159 (+0.0102): beats, noise (boot z +1.31) |
| logreg_lags | direction/acc | 0.5346 vs 0.5401 (-0.0055): does not beat, noise (DM z -0.44) | 0.5221 vs 0.5389 (-0.0169): does not beat, noise (DM z -1.57) | 0.5126 vs 0.5330 (-0.0204): does not beat, noise (DM z -1.56) |
| logreg_lags | direction/bal_acc | 0.5347 vs 0.5326 (+0.0022): beats, noise (boot z +0.21) | 0.5196 vs 0.5330 (-0.0134): does not beat, noise (boot z -1.51) | 0.5113 vs 0.5286 (-0.0172): does not beat, noise (boot z -1.63) |
| class_prior | direction/mcc | 0.0695 vs 0.0000 (+0.0695): beats (boot z +3.31) | 0.0404 vs 0.0000 (+0.0404): beats (boot z +1.97) | 0.0230 vs 0.0000 (+0.0230): beats, noise (boot z +1.16) |
| class_prior | direction/auc | 0.5444 vs 0.5000 (+0.0444): beats (boot z +3.44) | 0.5261 vs 0.5000 (+0.0261): beats, noise (boot z +1.91) | 0.5213 vs 0.5000 (+0.0213): beats, noise (boot z +1.71) |
| class_prior | direction/brier | 0.2494 vs 0.2499 (+0.0005): beats, noise (DM z +0.68) | 0.2496 vs 0.2499 (+0.0003): beats, noise (DM z +1.03) | 0.2496 vs 0.2499 (+0.0004): beats, noise (DM z +1.00) |
| class_prior | direction/ece_pos | 0.0218 vs 0.0013 (-0.0206): does not beat, significantly worse (boot z -2.17) | 0.0167 vs 0.0006 (-0.0160): does not beat, noise (boot z -1.66) | 0.0057 vs 0.0003 (-0.0054): does not beat, noise (boot z -0.92) |
| class_prior | direction/acc | 0.5346 vs 0.5116 (+0.0230): beats, noise (DM z +1.45) | 0.5221 vs 0.5102 (+0.0119): beats, noise (DM z +0.82) | 0.5126 vs 0.5077 (+0.0048): beats, noise (DM z +0.29) |
| class_prior | direction/bal_acc | 0.5347 vs 0.5000 (+0.0347): beats (boot z +3.31) | 0.5196 vs 0.5000 (+0.0196): beats (boot z +1.97) | 0.5113 vs 0.5000 (+0.0113): beats, noise (boot z +1.16) |
| zero_delta | delta/rmse | 147.02 vs 146.86 (-0.16, -0.11%): does not beat, noise (DM z -1.36) | 178.83 vs 178.61 (-0.22, -0.12%): does not beat, noise (DM z -1.12) | 203.58 vs 203.27 (-0.30, -0.15%): does not beat, noise (DM z -1.24) |
| zero_delta | delta/mae | 91.02 vs 91.11 (+0.08, +0.09%): beats, noise (DM z +1.08) | 111.68 vs 111.83 (+0.15, +0.14%): beats, noise (DM z +1.10) | 128.89 vs 129.04 (+0.14, +0.11%): beats, noise (DM z +0.82) |
| mean_delta | delta/rmse | 147.02 vs 146.88 (-0.14, -0.09%): does not beat, noise (DM z -0.72) | 178.83 vs 178.66 (-0.18, -0.10%): does not beat, noise (DM z -0.58) | 203.58 vs 203.34 (-0.23, -0.11%): does not beat, noise (DM z -0.50) |
| mean_delta | delta/mae | 91.02 vs 91.16 (+0.14, +0.16%): beats, noise (DM z +1.08) | 111.68 vs 111.89 (+0.21, +0.19%): beats, noise (DM z +0.95) | 128.89 vs 129.17 (+0.27, +0.21%): beats, noise (DM z +0.76) |
| const_var | variance/crps | 69.12 vs 76.99 (+7.87, +10.22%): beats (DM z +18.00) | 84.88 vs 94.18 (+9.31, +9.88%): beats (DM z +13.56) | 98.35 vs 108.15 (+9.80, +9.06%): beats (DM z +10.81) |
| const_var | variance/nll | 6.4771 vs 6.4903 (+0.0132): beats, noise (DM z +0.10) | 6.7613 vs 6.6867 (-0.0747): does not beat, noise (DM z -0.46) | 6.9078 vs 6.8194 (-0.0883): does not beat, noise (DM z -0.49) |
| const_var | variance/pit_ks | 0.0649 vs 0.1575 (+0.0926): beats (boot z +11.07) | 0.0509 vs 0.1581 (+0.1071): beats (boot z +12.18) | 0.0616 vs 0.1590 (+0.0974): beats (boot z +7.33) |
| const_var | variance/corr_var_err2_spearman | 0.2427 vs 0.0000 (+0.2427): beats (boot z +10.07) | 0.2380 vs 0.0000 (+0.2380): beats (boot z +9.47) | 0.2217 vs 0.0000 (+0.2217): beats (boot z +8.16) |

## Backtest (costs included)

- n_trades: 308
- total_return: 0.0294
- sharpe_net: 3.6925
- sharpe_gross: 3.6925
- sortino: 4.9618
- max_drawdown: 0.0460
- hit_rate: 0.5682
- hit_rate_gross: 0.5682
- profit_factor: 1.1015
- avg_hold_bars: 10.2110
- exposure: 0.2118
- turnover: 612.2988
- fees_paid: 0.0000
- traded_notional: 6122758.3512
- breakeven_cost_bps: 0.9588
- gross_edge_per_trade_bps: 0.9771
- costs_paid: 0.0000
- gross_pnl: 293.5277
- net_pnl: 293.5277

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 386.2263, indicator 788.4142 (clip 20).
Clipped steps over the run: main 32.0000, indicator 34.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 386.2263 / 788.4142 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3361.0000 / 3656.0000 / 3830.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.3624 / 4.5147 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3359.0000 / 3661.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 29.1539 / 34.9620 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3384.0000 / 3669.0000 / 3823.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.3213 / 14.8569 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4038.0000 / 4392.0000 / 4567.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 31.6695 / 72.8702 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3330.0000 / 3638.0000 / 3827.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 60.9027 / 44.7880 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3373.0000 / 3612.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 28.4087 / 54.3899 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3469.0000 / 3743.0000 / 3940.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 29.7263 / 75.4536 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3386.0000 / 3643.0000 / 3820.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 125.4445 / 63.2408 | 4.0000 / 5.0000 | 9.3% / 11.6% | 0.0000 | 3418.0000 / 3658.0000 / 3793.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 54.2877 / 49.5708 | 4.0000 / 4.0000 | 9.3% / 9.3% | 0.0000 | 3383.0000 / 3673.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 211.2708 / 467.0427 | 6.0000 / 6.0000 | 14.0% / 14.0% | 0.0000 | 3389.0000 / 3694.0000 / 3839.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 192.9464 / 419.9525 | 7.0000 / 7.0000 | 16.3% / 16.3% | 0.0000 | 3378.0000 / 3703.0000 / 3871.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.391 (corr skip/tower=-0.632), h1=0.885 (corr skip/tower=-0.792), h2=0.513 (corr skip/tower=-0.522).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-20T17:20:00 .. 2026-03-31T00:50:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4525, long_above 0.5266, short_below 0.4852, median 0.4991. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.94% | +3.69 | +4.60% | 308 |
| buy and hold | -3.74% | -2.66 | +9.63% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.04% .. +6.21%) | +0.47% | +0.84 | | |

The random null enters at the strategy's rate (0.0263 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 71% of its seeds on net return, 63% on net Sharpe and 71% on gross return.
