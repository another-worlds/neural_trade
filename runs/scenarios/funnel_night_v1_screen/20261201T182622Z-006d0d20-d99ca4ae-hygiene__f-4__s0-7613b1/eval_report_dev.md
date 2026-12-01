# Evaluation report - dev split - run `20261201T182622Z-006d0d20-d99ca4ae-hygiene__f-4__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5343 | 0.5852 | 0.4687 |
| accuracy | 0.5219 | 0.5226 | 0.5192 |
| balanced accuracy | 0.5224 | 0.5224 | 0.5192 |
| precision (up) | 0.5135 | 0.5201 | 0.5218 |
| recall / sensitivity (up) | 0.5570 | 0.6076 | 0.4878 |
| specificity (down) | 0.4878 | 0.4372 | 0.5506 |
| F1 (up) | 0.5344 | 0.5605 | 0.5042 |
| MCC | 0.0449 | 0.0455 | 0.0385 |
| AUC | 0.5287 | 0.5343 | 0.5283 |
| Brier | 0.2495 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0118 | 0.0140 | 0.0092 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2433 / 2305 / 2195 / 1935 | 2978 / 2748 / 2135 / 1923 | 2528 / 2317 / 2839 / 2654 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.1996 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | -0.0141 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5057 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0121 |
| Gaussian readout of the raw heads: calls up | 0.0622 | 0.2155 | 0.1996 |
| Gaussian readout of the raw heads: MCC | 0.0496 | 0.0249 | -0.0141 |
| Gaussian readout of the raw heads: AUC | 0.5281 | 0.5318 | 0.5057 |
| Gaussian readout of the raw heads: Brier | 0.2504 | 0.2504 | 0.2544 |
| Gaussian readout of the raw heads: ECE | 0.0350 | 0.0313 | 0.0632 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.47 | 123.55 |
| RMSE ($), raw heads | 88.15 | 107.80 | 124.92 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.73 |
| MAE ($), raw heads | 60.91 | 74.51 | 87.03 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0002 |
| skill vs zero, raw heads | -0.0049 | -0.0062 | -0.0225 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0003 |
| EV, raw heads | 0.0040 | -0.0002 | -0.0112 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0636 | 0.0434 | 0.0163 |
| corr, Spearman, raw heads | 0.0456 | 0.0513 | 0.0110 |
| mean predicted ($), served | 0.00 | 0.00 | -1.09 |
| mean predicted ($), raw heads | -7.20 | -6.65 | -10.92 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.0632 | 0.2420 | 0.2069 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0997 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.97 | 55.21 | 63.84 |
| CRPSS vs constant variance | 0.0506 | 0.0464 | 0.0424 |
| NLL | 5.7910 | 5.9989 | 6.1524 |
| PIT KS | 0.0653 | 0.0639 | 0.0703 |
| var / err^2 Spearman | 0.3461 | 0.3217 | 0.3264 |
| coverage of the 90% interval | 0.8930 | 0.8931 | 0.8960 |
| width of the 90% interval ($) | 264.29 | 329.73 | 381.79 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0203 | [-0.0094, 0.0475] | NOISE |
| h1 | 0.0338 | [0.0031, 0.0622] | WORKS |
| h2 | 0.0204 | [-0.0158, 0.0547] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.100) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5219 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.8147 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.4081 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4808 | 0.5406 | 0.6297 | 0.3435 |
| expected if the two signs were independent | 0.4483 | 0.4426 | 0.5036 | 0.2694 |

- P(up) unanimity (all three horizons call the same side): 0.7879

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0449 vs 0.0405 (+0.0044): beats, noise (boot z +0.66) | 0.0455 vs 0.0507 (-0.0051): does not beat, noise (boot z -0.61) | 0.0385 vs 0.0409 (-0.0024): does not beat, noise (boot z -0.25) |
| logreg_lags | direction/auc | 0.5287 vs 0.5252 (+0.0035): beats, noise (boot z +1.71) | 0.5343 vs 0.5308 (+0.0035): beats, noise (boot z +1.21) | 0.5283 vs 0.5261 (+0.0022): beats, noise (boot z +0.48) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.03) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.49) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.23) |
| logreg_lags | direction/ece_pos | 0.0118 vs 0.0108 (-0.0010): does not beat, noise (boot z -0.14) | 0.0140 vs 0.0098 (-0.0042): does not beat, noise (boot z -0.82) | 0.0092 vs 0.0047 (-0.0045): does not beat, noise (boot z -1.01) |
| logreg_lags | direction/acc | 0.5219 vs 0.5201 (+0.0018): beats, noise (DM z +0.52) | 0.5226 vs 0.5253 (-0.0028): does not beat, noise (DM z -0.58) | 0.5192 vs 0.5204 (-0.0013): does not beat, noise (DM z -0.24) |
| logreg_lags | direction/bal_acc | 0.5224 vs 0.5202 (+0.0022): beats, noise (boot z +0.65) | 0.5224 vs 0.5253 (-0.0029): does not beat, noise (boot z -0.69) | 0.5192 vs 0.5204 (-0.0012): does not beat, noise (boot z -0.26) |
| class_prior | direction/mcc | 0.0449 vs 0.0000 (+0.0449): beats (boot z +2.01) | 0.0455 vs 0.0000 (+0.0455): beats (boot z +2.01) | 0.0385 vs 0.0000 (+0.0385): beats, noise (boot z +1.58) |
| class_prior | direction/auc | 0.5287 vs 0.5000 (+0.0287): beats (boot z +2.10) | 0.5343 vs 0.5000 (+0.0343): beats (boot z +2.39) | 0.5283 vs 0.5000 (+0.0283): beats, noise (boot z +1.85) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.60) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.80) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.38) |
| class_prior | direction/ece_pos | 0.0118 vs 0.0078 (-0.0039): does not beat, noise (boot z -0.48) | 0.0140 vs 0.0001 (-0.0139): does not beat, noise (boot z -1.49) | 0.0092 vs 0.0019 (-0.0072): does not beat, noise (boot z -0.99) |
| class_prior | direction/acc | 0.5219 vs 0.4926 (+0.0293): beats, noise (DM z +1.74) | 0.5226 vs 0.5009 (+0.0217): beats, noise (DM z +1.26) | 0.5192 vs 0.4987 (+0.0204): beats, noise (DM z +0.99) |
| class_prior | direction/bal_acc | 0.5224 vs 0.5000 (+0.0224): beats (boot z +2.01) | 0.5224 vs 0.5000 (+0.0224): beats (boot z +2.01) | 0.5192 vs 0.5000 (+0.0192): beats, noise (boot z +1.58) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.55 vs 123.54 (-0.01, -0.01%): does not beat, noise (DM z -0.18) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.73 vs 85.71 (-0.02, -0.02%): does not beat, noise (DM z -0.32) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.55 vs 123.58 (+0.03, +0.02%): beats, noise (DM z +0.58) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.73 vs 85.74 (+0.01, +0.01%): beats, noise (DM z +0.20) |
| const_var | variance/crps | 44.97 vs 47.37 (+2.40, +5.06%): beats (DM z +14.48) | 55.21 vs 57.89 (+2.68, +4.64%): beats (DM z +12.45) | 63.84 vs 66.66 (+2.83, +4.24%): beats (DM z +11.22) |
| const_var | variance/nll | 5.7910 vs 5.9261 (+0.1351): beats (DM z +10.40) | 5.9989 vs 6.1233 (+0.1244): beats (DM z +8.78) | 6.1524 vs 6.2611 (+0.1087): beats (DM z +7.75) |
| const_var | variance/pit_ks | 0.0653 vs 0.1063 (+0.0410): beats (boot z +8.17) | 0.0639 vs 0.1055 (+0.0417): beats (boot z +9.46) | 0.0703 vs 0.1009 (+0.0306): beats (boot z +7.65) |
| const_var | variance/corr_var_err2_spearman | 0.3461 vs 0.0000 (+0.3461): beats (boot z +13.16) | 0.3217 vs 0.0000 (+0.3217): beats (boot z +11.44) | 0.3264 vs 0.0000 (+0.3264): beats (boot z +10.83) |

## Backtest (costs included)

- n_trades: 432
- total_return: 0.0279
- sharpe_net: 4.5607
- sharpe_gross: 4.5607
- sortino: 6.2306
- max_drawdown: 0.0398
- hit_rate: 0.6458
- hit_rate_gross: 0.6458
- profit_factor: 1.0995
- avg_hold_bars: 9.5185
- exposure: 0.2769
- turnover: 873.3701
- fees_paid: 0.0000
- traded_notional: 8733676.4655
- breakeven_cost_bps: 0.6385
- gross_edge_per_trade_bps: 0.6522
- costs_paid: 0.0000
- gross_pnl: 278.8426
- net_pnl: 278.8426

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.3229, indicator 207.5494 (clip 20).
Clipped steps over the run: main 6.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3229 / 7.8857 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7046 / 2.8075 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.4314 / 10.9940 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.4255 / 21.6219 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 29.3945 / 207.5494 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.5636 / 47.2805 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 26.4704 / 66.6097 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 22.5055 / 41.8700 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.977 (corr skip/tower=0.223), h1=0.992 (corr skip/tower=0.090), h2=0.964 (corr skip/tower=0.054).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8643, long_above 0.5149, short_below 0.4829, median 0.5000. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.79% | +4.56 | +3.98% | 432 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.24% .. +4.43%) | -0.07% | -0.09 | | |

The random null enters at the strategy's rate (0.0402 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 86% of its seeds on net return, 84% on net Sharpe and 86% on gross return.
