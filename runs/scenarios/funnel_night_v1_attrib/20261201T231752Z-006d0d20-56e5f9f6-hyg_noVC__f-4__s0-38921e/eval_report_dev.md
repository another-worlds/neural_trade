# Evaluation report - dev split - run `20261201T231752Z-006d0d20-56e5f9f6-hyg_noVC__f-4__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5233 | 0.5795 | 0.4186 |
| accuracy | 0.5206 | 0.5210 | 0.5217 |
| balanced accuracy | 0.5210 | 0.5208 | 0.5219 |
| precision (up) | 0.5126 | 0.5189 | 0.5274 |
| recall / sensitivity (up) | 0.5446 | 0.6003 | 0.4404 |
| specificity (down) | 0.4973 | 0.4413 | 0.6034 |
| F1 (up) | 0.5281 | 0.5566 | 0.4800 |
| MCC | 0.0420 | 0.0421 | 0.0443 |
| AUC | 0.5282 | 0.5324 | 0.5240 |
| Brier | 0.2495 | 0.2494 | 0.2495 |
| ECE (positive class) | 0.0104 | 0.0109 | 0.0108 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2379 / 2262 / 2238 / 1989 | 2942 / 2728 / 2155 / 1959 | 2282 / 2045 / 3111 / 2900 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.3393 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0035 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5108 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2499 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0060 |
| Gaussian readout of the raw heads: calls up | 0.2506 | 0.2571 | 0.3393 |
| Gaussian readout of the raw heads: MCC | 0.0529 | 0.0263 | 0.0035 |
| Gaussian readout of the raw heads: AUC | 0.5291 | 0.5234 | 0.5108 |
| Gaussian readout of the raw heads: Brier | 0.2495 | 0.2509 | 0.2524 |
| Gaussian readout of the raw heads: ECE | 0.0162 | 0.0322 | 0.0442 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.47 | 123.48 |
| RMSE ($), raw heads | 87.85 | 107.79 | 123.89 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.70 |
| MAE ($), raw heads | 60.60 | 74.62 | 86.29 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0009 |
| skill vs zero, raw heads | 0.0019 | -0.0060 | -0.0058 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0012 |
| EV, raw heads | 0.0052 | -0.0005 | -0.0027 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0735 | 0.0470 | 0.0422 |
| corr, Spearman, raw heads | 0.0503 | 0.0391 | 0.0273 |
| mean predicted ($), served | 0.00 | 0.00 | -0.77 |
| mean predicted ($), raw heads | -3.98 | -6.31 | -4.86 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.2671 | 0.2753 | 0.3543 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.1580 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.97 | 55.21 | 63.78 |
| CRPSS vs constant variance | 0.0507 | 0.0463 | 0.0432 |
| NLL | 5.7997 | 6.0061 | 6.1605 |
| PIT KS | 0.0605 | 0.0590 | 0.0633 |
| var / err^2 Spearman | 0.3320 | 0.3046 | 0.3138 |
| coverage of the 90% interval | 0.8930 | 0.8931 | 0.8963 |
| width of the 90% interval ($) | 264.29 | 329.73 | 382.32 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0197 | [-0.0102, 0.0499] | NOISE |
| h1 | 0.0253 | [-0.0043, 0.0541] | NOISE |
| h2 | 0.0013 | [-0.0341, 0.0355] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.158) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7381 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.6230 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.4226 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5489 | 0.5412 | 0.6748 | 0.3607 |
| expected if the two signs were independent | 0.4776 | 0.4517 | 0.5182 | 0.2638 |

- P(up) unanimity (all three horizons call the same side): 0.7509

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0420 vs 0.0405 (+0.0016): beats, noise (boot z +0.21) | 0.0421 vs 0.0507 (-0.0085): does not beat, noise (boot z -0.78) | 0.0443 vs 0.0409 (+0.0034): beats, noise (boot z +0.27) |
| logreg_lags | direction/auc | 0.5282 vs 0.5252 (+0.0030): beats, noise (boot z +1.03) | 0.5324 vs 0.5308 (+0.0016): beats, noise (boot z +0.29) | 0.5240 vs 0.5261 (-0.0021): does not beat, noise (boot z -0.35) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.05) | 0.2494 vs 0.2493 (-0.0001): does not beat, noise (DM z -0.34) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.38) |
| logreg_lags | direction/ece_pos | 0.0104 vs 0.0108 (+0.0004): beats, noise (boot z +0.06) | 0.0109 vs 0.0098 (-0.0011): does not beat, noise (boot z -0.26) | 0.0108 vs 0.0047 (-0.0061): does not beat, noise (boot z -1.06) |
| logreg_lags | direction/acc | 0.5206 vs 0.5201 (+0.0006): beats, noise (DM z +0.14) | 0.5210 vs 0.5253 (-0.0044): does not beat, noise (DM z -0.74) | 0.5217 vs 0.5204 (+0.0013): beats, noise (DM z +0.17) |
| logreg_lags | direction/bal_acc | 0.5210 vs 0.5202 (+0.0008): beats, noise (boot z +0.20) | 0.5208 vs 0.5253 (-0.0045): does not beat, noise (boot z -0.83) | 0.5219 vs 0.5204 (+0.0014): beats, noise (boot z +0.22) |
| class_prior | direction/mcc | 0.0420 vs 0.0000 (+0.0420): beats, noise (boot z +1.89) | 0.0421 vs 0.0000 (+0.0421): beats, noise (boot z +1.90) | 0.0443 vs 0.0000 (+0.0443): beats, noise (boot z +1.81) |
| class_prior | direction/auc | 0.5282 vs 0.5000 (+0.0282): beats (boot z +2.07) | 0.5324 vs 0.5000 (+0.0324): beats (boot z +2.28) | 0.5240 vs 0.5000 (+0.0240): beats, noise (boot z +1.57) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.59) | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +1.70) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.14) |
| class_prior | direction/ece_pos | 0.0104 vs 0.0078 (-0.0025): does not beat, noise (boot z -0.33) | 0.0109 vs 0.0001 (-0.0108): does not beat, noise (boot z -1.36) | 0.0108 vs 0.0019 (-0.0089): does not beat, noise (boot z -1.13) |
| class_prior | direction/acc | 0.5206 vs 0.4926 (+0.0281): beats, noise (DM z +1.64) | 0.5210 vs 0.5009 (+0.0200): beats, noise (DM z +1.15) | 0.5217 vs 0.4987 (+0.0229): beats, noise (DM z +1.21) |
| class_prior | direction/bal_acc | 0.5210 vs 0.5000 (+0.0210): beats, noise (boot z +1.89) | 0.5208 vs 0.5000 (+0.0208): beats, noise (boot z +1.90) | 0.5219 vs 0.5000 (+0.0219): beats, noise (boot z +1.81) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.48 vs 123.54 (+0.05, +0.04%): beats, noise (DM z +0.71) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.70 vs 85.71 (+0.01, +0.02%): beats, noise (DM z +0.24) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.48 vs 123.58 (+0.09, +0.08%): beats, noise (DM z +1.29) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.70 vs 85.74 (+0.04, +0.04%): beats, noise (DM z +0.66) |
| const_var | variance/crps | 44.97 vs 47.37 (+2.40, +5.07%): beats (DM z +15.04) | 55.21 vs 57.89 (+2.68, +4.63%): beats (DM z +12.64) | 63.78 vs 66.66 (+2.88, +4.32%): beats (DM z +10.68) |
| const_var | variance/nll | 5.7997 vs 5.9261 (+0.1264): beats (DM z +8.44) | 6.0061 vs 6.1233 (+0.1172): beats (DM z +7.05) | 6.1605 vs 6.2611 (+0.1006): beats (DM z +5.35) |
| const_var | variance/pit_ks | 0.0605 vs 0.1063 (+0.0458): beats (boot z +9.12) | 0.0590 vs 0.1055 (+0.0465): beats (boot z +10.39) | 0.0633 vs 0.1009 (+0.0376): beats (boot z +9.03) |
| const_var | variance/corr_var_err2_spearman | 0.3320 vs 0.0000 (+0.3320): beats (boot z +13.06) | 0.3046 vs 0.0000 (+0.3046): beats (boot z +11.09) | 0.3138 vs 0.0000 (+0.3138): beats (boot z +10.56) |

## Backtest (costs included)

- n_trades: 436
- total_return: 0.0570
- sharpe_net: 9.0944
- sharpe_gross: 9.0944
- sortino: 12.5913
- max_drawdown: 0.0272
- hit_rate: 0.6560
- hit_rate_gross: 0.6560
- profit_factor: 1.2082
- avg_hold_bars: 9.4885
- exposure: 0.2786
- turnover: 894.2234
- fees_paid: 0.0000
- traded_notional: 8942307.9991
- breakeven_cost_bps: 1.2738
- gross_edge_per_trade_bps: 1.2856
- costs_paid: 0.0000
- gross_pnl: 569.5317
- net_pnl: 569.5317

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 102.3759, indicator 302.9542 (clip 20).
Clipped steps over the run: main 7.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3189 / 36.3509 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.4791 / 6.0880 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.3997 / 12.8781 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.2986 / 22.5309 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.6817 / 26.7194 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 29.0168 / 73.1651 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 102.3759 / 302.9542 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 30.6977 / 30.2016 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.966 (corr skip/tower=0.164), h1=0.935 (corr skip/tower=0.095), h2=0.910 (corr skip/tower=-0.013).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.762, long_above 0.5161, short_below 0.4819, median 0.4996. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.70% | +9.09 | +2.72% | 436 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.80% .. +4.56%) | -0.02% | +0.02 | | |

The random null enters at the strategy's rate (0.0407 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 99% of its seeds on net return, 93% on net Sharpe and 99% on gross return.
