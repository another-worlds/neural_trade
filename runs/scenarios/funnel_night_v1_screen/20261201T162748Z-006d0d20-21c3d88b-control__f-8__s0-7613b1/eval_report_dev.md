# Evaluation report - dev split - run `20261201T162748Z-006d0d20-21c3d88b-control__f-8__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.4301 | 0.5626 | 0.4255 |
| accuracy | 0.5009 | 0.5116 | 0.5038 |
| balanced accuracy | 0.5008 | 0.5111 | 0.5041 |
| precision (up) | 0.5003 | 0.5140 | 0.5070 |
| recall / sensitivity (up) | 0.4309 | 0.5736 | 0.4296 |
| specificity (down) | 0.5706 | 0.4487 | 0.5786 |
| F1 (up) | 0.4630 | 0.5422 | 0.4651 |
| MCC | 0.0016 | 0.0224 | 0.0083 |
| AUC | 0.5036 | 0.5161 | 0.5136 |
| Brier | 0.2504 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0103 | 0.0050 | 0.0158 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2377 / 2374 / 3155 / 3139 | 3379 / 3195 / 2600 / 2512 | 2646 / 2573 / 3533 / 3513 |
| Gaussian readout: calls up | 0.5594 | 0.4237 | 0.3834 |
| Gaussian readout: MCC | -0.0051 | 0.0077 | 0.0085 |
| Gaussian readout: AUC | 0.5039 | 0.5107 | 0.5131 |
| Gaussian readout: Brier | 0.2501 | 0.2501 | 0.2500 |
| Gaussian readout: ECE | 0.0136 | 0.0094 | 0.0098 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.48 | 189.21 | 217.09 |
| RMSE ($), raw heads | 156.45 | 194.05 | 223.40 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.78 | 132.53 | 153.24 |
| MAE ($), raw heads | 109.47 | 135.67 | 157.92 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0019 | -0.0036 | -0.0030 |
| skill vs zero, raw heads | -0.0144 | -0.0557 | -0.0622 |
| EV, served | -0.0017 | -0.0036 | -0.0031 |
| EV, raw heads | -0.0132 | -0.0557 | -0.0619 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0154 | -0.0268 | -0.0160 |
| corr, Spearman, raw heads | 0.0063 | 0.0051 | 0.0157 |
| mean predicted ($), served | 1.31 | -0.36 | -1.10 |
| mean predicted ($), raw heads | 4.55 | -1.95 | -6.15 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.5501 | 0.4145 | 0.3745 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.2886 | 0.1863 | 0.1797 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.64 | 98.45 | 113.55 |
| CRPSS vs constant variance | 0.0088 | 0.0060 | 0.0025 |
| NLL | 6.4002 | 6.6203 | 6.7557 |
| PIT KS | 0.0597 | 0.0524 | 0.0583 |
| var / err^2 Spearman | 0.2632 | 0.2239 | 0.2310 |
| coverage of the 90% interval | 0.9015 | 0.9032 | 0.9059 |
| width of the 90% interval ($) | 472.28 | 585.85 | 684.13 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0110 | [-0.0199, 0.0406] | NOISE |
| h1 | 0.0216 | [-0.0083, 0.0549] | NOISE |
| h2 | 0.0349 | [0.0020, 0.0689] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.289 / h1 0.186 / h2 0.180) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7663 | 0.6046 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.7935 | 0.7789 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.5979 | 0.4557 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7474 | 0.7724 | 0.8001 | 0.5335 |
| expected if the two signs were independent | 0.4915 | 0.4909 | 0.5211 | 0.2454 |

- P(up) unanimity (all three horizons call the same side): 0.6033

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0016 vs 0.0272 (-0.0256): does not beat, noise (boot z -1.27) | 0.0224 vs 0.0519 (-0.0295): does not beat, noise (boot z -1.92) | 0.0083 vs 0.0380 (-0.0297): does not beat, noise (boot z -1.60) |
| logreg_lags | direction/auc | 0.5036 vs 0.5190 (-0.0154): does not beat, noise (boot z -1.25) | 0.5161 vs 0.5338 (-0.0178): does not beat, significantly worse (boot z -2.17) | 0.5136 vs 0.5302 (-0.0166): does not beat, noise (boot z -1.82) |
| logreg_lags | direction/brier | 0.2504 vs 0.2503 (-0.0001): does not beat, noise (DM z -0.12) | 0.2500 vs 0.2496 (-0.0004): does not beat, noise (DM z -0.39) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.05) |
| logreg_lags | direction/ece_pos | 0.0103 vs 0.0205 (+0.0103): beats, noise (boot z +1.21) | 0.0050 vs 0.0132 (+0.0082): beats, noise (boot z +1.29) | 0.0158 vs 0.0240 (+0.0081): beats, noise (boot z +0.70) |
| logreg_lags | direction/acc | 0.5009 vs 0.5135 (-0.0127): does not beat, noise (DM z -1.12) | 0.5116 vs 0.5263 (-0.0146): does not beat, noise (DM z -1.92) | 0.5038 vs 0.5190 (-0.0152): does not beat, noise (DM z -1.31) |
| logreg_lags | direction/bal_acc | 0.5008 vs 0.5136 (-0.0128): does not beat, noise (boot z -1.28) | 0.5111 vs 0.5257 (-0.0146): does not beat, noise (boot z -1.92) | 0.5041 vs 0.5186 (-0.0145): does not beat, noise (boot z -1.59) |
| class_prior | direction/mcc | 0.0016 vs 0.0000 (+0.0016): beats, noise (boot z +0.08) | 0.0224 vs 0.0000 (+0.0224): beats, noise (boot z +1.01) | 0.0083 vs 0.0000 (+0.0083): beats, noise (boot z +0.35) |
| class_prior | direction/auc | 0.5036 vs 0.5000 (+0.0036): beats, noise (boot z +0.30) | 0.5161 vs 0.5000 (+0.0161): beats, noise (boot z +1.12) | 0.5136 vs 0.5000 (+0.0136): beats, noise (boot z +0.87) |
| class_prior | direction/brier | 0.2504 vs 0.2500 (-0.0004): does not beat, noise (DM z -1.25) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.04) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.03) |
| class_prior | direction/ece_pos | 0.0103 vs 0.0015 (-0.0088): does not beat, noise (boot z -1.24) | 0.0050 vs 0.0014 (-0.0036): does not beat, noise (boot z -0.63) | 0.0158 vs 0.0022 (-0.0136): does not beat, noise (boot z -1.37) |
| class_prior | direction/acc | 0.5009 vs 0.4994 (+0.0014): beats, noise (DM z +0.09) | 0.5116 vs 0.5041 (+0.0075): beats, noise (DM z +0.44) | 0.5038 vs 0.5022 (+0.0016): beats, noise (DM z +0.07) |
| class_prior | direction/bal_acc | 0.5008 vs 0.5000 (+0.0008): beats, noise (boot z +0.08) | 0.5111 vs 0.5000 (+0.0111): beats, noise (boot z +1.01) | 0.5041 vs 0.5000 (+0.0041): beats, noise (boot z +0.35) |
| zero_delta | delta/rmse | 155.48 vs 155.33 (-0.15, -0.10%): does not beat, noise (DM z -1.36) | 189.21 vs 188.86 (-0.34, -0.18%): does not beat, noise (DM z -1.36) | 217.09 vs 216.76 (-0.33, -0.15%): does not beat, noise (DM z -1.05) |
| zero_delta | delta/mae | 108.78 vs 108.76 (-0.02, -0.02%): does not beat, noise (DM z -0.21) | 132.53 vs 132.39 (-0.13, -0.10%): does not beat, noise (DM z -0.82) | 153.24 vs 153.19 (-0.05, -0.04%): does not beat, noise (DM z -0.25) |
| mean_delta | delta/rmse | 155.48 vs 155.33 (-0.15, -0.10%): does not beat, noise (DM z -1.36) | 189.21 vs 188.86 (-0.34, -0.18%): does not beat, noise (DM z -1.36) | 217.09 vs 216.76 (-0.33, -0.15%): does not beat, noise (DM z -1.05) |
| mean_delta | delta/mae | 108.78 vs 108.76 (-0.02, -0.02%): does not beat, noise (DM z -0.21) | 132.53 vs 132.39 (-0.13, -0.10%): does not beat, noise (DM z -0.82) | 153.24 vs 153.19 (-0.05, -0.04%): does not beat, noise (DM z -0.25) |
| const_var | variance/crps | 80.64 vs 81.35 (+0.71, +0.88%): beats (DM z +2.62) | 98.45 vs 99.04 (+0.60, +0.60%): beats, noise (DM z +1.80) | 113.55 vs 113.83 (+0.28, +0.25%): beats, noise (DM z +0.55) |
| const_var | variance/nll | 6.4002 vs 6.4797 (+0.0796): beats (DM z +4.31) | 6.6203 vs 6.6737 (+0.0534): beats (DM z +2.75) | 6.7557 vs 6.8097 (+0.0540): beats (DM z +2.14) |
| const_var | variance/pit_ks | 0.0597 vs 0.0395 (-0.0202): does not beat, significantly worse (boot z -4.78) | 0.0524 vs 0.0423 (-0.0100): does not beat, significantly worse (boot z -3.02) | 0.0583 vs 0.0396 (-0.0187): does not beat, significantly worse (boot z -3.97) |
| const_var | variance/corr_var_err2_spearman | 0.2632 vs 0.0000 (+0.2632): beats (boot z +9.42) | 0.2239 vs 0.0000 (+0.2239): beats (boot z +8.00) | 0.2310 vs 0.0000 (+0.2310): beats (boot z +7.62) |

## Backtest (costs included)

- n_trades: 543
- total_return: -0.0769
- sharpe_net: -8.2294
- sharpe_gross: -8.2294
- sortino: -11.2689
- max_drawdown: 0.0923
- hit_rate: 0.5046
- hit_rate_gross: 0.5046
- profit_factor: 0.8370
- avg_hold_bars: 10.9337
- exposure: 0.3998
- turnover: 1044.9966
- fees_paid: 0.0000
- traded_notional: 10449649.8313
- breakeven_cost_bps: -1.4710
- gross_edge_per_trade_bps: -1.4465
- costs_paid: 0.0000
- gross_pnl: -768.5971
- net_pnl: -768.5971

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 127.6572, indicator 1633.5154 (clip 20).
Clipped steps over the run: main 31.0000, indicator 48.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 45.6952 / 96.2347 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 7.2203 / 15.8581 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 10.8409 / 29.3234 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.5883 / 21.3533 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.1024 / 48.4566 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.0352 / 68.9461 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 127.6572 / 672.7020 | 3.0000 / 6.0000 | 7.0% / 14.0% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 82.3643 / 1633.5154 | 4.0000 / 8.0000 | 9.3% / 18.6% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 82.7202 / 124.7386 | 8.0000 / 10.0000 | 18.6% / 23.3% | 0.0000 | 3000.0000 / 3343.0000 / 3575.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 115.6119 / 255.2010 | 15.0000 / 15.0000 | 34.9% / 34.9% | 0.0000 | 3062.0000 / 3319.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.089 (corr skip/tower=-0.807), h1=0.531 (corr skip/tower=-0.071), h2=0.506 (corr skip/tower=-0.449).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.243, long_above 0.5224, short_below 0.4841, median 0.5006. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -7.69% | -8.23 | +9.23% | 543 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.29% .. +8.91%) | -0.32% | -0.32 | | |

The random null enters at the strategy's rate (0.0609 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 8% of its seeds on net return, 9% on net Sharpe and 8% on gross return.
