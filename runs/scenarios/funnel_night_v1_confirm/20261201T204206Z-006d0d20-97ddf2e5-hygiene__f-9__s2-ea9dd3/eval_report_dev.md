# Evaluation report - dev split - run `20261201T204206Z-006d0d20-97ddf2e5-hygiene__f-9__s2-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10777 | 11541 | 11943 |
| n_eff of the scored moves (n scored // bars ahead) | 1077 | 769 | 597 |
| true up-rate | 0.4981 | 0.5011 | 0.5020 |
| calls up (predicted up-rate) | 0.7852 | 0.6306 | 0.6533 |
| accuracy | 0.5110 | 0.5322 | 0.5240 |
| balanced accuracy | 0.5121 | 0.5319 | 0.5234 |
| precision (up) | 0.5058 | 0.5264 | 0.5199 |
| recall / sensitivity (up) | 0.7973 | 0.6625 | 0.6766 |
| specificity (down) | 0.2268 | 0.4014 | 0.3702 |
| F1 (up) | 0.6189 | 0.5866 | 0.5880 |
| MCC | 0.0294 | 0.0661 | 0.0491 |
| AUC | 0.5321 | 0.5394 | 0.5357 |
| Brier | 0.2496 | 0.2491 | 0.2492 |
| ECE (positive class) | 0.0089 | 0.0151 | 0.0051 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0019 | 0.0011 | 0.0020 |
| TP / FP / TN / FN | 4280 / 4182 / 1227 / 1088 | 3831 / 3447 / 2311 / 1952 | 4056 / 3746 / 2202 / 1939 |
| Gaussian readout: calls up | 0.6799 | 0.6226 | 0.6213 |
| Gaussian readout: MCC | -0.0058 | 0.0101 | 0.0067 |
| Gaussian readout: AUC | 0.5057 | 0.5111 | 0.5139 |
| Gaussian readout: Brier | 0.2500 | 0.2497 | 0.2498 |
| Gaussian readout: ECE | 0.0055 | 0.0032 | 0.0101 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.49 | 177.34 | 204.10 |
| RMSE ($), raw heads | 149.24 | 181.77 | 210.52 |
| RMSE ($), zero prediction | 145.45 | 177.09 | 203.56 |
| MAE ($), served | 98.28 | 119.94 | 138.08 |
| MAE ($), raw heads | 100.40 | 122.64 | 142.15 |
| MAE ($), zero prediction | 98.27 | 119.90 | 137.99 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0005 | -0.0028 | -0.0054 |
| skill vs zero, raw heads | -0.0529 | -0.0535 | -0.0696 |
| EV, served | -0.0005 | -0.0028 | -0.0053 |
| EV, raw heads | -0.0523 | -0.0532 | -0.0692 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0265 | -0.0380 | -0.0441 |
| corr, Spearman, raw heads | -0.0067 | -0.0084 | -0.0060 |
| mean predicted ($), served | 0.11 | 0.24 | 0.42 |
| mean predicted ($), raw heads | 2.60 | 1.77 | 2.28 |
| mean realised ($) | -1.38 | -2.11 | -2.81 |
| share predicted up, raw heads | 0.6897 | 0.6231 | 0.6274 |
| share realised up | 0.5010 | 0.5003 | 0.5092 |
| shrink beta (served = beta x raw, fit on cal) | 0.0420 | 0.1384 | 0.1841 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 73.34 | 89.71 | 103.79 |
| CRPSS vs constant variance | 0.0307 | 0.0257 | 0.0223 |
| NLL | 6.2991 | 6.5323 | 6.6948 |
| PIT KS | 0.0745 | 0.0785 | 0.0759 |
| var / err^2 Spearman | 0.3498 | 0.3311 | 0.3116 |
| coverage of the 90% interval | 0.9097 | 0.9092 | 0.9059 |
| width of the 90% interval ($) | 459.25 | 565.45 | 654.54 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0400 | [0.0063, 0.0742] | WORKS |
| h1 | 0.0183 | [-0.0253, 0.0612] | NOISE |
| h2 | 0.0257 | [-0.0141, 0.0711] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.042 / h1 0.138 / h2 0.184) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7088 | 0.9343 | 0.5938 |
| abs(d h1) <= abs(d h2) | 0.7615 | 0.8589 | 0.5682 |
| full chain h0 <= h1 <= h2 | 0.5210 | 0.7963 | 0.3015 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7494 | 0.7740 | 0.7927 | 0.5925 |
| expected if the two signs were independent | 0.6162 | 0.5353 | 0.5425 | 0.3865 |

- P(up) unanimity (all three horizons call the same side): 0.8188

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0294 vs 0.0500 (-0.0206): does not beat, noise (boot z -1.76) | 0.0661 vs 0.0579 (+0.0082): beats, noise (boot z +0.78) | 0.0491 vs 0.0419 (+0.0072): beats, noise (boot z +0.81) |
| logreg_lags | direction/auc | 0.5321 vs 0.5361 (-0.0040): does not beat, noise (boot z -1.02) | 0.5394 vs 0.5365 (+0.0029): beats, noise (boot z +0.38) | 0.5357 vs 0.5335 (+0.0022): beats, noise (boot z +0.33) |
| logreg_lags | direction/brier | 0.2496 vs 0.2491 (-0.0005): does not beat, noise (DM z -0.90) | 0.2491 vs 0.2492 (+0.0000): beats, noise (DM z +0.06) | 0.2492 vs 0.2493 (+0.0001): beats, noise (DM z +0.14) |
| logreg_lags | direction/ece_pos | 0.0089 vs 0.0101 (+0.0012): beats, noise (boot z +0.35) | 0.0151 vs 0.0122 (-0.0029): does not beat, noise (boot z -0.29) | 0.0051 vs 0.0123 (+0.0072): beats, noise (boot z +0.78) |
| logreg_lags | direction/acc | 0.5110 vs 0.5234 (-0.0124): does not beat, noise (DM z -1.93) | 0.5322 vs 0.5270 (+0.0052): beats, noise (DM z +1.03) | 0.5240 vs 0.5201 (+0.0039): beats, noise (DM z +0.90) |
| logreg_lags | direction/bal_acc | 0.5121 vs 0.5240 (-0.0119): does not beat, significantly worse (boot z -2.19) | 0.5319 vs 0.5266 (+0.0053): beats, noise (boot z +1.07) | 0.5234 vs 0.5194 (+0.0040): beats, noise (boot z +0.94) |
| class_prior | direction/mcc | 0.0294 vs 0.0000 (+0.0294): beats, noise (boot z +1.57) | 0.0661 vs 0.0000 (+0.0661): beats (boot z +2.64) | 0.0491 vs 0.0000 (+0.0491): beats, noise (boot z +1.81) |
| class_prior | direction/auc | 0.5321 vs 0.5000 (+0.0321): beats (boot z +2.51) | 0.5394 vs 0.5000 (+0.0394): beats (boot z +2.40) | 0.5357 vs 0.5000 (+0.0357): beats (boot z +2.01) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.87) | 0.2491 vs 0.2502 (+0.0010): beats, noise (DM z +1.69) | 0.2492 vs 0.2502 (+0.0009): beats, noise (DM z +1.31) |
| class_prior | direction/ece_pos | 0.0089 vs 0.0107 (+0.0019): beats, noise (boot z +0.39) | 0.0151 vs 0.0127 (-0.0024): does not beat, noise (boot z -0.19) | 0.0051 vs 0.0126 (+0.0075): beats, noise (boot z +0.70) |
| class_prior | direction/acc | 0.5110 vs 0.4981 (+0.0129): beats, noise (DM z +1.37) | 0.5322 vs 0.5011 (+0.0311): beats (DM z +1.97) | 0.5240 vs 0.5020 (+0.0220): beats, noise (DM z +1.36) |
| class_prior | direction/bal_acc | 0.5121 vs 0.5000 (+0.0121): beats, noise (boot z +1.59) | 0.5319 vs 0.5000 (+0.0319): beats (boot z +2.64) | 0.5234 vs 0.5000 (+0.0234): beats, noise (boot z +1.81) |
| zero_delta | delta/rmse | 145.49 vs 145.45 (-0.04, -0.03%): does not beat, noise (DM z -1.24) | 177.34 vs 177.09 (-0.25, -0.14%): does not beat, significantly worse (DM z -1.99) | 204.10 vs 203.56 (-0.54, -0.27%): does not beat, significantly worse (DM z -2.05) |
| zero_delta | delta/mae | 98.28 vs 98.27 (-0.01, -0.01%): does not beat, noise (DM z -0.39) | 119.94 vs 119.90 (-0.04, -0.03%): does not beat, noise (DM z -0.38) | 138.08 vs 137.99 (-0.09, -0.06%): does not beat, noise (DM z -0.45) |
| mean_delta | delta/rmse | 145.49 vs 145.46 (-0.03, -0.02%): does not beat, noise (DM z -0.79) | 177.34 vs 177.11 (-0.23, -0.13%): does not beat, noise (DM z -1.73) | 204.10 vs 203.59 (-0.51, -0.25%): does not beat, noise (DM z -1.84) |
| mean_delta | delta/mae | 98.28 vs 98.27 (-0.01, -0.01%): does not beat, noise (DM z -0.26) | 119.94 vs 119.91 (-0.03, -0.03%): does not beat, noise (DM z -0.34) | 138.08 vs 137.97 (-0.11, -0.08%): does not beat, noise (DM z -0.57) |
| const_var | variance/crps | 73.34 vs 75.66 (+2.32, +3.07%): beats (DM z +7.89) | 89.71 vs 92.07 (+2.37, +2.57%): beats (DM z +5.50) | 103.79 vs 106.16 (+2.37, +2.23%): beats (DM z +3.96) |
| const_var | variance/nll | 6.2991 vs 6.4033 (+0.1042): beats (DM z +6.70) | 6.5323 vs 6.6017 (+0.0694): beats (DM z +2.85) | 6.6948 vs 6.7425 (+0.0477): beats, noise (DM z +1.52) |
| const_var | variance/pit_ks | 0.0745 vs 0.0921 (+0.0176): beats (boot z +2.82) | 0.0785 vs 0.0974 (+0.0189): beats (boot z +2.90) | 0.0759 vs 0.0982 (+0.0223): beats (boot z +3.04) |
| const_var | variance/corr_var_err2_spearman | 0.3498 vs 0.0000 (+0.3498): beats (boot z +14.01) | 0.3311 vs 0.0000 (+0.3311): beats (boot z +12.87) | 0.3116 vs 0.0000 (+0.3116): beats (boot z +11.43) |

## Backtest (costs included)

- n_trades: 384
- total_return: -0.0068
- sharpe_net: -0.5061
- sharpe_gross: -0.5061
- sortino: -0.6823
- max_drawdown: 0.0845
- hit_rate: 0.5573
- hit_rate_gross: 0.5573
- profit_factor: 0.9832
- avg_hold_bars: 12.1120
- exposure: 0.3132
- turnover: 770.3802
- fees_paid: 0.0000
- traded_notional: 7703430.2831
- breakeven_cost_bps: -0.1774
- gross_edge_per_trade_bps: -0.1357
- costs_paid: 0.0000
- gross_pnl: -68.3210
- net_pnl: -68.3210

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 128.6171, indicator 222.3171 (clip 20).
Clipped steps over the run: main 15.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 36.1225 / 9.0610 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3099.0000 / 3448.0000 / 3619.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.6940 / 2.2741 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3116.0000 / 3432.0000 / 3580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.4334 / 3.5929 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3138.0000 / 3496.0000 / 3653.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.0976 / 8.8316 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3729.0000 / 4114.0000 / 4366.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.8841 / 6.6870 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3134.0000 / 3433.0000 / 3586.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 56.2278 / 222.3171 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3044.0000 / 3372.0000 / 3596.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 54.6815 / 163.6094 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3229.0000 / 3535.0000 / 3741.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.9868 / 40.0759 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3143.0000 / 3453.0000 / 3634.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 128.6171 / 118.6415 | 9.0000 / 3.0000 | 20.9% / 7.0% | 0.0000 | 3079.0000 / 3412.0000 / 3629.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.832 (corr skip/tower=0.294), h1=0.639 (corr skip/tower=0.277), h2=0.743 (corr skip/tower=0.267).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-17T18:47:00 .. 2026-02-28T02:17:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.415, long_above 0.5256, short_below 0.4719, median 0.5043. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.68% | -0.51 | +8.45% | 384 |
| buy and hold | -2.97% | -1.73 | +8.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.68% .. +5.65%) | -1.17% | -1.40 | | |

The random null enters at the strategy's rate (0.0376 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 58% of its seeds on net return, 58% on net Sharpe and 58% on gross return.
