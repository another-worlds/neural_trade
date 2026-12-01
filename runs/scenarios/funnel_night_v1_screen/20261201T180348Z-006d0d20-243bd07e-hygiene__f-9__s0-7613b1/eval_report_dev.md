# Evaluation report - dev split - run `20261201T180348Z-006d0d20-243bd07e-hygiene__f-9__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.6844 | 0.7961 | 0.7962 |
| accuracy | 0.5395 | 0.5236 | 0.5253 |
| balanced accuracy | 0.5352 | 0.5153 | 0.5193 |
| precision (up) | 0.5375 | 0.5236 | 0.5223 |
| recall / sensitivity (up) | 0.7187 | 0.8109 | 0.8152 |
| specificity (down) | 0.3516 | 0.2197 | 0.2234 |
| F1 (up) | 0.6151 | 0.6364 | 0.6366 |
| MCC | 0.0756 | 0.0380 | 0.0479 |
| AUC | 0.5522 | 0.5486 | 0.5485 |
| Brier | 0.2493 | 0.2492 | 0.2490 |
| ECE (positive class) | 0.0335 | 0.0150 | 0.0148 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 4259 / 3664 / 1987 / 1667 | 5053 / 4597 / 1294 / 1178 | 5186 / 4744 / 1365 / 1176 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.5641 | 0.5389 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0490 | 0.0675 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5332 | 0.5345 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2492 | 0.2493 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0135 | 0.0155 |
| Gaussian readout of the raw heads: calls up | 0.6597 | 0.5641 | 0.5389 |
| Gaussian readout of the raw heads: MCC | 0.0484 | 0.0490 | 0.0675 |
| Gaussian readout of the raw heads: AUC | 0.5335 | 0.5332 | 0.5345 |
| Gaussian readout of the raw heads: Brier | 0.2490 | 0.2491 | 0.2504 |
| Gaussian readout of the raw heads: ECE | 0.0078 | 0.0082 | 0.0149 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.61 | 213.23 | 245.97 |
| RMSE ($), raw heads | 175.66 | 213.48 | 246.43 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.85 | 148.83 | 171.40 |
| MAE ($), raw heads | 122.65 | 149.03 | 172.04 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0014 | 0.0025 |
| skill vs zero, raw heads | -0.0006 | -0.0009 | -0.0012 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0014 | 0.0025 |
| EV, raw heads | 0.0002 | -0.0009 | -0.0012 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0395 | 0.0379 | 0.0502 |
| corr, Spearman, raw heads | 0.0527 | 0.0532 | 0.0529 |
| mean predicted ($), served | 0.00 | 0.27 | 0.32 |
| mean predicted ($), raw heads | 4.83 | 0.68 | 0.79 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.6604 | 0.5709 | 0.5354 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.4001 | 0.4003 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 89.74 | 109.27 | 126.19 |
| CRPSS vs constant variance | 0.0284 | 0.0284 | 0.0271 |
| NLL | 6.5096 | 6.7197 | 6.8713 |
| PIT KS | 0.0288 | 0.0305 | 0.0315 |
| var / err^2 Spearman | 0.3096 | 0.3009 | 0.2921 |
| coverage of the 90% interval | 0.9129 | 0.9117 | 0.9128 |
| width of the 90% interval ($) | 563.89 | 692.91 | 799.92 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0427 | [0.0183, 0.0696] | WORKS |
| h1 | 0.0793 | [0.0517, 0.1115] | WORKS |
| h2 | 0.0651 | [0.0314, 0.1008] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.400 / h2 0.400) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5502 | n/a (beta = 0: served delta is 0) | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.7275 | 0.7276 | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.3217 | n/a (beta = 0: served delta is 0) | 0.2860 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7113 | 0.6706 | 0.6567 | 0.4385 |
| expected if the two signs were independent | 0.5574 | 0.5422 | 0.5208 | 0.3095 |

- P(up) unanimity (all three horizons call the same side): 0.8461

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0756 vs 0.0691 (+0.0065): beats, noise (boot z +0.99) | 0.0380 vs 0.0496 (-0.0116): does not beat, noise (boot z -1.60) | 0.0479 vs 0.0527 (-0.0048): does not beat, noise (boot z -0.59) |
| logreg_lags | direction/auc | 0.5522 vs 0.5537 (-0.0015): does not beat, noise (boot z -0.70) | 0.5486 vs 0.5520 (-0.0034): does not beat, noise (boot z -1.03) | 0.5485 vs 0.5501 (-0.0016): does not beat, noise (boot z -0.52) |
| logreg_lags | direction/brier | 0.2493 vs 0.2483 (-0.0011): does not beat, significantly worse (DM z -2.81) | 0.2492 vs 0.2481 (-0.0011): does not beat, significantly worse (DM z -2.35) | 0.2490 vs 0.2480 (-0.0010): does not beat, noise (DM z -1.87) |
| logreg_lags | direction/ece_pos | 0.0335 vs 0.0180 (-0.0155): does not beat, significantly worse (boot z -3.07) | 0.0150 vs 0.0061 (-0.0089): does not beat, noise (boot z -1.13) | 0.0148 vs 0.0084 (-0.0064): does not beat, noise (boot z -0.62) |
| logreg_lags | direction/acc | 0.5395 vs 0.5365 (+0.0030): beats, noise (DM z +0.95) | 0.5236 vs 0.5285 (-0.0049): does not beat, noise (DM z -1.40) | 0.5253 vs 0.5279 (-0.0026): does not beat, noise (DM z -0.69) |
| logreg_lags | direction/bal_acc | 0.5352 vs 0.5332 (+0.0020): beats, noise (boot z +0.63) | 0.5153 vs 0.5214 (-0.0061): does not beat, significantly worse (boot z -2.00) | 0.5193 vs 0.5230 (-0.0037): does not beat, noise (boot z -1.09) |
| class_prior | direction/mcc | 0.0756 vs 0.0000 (+0.0756): beats (boot z +4.79) | 0.0380 vs 0.0000 (+0.0380): beats (boot z +1.99) | 0.0479 vs 0.0000 (+0.0479): beats (boot z +2.29) |
| class_prior | direction/auc | 0.5522 vs 0.5000 (+0.0522): beats (boot z +5.16) | 0.5486 vs 0.5000 (+0.0486): beats (boot z +3.80) | 0.5485 vs 0.5000 (+0.0485): beats (boot z +3.40) |
| class_prior | direction/brier | 0.2493 vs 0.2499 (+0.0006): beats (DM z +3.90) | 0.2492 vs 0.2498 (+0.0006): beats (DM z +2.68) | 0.2490 vs 0.2499 (+0.0009): beats (DM z +3.24) |
| class_prior | direction/ece_pos | 0.0335 vs 0.0064 (-0.0271): does not beat, significantly worse (boot z -2.80) | 0.0150 vs 0.0027 (-0.0123): does not beat, noise (boot z -1.43) | 0.0148 vs 0.0020 (-0.0129): does not beat, noise (boot z -1.28) |
| class_prior | direction/acc | 0.5395 vs 0.5119 (+0.0276): beats (DM z +2.70) | 0.5236 vs 0.5140 (+0.0096): beats, noise (DM z +1.00) | 0.5253 vs 0.5101 (+0.0152): beats, noise (DM z +1.47) |
| class_prior | direction/bal_acc | 0.5352 vs 0.5000 (+0.0352): beats (boot z +4.80) | 0.5153 vs 0.5000 (+0.0153): beats (boot z +2.00) | 0.5193 vs 0.5000 (+0.0193): beats (boot z +2.29) |
| zero_delta | delta/rmse | 175.61 vs 175.61 (+0.00, +0.00%): does not beat | 213.23 vs 213.39 (+0.15, +0.07%): beats, noise (DM z +0.63) | 245.97 vs 246.28 (+0.31, +0.12%): beats, noise (DM z +0.84) |
| zero_delta | delta/mae | 122.85 vs 122.85 (+0.00, +0.00%): does not beat | 148.83 vs 148.95 (+0.12, +0.08%): beats, noise (DM z +0.75) | 171.40 vs 171.67 (+0.27, +0.16%): beats, noise (DM z +1.03) |
| mean_delta | delta/rmse | 175.61 vs 175.61 (+0.00, +0.00%): beats, noise (DM z +0.09) | 213.23 vs 213.39 (+0.16, +0.07%): beats, noise (DM z +0.65) | 245.97 vs 246.28 (+0.31, +0.13%): beats, noise (DM z +0.85) |
| mean_delta | delta/mae | 122.85 vs 122.87 (+0.02, +0.01%): beats, noise (DM z +1.08) | 148.83 vs 148.97 (+0.14, +0.10%): beats, noise (DM z +0.90) | 171.40 vs 171.71 (+0.31, +0.18%): beats, noise (DM z +1.14) |
| const_var | variance/crps | 89.74 vs 92.37 (+2.62, +2.84%): beats (DM z +8.68) | 109.27 vs 112.47 (+3.20, +2.84%): beats (DM z +6.23) | 126.19 vs 129.71 (+3.52, +2.71%): beats (DM z +4.63) |
| const_var | variance/nll | 6.5096 vs 6.5876 (+0.0780): beats (DM z +3.82) | 6.7197 vs 6.7821 (+0.0623): beats (DM z +2.33) | 6.8713 vs 6.9254 (+0.0542): beats, noise (DM z +1.84) |
| const_var | variance/pit_ks | 0.0288 vs 0.0644 (+0.0356): beats (boot z +5.36) | 0.0305 vs 0.0740 (+0.0434): beats (boot z +4.47) | 0.0315 vs 0.0767 (+0.0452): beats (boot z +5.43) |
| const_var | variance/corr_var_err2_spearman | 0.3096 vs 0.0000 (+0.3096): beats (boot z +11.88) | 0.3009 vs 0.0000 (+0.3009): beats (boot z +10.64) | 0.2921 vs 0.0000 (+0.2921): beats (boot z +9.37) |

## Backtest (costs included)

- n_trades: 616
- total_return: 0.0586
- sharpe_net: 4.9198
- sharpe_gross: 4.9198
- sortino: 6.6831
- max_drawdown: 0.0515
- hit_rate: 0.6591
- hit_rate_gross: 0.6591
- profit_factor: 1.1001
- avg_hold_bars: 7.5357
- exposure: 0.3126
- turnover: 1297.8500
- fees_paid: 0.0000
- traded_notional: 12978089.9879
- breakeven_cost_bps: 0.9032
- gross_edge_per_trade_bps: 0.9599
- costs_paid: 0.0000
- gross_pnl: 586.0778
- net_pnl: 586.0778

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 344.5766, indicator 1627.4423 (clip 20).
Clipped steps over the run: main 9.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8449 / 32.6618 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6816 / 0.8407 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.7194 / 18.2787 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.7788 / 19.2193 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.8101 / 10.3735 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.4382 / 22.9695 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.9601 / 71.4968 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 344.5766 / 1627.4423 | 7.0000 / 7.0000 | 16.3% / 16.3% | 0.0000 | 3331.0000 / 3613.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.028 (corr skip/tower=-0.322), h1=0.981 (corr skip/tower=-0.162), h2=0.973 (corr skip/tower=-0.059).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5312, long_above 0.5163, short_below 0.4951, median 0.5037. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.86% | +4.92 | +5.15% | 616 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.32% .. +10.75%) | +0.86% | +0.90 | | |

The random null enters at the strategy's rate (0.0603 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 83% of its seeds on net return, 80% on net Sharpe and 83% on gross return.
