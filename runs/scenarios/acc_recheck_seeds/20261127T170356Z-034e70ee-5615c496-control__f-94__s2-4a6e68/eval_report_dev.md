# Evaluation report - dev split - run `20261127T170356Z-034e70ee-5615c496-control__f-94__s2-4a6e68`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9593 | 9933 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 639 | 496 |
| true up-rate | 0.4864 | 0.4793 | 0.4801 |
| calls up (predicted up-rate) | 0.3952 | 0.6141 | 0.4015 |
| accuracy | 0.5431 | 0.4966 | 0.5171 |
| balanced accuracy | 0.5403 | 0.5013 | 0.5132 |
| precision (up) | 0.5373 | 0.4804 | 0.4965 |
| recall / sensitivity (up) | 0.4366 | 0.6155 | 0.4152 |
| specificity (down) | 0.6440 | 0.3872 | 0.6112 |
| F1 (up) | 0.4817 | 0.5396 | 0.4522 |
| MCC | 0.0824 | 0.0027 | 0.0268 |
| AUC | 0.5428 | 0.5051 | 0.5231 |
| Brier | 0.2498 | 0.2501 | 0.2498 |
| ECE (positive class) | 0.0401 | 0.0229 | 0.0189 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0136 | 0.0207 | 0.0199 |
| TP / FP / TN / FN | 1879 / 1618 / 2927 / 2425 | 2830 / 3061 / 1934 / 1768 | 1980 / 2008 / 3156 / 2789 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4863 | 0.4821 | 0.3944 |
| Gaussian readout of the raw heads: MCC | 0.0385 | 0.0410 | 0.0305 |
| Gaussian readout of the raw heads: AUC | 0.5231 | 0.5266 | 0.5284 |
| Gaussian readout of the raw heads: Brier | 0.2571 | 0.2582 | 0.2570 |
| Gaussian readout of the raw heads: ECE | 0.0632 | 0.0744 | 0.0760 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 35.60 | 43.71 | 50.34 |
| RMSE ($), raw heads | 35.82 | 44.21 | 50.73 |
| RMSE ($), zero prediction | 35.60 | 43.71 | 50.34 |
| MAE ($), served | 22.55 | 27.19 | 30.71 |
| MAE ($), raw heads | 22.76 | 27.60 | 31.10 |
| MAE ($), zero prediction | 22.55 | 27.19 | 30.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0122 | -0.0231 | -0.0158 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0128 | -0.0243 | -0.0176 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0179 | -0.0044 | 0.0162 |
| corr, Spearman, raw heads | 0.0329 | 0.0272 | 0.0344 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -0.40 | -0.77 | -1.23 |
| mean realised ($) | -1.20 | -1.81 | -2.42 |
| share predicted up, raw heads | 0.5248 | 0.5022 | 0.4044 |
| share realised up | 0.4785 | 0.4800 | 0.4785 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 17.23 | 20.91 | 23.84 |
| CRPSS vs constant variance | 0.0028 | 0.0026 | 0.0027 |
| NLL | 5.4902 | 5.7230 | 6.0244 |
| PIT KS | 0.0769 | 0.0734 | 0.0759 |
| var / err^2 Spearman | 0.3165 | 0.2984 | 0.2788 |
| coverage of the 90% interval | 0.9082 | 0.9115 | 0.9160 |
| width of the 90% interval ($) | 102.00 | 125.30 | 146.25 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0003 | [-0.0421, 0.0413] | NOISE |
| h1 | 0.0002 | [-0.0344, 0.0324] | NOISE |
| h2 | 0.0337 | [0.0015, 0.0639] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7715 | n/a (beta = 0: served delta is 0) | 0.6023 |
| abs(d h1) <= abs(d h2) | 0.6005 | n/a (beta = 0: served delta is 0) | 0.5711 |
| full chain h0 <= h1 <= h2 | 0.4143 | n/a (beta = 0: served delta is 0) | 0.3135 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6656 | 0.6390 | 0.6913 | 0.2997 |
| expected if the two signs were independent | 0.4954 | 0.5004 | 0.5177 | 0.1611 |

- P(up) unanimity (all three horizons call the same side): 0.3415

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0824 vs 0.0988 (-0.0165): does not beat, noise (boot z -0.63) | 0.0027 vs 0.0921 (-0.0894): does not beat, significantly worse (boot z -3.46) | 0.0268 vs 0.0686 (-0.0417): does not beat, noise (boot z -1.68) |
| logreg_lags | direction/auc | 0.5428 vs 0.5568 (-0.0140): does not beat, noise (boot z -0.75) | 0.5051 vs 0.5638 (-0.0587): does not beat, significantly worse (boot z -3.66) | 0.5231 vs 0.5593 (-0.0362): does not beat, significantly worse (boot z -2.17) |
| logreg_lags | direction/brier | 0.2498 vs 0.2483 (-0.0016): does not beat, noise (DM z -1.64) | 0.2501 vs 0.2479 (-0.0022): does not beat, significantly worse (DM z -2.16) | 0.2498 vs 0.2483 (-0.0016): does not beat, noise (DM z -1.22) |
| logreg_lags | direction/ece_pos | 0.0401 vs 0.0242 (-0.0159): does not beat, noise (boot z -1.24) | 0.0229 vs 0.0319 (+0.0090): beats, noise (boot z +1.49) | 0.0189 vs 0.0350 (+0.0161): beats, noise (boot z +1.90) |
| logreg_lags | direction/acc | 0.5431 vs 0.5430 (+0.0001): beats, noise (DM z +0.01) | 0.4966 vs 0.5389 (-0.0423): does not beat, significantly worse (DM z -3.34) | 0.5171 vs 0.5243 (-0.0072): does not beat, noise (DM z -0.45) |
| logreg_lags | direction/bal_acc | 0.5403 vs 0.5471 (-0.0069): does not beat, noise (boot z -0.54) | 0.5013 vs 0.5445 (-0.0431): does not beat, significantly worse (boot z -3.45) | 0.5132 vs 0.5318 (-0.0186): does not beat, noise (boot z -1.56) |
| class_prior | direction/mcc | 0.0824 vs 0.0000 (+0.0824): beats (boot z +3.54) | 0.0027 vs 0.0000 (+0.0027): beats, noise (boot z +0.13) | 0.0268 vs 0.0000 (+0.0268): beats, noise (boot z +1.27) |
| class_prior | direction/auc | 0.5428 vs 0.5000 (+0.0428): beats (boot z +2.73) | 0.5051 vs 0.5000 (+0.0051): beats, noise (boot z +0.36) | 0.5231 vs 0.5000 (+0.0231): beats, noise (boot z +1.73) |
| class_prior | direction/brier | 0.2498 vs 0.2503 (+0.0005): beats, noise (DM z +1.84) | 0.2501 vs 0.2504 (+0.0003): beats, noise (DM z +1.08) | 0.2498 vs 0.2505 (+0.0007): beats, noise (DM z +1.76) |
| class_prior | direction/ece_pos | 0.0401 vs 0.0224 (-0.0177): does not beat, noise (boot z -1.26) | 0.0229 vs 0.0282 (+0.0054): beats, noise (boot z +1.13) | 0.0189 vs 0.0298 (+0.0110): beats, noise (boot z +1.30) |
| class_prior | direction/acc | 0.5431 vs 0.4864 (+0.0567): beats (DM z +3.01) | 0.4966 vs 0.4793 (+0.0173): beats, noise (DM z +1.12) | 0.5171 vs 0.4801 (+0.0369): beats, noise (DM z +1.61) |
| class_prior | direction/bal_acc | 0.5403 vs 0.5000 (+0.0403): beats (boot z +3.54) | 0.5013 vs 0.5000 (+0.0013): beats, noise (boot z +0.13) | 0.5132 vs 0.5000 (+0.0132): beats, noise (boot z +1.28) |
| zero_delta | delta/rmse | 35.60 vs 35.60 (+0.00, +0.00%): does not beat | 43.71 vs 43.71 (+0.00, +0.00%): does not beat | 50.34 vs 50.34 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 22.55 vs 22.55 (+0.00, +0.00%): does not beat | 27.19 vs 27.19 (+0.00, +0.00%): does not beat | 30.71 vs 30.71 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 35.60 vs 35.61 (+0.01, +0.02%): beats, noise (DM z +1.54) | 43.71 vs 43.73 (+0.01, +0.03%): beats, noise (DM z +1.56) | 50.34 vs 50.36 (+0.02, +0.05%): beats, noise (DM z +1.60) |
| mean_delta | delta/mae | 22.55 vs 22.56 (+0.01, +0.04%): beats (DM z +2.26) | 27.19 vs 27.20 (+0.01, +0.05%): beats, noise (DM z +1.77) | 30.71 vs 30.72 (+0.02, +0.06%): beats, noise (DM z +1.64) |
| const_var | variance/crps | 17.23 vs 17.28 (+0.05, +0.28%): beats, noise (DM z +0.74) | 20.91 vs 20.97 (+0.05, +0.26%): beats, noise (DM z +0.60) | 23.84 vs 23.90 (+0.06, +0.27%): beats, noise (DM z +0.57) |
| const_var | variance/nll | 5.4902 vs 5.2417 (-0.2484): does not beat, significantly worse (DM z -3.40) | 5.7230 vs 5.4377 (-0.2854): does not beat, significantly worse (DM z -3.20) | 6.0244 vs 5.5668 (-0.4576): does not beat, significantly worse (DM z -3.54) |
| const_var | variance/pit_ks | 0.0769 vs 0.0392 (-0.0377): does not beat, significantly worse (boot z -4.95) | 0.0734 vs 0.0494 (-0.0240): does not beat, significantly worse (boot z -2.05) | 0.0759 vs 0.0598 (-0.0161): does not beat, noise (boot z -1.15) |
| const_var | variance/corr_var_err2_spearman | 0.3165 vs 0.0000 (+0.3165): beats (boot z +12.35) | 0.2984 vs 0.0000 (+0.2984): beats (boot z +11.20) | 0.2788 vs 0.0000 (+0.2788): beats (boot z +10.06) |

## Backtest (costs included)

- n_trades: 466
- total_return: -0.0391
- sharpe_net: -6.0314
- sharpe_gross: -6.0314
- sortino: -8.1573
- max_drawdown: 0.0448
- hit_rate: 0.4936
- hit_rate_gross: 0.4936
- profit_factor: 0.8732
- avg_hold_bars: 8.2253
- exposure: 0.2581
- turnover: 911.0909
- fees_paid: 0.0000
- traded_notional: 9110142.3891
- breakeven_cost_bps: -0.8585
- gross_edge_per_trade_bps: -0.8420
- costs_paid: 0.0000
- gross_pnl: -391.0316
- net_pnl: -391.0316

## Training health

13 epoch(s). Pre-clip gradient norm maximum over the run: main 215.4166, indicator 370.7020 (clip 20).
Clipped steps over the run: main 48.0000, indicator 70.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 45.2560 / 17.5166 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2530.0000 / 2921.0000 / 3092.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.6206 / 5.0034 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2580.0000 / 2964.0000 / 3160.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 22.5498 / 19.8381 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2619.0000 / 2974.0000 / 3205.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 16.0040 / 20.1595 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3121.0000 / 3539.0000 / 3840.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 196.6260 / 119.7383 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 2560.0000 / 2939.0000 / 3137.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.7256 / 57.4654 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 2647.0000 / 2987.0000 / 3187.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 209.4888 / 370.7020 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3012.0000 / 3406.0000 / 3646.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 105.8453 / 135.5150 | 4.0000 / 6.0000 | 9.3% / 14.0% | 0.0000 | 2578.0000 / 2950.0000 / 3183.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 57.6557 / 121.0262 | 4.0000 / 4.0000 | 9.3% / 9.3% | 0.0000 | 2637.0000 / 2950.0000 / 3169.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 83.0047 / 94.9618 | 9.0000 / 9.0000 | 20.9% / 20.9% | 0.0000 | 2629.0000 / 2986.0000 / 3194.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 215.4166 / 273.6440 | 10.0000 / 16.0000 | 23.3% / 37.2% | 0.0000 | 2619.0000 / 2958.0000 / 3169.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 100.3962 / 143.6353 | 7.0000 / 12.0000 | 16.3% / 27.9% | 0.0000 | 2595.0000 / 2986.0000 / 3220.0000 | 0.0000 / 0.0000 / 0.0000 |
| 12 | 36.8307 / 94.3360 | 9.0000 / 13.0000 | 20.9% / 30.2% | 0.0000 | 2621.0000 / 2955.0000 / 3155.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.454 (corr skip/tower=-0.419), h1=0.821 (corr skip/tower=-0.608), h2=0.577 (corr skip/tower=-0.310).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -94 (TimeSeriesSplit fold 7, 96 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-02-02T17:44:00 .. 2023-02-13T01:14:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6795, long_above 0.5036, short_below 0.4952, median 0.4995. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -3.91% | -6.03 | +4.48% | 466 |
| buy and hold | -7.43% | -7.41 | +10.90% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.65% .. +5.33%) | +0.59% | +1.25 | | |

The random null enters at the strategy's rate (0.0423 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 9% of its seeds on net return, 15% on net Sharpe and 9% on gross return.
