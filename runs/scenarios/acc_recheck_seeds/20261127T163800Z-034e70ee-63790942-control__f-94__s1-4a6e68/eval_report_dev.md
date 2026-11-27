# Evaluation report - dev split - run `20261127T163800Z-034e70ee-63790942-control__f-94__s1-4a6e68`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9593 | 9933 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 639 | 496 |
| true up-rate | 0.4864 | 0.4793 | 0.4801 |
| calls up (predicted up-rate) | 0.5952 | 0.6545 | 0.5660 |
| accuracy | 0.5280 | 0.5185 | 0.5310 |
| balanced accuracy | 0.5306 | 0.5249 | 0.5336 |
| precision (up) | 0.5121 | 0.4983 | 0.5098 |
| recall / sensitivity (up) | 0.6266 | 0.6805 | 0.6010 |
| specificity (down) | 0.4345 | 0.3694 | 0.4663 |
| F1 (up) | 0.5636 | 0.5753 | 0.5516 |
| MCC | 0.0623 | 0.0524 | 0.0678 |
| AUC | 0.5430 | 0.5456 | 0.5524 |
| Brier | 0.2500 | 0.2496 | 0.2489 |
| ECE (positive class) | 0.0278 | 0.0229 | 0.0236 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0136 | 0.0207 | 0.0199 |
| TP / FP / TN / FN | 2697 / 2570 / 1975 / 1607 | 3129 / 3150 / 1845 / 1469 | 2866 / 2756 / 2408 / 1903 |
| Gaussian readout: calls up | 0.6630 | 0.6768 | 0.6220 |
| Gaussian readout: MCC | 0.0652 | 0.0588 | 0.0265 |
| Gaussian readout: AUC | 0.5573 | 0.5484 | 0.5324 |
| Gaussian readout: Brier | 0.2487 | 0.2493 | 0.2496 |
| Gaussian readout: ECE | 0.0280 | 0.0297 | 0.0246 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 35.61 | 43.71 | 50.37 |
| RMSE ($), raw heads | 36.06 | 44.50 | 51.71 |
| RMSE ($), zero prediction | 35.60 | 43.71 | 50.34 |
| MAE ($), served | 22.53 | 27.16 | 30.70 |
| MAE ($), raw heads | 22.77 | 27.69 | 31.76 |
| MAE ($), zero prediction | 22.55 | 27.19 | 30.71 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0004 | 0.0001 | -0.0012 |
| skill vs zero, raw heads | -0.0259 | -0.0362 | -0.0552 |
| EV, served | 0.0007 | 0.0008 | -0.0005 |
| EV, raw heads | -0.0180 | -0.0298 | -0.0483 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0273 | 0.0276 | 0.0061 |
| corr, Spearman, raw heads | 0.0704 | 0.0577 | 0.0361 |
| mean predicted ($), served | 0.48 | 0.31 | 0.32 |
| mean predicted ($), raw heads | 2.18 | 2.14 | 2.43 |
| mean realised ($) | -1.20 | -1.81 | -2.42 |
| share predicted up, raw heads | 0.6409 | 0.6568 | 0.6002 |
| share realised up | 0.4785 | 0.4800 | 0.4785 |
| shrink beta (served = beta x raw, fit on cal) | 0.2187 | 0.1437 | 0.1338 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 16.97 | 20.67 | 23.42 |
| CRPSS vs constant variance | 0.0182 | 0.0140 | 0.0201 |
| NLL | 5.1332 | 5.4590 | 5.4704 |
| PIT KS | 0.0555 | 0.0586 | 0.0489 |
| var / err^2 Spearman | 0.3567 | 0.3253 | 0.3226 |
| coverage of the 90% interval | 0.9082 | 0.9127 | 0.9156 |
| width of the 90% interval ($) | 101.98 | 125.50 | 146.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0228 | [-0.0195, 0.0586] | NOISE |
| h1 | 0.0391 | [0.0015, 0.0736] | WORKS |
| h2 | 0.0485 | [0.0103, 0.0840] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.219 / h1 0.144 / h2 0.134) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7911 | 0.3447 | 0.6023 |
| abs(d h1) <= abs(d h2) | 0.7696 | 0.7245 | 0.5711 |
| full chain h0 <= h1 <= h2 | 0.5946 | 0.2080 | 0.3135 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7175 | 0.7571 | 0.7412 | 0.5021 |
| expected if the two signs were independent | 0.5317 | 0.5495 | 0.5119 | 0.2962 |

- P(up) unanimity (all three horizons call the same side): 0.5910

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0623 vs 0.0988 (-0.0366): does not beat, noise (boot z -1.43) | 0.0524 vs 0.0921 (-0.0397): does not beat, noise (boot z -1.42) | 0.0678 vs 0.0686 (-0.0008): does not beat, noise (boot z -0.03) |
| logreg_lags | direction/auc | 0.5430 vs 0.5568 (-0.0138): does not beat, noise (boot z -0.81) | 0.5456 vs 0.5638 (-0.0182): does not beat, noise (boot z -0.97) | 0.5524 vs 0.5593 (-0.0068): does not beat, noise (boot z -0.50) |
| logreg_lags | direction/brier | 0.2500 vs 0.2483 (-0.0017): does not beat, noise (DM z -1.86) | 0.2496 vs 0.2479 (-0.0017): does not beat, noise (DM z -1.47) | 0.2489 vs 0.2483 (-0.0007): does not beat, noise (DM z -0.59) |
| logreg_lags | direction/ece_pos | 0.0278 vs 0.0242 (-0.0035): does not beat, noise (boot z -0.30) | 0.0229 vs 0.0319 (+0.0090): beats, noise (boot z +1.26) | 0.0236 vs 0.0350 (+0.0113): beats, noise (boot z +1.22) |
| logreg_lags | direction/acc | 0.5280 vs 0.5430 (-0.0150): does not beat, noise (DM z -1.19) | 0.5185 vs 0.5389 (-0.0204): does not beat, noise (DM z -1.53) | 0.5310 vs 0.5243 (+0.0066): beats, noise (DM z +0.56) |
| logreg_lags | direction/bal_acc | 0.5306 vs 0.5471 (-0.0166): does not beat, noise (boot z -1.35) | 0.5249 vs 0.5445 (-0.0195): does not beat, noise (boot z -1.47) | 0.5336 vs 0.5318 (+0.0018): beats, noise (boot z +0.17) |
| class_prior | direction/mcc | 0.0623 vs 0.0000 (+0.0623): beats (boot z +2.98) | 0.0524 vs 0.0000 (+0.0524): beats (boot z +2.21) | 0.0678 vs 0.0000 (+0.0678): beats (boot z +2.97) |
| class_prior | direction/auc | 0.5430 vs 0.5000 (+0.0430): beats (boot z +3.03) | 0.5456 vs 0.5000 (+0.0456): beats (boot z +2.99) | 0.5524 vs 0.5000 (+0.0524): beats (boot z +3.66) |
| class_prior | direction/brier | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +1.44) | 0.2496 vs 0.2504 (+0.0007): beats (DM z +2.13) | 0.2489 vs 0.2505 (+0.0016): beats (DM z +2.87) |
| class_prior | direction/ece_pos | 0.0278 vs 0.0224 (-0.0054): does not beat, noise (boot z -0.37) | 0.0229 vs 0.0282 (+0.0053): beats, noise (boot z +0.62) | 0.0236 vs 0.0298 (+0.0062): beats, noise (boot z +0.65) |
| class_prior | direction/acc | 0.5280 vs 0.4864 (+0.0416): beats (DM z +2.91) | 0.5185 vs 0.4793 (+0.0392): beats (DM z +2.69) | 0.5310 vs 0.4801 (+0.0508): beats (DM z +2.81) |
| class_prior | direction/bal_acc | 0.5306 vs 0.5000 (+0.0306): beats (boot z +2.98) | 0.5249 vs 0.5000 (+0.0249): beats (boot z +2.22) | 0.5336 vs 0.5000 (+0.0336): beats (boot z +2.97) |
| zero_delta | delta/rmse | 35.61 vs 35.60 (-0.01, -0.02%): does not beat, noise (DM z -0.19) | 43.71 vs 43.71 (+0.00, +0.01%): beats, noise (DM z +0.07) | 50.37 vs 50.34 (-0.03, -0.06%): does not beat, noise (DM z -0.57) |
| zero_delta | delta/mae | 22.53 vs 22.55 (+0.02, +0.10%): beats, noise (DM z +0.90) | 27.16 vs 27.19 (+0.03, +0.11%): beats, noise (DM z +1.12) | 30.70 vs 30.71 (+0.01, +0.03%): beats, noise (DM z +0.24) |
| mean_delta | delta/rmse | 35.61 vs 35.61 (+0.00, +0.00%): beats, noise (DM z +0.02) | 43.71 vs 43.73 (+0.02, +0.04%): beats, noise (DM z +0.48) | 50.37 vs 50.36 (-0.01, -0.01%): does not beat, noise (DM z -0.15) |
| mean_delta | delta/mae | 22.53 vs 22.56 (+0.03, +0.14%): beats, noise (DM z +1.35) | 27.16 vs 27.20 (+0.04, +0.16%): beats, noise (DM z +1.68) | 30.70 vs 30.72 (+0.03, +0.09%): beats, noise (DM z +0.81) |
| const_var | variance/crps | 16.97 vs 17.28 (+0.31, +1.82%): beats (DM z +4.71) | 20.67 vs 20.97 (+0.29, +1.40%): beats (DM z +3.32) | 23.42 vs 23.90 (+0.48, +2.01%): beats (DM z +4.07) |
| const_var | variance/nll | 5.1332 vs 5.2417 (+0.1085): beats, noise (DM z +1.93) | 5.4590 vs 5.4377 (-0.0213): does not beat, noise (DM z -0.31) | 5.4704 vs 5.5668 (+0.0964): beats, noise (DM z +1.26) |
| const_var | variance/pit_ks | 0.0555 vs 0.0392 (-0.0163): does not beat, significantly worse (boot z -2.27) | 0.0586 vs 0.0494 (-0.0092): does not beat, noise (boot z -0.82) | 0.0489 vs 0.0598 (+0.0109): beats, noise (boot z +0.83) |
| const_var | variance/corr_var_err2_spearman | 0.3567 vs 0.0000 (+0.3567): beats (boot z +14.83) | 0.3253 vs 0.0000 (+0.3253): beats (boot z +12.89) | 0.3226 vs 0.0000 (+0.3226): beats (boot z +11.99) |

## Backtest (costs included)

- n_trades: 547
- total_return: 0.0765
- sharpe_net: 11.0674
- sharpe_gross: 11.0674
- sortino: 16.4304
- max_drawdown: 0.0208
- hit_rate: 0.5667
- hit_rate_gross: 0.5667
- profit_factor: 1.2584
- avg_hold_bars: 7.9378
- exposure: 0.2924
- turnover: 1150.3424
- fees_paid: 0.0000
- traded_notional: 11503224.8437
- breakeven_cost_bps: 1.3297
- gross_edge_per_trade_bps: 1.3598
- costs_paid: 0.0000
- gross_pnl: 764.7913
- net_pnl: 764.7913

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 289.6760, indicator 387.8862 (clip 20).
Clipped steps over the run: main 13.0000, indicator 46.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 37.5950 / 48.1075 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2636.0000 / 2961.0000 / 3192.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.0879 / 5.7775 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2550.0000 / 2958.0000 / 3153.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 13.7717 / 79.3586 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2558.0000 / 2986.0000 / 3182.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.8627 / 29.5992 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3116.0000 / 3536.0000 / 3841.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.3121 / 24.5326 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2642.0000 / 3011.0000 / 3194.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.6220 / 142.2275 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 2619.0000 / 3000.0000 / 3198.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.0019 / 28.3350 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 2997.0000 / 3396.0000 / 3662.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 19.8297 / 89.0238 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 2586.0000 / 2958.0000 / 3216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 28.0577 / 100.0650 | 3.0000 / 8.0000 | 7.0% / 18.6% | 0.0000 | 2686.0000 / 2968.0000 / 3156.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 83.7995 / 69.4068 | 2.0000 / 6.0000 | 4.7% / 14.0% | 0.0000 | 2602.0000 / 2987.0000 / 3210.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 289.6760 / 387.8862 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 2585.0000 / 2926.0000 / 3174.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 48.6173 / 320.8933 | 5.0000 / 14.0000 | 11.6% / 32.6% | 0.0000 | 2592.0000 / 2988.0000 / 3210.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.375 (corr skip/tower=-0.708), h1=0.166 (corr skip/tower=-0.627), h2=0.493 (corr skip/tower=-0.172).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -94 (TimeSeriesSplit fold 7, 96 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-02-02T17:44:00 .. 2023-02-13T01:14:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9672, long_above 0.5165, short_below 0.4859, median 0.5017. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +7.65% | +11.07 | +2.08% | 547 |
| buy and hold | -7.43% | -7.41 | +10.90% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.36% .. +5.86%) | +0.54% | +1.01 | | |

The random null enters at the strategy's rate (0.0521 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 96% on net Sharpe and 98% on gross return.
