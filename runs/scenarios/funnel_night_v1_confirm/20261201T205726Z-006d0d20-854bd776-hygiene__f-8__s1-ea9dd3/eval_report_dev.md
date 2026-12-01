# Evaluation report - dev split - run `20261201T205726Z-006d0d20-854bd776-hygiene__f-8__s1-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10177 | 11016 | 11567 |
| n_eff of the scored moves (n scored // bars ahead) | 1017 | 734 | 578 |
| true up-rate | 0.4884 | 0.4898 | 0.4923 |
| calls up (predicted up-rate) | 0.2600 | 0.3011 | 0.5013 |
| accuracy | 0.5439 | 0.5388 | 0.5428 |
| balanced accuracy | 0.5383 | 0.5347 | 0.5428 |
| precision (up) | 0.5620 | 0.5475 | 0.5349 |
| recall / sensitivity (up) | 0.2992 | 0.3365 | 0.5448 |
| specificity (down) | 0.7774 | 0.7329 | 0.5408 |
| F1 (up) | 0.3905 | 0.4168 | 0.5398 |
| MCC | 0.0873 | 0.0757 | 0.0856 |
| AUC | 0.5603 | 0.5546 | 0.5567 |
| Brier | 0.2480 | 0.2481 | 0.2482 |
| ECE (positive class) | 0.0256 | 0.0183 | 0.0254 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0116 | 0.0102 | 0.0077 |
| TP / FP / TN / FN | 1487 / 1159 / 4048 / 3483 | 1816 / 1501 / 4119 / 3580 | 3102 / 2697 / 3176 / 2592 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.2991 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0468 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5322 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2499 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0242 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6420 | 0.2991 | 0.3452 |
| Gaussian readout of the raw heads: MCC | 0.0386 | 0.0468 | 0.0383 |
| Gaussian readout of the raw heads: AUC | 0.5312 | 0.5322 | 0.5447 |
| Gaussian readout of the raw heads: Brier | 0.2503 | 0.2516 | 0.2502 |
| Gaussian readout of the raw heads: ECE | 0.0326 | 0.0338 | 0.0477 |

beta = 0 for h0, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 146.86 | 178.61 | 203.27 |
| RMSE ($), raw heads | 147.76 | 181.02 | 207.02 |
| RMSE ($), zero prediction | 146.86 | 178.61 | 203.27 |
| MAE ($), served | 91.11 | 111.81 | 129.04 |
| MAE ($), raw heads | 91.52 | 113.29 | 131.37 |
| MAE ($), zero prediction | 91.11 | 111.83 | 129.04 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0000 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0123 | -0.0271 | -0.0372 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0000 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0104 | -0.0267 | -0.0370 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0011 | 0.0006 | 0.0092 |
| corr, Spearman, raw heads | 0.0401 | 0.0391 | 0.0470 |
| mean predicted ($), served | 0.00 | -0.15 | 0.00 |
| mean predicted ($), raw heads | 4.96 | -7.11 | -7.88 |
| mean realised ($) | -1.74 | -2.55 | -3.36 |
| share predicted up, raw heads | 0.6280 | 0.2757 | 0.3340 |
| share realised up | 0.4942 | 0.4905 | 0.4920 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0217 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.18 | 85.69 | 98.38 |
| CRPSS vs constant variance | 0.1015 | 0.0902 | 0.0904 |
| NLL | 6.3624 | 6.5909 | 6.7531 |
| PIT KS | 0.0933 | 0.0909 | 0.0824 |
| var / err^2 Spearman | 0.3297 | 0.3056 | 0.2925 |
| coverage of the 90% interval | 0.8975 | 0.8976 | 0.8964 |
| width of the 90% interval ($) | 398.55 | 494.97 | 571.67 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0380 | [0.0063, 0.0736] | WORKS |
| h1 | 0.0462 | [0.0195, 0.0828] | WORKS |
| h2 | 0.0333 | [0.0004, 0.0690] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.022 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7373 | n/a (beta = 0: served delta is 0) | 0.5916 |
| abs(d h1) <= abs(d h2) | 0.6295 | n/a (beta = 0: served delta is 0) | 0.5686 |
| full chain h0 <= h1 <= h2 | 0.4298 | n/a (beta = 0: served delta is 0) | 0.3030 |

beta = 0 for h0, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5215 | 0.8379 | 0.7340 | 0.3905 |
| expected if the two signs were independent | 0.4303 | 0.6008 | 0.5082 | 0.2175 |

- P(up) unanimity (all three horizons call the same side): 0.7337

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0873 vs 0.0858 (+0.0015): beats, noise (boot z +0.13) | 0.0757 vs 0.0813 (-0.0056): does not beat, noise (boot z -0.51) | 0.0856 vs 0.0696 (+0.0159): beats, noise (boot z +0.91) |
| logreg_lags | direction/auc | 0.5603 vs 0.5660 (-0.0056): does not beat, noise (boot z -1.17) | 0.5546 vs 0.5574 (-0.0028): does not beat, noise (boot z -0.43) | 0.5567 vs 0.5612 (-0.0045): does not beat, noise (boot z -0.74) |
| logreg_lags | direction/brier | 0.2480 vs 0.2481 (+0.0001): beats, noise (DM z +0.59) | 0.2481 vs 0.2481 (-0.0000): does not beat, noise (DM z -0.00) | 0.2482 vs 0.2483 (+0.0000): beats, noise (DM z +0.01) |
| logreg_lags | direction/ece_pos | 0.0256 vs 0.0234 (-0.0022): does not beat, noise (boot z -0.42) | 0.0183 vs 0.0198 (+0.0015): beats, noise (boot z +0.31) | 0.0254 vs 0.0159 (-0.0096): does not beat, noise (boot z -1.01) |
| logreg_lags | direction/acc | 0.5439 vs 0.5401 (+0.0037): beats, noise (DM z +0.72) | 0.5388 vs 0.5389 (-0.0002): does not beat, noise (DM z -0.03) | 0.5428 vs 0.5330 (+0.0098): beats, noise (DM z +0.76) |
| logreg_lags | direction/bal_acc | 0.5383 vs 0.5326 (+0.0057): beats, noise (boot z +1.16) | 0.5347 vs 0.5330 (+0.0017): beats, noise (boot z +0.34) | 0.5428 vs 0.5286 (+0.0142): beats, noise (boot z +1.67) |
| class_prior | direction/mcc | 0.0873 vs 0.0000 (+0.0873): beats (boot z +4.15) | 0.0757 vs 0.0000 (+0.0757): beats (boot z +3.39) | 0.0856 vs 0.0000 (+0.0856): beats (boot z +3.54) |
| class_prior | direction/auc | 0.5603 vs 0.5000 (+0.0603): beats (boot z +4.86) | 0.5546 vs 0.5000 (+0.0546): beats (boot z +4.09) | 0.5567 vs 0.5000 (+0.0567): beats (boot z +3.81) |
| class_prior | direction/brier | 0.2480 vs 0.2499 (+0.0019): beats (DM z +3.89) | 0.2481 vs 0.2499 (+0.0018): beats (DM z +2.98) | 0.2482 vs 0.2499 (+0.0017): beats (DM z +2.53) |
| class_prior | direction/ece_pos | 0.0256 vs 0.0013 (-0.0243): does not beat, significantly worse (boot z -2.24) | 0.0183 vs 0.0006 (-0.0177): does not beat, noise (boot z -1.79) | 0.0254 vs 0.0003 (-0.0252): does not beat, significantly worse (boot z -2.06) |
| class_prior | direction/acc | 0.5439 vs 0.5116 (+0.0322): beats (DM z +2.84) | 0.5388 vs 0.5102 (+0.0286): beats (DM z +2.16) | 0.5428 vs 0.5077 (+0.0350): beats, noise (DM z +1.75) |
| class_prior | direction/bal_acc | 0.5383 vs 0.5000 (+0.0383): beats (boot z +4.19) | 0.5347 vs 0.5000 (+0.0347): beats (boot z +3.40) | 0.5428 vs 0.5000 (+0.0428): beats (boot z +3.54) |
| zero_delta | delta/rmse | 146.86 vs 146.86 (+0.00, +0.00%): does not beat | 178.61 vs 178.61 (+0.00, +0.00%): beats, noise (DM z +0.08) | 203.27 vs 203.27 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 91.11 vs 91.11 (+0.00, +0.00%): does not beat | 111.81 vs 111.83 (+0.02, +0.02%): beats, noise (DM z +1.25) | 129.04 vs 129.04 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 146.86 vs 146.88 (+0.02, +0.01%): beats, noise (DM z +0.20) | 178.61 vs 178.66 (+0.04, +0.03%): beats, noise (DM z +0.22) | 203.27 vs 203.34 (+0.07, +0.03%): beats, noise (DM z +0.23) |
| mean_delta | delta/mae | 91.11 vs 91.16 (+0.06, +0.06%): beats, noise (DM z +0.63) | 111.81 vs 111.89 (+0.08, +0.07%): beats, noise (DM z +0.47) | 129.04 vs 129.17 (+0.13, +0.10%): beats, noise (DM z +0.52) |
| const_var | variance/crps | 69.18 vs 76.99 (+7.81, +10.15%): beats (DM z +21.89) | 85.69 vs 94.18 (+8.50, +9.02%): beats (DM z +13.49) | 98.38 vs 108.15 (+9.77, +9.04%): beats (DM z +11.18) |
| const_var | variance/nll | 6.3624 vs 6.4903 (+0.1279): beats, noise (DM z +1.91) | 6.5909 vs 6.6867 (+0.0958): beats, noise (DM z +1.31) | 6.7531 vs 6.8194 (+0.0663): beats, noise (DM z +0.73) |
| const_var | variance/pit_ks | 0.0933 vs 0.1575 (+0.0643): beats (boot z +8.10) | 0.0909 vs 0.1581 (+0.0671): beats (boot z +6.36) | 0.0824 vs 0.1590 (+0.0766): beats (boot z +6.08) |
| const_var | variance/corr_var_err2_spearman | 0.3297 vs 0.0000 (+0.3297): beats (boot z +13.72) | 0.3056 vs 0.0000 (+0.3056): beats (boot z +11.67) | 0.2925 vs 0.0000 (+0.2925): beats (boot z +10.48) |

## Backtest (costs included)

- n_trades: 321
- total_return: -0.0361
- sharpe_net: -4.0936
- sharpe_gross: -4.0936
- sortino: -5.3112
- max_drawdown: 0.0627
- hit_rate: 0.5140
- hit_rate_gross: 0.5140
- profit_factor: 0.8911
- avg_hold_bars: 12.8255
- exposure: 0.2773
- turnover: 624.7887
- fees_paid: 0.0000
- traded_notional: 6247530.0295
- breakeven_cost_bps: -1.1568
- gross_edge_per_trade_bps: -1.1082
- costs_paid: 0.0000
- gross_pnl: -361.3418
- net_pnl: -361.3418

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 21.1252, indicator 52.1161 (clip 20).
Clipped steps over the run: main 1.0000, indicator 3.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 13.8042 / 7.7207 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3371.0000 / 3645.0000 / 3801.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.9071 / 10.9474 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3381.0000 / 3624.0000 / 3796.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.5961 / 5.4398 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3392.0000 / 3661.0000 / 3868.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.1960 / 12.7478 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4081.0000 / 4414.0000 / 4607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.5226 / 13.7497 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3332.0000 / 3648.0000 / 3863.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.7541 / 32.3553 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3395.0000 / 3674.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.7051 / 14.4735 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3493.0000 / 3740.0000 / 3936.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.1252 / 52.1161 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3333.0000 / 3681.0000 / 3832.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.875 (corr skip/tower=0.581), h1=0.918 (corr skip/tower=0.367), h2=1.003 (corr skip/tower=-0.182).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-20T17:20:00 .. 2026-03-31T00:50:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5882, long_above 0.5272, short_below 0.4702, median 0.4948. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -3.61% | -4.09 | +6.27% | 321 |
| buy and hold | -3.74% | -2.66 | +9.63% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.83% .. +7.24%) | +0.61% | +0.87 | | |

The random null enters at the strategy's rate (0.0299 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 17% of its seeds on net return, 22% on net Sharpe and 17% on gross return.
