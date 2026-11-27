# Evaluation report - dev split - run `20261127T161342Z-034e70ee-123100b7-control__f-95__s1-4a6e68`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10047 | 10743 | 11232 |
| n_eff of the scored moves (n scored // bars ahead) | 1004 | 716 | 561 |
| true up-rate | 0.5088 | 0.5070 | 0.5105 |
| calls up (predicted up-rate) | 0.2068 | 0.2625 | 0.4451 |
| accuracy | 0.4824 | 0.4866 | 0.5378 |
| balanced accuracy | 0.4876 | 0.4900 | 0.5390 |
| precision (up) | 0.4788 | 0.4879 | 0.5543 |
| recall / sensitivity (up) | 0.1946 | 0.2526 | 0.4833 |
| specificity (down) | 0.7805 | 0.7273 | 0.5948 |
| F1 (up) | 0.2768 | 0.3329 | 0.5164 |
| MCC | -0.0306 | -0.0228 | 0.0785 |
| AUC | 0.4639 | 0.4762 | 0.5462 |
| Brier | 0.2500 | 0.2502 | 0.2490 |
| ECE (positive class) | 0.0179 | 0.0154 | 0.0285 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0088 | 0.0070 | 0.0105 |
| TP / FP / TN / FN | 995 / 1083 / 3852 / 4117 | 1376 / 1444 / 3852 / 4071 | 2771 / 2228 / 3270 / 2963 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.2971 | 0.2214 | 0.2134 |
| Gaussian readout of the raw heads: MCC | 0.0363 | 0.0533 | 0.0484 |
| Gaussian readout of the raw heads: AUC | 0.5114 | 0.5185 | 0.5264 |
| Gaussian readout of the raw heads: Brier | 0.2588 | 0.2585 | 0.2622 |
| Gaussian readout of the raw heads: ECE | 0.0682 | 0.0732 | 0.0907 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 45.63 | 55.69 | 63.66 |
| RMSE ($), raw heads | 45.87 | 56.10 | 64.06 |
| RMSE ($), zero prediction | 45.63 | 55.69 | 63.66 |
| MAE ($), served | 28.77 | 35.11 | 40.44 |
| MAE ($), raw heads | 28.91 | 35.43 | 40.83 |
| MAE ($), zero prediction | 28.77 | 35.11 | 40.44 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0105 | -0.0148 | -0.0126 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0078 | -0.0089 | -0.0050 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0119 | -0.0135 | 0.0168 |
| corr, Spearman, raw heads | 0.0117 | 0.0054 | 0.0273 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -1.79 | -3.35 | -4.30 |
| mean realised ($) | 0.71 | 1.07 | 1.42 |
| share predicted up, raw heads | 0.2944 | 0.2204 | 0.2112 |
| share realised up | 0.4979 | 0.4947 | 0.4994 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 22.02 | 26.87 | 31.05 |
| CRPSS vs constant variance | 0.0141 | 0.0164 | 0.0141 |
| NLL | 5.7829 | 5.8595 | 6.1068 |
| PIT KS | 0.0816 | 0.0661 | 0.0748 |
| var / err^2 Spearman | 0.2497 | 0.2196 | 0.2392 |
| coverage of the 90% interval | 0.9070 | 0.9115 | 0.9127 |
| width of the 90% interval ($) | 137.73 | 172.52 | 203.44 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0396 | [-0.0715, -0.0092] | INVERTED |
| h1 | -0.0191 | [-0.0471, 0.0084] | NOISE |
| h2 | 0.0324 | [0.0048, 0.0604] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8105 | n/a (beta = 0: served delta is 0) | 0.6071 |
| abs(d h1) <= abs(d h2) | 0.7367 | n/a (beta = 0: served delta is 0) | 0.5872 |
| full chain h0 <= h1 <= h2 | 0.6212 | n/a (beta = 0: served delta is 0) | 0.3254 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7000 | 0.7502 | 0.6149 | 0.3891 |
| expected if the two signs were independent | 0.6205 | 0.6339 | 0.5371 | 0.2995 |

- P(up) unanimity (all three horizons call the same side): 0.4893

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0306 vs 0.0878 (-0.1185): does not beat, significantly worse (boot z -4.19) | -0.0228 vs 0.1036 (-0.1264): does not beat, significantly worse (boot z -4.49) | 0.0785 vs 0.0915 (-0.0130): does not beat, noise (boot z -0.54) |
| logreg_lags | direction/auc | 0.4639 vs 0.5646 (-0.1007): does not beat, significantly worse (boot z -5.43) | 0.4762 vs 0.5749 (-0.0986): does not beat, significantly worse (boot z -5.11) | 0.5462 vs 0.5760 (-0.0297): does not beat, significantly worse (boot z -2.41) |
| logreg_lags | direction/brier | 0.2500 vs 0.2478 (-0.0023): does not beat, noise (DM z -1.66) | 0.2502 vs 0.2466 (-0.0036): does not beat, significantly worse (DM z -2.17) | 0.2490 vs 0.2460 (-0.0030): does not beat, significantly worse (DM z -1.99) |
| logreg_lags | direction/ece_pos | 0.0179 vs 0.0151 (-0.0028): does not beat, noise (boot z -0.23) | 0.0154 vs 0.0181 (+0.0027): beats, noise (boot z +0.21) | 0.0285 vs 0.0083 (-0.0202): does not beat, noise (boot z -1.80) |
| logreg_lags | direction/acc | 0.4824 vs 0.5446 (-0.0622): does not beat, significantly worse (DM z -3.51) | 0.4866 vs 0.5521 (-0.0654): does not beat, significantly worse (DM z -3.78) | 0.5378 vs 0.5468 (-0.0090): does not beat, noise (DM z -0.64) |
| logreg_lags | direction/bal_acc | 0.4876 vs 0.5422 (-0.0546): does not beat, significantly worse (boot z -4.34) | 0.4900 vs 0.5505 (-0.0606): does not beat, significantly worse (boot z -4.58) | 0.5390 vs 0.5439 (-0.0049): does not beat, noise (boot z -0.42) |
| class_prior | direction/mcc | -0.0306 vs 0.0000 (-0.0306): does not beat, noise (boot z -1.66) | -0.0228 vs 0.0000 (-0.0228): does not beat, noise (boot z -1.27) | 0.0785 vs 0.0000 (+0.0785): beats (boot z +4.05) |
| class_prior | direction/auc | 0.4639 vs 0.5000 (-0.0361): does not beat, significantly worse (boot z -3.09) | 0.4762 vs 0.5000 (-0.0238): does not beat, noise (boot z -1.94) | 0.5462 vs 0.5000 (+0.0462): beats (boot z +3.71) |
| class_prior | direction/brier | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.51) | 0.2502 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.96) | 0.2490 vs 0.2499 (+0.0009): beats (DM z +2.00) |
| class_prior | direction/ece_pos | 0.0179 vs 0.0002 (-0.0177): does not beat, noise (boot z -1.77) | 0.0154 vs 0.0002 (-0.0152): does not beat, noise (boot z -1.56) | 0.0285 vs 0.0011 (-0.0274): does not beat, significantly worse (boot z -2.51) |
| class_prior | direction/acc | 0.4824 vs 0.5088 (-0.0264): does not beat, noise (DM z -1.22) | 0.4866 vs 0.5070 (-0.0204): does not beat, noise (DM z -0.88) | 0.5378 vs 0.5105 (+0.0273): beats, noise (DM z +1.30) |
| class_prior | direction/bal_acc | 0.4876 vs 0.5000 (-0.0124): does not beat, noise (boot z -1.66) | 0.4900 vs 0.5000 (-0.0100): does not beat, noise (boot z -1.27) | 0.5390 vs 0.5000 (+0.0390): beats (boot z +4.05) |
| zero_delta | delta/rmse | 45.63 vs 45.63 (+0.00, +0.00%): does not beat | 55.69 vs 55.69 (+0.00, +0.00%): does not beat | 63.66 vs 63.66 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 28.77 vs 28.77 (+0.00, +0.00%): does not beat | 35.11 vs 35.11 (+0.00, +0.00%): does not beat | 40.44 vs 40.44 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 45.63 vs 45.63 (-0.00, -0.01%): does not beat, noise (DM z -0.47) | 55.69 vs 55.68 (-0.01, -0.02%): does not beat, noise (DM z -0.48) | 63.66 vs 63.64 (-0.01, -0.02%): does not beat, noise (DM z -0.49) |
| mean_delta | delta/mae | 28.77 vs 28.77 (+0.00, +0.01%): beats, noise (DM z +0.21) | 35.11 vs 35.12 (+0.01, +0.02%): beats, noise (DM z +0.46) | 40.44 vs 40.44 (+0.00, +0.00%): beats, noise (DM z +0.05) |
| const_var | variance/crps | 22.02 vs 22.33 (+0.31, +1.41%): beats (DM z +4.38) | 26.87 vs 27.32 (+0.45, +1.64%): beats (DM z +5.00) | 31.05 vs 31.49 (+0.45, +1.41%): beats (DM z +3.84) |
| const_var | variance/nll | 5.7829 vs 6.2119 (+0.4291): beats (DM z +2.87) | 5.8595 vs 6.3726 (+0.5132): beats (DM z +3.36) | 6.1068 vs 6.4597 (+0.3529): beats (DM z +2.24) |
| const_var | variance/pit_ks | 0.0816 vs 0.0879 (+0.0063): beats, noise (boot z +1.58) | 0.0661 vs 0.0814 (+0.0153): beats (boot z +3.30) | 0.0748 vs 0.0786 (+0.0038): beats, noise (boot z +0.80) |
| const_var | variance/corr_var_err2_spearman | 0.2497 vs 0.0000 (+0.2497): beats (boot z +9.89) | 0.2196 vs 0.0000 (+0.2196): beats (boot z +7.89) | 0.2392 vs 0.0000 (+0.2392): beats (boot z +8.05) |

## Backtest (costs included)

- n_trades: 1050
- total_return: -0.0732
- sharpe_net: -7.7221
- sharpe_gross: -7.7221
- sortino: -10.5875
- max_drawdown: 0.0859
- hit_rate: 0.5600
- hit_rate_gross: 0.5600
- profit_factor: 0.8902
- avg_hold_bars: 7.0667
- exposure: 0.4997
- turnover: 2032.5641
- fees_paid: 0.0000
- traded_notional: 20326216.1539
- breakeven_cost_bps: -0.7205
- gross_edge_per_trade_bps: -0.7093
- costs_paid: 0.0000
- gross_pnl: -732.2556
- net_pnl: -732.2556

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 326.4113, indicator 448.6613 (clip 20).
Clipped steps over the run: main 26.0000, indicator 26.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.5090 / 33.2436 | 1.0000 / 1.0000 | 3.4% / 3.4% | 0.0000 | 1574.0000 / 1764.0000 / 1910.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.1113 / 2.0003 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2076.0000 / 2329.0000 / 2535.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.8511 / 3.4083 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2089.0000 / 2362.0000 / 2539.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.6090 / 4.3528 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2046.0000 / 2322.0000 / 2538.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.2371 / 10.4382 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2019.0000 / 2316.0000 / 2491.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 36.5894 / 155.8262 | 1.0000 / 1.0000 | 3.4% / 3.4% | 0.0000 | 2059.0000 / 2346.0000 / 2501.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 19.3385 / 90.2897 | 0.0000 / 2.0000 | 0.0% / 6.9% | 0.0000 | 2003.0000 / 2311.0000 / 2529.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 26.3784 / 143.4123 | 1.0000 / 4.0000 | 3.4% / 13.8% | 0.0000 | 2054.0000 / 2307.0000 / 2502.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 31.4925 / 134.7767 | 2.0000 / 1.0000 | 6.9% / 3.4% | 0.0000 | 1660.0000 / 1885.0000 / 2047.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 24.9522 / 68.1348 | 5.0000 / 4.0000 | 17.2% / 13.8% | 0.0000 | 1533.0000 / 1779.0000 / 1907.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 326.4113 / 448.6613 | 8.0000 / 6.0000 | 27.6% / 20.7% | 0.0000 | 1528.0000 / 1723.0000 / 1893.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 98.0389 / 324.2510 | 8.0000 / 7.0000 | 27.6% / 24.1% | 0.0000 | 2072.0000 / 2407.0000 / 2535.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.833 (corr skip/tower=-0.638), h1=0.547 (corr skip/tower=-0.646), h2=0.931 (corr skip/tower=-0.243).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -95 (TimeSeriesSplit fold 6, 96 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-01-23T10:13:00 .. 2023-02-02T17:43:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6079, long_above 0.5029, short_below 0.4943, median 0.4990. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -7.32% | -7.72 | +8.59% | 1050 |
| buy and hold | +4.56% | +3.67 | +5.61% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.90% .. +7.98%) | +0.14% | +0.15 | | |

The random null enters at the strategy's rate (0.1413 per flat bar), holds 7 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 11% of its seeds on net return, 13% on net Sharpe and 11% on gross return.
