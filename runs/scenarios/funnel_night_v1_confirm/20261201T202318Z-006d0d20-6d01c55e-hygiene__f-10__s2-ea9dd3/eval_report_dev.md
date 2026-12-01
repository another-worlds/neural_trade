# Evaluation report - dev split - run `20261201T202318Z-006d0d20-6d01c55e-hygiene__f-10__s2-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8764 | 9725 | 10263 |
| n_eff of the scored moves (n scored // bars ahead) | 876 | 648 | 513 |
| true up-rate | 0.4932 | 0.4929 | 0.4967 |
| calls up (predicted up-rate) | 0.2192 | 0.1586 | 0.1730 |
| accuracy | 0.5122 | 0.5139 | 0.5030 |
| balanced accuracy | 0.5084 | 0.5091 | 0.5008 |
| precision (up) | 0.5122 | 0.5214 | 0.4992 |
| recall / sensitivity (up) | 0.2277 | 0.1677 | 0.1738 |
| specificity (down) | 0.7891 | 0.8504 | 0.8279 |
| F1 (up) | 0.3152 | 0.2538 | 0.2578 |
| MCC | 0.0202 | 0.0248 | 0.0022 |
| AUC | 0.5312 | 0.5373 | 0.5319 |
| Brier | 0.2499 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0096 | 0.0139 | 0.0032 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0068 | 0.0071 | 0.0033 |
| TP / FP / TN / FN | 984 / 937 / 3505 / 3338 | 804 / 738 / 4194 / 3989 | 886 / 889 / 4276 / 4212 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3373 | 0.2303 | 0.3007 |
| Gaussian readout of the raw heads: MCC | 0.0590 | 0.0093 | 0.0124 |
| Gaussian readout of the raw heads: AUC | 0.5403 | 0.5263 | 0.5326 |
| Gaussian readout of the raw heads: Brier | 0.2504 | 0.2583 | 0.2616 |
| Gaussian readout of the raw heads: ECE | 0.0287 | 0.0855 | 0.0994 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.26 | 178.52 | 208.51 |
| RMSE ($), raw heads | 147.02 | 183.92 | 217.52 |
| RMSE ($), zero prediction | 145.26 | 178.52 | 208.51 |
| MAE ($), served | 92.57 | 114.19 | 131.70 |
| MAE ($), raw heads | 94.18 | 118.35 | 140.27 |
| MAE ($), zero prediction | 92.57 | 114.19 | 131.70 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0244 | -0.0614 | -0.0883 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0242 | -0.0545 | -0.0803 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0253 | -0.0358 | -0.0347 |
| corr, Spearman, raw heads | 0.0458 | 0.0152 | 0.0262 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -8.66 | -22.40 | -28.86 |
| mean realised ($) | -4.15 | -6.23 | -8.31 |
| share predicted up, raw heads | 0.3565 | 0.2043 | 0.2720 |
| share realised up | 0.4918 | 0.4938 | 0.5012 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 68.96 | 84.43 | 98.19 |
| CRPSS vs constant variance | 0.1328 | 0.1367 | 0.1349 |
| NLL | 6.1953 | 6.3878 | 6.5386 |
| PIT KS | 0.0790 | 0.0652 | 0.0799 |
| var / err^2 Spearman | 0.4625 | 0.4646 | 0.4503 |
| coverage of the 90% interval | 0.9013 | 0.9030 | 0.9005 |
| width of the 90% interval ($) | 421.41 | 517.71 | 593.55 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0348 | [0.0058, 0.0629] | WORKS |
| h1 | 0.0347 | [-0.0079, 0.0778] | NOISE |
| h2 | 0.0322 | [-0.0142, 0.0803] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7618 | n/a (beta = 0: served delta is 0) | 0.5993 |
| abs(d h1) <= abs(d h2) | 0.7056 | n/a (beta = 0: served delta is 0) | 0.5729 |
| full chain h0 <= h1 <= h2 | 0.5231 | n/a (beta = 0: served delta is 0) | 0.3116 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6090 | 0.8208 | 0.8125 | 0.5277 |
| expected if the two signs were independent | 0.5951 | 0.7179 | 0.6630 | 0.4292 |

- P(up) unanimity (all three horizons call the same side): 0.8350

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0202 vs 0.0269 (-0.0067): does not beat, noise (boot z -0.46) | 0.0248 vs 0.0330 (-0.0082): does not beat, noise (boot z -0.45) | 0.0022 vs 0.0472 (-0.0450): does not beat, noise (boot z -1.96) |
| logreg_lags | direction/auc | 0.5312 vs 0.5109 (+0.0202): beats, noise (boot z +1.76) | 0.5373 vs 0.5167 (+0.0207): beats, noise (boot z +1.48) | 0.5319 vs 0.5366 (-0.0046): does not beat, noise (boot z -0.27) |
| logreg_lags | direction/brier | 0.2499 vs 0.2499 (-0.0000): does not beat, noise (DM z -0.16) | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.37) | 0.2500 vs 0.2496 (-0.0004): does not beat, noise (DM z -1.27) |
| logreg_lags | direction/ece_pos | 0.0096 vs 0.0054 (-0.0042): does not beat, noise (boot z -0.78) | 0.0139 vs 0.0102 (-0.0037): does not beat, noise (boot z -0.60) | 0.0032 vs 0.0146 (+0.0114): beats, noise (boot z +1.45) |
| logreg_lags | direction/acc | 0.5122 vs 0.5149 (-0.0027): does not beat, noise (DM z -0.43) | 0.5139 vs 0.5177 (-0.0038): does not beat, noise (DM z -0.51) | 0.5030 vs 0.5226 (-0.0196): does not beat, significantly worse (DM z -2.11) |
| logreg_lags | direction/bal_acc | 0.5084 vs 0.5111 (-0.0027): does not beat, noise (boot z -0.45) | 0.5091 vs 0.5139 (-0.0048): does not beat, noise (boot z -0.67) | 0.5008 vs 0.5211 (-0.0203): does not beat, significantly worse (boot z -2.17) |
| class_prior | direction/mcc | 0.0202 vs 0.0000 (+0.0202): beats, noise (boot z +1.14) | 0.0248 vs 0.0000 (+0.0248): beats, noise (boot z +1.07) | 0.0022 vs 0.0000 (+0.0022): beats, noise (boot z +0.07) |
| class_prior | direction/auc | 0.5312 vs 0.5000 (+0.0312): beats (boot z +2.70) | 0.5373 vs 0.5000 (+0.0373): beats (boot z +2.40) | 0.5319 vs 0.5000 (+0.0319): beats, noise (boot z +1.69) |
| class_prior | direction/brier | 0.2499 vs 0.2500 (+0.0000): beats, noise (DM z +0.27) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.28) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.08) |
| class_prior | direction/ece_pos | 0.0096 vs 0.0004 (-0.0092): does not beat, noise (boot z -1.28) | 0.0139 vs 0.0015 (-0.0124): does not beat, noise (boot z -1.43) | 0.0032 vs 0.0002 (-0.0030): does not beat, noise (boot z -0.44) |
| class_prior | direction/acc | 0.5122 vs 0.5068 (+0.0054): beats, noise (DM z +0.52) | 0.5139 vs 0.5071 (+0.0068): beats, noise (DM z +0.69) | 0.5030 vs 0.5033 (-0.0003): does not beat, noise (DM z -0.02) |
| class_prior | direction/bal_acc | 0.5084 vs 0.5000 (+0.0084): beats, noise (boot z +1.15) | 0.5091 vs 0.5000 (+0.0091): beats, noise (boot z +1.07) | 0.5008 vs 0.5000 (+0.0008): beats, noise (boot z +0.07) |
| zero_delta | delta/rmse | 145.26 vs 145.26 (+0.00, +0.00%): does not beat | 178.52 vs 178.52 (+0.00, +0.00%): does not beat | 208.51 vs 208.51 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 92.57 vs 92.57 (+0.00, +0.00%): does not beat | 114.19 vs 114.19 (+0.00, +0.00%): does not beat | 131.70 vs 131.70 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 145.26 vs 145.21 (-0.05, -0.04%): does not beat, noise (DM z -0.79) | 178.52 vs 178.42 (-0.10, -0.05%): does not beat, noise (DM z -0.79) | 208.51 vs 208.37 (-0.15, -0.07%): does not beat, noise (DM z -0.79) |
| mean_delta | delta/mae | 92.57 vs 92.59 (+0.02, +0.03%): beats, noise (DM z +0.44) | 114.19 vs 114.24 (+0.05, +0.04%): beats, noise (DM z +0.53) | 131.70 vs 131.85 (+0.15, +0.11%): beats, noise (DM z +0.99) |
| const_var | variance/crps | 68.96 vs 79.52 (+10.56, +13.28%): beats (DM z +24.68) | 84.43 vs 97.80 (+13.37, +13.67%): beats (DM z +19.50) | 98.19 vs 113.51 (+15.32, +13.49%): beats (DM z +16.82) |
| const_var | variance/nll | 6.1953 vs 6.4984 (+0.3031): beats (DM z +11.75) | 6.3878 vs 6.7001 (+0.3123): beats (DM z +9.21) | 6.5386 vs 6.8498 (+0.3112): beats (DM z +8.60) |
| const_var | variance/pit_ks | 0.0790 vs 0.1629 (+0.0839): beats (boot z +11.99) | 0.0652 vs 0.1616 (+0.0965): beats (boot z +10.80) | 0.0799 vs 0.1644 (+0.0845): beats (boot z +8.33) |
| const_var | variance/corr_var_err2_spearman | 0.4625 vs 0.0000 (+0.4625): beats (boot z +20.76) | 0.4646 vs 0.0000 (+0.4646): beats (boot z +19.49) | 0.4503 vs 0.0000 (+0.4503): beats (boot z +18.21) |

## Backtest (costs included)

- n_trades: 723
- total_return: -0.0065
- sharpe_net: -0.6124
- sharpe_gross: -0.6124
- sortino: -0.8372
- max_drawdown: 0.0488
- hit_rate: 0.5671
- hit_rate_gross: 0.5671
- profit_factor: 0.9855
- avg_hold_bars: 8.4371
- exposure: 0.4107
- turnover: 1422.7367
- fees_paid: 0.0000
- traded_notional: 14227045.8239
- breakeven_cost_bps: -0.0910
- gross_edge_per_trade_bps: -0.0736
- costs_paid: 0.0000
- gross_pnl: -64.7116
- net_pnl: -64.7116

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 45.1578, indicator 184.5660 (clip 20).
Clipped steps over the run: main 4.0000, indicator 6.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 36.8192 / 10.3030 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3833.0000 / 4044.0000 / 4226.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.6683 / 7.2251 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3779.0000 / 4037.0000 / 4217.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.8305 / 2.6427 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3861.0000 / 4101.0000 / 4242.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.0134 / 12.7182 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4594.0000 / 4878.0000 / 4994.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.3721 / 23.2321 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3835.0000 / 4046.0000 / 4218.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.6791 / 32.5629 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3798.0000 / 4065.0000 / 4165.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 45.1578 / 184.5660 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3929.0000 / 4236.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 18.8239 / 40.8271 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3815.0000 / 4089.0000 / 4201.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 34.4289 / 44.7135 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3796.0000 / 4050.0000 / 4202.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.475 (corr skip/tower=-0.209), h1=0.434 (corr skip/tower=-0.395), h2=0.457 (corr skip/tower=-0.293).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-17T20:14:00 .. 2026-01-28T03:44:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2686, long_above 0.5006, short_below 0.4954, median 0.4976. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.65% | -0.61 | +4.88% | 723 |
| buy and hold | -6.52% | -5.89 | +9.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.33% .. +5.84%) | +0.52% | +0.77 | | |

The random null enters at the strategy's rate (0.0826 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 41% of its seeds on net return, 42% on net Sharpe and 41% on gross return.
