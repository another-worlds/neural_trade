# Evaluation report - dev split - run `20261127T220951Z-e3f02624-c83ed2be-var_context__f-6__s0-125511`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8505 | 9569 | 10243 |
| n_eff of the scored moves (n scored // bars ahead) | 850 | 637 | 512 |
| true up-rate | 0.5153 | 0.5144 | 0.5139 |
| calls up (predicted up-rate) | 0.4249 | 0.5419 | 0.2719 |
| accuracy | 0.4903 | 0.5154 | 0.4805 |
| balanced accuracy | 0.4926 | 0.5142 | 0.4869 |
| precision (up) | 0.5066 | 0.5275 | 0.4898 |
| recall / sensitivity (up) | 0.4178 | 0.5557 | 0.2591 |
| specificity (down) | 0.5674 | 0.4728 | 0.7146 |
| F1 (up) | 0.4579 | 0.5412 | 0.3389 |
| MCC | -0.0150 | 0.0285 | -0.0295 |
| AUC | 0.4879 | 0.5184 | 0.4895 |
| Brier | 0.2500 | 0.2496 | 0.2503 |
| ECE (positive class) | 0.0154 | 0.0122 | 0.0274 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0144 | 0.0139 |
| TP / FP / TN / FN | 1831 / 1783 / 2339 / 2552 | 2735 / 2450 / 2197 / 2187 | 1364 / 1421 / 3558 / 3900 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4999 | 0.4880 | 0.4358 |
| Gaussian readout of the raw heads: MCC | -0.0067 | -0.0235 | -0.0044 |
| Gaussian readout of the raw heads: AUC | 0.4909 | 0.4782 | 0.4861 |
| Gaussian readout of the raw heads: Brier | 0.2564 | 0.2641 | 0.2645 |
| Gaussian readout of the raw heads: ECE | 0.0550 | 0.0819 | 0.0885 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 108.31 | 131.35 | 151.65 |
| RMSE ($), raw heads | 109.31 | 134.70 | 156.68 |
| RMSE ($), zero prediction | 108.31 | 131.35 | 151.65 |
| MAE ($), served | 72.26 | 88.11 | 101.70 |
| MAE ($), raw heads | 73.64 | 91.77 | 107.53 |
| MAE ($), zero prediction | 72.26 | 88.11 | 101.70 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0185 | -0.0516 | -0.0675 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0185 | -0.0490 | -0.0633 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0031 | -0.0276 | -0.0080 |
| corr, Spearman, raw heads | -0.0097 | -0.0259 | -0.0152 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -0.15 | -3.62 | -5.55 |
| mean realised ($) | 3.02 | 4.50 | 5.99 |
| share predicted up, raw heads | 0.4857 | 0.4828 | 0.4324 |
| share realised up | 0.5035 | 0.5076 | 0.5087 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.89 | 65.87 | 76.22 |
| CRPSS vs constant variance | 0.1174 | 0.1150 | 0.1111 |
| NLL | 5.9858 | 6.1879 | 6.3422 |
| PIT KS | 0.0831 | 0.0885 | 0.0968 |
| var / err^2 Spearman | 0.3657 | 0.3454 | 0.3581 |
| coverage of the 90% interval | 0.8970 | 0.9050 | 0.9082 |
| width of the 90% interval ($) | 313.18 | 391.55 | 454.87 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0123 | [-0.0447, 0.0209] | NOISE |
| h1 | 0.0126 | [-0.0173, 0.0434] | NOISE |
| h2 | -0.0078 | [-0.0416, 0.0219] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7856 | n/a (beta = 0: served delta is 0) | 0.5946 |
| abs(d h1) <= abs(d h2) | 0.8094 | n/a (beta = 0: served delta is 0) | 0.5786 |
| full chain h0 <= h1 <= h2 | 0.6135 | n/a (beta = 0: served delta is 0) | 0.3087 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7305 | 0.6282 | 0.6760 | 0.3504 |
| expected if the two signs were independent | 0.5027 | 0.4982 | 0.5340 | 0.2010 |

- P(up) unanimity (all three horizons call the same side): 0.4229

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0150 vs 0.0076 (-0.0225): does not beat, noise (boot z -0.70) | 0.0285 vs 0.0065 (+0.0221): beats, noise (boot z +0.79) | -0.0295 vs 0.0105 (-0.0400): does not beat, noise (boot z -1.44) |
| logreg_lags | direction/auc | 0.4879 vs 0.5037 (-0.0158): does not beat, noise (boot z -0.89) | 0.5184 vs 0.5056 (+0.0128): beats, noise (boot z +0.87) | 0.4895 vs 0.4938 (-0.0043): does not beat, noise (boot z -0.27) |
| logreg_lags | direction/brier | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +0.79) | 0.2496 vs 0.2506 (+0.0010): beats, noise (DM z +1.28) | 0.2503 vs 0.2510 (+0.0007): beats, noise (DM z +0.93) |
| logreg_lags | direction/ece_pos | 0.0154 vs 0.0307 (+0.0154): beats, noise (boot z +1.63) | 0.0122 vs 0.0311 (+0.0189): beats, noise (boot z +1.63) | 0.0274 vs 0.0333 (+0.0059): beats, noise (boot z +0.58) |
| logreg_lags | direction/acc | 0.4903 vs 0.4930 (-0.0027): does not beat, noise (DM z -0.18) | 0.5154 vs 0.4933 (+0.0222): beats, noise (DM z +1.30) | 0.4805 vs 0.4941 (-0.0136): does not beat, noise (DM z -1.20) |
| logreg_lags | direction/bal_acc | 0.4926 vs 0.5029 (-0.0103): does not beat, noise (boot z -0.73) | 0.5142 vs 0.5025 (+0.0117): beats, noise (boot z +0.98) | 0.4869 vs 0.5038 (-0.0169): does not beat, noise (boot z -1.60) |
| class_prior | direction/mcc | -0.0150 vs 0.0000 (-0.0150): does not beat, noise (boot z -0.64) | 0.0285 vs 0.0000 (+0.0285): beats, noise (boot z +1.30) | -0.0295 vs 0.0000 (-0.0295): does not beat, noise (boot z -1.33) |
| class_prior | direction/auc | 0.4879 vs 0.5000 (-0.0121): does not beat, noise (boot z -0.84) | 0.5184 vs 0.5000 (+0.0184): beats, noise (boot z +1.28) | 0.4895 vs 0.5000 (-0.0105): does not beat, noise (boot z -0.71) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.78) | 0.2496 vs 0.2500 (+0.0005): beats, noise (DM z +0.85) | 0.2503 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.91) |
| class_prior | direction/ece_pos | 0.0154 vs 0.0160 (+0.0006): beats, noise (boot z +0.09) | 0.0122 vs 0.0148 (+0.0026): beats, noise (boot z +0.49) | 0.0274 vs 0.0152 (-0.0123): does not beat, noise (boot z -1.32) |
| class_prior | direction/acc | 0.4903 vs 0.4847 (+0.0056): beats, noise (DM z +0.35) | 0.5154 vs 0.4856 (+0.0298): beats, noise (DM z +1.43) | 0.4805 vs 0.4861 (-0.0056): does not beat, noise (DM z -0.39) |
| class_prior | direction/bal_acc | 0.4926 vs 0.5000 (-0.0074): does not beat, noise (boot z -0.64) | 0.5142 vs 0.5000 (+0.0142): beats, noise (boot z +1.30) | 0.4869 vs 0.5000 (-0.0131): does not beat, noise (boot z -1.33) |
| zero_delta | delta/rmse | 108.31 vs 108.31 (+0.00, +0.00%): does not beat | 131.35 vs 131.35 (+0.00, +0.00%): does not beat | 151.65 vs 151.65 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 72.26 vs 72.26 (+0.00, +0.00%): does not beat | 88.11 vs 88.11 (+0.00, +0.00%): does not beat | 101.70 vs 101.70 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 108.31 vs 108.29 (-0.02, -0.02%): does not beat, noise (DM z -1.04) | 131.35 vs 131.32 (-0.03, -0.02%): does not beat, noise (DM z -1.04) | 151.65 vs 151.60 (-0.05, -0.03%): does not beat, noise (DM z -1.05) |
| mean_delta | delta/mae | 72.26 vs 72.25 (-0.00, -0.00%): does not beat, noise (DM z -0.09) | 88.11 vs 88.10 (-0.01, -0.01%): does not beat, noise (DM z -0.41) | 101.70 vs 101.68 (-0.02, -0.02%): does not beat, noise (DM z -0.41) |
| const_var | variance/crps | 53.89 vs 61.06 (+7.17, +11.74%): beats (DM z +26.13) | 65.87 vs 74.42 (+8.56, +11.50%): beats (DM z +21.43) | 76.22 vs 85.74 (+9.53, +11.11%): beats (DM z +18.44) |
| const_var | variance/nll | 5.9858 vs 6.2348 (+0.2490): beats (DM z +11.90) | 6.1879 vs 6.4328 (+0.2449): beats (DM z +12.44) | 6.3422 vs 6.5739 (+0.2316): beats (DM z +10.23) |
| const_var | variance/pit_ks | 0.0831 vs 0.1607 (+0.0776): beats (boot z +17.76) | 0.0885 vs 0.1645 (+0.0760): beats (boot z +14.11) | 0.0968 vs 0.1673 (+0.0705): beats (boot z +13.69) |
| const_var | variance/corr_var_err2_spearman | 0.3657 vs 0.0000 (+0.3657): beats (boot z +15.57) | 0.3454 vs 0.0000 (+0.3454): beats (boot z +12.64) | 0.3581 vs 0.0000 (+0.3581): beats (boot z +11.98) |

## Backtest (costs included)

- n_trades: 532
- total_return: -0.0384
- sharpe_net: -6.5245
- sharpe_gross: -6.5245
- sortino: -8.9173
- max_drawdown: 0.0474
- hit_rate: 0.5019
- hit_rate_gross: 0.5019
- profit_factor: 0.8770
- avg_hold_bars: 9.0282
- exposure: 0.3234
- turnover: 1052.6285
- fees_paid: 0.0000
- traded_notional: 10526997.8366
- breakeven_cost_bps: -0.7300
- gross_edge_per_trade_bps: -0.7231
- costs_paid: 0.0000
- gross_pnl: -384.2436
- net_pnl: -384.2436

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 189.6967, indicator 226.6391 (clip 20).
Clipped steps over the run: main 45.0000, indicator 43.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 41.4185 / 28.4948 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3836.0000 / 4080.0000 / 4216.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.2776 / 8.6140 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3802.0000 / 4098.0000 / 4211.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.8930 / 20.2201 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3856.0000 / 4101.0000 / 4257.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.3819 / 7.3982 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4595.0000 / 4952.0000 / 5112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 99.0600 / 143.6333 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3773.0000 / 4068.0000 / 4238.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 189.6967 / 147.4956 | 6.0000 / 6.0000 | 14.0% / 14.0% | 0.0000 | 3889.0000 / 4102.0000 / 4224.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 25.1104 / 103.8158 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3979.0000 / 4199.0000 / 4377.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.5659 / 109.4247 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3868.0000 / 4113.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 36.3838 / 205.3601 | 10.0000 / 11.0000 | 23.3% / 25.6% | 0.0000 | 3789.0000 / 4086.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 125.1851 / 226.6391 | 20.0000 / 11.0000 | 46.5% / 25.6% | 0.0000 | 3839.0000 / 4096.0000 / 4247.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.880 (corr skip/tower=-0.869), h1=0.541 (corr skip/tower=-0.050), h2=0.490 (corr skip/tower=-0.622).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-30T23:24:00 .. 2026-05-11T06:54:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5273, long_above 0.5152, short_below 0.4836, median 0.4978. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -3.84% | -6.52 | +4.74% | 532 |
| buy and hold | +5.91% | +6.71 | +4.32% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.39% .. +4.29%) | -0.21% | -0.41 | | |

The random null enters at the strategy's rate (0.0529 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 9% of its seeds on net return, 13% on net Sharpe and 9% on gross return.
