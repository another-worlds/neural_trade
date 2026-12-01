# Evaluation report - dev split - run `20261201T175919Z-006d0d20-6c1f435d-hygiene__f-10__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.1430 | 0.0421 | 0.0106 |
| accuracy | 0.5044 | 0.4938 | 0.4873 |
| balanced accuracy | 0.5086 | 0.5033 | 0.4984 |
| precision (up) | 0.5362 | 0.5490 | 0.4364 |
| recall / sensitivity (up) | 0.1515 | 0.0453 | 0.0090 |
| specificity (down) | 0.8658 | 0.9612 | 0.9878 |
| F1 (up) | 0.2362 | 0.0838 | 0.0177 |
| MCC | 0.0247 | 0.0162 | -0.0155 |
| AUC | 0.5203 | 0.5338 | 0.5472 |
| Brier | 0.2499 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0135 | 0.0103 | 0.0127 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 667 / 577 / 3722 / 3736 | 224 / 184 / 4556 / 4716 | 48 / 62 / 5028 / 5279 |
| Gaussian readout: calls up | 0.5331 | 0.5517 | 0.5101 |
| Gaussian readout: MCC | 0.0082 | 0.0120 | 0.0075 |
| Gaussian readout: AUC | 0.4951 | 0.4954 | 0.5070 |
| Gaussian readout: Brier | 0.2504 | 0.2503 | 0.2500 |
| Gaussian readout: ECE | 0.0040 | 0.0077 | 0.0109 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.81 | 172.74 | 197.43 |
| RMSE ($), raw heads | 144.85 | 175.42 | 200.88 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.96 | 113.95 | 131.32 |
| MAE ($), raw heads | 95.18 | 116.59 | 133.86 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0026 | -0.0025 | -0.0009 |
| skill vs zero, raw heads | -0.0314 | -0.0339 | -0.0362 |
| EV, served | -0.0027 | -0.0026 | -0.0009 |
| EV, raw heads | -0.0316 | -0.0343 | -0.0365 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0444 | -0.0422 | -0.0325 |
| corr, Spearman, raw heads | -0.0119 | -0.0118 | 0.0131 |
| mean predicted ($), served | 0.66 | 0.71 | 0.13 |
| mean predicted ($), raw heads | 3.79 | 4.30 | 1.81 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.6136 | 0.6106 | 0.5286 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.1752 | 0.1647 | 0.0745 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.99 | 85.41 | 98.75 |
| CRPSS vs constant variance | 0.1373 | 0.1337 | 0.1300 |
| NLL | 6.2254 | 6.4238 | 6.5879 |
| PIT KS | 0.0981 | 0.0981 | 0.0980 |
| var / err^2 Spearman | 0.4707 | 0.4737 | 0.4935 |
| coverage of the 90% interval | 0.8807 | 0.8826 | 0.8932 |
| width of the 90% interval ($) | 390.30 | 480.47 | 559.48 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0112 | [-0.0215, 0.0414] | NOISE |
| h1 | 0.0563 | [0.0156, 0.0943] | WORKS |
| h2 | 0.0841 | [0.0370, 0.1311] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.175 / h1 0.165 / h2 0.075) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6817 | 0.6401 | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.6138 | 0.3158 | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.3749 | 0.1450 | 0.3260 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4006 | 0.3834 | 0.4736 | 0.2469 |
| expected if the two signs were independent | 0.4128 | 0.3967 | 0.4719 | 0.2490 |

- P(up) unanimity (all three horizons call the same side): 0.8843

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0247 vs 0.0327 (-0.0081): does not beat, noise (boot z -0.71) | 0.0162 vs 0.0296 (-0.0134): does not beat, noise (boot z -1.63) | -0.0155 vs 0.0107 (-0.0262): does not beat, noise (boot z -1.70) |
| logreg_lags | direction/auc | 0.5203 vs 0.5254 (-0.0052): does not beat, noise (boot z -1.64) | 0.5338 vs 0.5321 (+0.0017): beats, noise (boot z +0.36) | 0.5472 vs 0.5523 (-0.0051): does not beat, noise (boot z -0.68) |
| logreg_lags | direction/brier | 0.2499 vs 0.2501 (+0.0002): beats, noise (DM z +0.68) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0135 vs 0.0225 (+0.0090): beats, noise (boot z +1.91) | 0.0103 vs 0.0291 (+0.0188): beats (boot z +1.98) | 0.0127 vs 0.0299 (+0.0172): beats, noise (boot z +1.92) |
| logreg_lags | direction/acc | 0.5044 vs 0.5040 (+0.0003): beats, noise (DM z +0.09) | 0.4938 vs 0.4961 (-0.0023): does not beat, noise (DM z -1.40) | 0.4873 vs 0.4912 (-0.0039): does not beat, noise (DM z -1.27) |
| logreg_lags | direction/bal_acc | 0.5086 vs 0.5090 (-0.0004): does not beat, noise (boot z -0.10) | 0.5033 vs 0.5056 (-0.0024): does not beat, noise (boot z -1.42) | 0.4984 vs 0.5019 (-0.0035): does not beat, noise (boot z -1.29) |
| class_prior | direction/mcc | 0.0247 vs 0.0000 (+0.0247): beats, noise (boot z +1.36) | 0.0162 vs 0.0000 (+0.0162): beats, noise (boot z +1.09) | -0.0155 vs 0.0000 (-0.0155): does not beat, noise (boot z -1.04) |
| class_prior | direction/auc | 0.5203 vs 0.5000 (+0.0203): beats, noise (boot z +1.89) | 0.5338 vs 0.5000 (+0.0338): beats (boot z +2.76) | 0.5472 vs 0.5000 (+0.0472): beats (boot z +2.95) |
| class_prior | direction/brier | 0.2499 vs 0.2504 (+0.0006): beats, noise (DM z +1.95) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0135 vs 0.0220 (+0.0085): beats, noise (boot z +1.55) | 0.0103 vs 0.0274 (+0.0170): beats, noise (boot z +1.76) | 0.0127 vs 0.0272 (+0.0145): beats, noise (boot z +1.76) |
| class_prior | direction/acc | 0.5044 vs 0.4940 (+0.0103): beats, noise (DM z +1.50) | 0.4938 vs 0.4897 (+0.0041): beats, noise (DM z +1.26) | 0.4873 vs 0.4886 (-0.0013): does not beat, noise (DM z -0.81) |
| class_prior | direction/bal_acc | 0.5086 vs 0.5000 (+0.0086): beats, noise (boot z +1.36) | 0.5033 vs 0.5000 (+0.0033): beats, noise (boot z +1.10) | 0.4984 vs 0.5000 (-0.0016): does not beat, noise (boot z -1.03) |
| zero_delta | delta/rmse | 142.81 vs 142.63 (-0.19, -0.13%): does not beat, noise (DM z -1.91) | 172.74 vs 172.52 (-0.22, -0.13%): does not beat, noise (DM z -1.61) | 197.43 vs 197.34 (-0.09, -0.04%): does not beat, noise (DM z -0.99) |
| zero_delta | delta/mae | 92.96 vs 92.83 (-0.14, -0.15%): does not beat, significantly worse (DM z -1.97) | 113.95 vs 113.81 (-0.13, -0.12%): does not beat, noise (DM z -1.42) | 131.32 vs 131.31 (-0.01, -0.01%): does not beat, noise (DM z -0.22) |
| mean_delta | delta/rmse | 142.81 vs 142.87 (+0.06, +0.04%): beats, noise (DM z +0.40) | 172.74 vs 172.98 (+0.24, +0.14%): beats, noise (DM z +0.96) | 197.43 vs 198.05 (+0.62, +0.31%): beats, noise (DM z +1.59) |
| mean_delta | delta/mae | 92.96 vs 93.12 (+0.16, +0.17%): beats, noise (DM z +1.01) | 113.95 vs 114.38 (+0.43, +0.38%): beats, noise (DM z +1.64) | 131.32 vs 132.08 (+0.76, +0.58%): beats (DM z +2.16) |
| const_var | variance/crps | 69.99 vs 81.14 (+11.14, +13.73%): beats (DM z +27.02) | 85.41 vs 98.59 (+13.18, +13.37%): beats (DM z +21.19) | 98.75 vs 113.51 (+14.76, +13.00%): beats (DM z +19.59) |
| const_var | variance/nll | 6.2254 vs 6.5293 (+0.3039): beats (DM z +18.41) | 6.4238 vs 6.7201 (+0.2963): beats (DM z +15.69) | 6.5879 vs 6.8607 (+0.2728): beats (DM z +14.23) |
| const_var | variance/pit_ks | 0.0981 vs 0.1771 (+0.0790): beats (boot z +8.47) | 0.0981 vs 0.1768 (+0.0787): beats (boot z +6.80) | 0.0980 vs 0.1837 (+0.0857): beats (boot z +9.00) |
| const_var | variance/corr_var_err2_spearman | 0.4707 vs 0.0000 (+0.4707): beats (boot z +20.67) | 0.4737 vs 0.0000 (+0.4737): beats (boot z +19.54) | 0.4935 vs 0.0000 (+0.4935): beats (boot z +19.32) |

## Backtest (costs included)

- n_trades: 972
- total_return: 0.0026
- sharpe_net: 0.4758
- sharpe_gross: 0.4758
- sortino: 0.6607
- max_drawdown: 0.0505
- hit_rate: 0.5813
- hit_rate_gross: 0.5813
- profit_factor: 1.0056
- avg_hold_bars: 5.5689
- exposure: 0.3645
- turnover: 1962.4087
- fees_paid: 0.0000
- traded_notional: 19624050.3040
- breakeven_cost_bps: 0.0267
- gross_edge_per_trade_bps: 0.0367
- costs_paid: 0.0000
- gross_pnl: 26.1740
- net_pnl: 26.1740

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 46.7127, indicator 245.8502 (clip 20).
Clipped steps over the run: main 18.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8083 / 5.9243 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.0159 / 2.9564 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.1518 / 6.4611 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.9668 / 8.6605 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 46.7127 / 245.8502 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 12.9316 / 34.5097 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 25.6513 / 45.4154 | 6.0000 / 4.0000 | 14.0% / 9.3% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 28.3330 / 66.9383 | 10.0000 / 8.0000 | 23.3% / 18.6% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.955 (corr skip/tower=0.015), h1=0.992 (corr skip/tower=-0.197), h2=0.985 (corr skip/tower=-0.350).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3788, long_above 0.5002, short_below 0.4851, median 0.4935. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.26% | +0.48 | +5.05% | 972 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.76% .. +5.87%) | -0.23% | -0.42 | | |

The random null enters at the strategy's rate (0.1030 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 55% of its seeds on net return, 55% on net Sharpe and 55% on gross return.
