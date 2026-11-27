# Evaluation report - dev split - run `20261127T194527Z-e3f02624-516183e8-no_skip__f-9__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12127 | 12601 | 12779 |
| n_eff of the scored moves (n scored // bars ahead) | 1212 | 840 | 638 |
| true up-rate | 0.4758 | 0.4699 | 0.4732 |
| calls up (predicted up-rate) | 0.6539 | 0.7195 | 0.6819 |
| accuracy | 0.5080 | 0.5122 | 0.5082 |
| balanced accuracy | 0.5155 | 0.5255 | 0.5180 |
| precision (up) | 0.4876 | 0.4875 | 0.4863 |
| recall / sensitivity (up) | 0.6702 | 0.7465 | 0.7008 |
| specificity (down) | 0.3609 | 0.3045 | 0.3351 |
| F1 (up) | 0.5645 | 0.5898 | 0.5742 |
| MCC | 0.0326 | 0.0566 | 0.0385 |
| AUC | 0.5197 | 0.5279 | 0.5342 |
| Brier | 0.2505 | 0.2520 | 0.2501 |
| ECE (positive class) | 0.0313 | 0.0564 | 0.0407 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0242 | 0.0301 | 0.0268 |
| TP / FP / TN / FN | 3867 / 4063 / 2294 / 1903 | 4420 / 4646 / 2034 / 1501 | 4238 / 4476 / 2256 / 1809 |
| Gaussian readout: calls up | 0.7500 | 0.8084 | 0.7852 |
| Gaussian readout: MCC | 0.0357 | 0.0446 | 0.0320 |
| Gaussian readout: AUC | 0.5199 | 0.5229 | 0.5148 |
| Gaussian readout: Brier | 0.2507 | 0.2509 | 0.2508 |
| Gaussian readout: ECE | 0.0390 | 0.0488 | 0.0413 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 286.51 | 349.43 | 400.39 |
| RMSE ($), raw heads | 290.83 | 353.92 | 406.95 |
| RMSE ($), zero prediction | 285.65 | 348.29 | 398.81 |
| MAE ($), served | 195.38 | 239.01 | 272.33 |
| MAE ($), raw heads | 198.57 | 242.39 | 277.43 |
| MAE ($), zero prediction | 194.91 | 238.44 | 271.41 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0060 | -0.0065 | -0.0080 |
| skill vs zero, raw heads | -0.0366 | -0.0326 | -0.0412 |
| EV, served | -0.0024 | -0.0018 | -0.0038 |
| EV, raw heads | -0.0192 | -0.0141 | -0.0261 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0097 | -0.0000 | -0.0102 |
| corr, Spearman, raw heads | 0.0049 | 0.0058 | -0.0060 |
| mean predicted ($), served | 8.12 | 10.83 | 9.85 |
| mean predicted ($), raw heads | 26.09 | 30.61 | 28.37 |
| mean realised ($) | -14.25 | -21.38 | -28.51 |
| share predicted up, raw heads | 0.7246 | 0.7954 | 0.7746 |
| share realised up | 0.4786 | 0.4760 | 0.4775 |
| shrink beta (served = beta x raw, fit on cal) | 0.3112 | 0.3539 | 0.3471 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 142.90 | 175.30 | 200.84 |
| CRPSS vs constant variance | 0.0363 | 0.0330 | 0.0296 |
| NLL | 6.9359 | 7.1676 | 7.3068 |
| PIT KS | 0.0367 | 0.0503 | 0.0477 |
| var / err^2 Spearman | 0.4245 | 0.4128 | 0.4095 |
| coverage of the 90% interval | 0.8911 | 0.8951 | 0.8877 |
| width of the 90% interval ($) | 847.93 | 1042.78 | 1183.69 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0069 | [-0.0290, 0.0392] | NOISE |
| h1 | -0.0149 | [-0.0534, 0.0133] | NOISE |
| h2 | 0.0478 | [0.0103, 0.0831] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.311 / h1 0.354 / h2 0.347) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7237 | 0.8240 | 0.5971 |
| abs(d h1) <= abs(d h2) | 0.7530 | 0.7296 | 0.5618 |
| full chain h0 <= h1 <= h2 | 0.5385 | 0.5946 | 0.3019 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.8311 | 0.8668 | 0.8824 | 0.7139 |
| expected if the two signs were independent | 0.5581 | 0.6174 | 0.5919 | 0.4281 |

- P(up) unanimity (all three horizons call the same side): 0.7733

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0326 vs 0.0109 (+0.0217): beats, noise (boot z +0.88) | 0.0566 vs 0.0253 (+0.0314): beats, noise (boot z +1.23) | 0.0385 vs 0.0397 (-0.0012): does not beat, noise (boot z -0.04) |
| logreg_lags | direction/auc | 0.5197 vs 0.5098 (+0.0099): beats, noise (boot z +0.64) | 0.5279 vs 0.5194 (+0.0085): beats, noise (boot z +0.54) | 0.5342 vs 0.5262 (+0.0080): beats, noise (boot z +0.39) |
| logreg_lags | direction/brier | 0.2505 vs 0.2507 (+0.0002): beats, noise (DM z +0.23) | 0.2520 vs 0.2505 (-0.0015): does not beat, noise (DM z -1.14) | 0.2501 vs 0.2504 (+0.0003): beats, noise (DM z +0.20) |
| logreg_lags | direction/ece_pos | 0.0313 vs 0.0273 (-0.0040): does not beat, noise (boot z -0.87) | 0.0564 vs 0.0390 (-0.0174): does not beat, significantly worse (boot z -5.11) | 0.0407 vs 0.0401 (-0.0007): does not beat, noise (boot z -0.09) |
| logreg_lags | direction/acc | 0.5080 vs 0.5080 (+0.0000): does not beat, noise (DM z +0.00) | 0.5122 vs 0.5115 (+0.0007): beats, noise (DM z +0.06) | 0.5082 vs 0.5173 (-0.0091): does not beat, noise (DM z -0.65) |
| logreg_lags | direction/bal_acc | 0.5155 vs 0.5054 (+0.0101): beats, noise (boot z +0.85) | 0.5255 vs 0.5126 (+0.0128): beats, noise (boot z +1.07) | 0.5180 vs 0.5198 (-0.0018): does not beat, noise (boot z -0.13) |
| class_prior | direction/mcc | 0.0326 vs 0.0000 (+0.0326): beats, noise (boot z +1.49) | 0.0566 vs 0.0000 (+0.0566): beats (boot z +2.46) | 0.0385 vs 0.0000 (+0.0385): beats, noise (boot z +1.53) |
| class_prior | direction/auc | 0.5197 vs 0.5000 (+0.0197): beats, noise (boot z +1.47) | 0.5279 vs 0.5000 (+0.0279): beats (boot z +2.01) | 0.5342 vs 0.5000 (+0.0342): beats (boot z +2.12) |
| class_prior | direction/brier | 0.2505 vs 0.2497 (-0.0007): does not beat, noise (DM z -1.01) | 0.2520 vs 0.2498 (-0.0022): does not beat, noise (DM z -1.54) | 0.2501 vs 0.2499 (-0.0002): does not beat, noise (DM z -0.18) |
| class_prior | direction/ece_pos | 0.0313 vs 0.0179 (-0.0134): does not beat, significantly worse (boot z -3.15) | 0.0564 vs 0.0266 (-0.0298): does not beat, significantly worse (boot z -8.84) | 0.0407 vs 0.0242 (-0.0165): does not beat, significantly worse (boot z -2.55) |
| class_prior | direction/acc | 0.5080 vs 0.5242 (-0.0162): does not beat, noise (DM z -0.92) | 0.5122 vs 0.5301 (-0.0179): does not beat, noise (DM z -0.84) | 0.5082 vs 0.5268 (-0.0186): does not beat, noise (DM z -0.80) |
| class_prior | direction/bal_acc | 0.5155 vs 0.5000 (+0.0155): beats, noise (boot z +1.50) | 0.5255 vs 0.5000 (+0.0255): beats (boot z +2.46) | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.53) |
| zero_delta | delta/rmse | 286.51 vs 285.65 (-0.86, -0.30%): does not beat, significantly worse (DM z -2.34) | 349.43 vs 348.29 (-1.14, -0.33%): does not beat, significantly worse (DM z -2.09) | 400.39 vs 398.81 (-1.59, -0.40%): does not beat, significantly worse (DM z -2.12) |
| zero_delta | delta/mae | 195.38 vs 194.91 (-0.47, -0.24%): does not beat, noise (DM z -1.76) | 239.01 vs 238.44 (-0.57, -0.24%): does not beat, noise (DM z -1.44) | 272.33 vs 271.41 (-0.92, -0.34%): does not beat, noise (DM z -1.64) |
| mean_delta | delta/rmse | 286.51 vs 285.55 (-0.95, -0.33%): does not beat, significantly worse (DM z -2.39) | 349.43 vs 348.12 (-1.31, -0.38%): does not beat, significantly worse (DM z -2.17) | 400.39 vs 398.54 (-1.86, -0.47%): does not beat, significantly worse (DM z -2.31) |
| mean_delta | delta/mae | 195.38 vs 194.84 (-0.54, -0.28%): does not beat, noise (DM z -1.85) | 239.01 vs 238.31 (-0.70, -0.29%): does not beat, noise (DM z -1.57) | 272.33 vs 271.26 (-1.07, -0.39%): does not beat, noise (DM z -1.74) |
| const_var | variance/crps | 142.90 vs 148.28 (+5.38, +3.63%): beats (DM z +10.21) | 175.30 vs 181.27 (+5.97, +3.30%): beats (DM z +7.76) | 200.84 vs 206.96 (+6.12, +2.96%): beats (DM z +6.61) |
| const_var | variance/nll | 6.9359 vs 7.2674 (+0.3315): beats (DM z +8.35) | 7.1676 vs 7.4558 (+0.2882): beats (DM z +6.28) | 7.3068 vs 7.5738 (+0.2669): beats (DM z +5.42) |
| const_var | variance/pit_ks | 0.0367 vs 0.0504 (+0.0137): beats, noise (boot z +1.66) | 0.0503 vs 0.0508 (+0.0005): beats, noise (boot z +0.07) | 0.0477 vs 0.0507 (+0.0029): beats, noise (boot z +0.50) |
| const_var | variance/corr_var_err2_spearman | 0.4245 vs 0.0000 (+0.4245): beats (boot z +19.62) | 0.4128 vs 0.0000 (+0.4128): beats (boot z +17.10) | 0.4095 vs 0.0000 (+0.4095): beats (boot z +14.73) |

## Backtest (costs included)

- n_trades: 501
- total_return: 0.0012
- sharpe_net: 0.3655
- sharpe_gross: 0.3655
- sortino: 0.5259
- max_drawdown: 0.0959
- hit_rate: 0.5130
- hit_rate_gross: 0.5130
- profit_factor: 1.0015
- avg_hold_bars: 13.3174
- exposure: 0.4493
- turnover: 980.5328
- fees_paid: 0.0000
- traded_notional: 9804773.6097
- breakeven_cost_bps: 0.0237
- gross_edge_per_trade_bps: 0.1231
- costs_paid: 0.0000
- gross_pnl: 11.6242
- net_pnl: 11.6242

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 116.4513, indicator 1024.9735 (clip 20).
Clipped steps over the run: main 42.0000, indicator 59.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 32.5956 / 16.0859 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3690.0000 / 3923.0000 / 4059.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.2975 / 6.2736 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3667.0000 / 3910.0000 / 4056.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.7191 / 16.1925 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3666.0000 / 3885.0000 / 4058.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.8493 / 27.9950 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4427.0000 / 4752.0000 / 4897.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.6701 / 34.4227 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3636.0000 / 3931.0000 / 4109.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.4320 / 42.9050 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3688.0000 / 3972.0000 / 4081.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 116.4513 / 1024.9735 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3781.0000 / 4052.0000 / 4261.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 73.2545 / 235.0623 | 7.0000 / 8.0000 | 16.3% / 18.6% | 0.0000 | 3676.0000 / 3870.0000 / 4049.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 27.1274 / 53.4477 | 5.0000 / 7.0000 | 11.6% / 16.3% | 0.0000 | 3659.0000 / 3913.0000 / 4038.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 100.2065 / 338.4821 | 14.0000 / 17.0000 | 32.6% / 39.5% | 0.0000 | 3684.0000 / 3904.0000 / 4077.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 60.8934 / 525.7810 | 14.0000 / 18.0000 | 32.6% / 41.9% | 0.0000 | 3618.0000 / 3898.0000 / 4071.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
Learned periods sitting at their configured bound: period/donchian_period_2=59.9669.

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-28T03:45:00 .. 2026-02-07T11:15:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2835, long_above 0.5394, short_below 0.4225, median 0.4805. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.12% | +0.37 | +9.59% | 501 |
| buy and hold | -23.70% | -10.12 | +33.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -15.16% .. +16.97%) | +0.02% | +0.07 | | |

The random null enters at the strategy's rate (0.0613 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 52% of its seeds on net return, 52% on net Sharpe and 52% on gross return.
