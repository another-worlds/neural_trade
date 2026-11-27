# Evaluation report - dev split - run `20261127T220143Z-e3f02624-04ca87f4-var_context__f-7__s0-125511`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9904 | 10749 | 11190 |
| n_eff of the scored moves (n scored // bars ahead) | 990 | 716 | 559 |
| true up-rate | 0.4979 | 0.4939 | 0.5013 |
| calls up (predicted up-rate) | 0.4089 | 0.6546 | 0.4993 |
| accuracy | 0.5049 | 0.5208 | 0.5108 |
| balanced accuracy | 0.5046 | 0.5227 | 0.5108 |
| precision (up) | 0.5035 | 0.5112 | 0.5121 |
| recall / sensitivity (up) | 0.4135 | 0.6775 | 0.5101 |
| specificity (down) | 0.5956 | 0.3678 | 0.5116 |
| F1 (up) | 0.4541 | 0.5827 | 0.5111 |
| MCC | 0.0093 | 0.0477 | 0.0216 |
| AUC | 0.5083 | 0.5256 | 0.5162 |
| Brier | 0.2500 | 0.2499 | 0.2500 |
| ECE (positive class) | 0.0017 | 0.0164 | 0.0038 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0021 | 0.0061 | 0.0013 |
| TP / FP / TN / FN | 2039 / 2011 / 2962 / 2892 | 3597 / 3439 / 2001 / 1712 | 2861 / 2726 / 2855 / 2748 |
| Gaussian readout: calls up | 0.3991 | 0.4399 | 0.5316 |
| Gaussian readout: MCC | 0.0296 | 0.0305 | 0.0337 |
| Gaussian readout: AUC | 0.5141 | 0.5147 | 0.5170 |
| Gaussian readout: Brier | 0.2500 | 0.2499 | 0.2499 |
| Gaussian readout: ECE | 0.0055 | 0.0066 | 0.0087 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.33 | 153.59 | 177.01 |
| RMSE ($), raw heads | 127.71 | 159.60 | 184.77 |
| RMSE ($), zero prediction | 125.18 | 153.33 | 176.76 |
| MAE ($), served | 84.57 | 104.00 | 119.55 |
| MAE ($), raw heads | 86.42 | 107.87 | 124.70 |
| MAE ($), zero prediction | 84.51 | 103.93 | 119.52 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0024 | -0.0034 | -0.0028 |
| skill vs zero, raw heads | -0.0409 | -0.0835 | -0.0927 |
| EV, served | -0.0021 | -0.0034 | -0.0029 |
| EV, raw heads | -0.0381 | -0.0833 | -0.0937 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0207 | -0.0317 | -0.0350 |
| corr, Spearman, raw heads | 0.0143 | 0.0137 | 0.0171 |
| mean predicted ($), served | -0.71 | -0.08 | 0.36 |
| mean predicted ($), raw heads | -4.18 | -0.59 | 3.33 |
| mean realised ($) | 3.05 | 4.55 | 6.11 |
| share predicted up, raw heads | 0.3773 | 0.4207 | 0.5260 |
| share realised up | 0.4955 | 0.4931 | 0.4966 |
| shrink beta (served = beta x raw, fit on cal) | 0.1694 | 0.1330 | 0.1082 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.73 | 78.54 | 90.54 |
| CRPSS vs constant variance | 0.1447 | 0.1407 | 0.1417 |
| NLL | 6.1370 | 6.3460 | 6.4898 |
| PIT KS | 0.0969 | 0.0964 | 0.0979 |
| var / err^2 Spearman | 0.3924 | 0.3662 | 0.3546 |
| coverage of the 90% interval | 0.8988 | 0.9000 | 0.9005 |
| width of the 90% interval ($) | 363.06 | 450.81 | 521.25 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0100 | [-0.0193, 0.0397] | NOISE |
| h1 | 0.0079 | [-0.0275, 0.0416] | NOISE |
| h2 | 0.0173 | [-0.0157, 0.0478] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.169 / h1 0.133 / h2 0.108) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7428 | 0.5800 | 0.5952 |
| abs(d h1) <= abs(d h2) | 0.6739 | 0.5541 | 0.5662 |
| full chain h0 <= h1 <= h2 | 0.4605 | 0.2716 | 0.3056 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7715 | 0.7289 | 0.8040 | 0.5198 |
| expected if the two signs were independent | 0.5327 | 0.4755 | 0.4984 | 0.2433 |

- P(up) unanimity (all three horizons call the same side): 0.6038

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0093 vs 0.0362 (-0.0270): does not beat, noise (boot z -1.23) | 0.0477 vs 0.0215 (+0.0262): beats, noise (boot z +1.11) | 0.0216 vs 0.0162 (+0.0055): beats, noise (boot z +0.24) |
| logreg_lags | direction/auc | 0.5083 vs 0.5296 (-0.0213): does not beat, noise (boot z -1.51) | 0.5256 vs 0.5212 (+0.0043): beats, noise (boot z +0.45) | 0.5162 vs 0.5193 (-0.0031): does not beat, noise (boot z -0.24) |
| logreg_lags | direction/brier | 0.2500 vs 0.2495 (-0.0005): does not beat, noise (DM z -1.04) | 0.2499 vs 0.2497 (-0.0002): does not beat, noise (DM z -0.20) | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.01) |
| logreg_lags | direction/ece_pos | 0.0017 vs 0.0078 (+0.0061): beats, noise (boot z +0.81) | 0.0164 vs 0.0064 (-0.0100): does not beat, noise (boot z -0.68) | 0.0038 vs 0.0132 (+0.0095): beats, noise (boot z +0.95) |
| logreg_lags | direction/acc | 0.5049 vs 0.5168 (-0.0118): does not beat, noise (DM z -1.02) | 0.5208 vs 0.5123 (+0.0085): beats, noise (DM z +0.50) | 0.5108 vs 0.5060 (+0.0048): beats, noise (DM z +0.32) |
| logreg_lags | direction/bal_acc | 0.5046 vs 0.5157 (-0.0111): does not beat, noise (boot z -1.11) | 0.5227 vs 0.5090 (+0.0137): beats, noise (boot z +1.31) | 0.5108 vs 0.5067 (+0.0041): beats, noise (boot z +0.40) |
| class_prior | direction/mcc | 0.0093 vs 0.0000 (+0.0093): beats, noise (boot z +0.45) | 0.0477 vs 0.0000 (+0.0477): beats (boot z +2.12) | 0.0216 vs 0.0000 (+0.0216): beats, noise (boot z +0.94) |
| class_prior | direction/auc | 0.5083 vs 0.5000 (+0.0083): beats, noise (boot z +0.64) | 0.5256 vs 0.5000 (+0.0256): beats, noise (boot z +1.70) | 0.5162 vs 0.5000 (+0.0162): beats, noise (boot z +1.09) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.27) | 0.2499 vs 0.2500 (+0.0001): beats, noise (DM z +0.09) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.19) |
| class_prior | direction/ece_pos | 0.0017 vs 0.0046 (+0.0029): beats, noise (boot z +0.43) | 0.0164 vs 0.0019 (-0.0145): does not beat, noise (boot z -1.22) | 0.0038 vs 0.0076 (+0.0039): beats, noise (boot z +0.54) |
| class_prior | direction/acc | 0.5049 vs 0.5021 (+0.0028): beats, noise (DM z +0.19) | 0.5208 vs 0.5061 (+0.0147): beats, noise (DM z +0.65) | 0.5108 vs 0.4987 (+0.0121): beats, noise (DM z +0.57) |
| class_prior | direction/bal_acc | 0.5046 vs 0.5000 (+0.0046): beats, noise (boot z +0.45) | 0.5227 vs 0.5000 (+0.0227): beats (boot z +2.12) | 0.5108 vs 0.5000 (+0.0108): beats, noise (boot z +0.94) |
| zero_delta | delta/rmse | 125.33 vs 125.18 (-0.15, -0.12%): does not beat, noise (DM z -1.57) | 153.59 vs 153.33 (-0.26, -0.17%): does not beat, noise (DM z -1.30) | 177.01 vs 176.76 (-0.25, -0.14%): does not beat, noise (DM z -1.23) |
| zero_delta | delta/mae | 84.57 vs 84.51 (-0.05, -0.06%): does not beat, noise (DM z -0.76) | 104.00 vs 103.93 (-0.08, -0.07%): does not beat, noise (DM z -0.70) | 119.55 vs 119.52 (-0.03, -0.03%): does not beat, noise (DM z -0.25) |
| mean_delta | delta/rmse | 125.33 vs 125.48 (+0.15, +0.12%): beats, noise (DM z +0.84) | 153.59 vs 153.88 (+0.29, +0.19%): beats, noise (DM z +0.80) | 177.01 vs 177.61 (+0.61, +0.34%): beats, noise (DM z +1.28) |
| mean_delta | delta/mae | 84.57 vs 84.69 (+0.12, +0.14%): beats, noise (DM z +0.93) | 104.00 vs 104.18 (+0.17, +0.17%): beats, noise (DM z +0.70) | 119.55 vs 120.03 (+0.48, +0.40%): beats, noise (DM z +1.28) |
| const_var | variance/crps | 63.73 vs 74.51 (+10.78, +14.47%): beats (DM z +25.81) | 78.54 vs 91.41 (+12.86, +14.07%): beats (DM z +20.45) | 90.54 vs 105.50 (+14.95, +14.17%): beats (DM z +18.16) |
| const_var | variance/nll | 6.1370 vs 6.4525 (+0.3155): beats (DM z +18.70) | 6.3460 vs 6.6528 (+0.3067): beats (DM z +15.19) | 6.4898 vs 6.7939 (+0.3042): beats (DM z +13.35) |
| const_var | variance/pit_ks | 0.0969 vs 0.1880 (+0.0911): beats (boot z +15.92) | 0.0964 vs 0.1936 (+0.0971): beats (boot z +15.20) | 0.0979 vs 0.1974 (+0.0995): beats (boot z +13.44) |
| const_var | variance/corr_var_err2_spearman | 0.3924 vs 0.0000 (+0.3924): beats (boot z +15.78) | 0.3662 vs 0.0000 (+0.3662): beats (boot z +13.19) | 0.3546 vs 0.0000 (+0.3546): beats (boot z +12.05) |

## Backtest (costs included)

- n_trades: 514
- total_return: -0.0075
- sharpe_net: -0.9351
- sharpe_gross: -0.9351
- sortino: -1.2579
- max_drawdown: 0.0450
- hit_rate: 0.5934
- hit_rate_gross: 0.5934
- profit_factor: 0.9782
- avg_hold_bars: 10.9047
- exposure: 0.3774
- turnover: 1023.1618
- fees_paid: 0.0000
- traded_notional: 10231738.7457
- breakeven_cost_bps: -0.1462
- gross_edge_per_trade_bps: -0.1291
- costs_paid: 0.0000
- gross_pnl: -74.7821
- net_pnl: -74.7821

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 1269.1490, indicator 2765.7415 (clip 20).
Clipped steps over the run: main 49.0000, indicator 70.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.2038 / 78.6660 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3750.0000 / 3982.0000 / 4104.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.2807 / 6.6090 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3769.0000 / 3960.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 14.9573 / 60.1436 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3789.0000 / 3983.0000 / 4088.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 19.9912 / 56.2931 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 4541.0000 / 4801.0000 / 4937.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.4798 / 52.3491 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3753.0000 / 3993.0000 / 4144.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.0459 / 33.8349 | 0.0000 / 5.0000 | 0.0% / 11.6% | 0.0000 | 3754.0000 / 3975.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 25.2534 / 24.6225 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3929.0000 / 4148.0000 / 4263.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 96.5166 / 201.1902 | 7.0000 / 5.0000 | 16.3% / 11.6% | 0.0000 | 3747.0000 / 3966.0000 / 4096.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 1269.1490 / 2765.7415 | 9.0000 / 14.0000 | 20.9% / 32.6% | 0.0000 | 3742.0000 / 4030.0000 / 4077.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 44.2374 / 105.8209 | 6.0000 / 12.0000 | 14.0% / 27.9% | 0.0000 | 3736.0000 / 4008.0000 / 4116.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 35.8448 / 72.1437 | 11.0000 / 11.0000 | 25.6% / 25.6% | 0.0000 | 3773.0000 / 3966.0000 / 4054.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 57.2599 / 458.5466 | 14.0000 / 12.0000 | 32.6% / 27.9% | 0.0000 | 3741.0000 / 3897.0000 / 4122.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.091 (corr skip/tower=-0.869), h1=0.067 (corr skip/tower=-0.119), h2=-0.027 (corr skip/tower=-0.673).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-31T00:51:00 .. 2026-04-10T08:21:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4328, long_above 0.5193, short_below 0.4866, median 0.5029. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.75% | -0.94 | +4.50% | 514 |
| buy and hold | +6.89% | +5.91 | +5.00% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.85% .. +6.57%) | +0.17% | +0.23 | | |

The random null enters at the strategy's rate (0.0556 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 45% of its seeds on net return, 45% on net Sharpe and 45% on gross return.
