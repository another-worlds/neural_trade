# Evaluation report - dev split - run `20261201T181729Z-006d0d20-fd0a0406-hygiene__f-6__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8849 | 9877 | 10561 |
| n_eff of the scored moves (n scored // bars ahead) | 884 | 658 | 528 |
| true up-rate | 0.4925 | 0.4966 | 0.4939 |
| calls up (predicted up-rate) | 0.2471 | 0.2278 | 0.2035 |
| accuracy | 0.5237 | 0.5245 | 0.5212 |
| balanced accuracy | 0.5199 | 0.5226 | 0.5175 |
| precision (up) | 0.5327 | 0.5462 | 0.5370 |
| recall / sensitivity (up) | 0.2673 | 0.2506 | 0.2212 |
| specificity (down) | 0.7724 | 0.7947 | 0.8138 |
| F1 (up) | 0.3560 | 0.3435 | 0.3134 |
| MCC | 0.0461 | 0.0539 | 0.0436 |
| AUC | 0.5169 | 0.5166 | 0.5133 |
| Brier | 0.2495 | 0.2497 | 0.2498 |
| ECE (positive class) | 0.0118 | 0.0135 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0075 | 0.0034 | 0.0061 |
| TP / FP / TN / FN | 1165 / 1022 / 3469 / 3193 | 1229 / 1021 / 3951 / 3676 | 1154 / 995 / 4350 / 4062 |
| Gaussian readout: calls up | 0.7501 | 0.6812 | 0.4863 |
| Gaussian readout: MCC | 0.0109 | -0.0109 | 0.0043 |
| Gaussian readout: AUC | 0.5051 | 0.4962 | 0.5142 |
| Gaussian readout: Brier | 0.2509 | 0.2505 | 0.2499 |
| Gaussian readout: ECE | 0.0225 | 0.0214 | 0.0127 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 104.86 | 125.75 | 142.54 |
| RMSE ($), raw heads | 106.17 | 128.37 | 146.02 |
| RMSE ($), zero prediction | 104.62 | 125.50 | 142.40 |
| MAE ($), served | 72.96 | 88.65 | 101.73 |
| MAE ($), raw heads | 74.13 | 90.83 | 104.34 |
| MAE ($), zero prediction | 72.82 | 88.53 | 101.73 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0046 | -0.0040 | -0.0019 |
| skill vs zero, raw heads | -0.0300 | -0.0464 | -0.0515 |
| EV, served | -0.0019 | -0.0023 | -0.0016 |
| EV, raw heads | -0.0181 | -0.0337 | -0.0501 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0108 | -0.0023 | 0.0099 |
| corr, Spearman, raw heads | 0.0103 | 0.0024 | 0.0198 |
| mean predicted ($), served | 3.50 | 2.72 | 0.53 |
| mean predicted ($), raw heads | 9.18 | 10.90 | 2.43 |
| mean realised ($) | -2.52 | -3.73 | -5.01 |
| share predicted up, raw heads | 0.7702 | 0.6966 | 0.4788 |
| share realised up | 0.4986 | 0.4973 | 0.5001 |
| shrink beta (served = beta x raw, fit on cal) | 0.3813 | 0.2498 | 0.2205 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 55.22 | 67.11 | 76.83 |
| CRPSS vs constant variance | 0.0876 | 0.0842 | 0.0817 |
| NLL | 6.0369 | 6.2361 | 6.3745 |
| PIT KS | 0.1058 | 0.1083 | 0.1056 |
| var / err^2 Spearman | 0.2803 | 0.2805 | 0.2583 |
| coverage of the 90% interval | 0.8982 | 0.9003 | 0.9059 |
| width of the 90% interval ($) | 325.52 | 401.23 | 461.94 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0014 | [-0.0482, 0.0481] | NOISE |
| h1 | -0.0118 | [-0.0676, 0.0403] | NOISE |
| h2 | -0.0197 | [-0.0718, 0.0377] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.381 / h1 0.250 / h2 0.220) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7586 | 0.5012 | 0.6002 |
| abs(d h1) <= abs(d h2) | 0.6412 | 0.5727 | 0.5810 |
| full chain h0 <= h1 <= h2 | 0.4536 | 0.2790 | 0.3147 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3541 | 0.4263 | 0.6235 | 0.2887 |
| expected if the two signs were independent | 0.3400 | 0.3819 | 0.5135 | 0.2323 |

- P(up) unanimity (all three horizons call the same side): 0.9465

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0461 vs 0.0439 (+0.0022): beats, noise (boot z +0.31) | 0.0539 vs 0.0607 (-0.0068): does not beat, noise (boot z -1.16) | 0.0436 vs 0.0425 (+0.0011): beats, noise (boot z +0.18) |
| logreg_lags | direction/auc | 0.5169 vs 0.5174 (-0.0004): does not beat, noise (boot z -0.16) | 0.5166 vs 0.5211 (-0.0045): does not beat, noise (boot z -1.28) | 0.5133 vs 0.5162 (-0.0028): does not beat, noise (boot z -0.65) |
| logreg_lags | direction/brier | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.30) | 0.2497 vs 0.2501 (+0.0004): beats, noise (DM z +0.52) | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +0.77) |
| logreg_lags | direction/ece_pos | 0.0118 vs 0.0087 (-0.0031): does not beat, noise (boot z -0.27) | 0.0135 vs 0.0184 (+0.0049): beats, noise (boot z +0.42) | 0.0114 vs 0.0215 (+0.0102): beats, noise (boot z +0.66) |
| logreg_lags | direction/acc | 0.5237 vs 0.5223 (+0.0014): beats, noise (DM z +0.45) | 0.5245 vs 0.5269 (-0.0024): does not beat, noise (DM z -1.03) | 0.5212 vs 0.5205 (+0.0007): beats, noise (DM z +0.27) |
| logreg_lags | direction/bal_acc | 0.5199 vs 0.5180 (+0.0018): beats, noise (boot z +0.63) | 0.5226 vs 0.5250 (-0.0023): does not beat, noise (boot z -0.99) | 0.5175 vs 0.5167 (+0.0008): beats, noise (boot z +0.34) |
| class_prior | direction/mcc | 0.0461 vs 0.0000 (+0.0461): beats, noise (boot z +1.91) | 0.0539 vs 0.0000 (+0.0539): beats, noise (boot z +1.94) | 0.0436 vs 0.0000 (+0.0436): beats, noise (boot z +1.45) |
| class_prior | direction/auc | 0.5169 vs 0.5000 (+0.0169): beats, noise (boot z +1.12) | 0.5166 vs 0.5000 (+0.0166): beats, noise (boot z +0.96) | 0.5133 vs 0.5000 (+0.0133): beats, noise (boot z +0.70) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0004): beats, noise (DM z +1.20) | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.86) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.56) |
| class_prior | direction/ece_pos | 0.0118 vs 0.0035 (-0.0084): does not beat, noise (boot z -1.19) | 0.0135 vs 0.0002 (-0.0133): does not beat, noise (boot z -1.58) | 0.0114 vs 0.0021 (-0.0092): does not beat, noise (boot z -1.18) |
| class_prior | direction/acc | 0.5237 vs 0.5075 (+0.0162): beats, noise (DM z +1.29) | 0.5245 vs 0.5034 (+0.0211): beats, noise (DM z +1.57) | 0.5212 vs 0.5061 (+0.0151): beats, noise (DM z +1.10) |
| class_prior | direction/bal_acc | 0.5199 vs 0.5000 (+0.0199): beats, noise (boot z +1.94) | 0.5226 vs 0.5000 (+0.0226): beats (boot z +1.98) | 0.5175 vs 0.5000 (+0.0175): beats, noise (boot z +1.48) |
| zero_delta | delta/rmse | 104.86 vs 104.62 (-0.24, -0.23%): does not beat, noise (DM z -0.97) | 125.75 vs 125.50 (-0.25, -0.20%): does not beat, noise (DM z -1.12) | 142.54 vs 142.40 (-0.14, -0.10%): does not beat, noise (DM z -0.47) |
| zero_delta | delta/mae | 72.96 vs 72.82 (-0.14, -0.19%): does not beat, noise (DM z -1.09) | 88.65 vs 88.53 (-0.12, -0.14%): does not beat, noise (DM z -0.87) | 101.73 vs 101.73 (+0.01, +0.01%): beats, noise (DM z +0.03) |
| mean_delta | delta/rmse | 104.86 vs 104.64 (-0.22, -0.21%): does not beat, noise (DM z -0.90) | 125.75 vs 125.54 (-0.21, -0.17%): does not beat, noise (DM z -0.97) | 142.54 vs 142.47 (-0.07, -0.05%): does not beat, noise (DM z -0.25) |
| mean_delta | delta/mae | 72.96 vs 72.83 (-0.13, -0.18%): does not beat, noise (DM z -1.11) | 88.65 vs 88.54 (-0.11, -0.12%): does not beat, noise (DM z -0.83) | 101.73 vs 101.75 (+0.02, +0.02%): beats, noise (DM z +0.10) |
| const_var | variance/crps | 55.22 vs 60.52 (+5.30, +8.76%): beats (DM z +25.00) | 67.11 vs 73.28 (+6.17, +8.42%): beats (DM z +21.52) | 76.83 vs 83.67 (+6.84, +8.17%): beats (DM z +18.59) |
| const_var | variance/nll | 6.0369 vs 6.2182 (+0.1813): beats (DM z +19.21) | 6.2361 vs 6.4110 (+0.1749): beats (DM z +18.92) | 6.3745 vs 6.5428 (+0.1684): beats (DM z +17.15) |
| const_var | variance/pit_ks | 0.1058 vs 0.1580 (+0.0521): beats (boot z +15.32) | 0.1083 vs 0.1594 (+0.0511): beats (boot z +14.07) | 0.1056 vs 0.1590 (+0.0534): beats (boot z +20.55) |
| const_var | variance/corr_var_err2_spearman | 0.2803 vs 0.0000 (+0.2803): beats (boot z +11.25) | 0.2805 vs 0.0000 (+0.2805): beats (boot z +10.34) | 0.2583 vs 0.0000 (+0.2583): beats (boot z +8.35) |

## Backtest (costs included)

- n_trades: 283
- total_return: 0.0207
- sharpe_net: 3.4944
- sharpe_gross: 3.4944
- sortino: 4.9412
- max_drawdown: 0.0328
- hit_rate: 0.5336
- hit_rate_gross: 0.5336
- profit_factor: 1.1014
- avg_hold_bars: 13.9152
- exposure: 0.2652
- turnover: 574.9476
- fees_paid: 0.0000
- traded_notional: 5749623.1216
- breakeven_cost_bps: 0.7201
- gross_edge_per_trade_bps: 0.7463
- costs_paid: 0.0000
- gross_pnl: 207.0262
- net_pnl: 207.0262

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.6709, indicator 137.4703 (clip 20).
Clipped steps over the run: main 9.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.6709 / 4.0793 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3763.0000 / 4032.0000 / 4245.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.8952 / 1.6620 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3760.0000 / 4001.0000 / 4234.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.6939 / 8.2635 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3821.0000 / 3979.0000 / 4229.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.8206 / 61.0853 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4504.0000 / 4834.0000 / 5035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.4277 / 30.0572 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3748.0000 / 3973.0000 / 4191.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 21.4973 / 87.0513 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3825.0000 / 4050.0000 / 4195.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 29.5001 / 115.5282 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3890.0000 / 4142.0000 / 4351.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 26.5402 / 137.4703 | 6.0000 / 4.0000 | 14.0% / 9.3% | 0.0000 | 3734.0000 / 4000.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.936 (corr skip/tower=0.599), h1=0.923 (corr skip/tower=0.550), h2=0.893 (corr skip/tower=0.554).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-11T06:55:00 .. 2026-05-21T14:25:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.544, long_above 0.5065, short_below 0.4801, median 0.4899. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.07% | +3.49 | +3.28% | 283 |
| buy and hold | -4.80% | -5.42 | +7.36% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.78% .. +4.25%) | -0.28% | -0.60 | | |

The random null enters at the strategy's rate (0.0259 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 85% of its seeds on net return, 78% on net Sharpe and 85% on gross return.
