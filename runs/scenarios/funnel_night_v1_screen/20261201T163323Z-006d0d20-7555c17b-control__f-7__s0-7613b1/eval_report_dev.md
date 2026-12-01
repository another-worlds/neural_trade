# Evaluation report - dev split - run `20261201T163323Z-006d0d20-7555c17b-control__f-7__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9950 | 10794 | 11303 |
| n_eff of the scored moves (n scored // bars ahead) | 995 | 719 | 565 |
| true up-rate | 0.5172 | 0.5207 | 0.5198 |
| calls up (predicted up-rate) | 0.3228 | 0.3161 | 0.2530 |
| accuracy | 0.5003 | 0.5238 | 0.4947 |
| balanced accuracy | 0.5064 | 0.5315 | 0.5045 |
| precision (up) | 0.5271 | 0.5703 | 0.5287 |
| recall / sensitivity (up) | 0.3290 | 0.3463 | 0.2574 |
| specificity (down) | 0.6838 | 0.7167 | 0.7517 |
| F1 (up) | 0.4051 | 0.4309 | 0.3462 |
| MCC | 0.0137 | 0.0676 | 0.0104 |
| AUC | 0.5064 | 0.5343 | 0.5011 |
| Brier | 0.2500 | 0.2499 | 0.2502 |
| ECE (positive class) | 0.0172 | 0.0322 | 0.0240 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0172 | 0.0207 | 0.0198 |
| TP / FP / TN / FN | 1693 / 1519 / 3285 / 3453 | 1946 / 1466 / 3708 / 3674 | 1512 / 1348 / 4080 / 4363 |
| Gaussian readout: calls up | 0.4378 | 0.4898 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0094 | 0.0109 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5041 | 0.5007 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | 0.2500 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0179 | 0.0208 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4378 | 0.4898 | 0.2607 |
| Gaussian readout of the raw heads: MCC | 0.0094 | 0.0109 | 0.0057 |
| Gaussian readout of the raw heads: AUC | 0.5041 | 0.5007 | 0.5023 |
| Gaussian readout of the raw heads: Brier | 0.2505 | 0.2518 | 0.2536 |
| Gaussian readout of the raw heads: ECE | 0.0208 | 0.0268 | 0.0492 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 124.96 | 153.36 | 177.09 |
| RMSE ($), raw heads | 125.24 | 154.41 | 179.38 |
| RMSE ($), zero prediction | 124.94 | 153.35 | 177.09 |
| MAE ($), served | 85.95 | 105.72 | 122.06 |
| MAE ($), raw heads | 86.17 | 106.63 | 124.14 |
| MAE ($), zero prediction | 85.93 | 105.70 | 122.06 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0004 | -0.0002 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0049 | -0.0139 | -0.0260 |
| EV, served | -0.0004 | -0.0001 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0045 | -0.0131 | -0.0196 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0082 | -0.0162 | -0.0037 |
| corr, Spearman, raw heads | 0.0033 | 0.0082 | -0.0007 |
| mean predicted ($), served | -0.21 | -0.08 | 0.00 |
| mean predicted ($), raw heads | -1.01 | -2.00 | -9.88 |
| mean realised ($) | 2.68 | 3.99 | 5.24 |
| share predicted up, raw heads | 0.4332 | 0.4837 | 0.2534 |
| share realised up | 0.5113 | 0.5193 | 0.5196 |
| shrink beta (served = beta x raw, fit on cal) | 0.2094 | 0.0388 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 64.70 | 79.08 | 91.54 |
| CRPSS vs constant variance | 0.1326 | 0.1346 | 0.1311 |
| NLL | 6.1946 | 6.3914 | 6.5435 |
| PIT KS | 0.0843 | 0.0723 | 0.0768 |
| var / err^2 Spearman | 0.2553 | 0.2666 | 0.2609 |
| coverage of the 90% interval | 0.9049 | 0.9053 | 0.9040 |
| width of the 90% interval ($) | 392.45 | 486.22 | 562.36 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0030 | [-0.0331, 0.0287] | NOISE |
| h1 | 0.0047 | [-0.0272, 0.0396] | NOISE |
| h2 | -0.0045 | [-0.0387, 0.0296] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.209 / h1 0.039 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7254 | 0.2363 | 0.5972 |
| abs(d h1) <= abs(d h2) | 0.7176 | n/a (beta = 0: served delta is 0) | 0.5736 |
| full chain h0 <= h1 <= h2 | 0.4694 | n/a (beta = 0: served delta is 0) | 0.3075 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5841 | 0.5241 | 0.6932 | 0.2483 |
| expected if the two signs were independent | 0.5270 | 0.5060 | 0.6238 | 0.2016 |

- P(up) unanimity (all three horizons call the same side): 0.4963

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0137 vs 0.0527 (-0.0390): does not beat, noise (boot z -1.93) | 0.0676 vs 0.0799 (-0.0123): does not beat, noise (boot z -0.74) | 0.0104 vs 0.0776 (-0.0673): does not beat, significantly worse (boot z -2.92) |
| logreg_lags | direction/auc | 0.5064 vs 0.5297 (-0.0233): does not beat, noise (boot z -1.63) | 0.5343 vs 0.5412 (-0.0069): does not beat, noise (boot z -0.69) | 0.5011 vs 0.5441 (-0.0430): does not beat, significantly worse (boot z -2.72) |
| logreg_lags | direction/brier | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.50) | 0.2499 vs 0.2496 (-0.0003): does not beat, noise (DM z -0.62) | 0.2502 vs 0.2495 (-0.0007): does not beat, noise (DM z -1.49) |
| logreg_lags | direction/ece_pos | 0.0172 vs 0.0246 (+0.0074): beats (boot z +2.13) | 0.0322 vs 0.0294 (-0.0027): does not beat, noise (boot z -0.43) | 0.0240 vs 0.0312 (+0.0071): beats, noise (boot z +1.40) |
| logreg_lags | direction/acc | 0.5003 vs 0.5148 (-0.0145): does not beat, noise (DM z -1.36) | 0.5238 vs 0.5245 (-0.0006): does not beat, noise (DM z -0.08) | 0.4947 vs 0.5198 (-0.0250): does not beat, significantly worse (DM z -2.43) |
| logreg_lags | direction/bal_acc | 0.5064 vs 0.5231 (-0.0167): does not beat, noise (boot z -1.82) | 0.5315 vs 0.5347 (-0.0033): does not beat, noise (boot z -0.44) | 0.5045 vs 0.5314 (-0.0269): does not beat, significantly worse (boot z -2.77) |
| class_prior | direction/mcc | 0.0137 vs 0.0000 (+0.0137): beats, noise (boot z +0.71) | 0.0676 vs 0.0000 (+0.0676): beats (boot z +3.25) | 0.0104 vs 0.0000 (+0.0104): beats, noise (boot z +0.51) |
| class_prior | direction/auc | 0.5064 vs 0.5000 (+0.0064): beats, noise (boot z +0.49) | 0.5343 vs 0.5000 (+0.0343): beats (boot z +2.54) | 0.5011 vs 0.5000 (+0.0011): beats, noise (boot z +0.08) |
| class_prior | direction/brier | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +1.54) | 0.2499 vs 0.2503 (+0.0003): beats, noise (DM z +0.50) | 0.2502 vs 0.2503 (+0.0001): beats, noise (DM z +0.68) |
| class_prior | direction/ece_pos | 0.0172 vs 0.0225 (+0.0052): beats, noise (boot z +1.00) | 0.0322 vs 0.0268 (-0.0053): does not beat, noise (boot z -1.43) | 0.0240 vs 0.0260 (+0.0020): beats, noise (boot z +0.64) |
| class_prior | direction/acc | 0.5003 vs 0.4828 (+0.0175): beats, noise (DM z +1.44) | 0.5238 vs 0.4793 (+0.0445): beats (DM z +3.46) | 0.4947 vs 0.4802 (+0.0145): beats, noise (DM z +1.26) |
| class_prior | direction/bal_acc | 0.5064 vs 0.5000 (+0.0064): beats, noise (boot z +0.71) | 0.5315 vs 0.5000 (+0.0315): beats (boot z +3.24) | 0.5045 vs 0.5000 (+0.0045): beats, noise (boot z +0.51) |
| zero_delta | delta/rmse | 124.96 vs 124.94 (-0.03, -0.02%): does not beat, noise (DM z -0.67) | 153.36 vs 153.35 (-0.01, -0.01%): does not beat, noise (DM z -0.81) | 177.09 vs 177.09 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 85.95 vs 85.93 (-0.02, -0.03%): does not beat, noise (DM z -0.81) | 105.72 vs 105.70 (-0.01, -0.01%): does not beat, noise (DM z -1.33) | 122.06 vs 122.06 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 124.96 vs 125.18 (+0.21, +0.17%): beats, noise (DM z +1.63) | 153.36 vs 153.79 (+0.43, +0.28%): beats, noise (DM z +1.80) | 177.09 vs 177.76 (+0.67, +0.38%): beats, noise (DM z +1.84) |
| mean_delta | delta/mae | 85.95 vs 86.21 (+0.26, +0.30%): beats (DM z +2.35) | 105.72 vs 106.28 (+0.56, +0.53%): beats (DM z +2.88) | 122.06 vs 122.89 (+0.84, +0.68%): beats (DM z +2.84) |
| const_var | variance/crps | 64.70 vs 74.59 (+9.89, +13.26%): beats (DM z +25.71) | 79.08 vs 91.38 (+12.30, +13.46%): beats (DM z +20.25) | 91.54 vs 105.35 (+13.81, +13.11%): beats (DM z +17.34) |
| const_var | variance/nll | 6.1946 vs 6.4531 (+0.2585): beats (DM z +13.98) | 6.3914 vs 6.6533 (+0.2619): beats (DM z +9.77) | 6.5435 vs 6.7937 (+0.2502): beats (DM z +7.65) |
| const_var | variance/pit_ks | 0.0843 vs 0.1888 (+0.1046): beats (boot z +19.27) | 0.0723 vs 0.1882 (+0.1159): beats (boot z +14.24) | 0.0768 vs 0.1886 (+0.1119): beats (boot z +13.66) |
| const_var | variance/corr_var_err2_spearman | 0.2553 vs 0.0000 (+0.2553): beats (boot z +10.62) | 0.2666 vs 0.0000 (+0.2666): beats (boot z +9.88) | 0.2609 vs 0.0000 (+0.2609): beats (boot z +9.28) |

## Backtest (costs included)

- n_trades: 584
- total_return: 0.0029
- sharpe_net: 0.5117
- sharpe_gross: 0.5117
- sortino: 0.7021
- max_drawdown: 0.0528
- hit_rate: 0.5428
- hit_rate_gross: 0.5428
- profit_factor: 1.0073
- avg_hold_bars: 8.5342
- exposure: 0.3357
- turnover: 1175.6586
- fees_paid: 0.0000
- traded_notional: 11756909.8544
- breakeven_cost_bps: 0.0501
- gross_edge_per_trade_bps: 0.0682
- costs_paid: 0.0000
- gross_pnl: 29.4507
- net_pnl: 29.4507

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 173.9152, indicator 492.0467 (clip 20).
Clipped steps over the run: main 12.0000, indicator 31.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 111.5928 / 115.5493 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3978.0000 / 4192.0000 / 4309.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 26.5391 / 73.0623 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3943.0000 / 4166.0000 / 4276.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.1971 / 11.7586 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3971.0000 / 4181.0000 / 4290.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.3425 / 9.5901 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4805.0000 / 4994.0000 / 5165.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.2934 / 106.5911 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3967.0000 / 4197.0000 / 4299.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 12.9733 / 29.9262 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4017.0000 / 4209.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 26.5801 / 31.2545 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 4179.0000 / 4356.0000 / 4462.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 20.9298 / 66.5368 | 2.0000 / 7.0000 | 4.7% / 16.3% | 0.0000 | 3953.0000 / 4154.0000 / 4285.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 21.3402 / 54.9855 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3978.0000 / 4169.0000 / 4314.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 173.9152 / 492.0467 | 4.0000 / 8.0000 | 9.3% / 18.6% | 0.0000 | 3963.0000 / 4165.0000 / 4297.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.863 (corr skip/tower=-0.909), h1=0.649 (corr skip/tower=-0.003), h2=0.337 (corr skip/tower=-0.713).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3157, long_above 0.5154, short_below 0.4694, median 0.4921. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.29% | +0.51 | +5.28% | 584 |
| buy and hold | +5.54% | +4.90 | +5.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.19% .. +5.83%) | +0.11% | +0.18 | | |

The random null enters at the strategy's rate (0.0592 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 50% of its seeds on net return, 49% on net Sharpe and 50% on gross return.
