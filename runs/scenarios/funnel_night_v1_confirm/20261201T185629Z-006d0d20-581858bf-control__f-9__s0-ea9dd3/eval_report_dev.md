# Evaluation report - dev split - run `20261201T185629Z-006d0d20-581858bf-control__f-9__s0-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10777 | 11541 | 11943 |
| n_eff of the scored moves (n scored // bars ahead) | 1077 | 769 | 597 |
| true up-rate | 0.4981 | 0.5011 | 0.5020 |
| calls up (predicted up-rate) | 0.7505 | 0.7393 | 0.7202 |
| accuracy | 0.4932 | 0.5199 | 0.5105 |
| balanced accuracy | 0.4941 | 0.5194 | 0.5096 |
| precision (up) | 0.4942 | 0.5142 | 0.5087 |
| recall / sensitivity (up) | 0.7446 | 0.7586 | 0.7298 |
| specificity (down) | 0.2437 | 0.2801 | 0.2895 |
| F1 (up) | 0.5941 | 0.6129 | 0.5995 |
| MCC | -0.0136 | 0.0441 | 0.0215 |
| AUC | 0.4978 | 0.5271 | 0.5154 |
| Brier | 0.2500 | 0.2497 | 0.2499 |
| ECE (positive class) | 0.0070 | 0.0095 | 0.0081 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0019 | 0.0011 | 0.0020 |
| TP / FP / TN / FN | 3997 / 4091 / 1318 / 1371 | 4387 / 4145 / 1613 / 1396 | 4375 / 4226 / 1722 / 1620 |
| Gaussian readout: calls up | 0.8221 | 0.8116 | 0.8376 |
| Gaussian readout: MCC | -0.0074 | 0.0037 | -0.0003 |
| Gaussian readout: AUC | 0.5099 | 0.5135 | 0.5227 |
| Gaussian readout: Brier | 0.2501 | 0.2502 | 0.2499 |
| Gaussian readout: ECE | 0.0140 | 0.0219 | 0.0182 |


**No usable direction signal on h0**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.60 | 177.69 | 204.11 |
| RMSE ($), raw heads | 146.65 | 179.49 | 207.73 |
| RMSE ($), zero prediction | 145.45 | 177.09 | 203.56 |
| MAE ($), served | 98.34 | 120.09 | 137.95 |
| MAE ($), raw heads | 99.08 | 121.35 | 140.38 |
| MAE ($), zero prediction | 98.27 | 119.90 | 137.99 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0021 | -0.0068 | -0.0054 |
| skill vs zero, raw heads | -0.0166 | -0.0273 | -0.0414 |
| EV, served | -0.0016 | -0.0045 | -0.0036 |
| EV, raw heads | -0.0119 | -0.0177 | -0.0258 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0289 | -0.0193 | -0.0320 |
| corr, Spearman, raw heads | -0.0046 | 0.0106 | 0.0133 |
| mean predicted ($), served | 2.12 | 6.70 | 6.29 |
| mean predicted ($), raw heads | 8.61 | 15.35 | 22.82 |
| mean realised ($) | -1.38 | -2.11 | -2.81 |
| share predicted up, raw heads | 0.8234 | 0.8109 | 0.8359 |
| share realised up | 0.5010 | 0.5003 | 0.5092 |
| shrink beta (served = beta x raw, fit on cal) | 0.2464 | 0.4362 | 0.2757 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 73.56 | 90.56 | 103.99 |
| CRPSS vs constant variance | 0.0278 | 0.0164 | 0.0204 |
| NLL | 6.3346 | 6.5618 | 6.7076 |
| PIT KS | 0.0678 | 0.0914 | 0.0806 |
| var / err^2 Spearman | 0.3101 | 0.3034 | 0.2931 |
| coverage of the 90% interval | 0.9094 | 0.9076 | 0.9048 |
| width of the 90% interval ($) | 459.73 | 565.93 | 652.99 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0160 | [-0.0155, 0.0480] | NOISE |
| h1 | 0.0139 | [-0.0242, 0.0495] | NOISE |
| h2 | 0.0192 | [-0.0172, 0.0528] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.246 / h1 0.436 / h2 0.276) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7938 | 0.9088 | 0.5938 |
| abs(d h1) <= abs(d h2) | 0.8083 | 0.4322 | 0.5682 |
| full chain h0 <= h1 <= h2 | 0.6266 | 0.3534 | 0.3015 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7488 | 0.8200 | 0.7492 | 0.5328 |
| expected if the two signs were independent | 0.6593 | 0.6533 | 0.6493 | 0.3998 |

- P(up) unanimity (all three horizons call the same side): 0.5886

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0136 vs 0.0500 (-0.0636): does not beat, significantly worse (boot z -2.54) | 0.0441 vs 0.0579 (-0.0138): does not beat, noise (boot z -0.82) | 0.0215 vs 0.0419 (-0.0204): does not beat, noise (boot z -0.79) |
| logreg_lags | direction/auc | 0.4978 vs 0.5361 (-0.0383): does not beat, significantly worse (boot z -2.20) | 0.5271 vs 0.5365 (-0.0094): does not beat, noise (boot z -1.13) | 0.5154 vs 0.5335 (-0.0181): does not beat, noise (boot z -1.10) |
| logreg_lags | direction/brier | 0.2500 vs 0.2491 (-0.0009): does not beat, noise (DM z -1.12) | 0.2497 vs 0.2492 (-0.0005): does not beat, noise (DM z -0.65) | 0.2499 vs 0.2493 (-0.0006): does not beat, noise (DM z -0.49) |
| logreg_lags | direction/ece_pos | 0.0070 vs 0.0101 (+0.0031): beats, noise (boot z +0.47) | 0.0095 vs 0.0122 (+0.0027): beats, noise (boot z +0.33) | 0.0081 vs 0.0123 (+0.0042): beats, noise (boot z +0.36) |
| logreg_lags | direction/acc | 0.4932 vs 0.5234 (-0.0302): does not beat, significantly worse (DM z -2.44) | 0.5199 vs 0.5270 (-0.0071): does not beat, noise (DM z -0.98) | 0.5105 vs 0.5201 (-0.0096): does not beat, noise (DM z -0.78) |
| logreg_lags | direction/bal_acc | 0.4941 vs 0.5240 (-0.0298): does not beat, significantly worse (boot z -2.60) | 0.5194 vs 0.5266 (-0.0072): does not beat, noise (boot z -0.94) | 0.5096 vs 0.5194 (-0.0098): does not beat, noise (boot z -0.82) |
| class_prior | direction/mcc | -0.0136 vs 0.0000 (-0.0136): does not beat, noise (boot z -0.76) | 0.0441 vs 0.0000 (+0.0441): beats (boot z +2.01) | 0.0215 vs 0.0000 (+0.0215): beats, noise (boot z +1.14) |
| class_prior | direction/auc | 0.4978 vs 0.5000 (-0.0022): does not beat, noise (boot z -0.18) | 0.5271 vs 0.5000 (+0.0271): beats, noise (boot z +1.86) | 0.5154 vs 0.5000 (+0.0154): beats, noise (boot z +1.18) |
| class_prior | direction/brier | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.52) | 0.2497 vs 0.2502 (+0.0005): beats, noise (DM z +1.46) | 0.2499 vs 0.2502 (+0.0002): beats, noise (DM z +0.56) |
| class_prior | direction/ece_pos | 0.0070 vs 0.0107 (+0.0037): beats, noise (boot z +0.53) | 0.0095 vs 0.0127 (+0.0032): beats, noise (boot z +0.30) | 0.0081 vs 0.0126 (+0.0045): beats, noise (boot z +0.36) |
| class_prior | direction/acc | 0.4932 vs 0.4981 (-0.0049): does not beat, noise (DM z -0.50) | 0.5199 vs 0.5011 (+0.0188): beats, noise (DM z +1.55) | 0.5105 vs 0.5020 (+0.0085): beats, noise (DM z +0.70) |
| class_prior | direction/bal_acc | 0.4941 vs 0.5000 (-0.0059): does not beat, noise (boot z -0.76) | 0.5194 vs 0.5000 (+0.0194): beats (boot z +2.02) | 0.5096 vs 0.5000 (+0.0096): beats, noise (boot z +1.14) |
| zero_delta | delta/rmse | 145.60 vs 145.45 (-0.15, -0.11%): does not beat, noise (DM z -1.74) | 177.69 vs 177.09 (-0.60, -0.34%): does not beat, noise (DM z -1.92) | 204.11 vs 203.56 (-0.55, -0.27%): does not beat, noise (DM z -1.73) |
| zero_delta | delta/mae | 98.34 vs 98.27 (-0.07, -0.07%): does not beat, noise (DM z -1.02) | 120.09 vs 119.90 (-0.18, -0.15%): does not beat, noise (DM z -0.74) | 137.95 vs 137.99 (+0.04, +0.03%): beats, noise (DM z +0.17) |
| mean_delta | delta/rmse | 145.60 vs 145.46 (-0.14, -0.10%): does not beat, noise (DM z -1.80) | 177.69 vs 177.11 (-0.58, -0.33%): does not beat, noise (DM z -1.96) | 204.11 vs 203.59 (-0.52, -0.26%): does not beat, noise (DM z -1.83) |
| mean_delta | delta/mae | 98.34 vs 98.27 (-0.06, -0.07%): does not beat, noise (DM z -1.16) | 120.09 vs 119.91 (-0.18, -0.15%): does not beat, noise (DM z -0.79) | 137.95 vs 137.97 (+0.02, +0.02%): beats, noise (DM z +0.10) |
| const_var | variance/crps | 73.56 vs 75.66 (+2.10, +2.78%): beats (DM z +6.99) | 90.56 vs 92.07 (+1.51, +1.64%): beats (DM z +3.22) | 103.99 vs 106.16 (+2.17, +2.04%): beats (DM z +3.57) |
| const_var | variance/nll | 6.3346 vs 6.4033 (+0.0688): beats (DM z +2.24) | 6.5618 vs 6.6017 (+0.0399): beats, noise (DM z +1.13) | 6.7076 vs 6.7425 (+0.0348): beats, noise (DM z +0.82) |
| const_var | variance/pit_ks | 0.0678 vs 0.0921 (+0.0243): beats (boot z +4.06) | 0.0914 vs 0.0974 (+0.0060): beats, noise (boot z +0.78) | 0.0806 vs 0.0982 (+0.0176): beats (boot z +2.33) |
| const_var | variance/corr_var_err2_spearman | 0.3101 vs 0.0000 (+0.3101): beats (boot z +12.19) | 0.3034 vs 0.0000 (+0.3034): beats (boot z +11.60) | 0.2931 vs 0.0000 (+0.2931): beats (boot z +10.85) |

## Backtest (costs included)

- n_trades: 349
- total_return: -0.0061
- sharpe_net: -0.5083
- sharpe_gross: -0.5083
- sortino: -0.6864
- max_drawdown: 0.0737
- hit_rate: 0.5301
- hit_rate_gross: 0.5301
- profit_factor: 0.9822
- avg_hold_bars: 10.8797
- exposure: 0.2557
- turnover: 688.7036
- fees_paid: 0.0000
- traded_notional: 6886929.8603
- breakeven_cost_bps: -0.1772
- gross_edge_per_trade_bps: -0.1407
- costs_paid: 0.0000
- gross_pnl: -61.0017
- net_pnl: -61.0017

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 177.1019, indicator 513.7238 (clip 20).
Clipped steps over the run: main 27.0000, indicator 36.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 41.6685 / 7.5354 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3113.0000 / 3419.0000 / 3605.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.9433 / 8.1910 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3130.0000 / 3413.0000 / 3629.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.6812 / 20.3734 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3072.0000 / 3374.0000 / 3564.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.4124 / 12.5571 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3751.0000 / 4079.0000 / 4273.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.4858 / 22.6097 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3098.0000 / 3449.0000 / 3600.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.3632 / 12.3681 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3057.0000 / 3440.0000 / 3650.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 110.5444 / 224.9821 | 4.0000 / 6.0000 | 9.3% / 14.0% | 0.0000 | 3200.0000 / 3586.0000 / 3800.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 33.4747 / 151.0936 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3104.0000 / 3391.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 22.0274 / 208.5572 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 3109.0000 / 3416.0000 / 3616.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 49.9675 / 420.6088 | 4.0000 / 8.0000 | 9.3% / 18.6% | 0.0000 | 3151.0000 / 3455.0000 / 3698.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 177.1019 / 513.7238 | 15.0000 / 9.0000 | 34.9% / 20.9% | 0.0000 | 3147.0000 / 3443.0000 / 3627.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.823 (corr skip/tower=-0.891), h1=0.445 (corr skip/tower=0.186), h2=0.399 (corr skip/tower=-0.695).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-17T18:47:00 .. 2026-02-28T02:17:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.332, long_above 0.5125, short_below 0.4909, median 0.5037. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.61% | -0.51 | +7.37% | 349 |
| buy and hold | -2.97% | -1.73 | +8.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.05% .. +5.93%) | -0.79% | -1.04 | | |

The random null enters at the strategy's rate (0.0316 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 54% of its seeds on net return, 55% on net Sharpe and 54% on gross return.
