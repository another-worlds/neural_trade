# Evaluation report - dev split - run `20261127T190409Z-1cb46ac2-e7275446-control__f-4__s0-d698d1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9661 | 10585 | 11185 |
| n_eff of the scored moves (n scored // bars ahead) | 966 | 705 | 559 |
| true up-rate | 0.5153 | 0.5130 | 0.5123 |
| calls up (predicted up-rate) | 0.3595 | 0.6250 | 0.4597 |
| accuracy | 0.4763 | 0.5188 | 0.4981 |
| balanced accuracy | 0.4806 | 0.5155 | 0.4991 |
| precision (up) | 0.4883 | 0.5254 | 0.5113 |
| recall / sensitivity (up) | 0.3407 | 0.6401 | 0.4588 |
| specificity (down) | 0.6205 | 0.3909 | 0.5393 |
| F1 (up) | 0.4014 | 0.5771 | 0.4836 |
| MCC | -0.0404 | 0.0320 | -0.0019 |
| AUC | 0.4630 | 0.5220 | 0.5020 |
| Brier | 0.2502 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0257 | 0.0187 | 0.0125 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0130 | 0.0123 |
| TP / FP / TN / FN | 1696 / 1777 / 2906 / 3282 | 3476 / 3140 / 2015 / 1954 | 2629 / 2513 / 2942 / 3101 |
| Gaussian readout: calls up | 0.8273 | n/a (beta = 0: readout is the constant 0.5) | 0.3593 |
| Gaussian readout: MCC | 0.0068 | n/a (beta = 0: readout is the constant 0.5) | 0.0392 |
| Gaussian readout: AUC | 0.5184 | n/a (beta = 0: readout is the constant 0.5) | 0.5296 |
| Gaussian readout: Brier | 0.2498 | n/a (beta = 0: readout is the constant 0.5) | 0.2499 |
| Gaussian readout: ECE | 0.0102 | n/a (beta = 0: readout is the constant 0.5) | 0.0136 |
| Gaussian readout of the raw heads: calls up | 0.8273 | 0.5773 | 0.3593 |
| Gaussian readout of the raw heads: MCC | 0.0068 | 0.0077 | 0.0392 |
| Gaussian readout of the raw heads: AUC | 0.5184 | 0.5063 | 0.5296 |
| Gaussian readout of the raw heads: Brier | 0.2497 | 0.2505 | 0.2505 |
| Gaussian readout of the raw heads: ECE | 0.0078 | 0.0155 | 0.0317 |


**No usable direction signal on h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 99.85 | 121.41 | 139.61 |
| RMSE ($), raw heads | 99.86 | 121.83 | 140.23 |
| RMSE ($), zero prediction | 99.89 | 121.41 | 139.61 |
| MAE ($), served | 69.08 | 84.32 | 97.55 |
| MAE ($), raw heads | 69.13 | 84.50 | 97.88 |
| MAE ($), zero prediction | 69.09 | 84.32 | 97.56 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0009 | n/a (beta = 0: served delta is 0) | 0.0001 |
| skill vs zero, raw heads | 0.0006 | -0.0070 | -0.0088 |
| EV, served | 0.0004 | n/a (beta = 0: served delta is 0) | 0.0003 |
| EV, raw heads | -0.0002 | -0.0075 | -0.0039 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0213 | -0.0256 | 0.0264 |
| corr, Spearman, raw heads | 0.0188 | 0.0034 | 0.0409 |
| mean predicted ($), served | 0.99 | 0.00 | -0.38 |
| mean predicted ($), raw heads | 3.43 | 1.01 | -5.70 |
| mean realised ($) | 2.81 | 4.21 | 5.58 |
| share predicted up, raw heads | 0.8455 | 0.5876 | 0.3752 |
| share realised up | 0.5072 | 0.5078 | 0.5115 |
| shrink beta (served = beta x raw, fit on cal) | 0.2895 | 0.0000 | 0.0660 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.51 | 62.46 | 72.05 |
| CRPSS vs constant variance | 0.0245 | 0.0259 | 0.0253 |
| NLL | 5.9696 | 6.1623 | 6.3013 |
| PIT KS | 0.0683 | 0.0694 | 0.0734 |
| var / err^2 Spearman | 0.2703 | 0.2899 | 0.2963 |
| coverage of the 90% interval | 0.9114 | 0.9110 | 0.9136 |
| width of the 90% interval ($) | 313.32 | 389.87 | 453.59 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0429 | [-0.0705, -0.0125] | INVERTED |
| h1 | 0.0205 | [-0.0124, 0.0538] | NOISE |
| h2 | 0.0075 | [-0.0216, 0.0360] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.290 / h1 0.000 / h2 0.066) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5427 | n/a (beta = 0: served delta is 0) | 0.5939 |
| abs(d h1) <= abs(d h2) | 0.7342 | n/a (beta = 0: served delta is 0) | 0.5769 |
| full chain h0 <= h1 <= h2 | 0.3359 | n/a (beta = 0: served delta is 0) | 0.3065 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4469 | 0.6402 | 0.5959 | 0.1757 |
| expected if the two signs were independent | 0.4027 | 0.5221 | 0.5104 | 0.1093 |

- P(up) unanimity (all three horizons call the same side): 0.3439

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0404 vs 0.0700 (-0.1104): does not beat, significantly worse (boot z -4.01) | 0.0320 vs 0.0515 (-0.0195): does not beat, noise (boot z -1.00) | -0.0019 vs 0.0546 (-0.0564): does not beat, significantly worse (boot z -2.29) |
| logreg_lags | direction/auc | 0.4630 vs 0.5389 (-0.0759): does not beat, significantly worse (boot z -4.46) | 0.5220 vs 0.5280 (-0.0060): does not beat, noise (boot z -0.53) | 0.5020 vs 0.5276 (-0.0256): does not beat, noise (boot z -1.74) |
| logreg_lags | direction/brier | 0.2502 vs 0.2489 (-0.0014): does not beat, noise (DM z -1.63) | 0.2500 vs 0.2497 (-0.0003): does not beat, noise (DM z -0.26) | 0.2500 vs 0.2497 (-0.0003): does not beat, noise (DM z -0.30) |
| logreg_lags | direction/ece_pos | 0.0257 vs 0.0138 (-0.0118): does not beat, noise (boot z -1.02) | 0.0187 vs 0.0075 (-0.0112): does not beat, noise (boot z -1.14) | 0.0125 vs 0.0078 (-0.0048): does not beat, noise (boot z -0.61) |
| logreg_lags | direction/acc | 0.4763 vs 0.5375 (-0.0612): does not beat, significantly worse (DM z -4.24) | 0.5188 vs 0.5282 (-0.0094): does not beat, noise (DM z -1.01) | 0.4981 vs 0.5294 (-0.0313): does not beat, significantly worse (DM z -2.45) |
| logreg_lags | direction/bal_acc | 0.4806 vs 0.5342 (-0.0535): does not beat, significantly worse (boot z -4.02) | 0.5155 vs 0.5249 (-0.0094): does not beat, noise (boot z -1.00) | 0.4991 vs 0.5266 (-0.0275): does not beat, significantly worse (boot z -2.30) |
| class_prior | direction/mcc | -0.0404 vs 0.0000 (-0.0404): does not beat, significantly worse (boot z -2.19) | 0.0320 vs 0.0000 (+0.0320): beats, noise (boot z +1.40) | -0.0019 vs 0.0000 (-0.0019): does not beat, noise (boot z -0.10) |
| class_prior | direction/auc | 0.4630 vs 0.5000 (-0.0370): does not beat, significantly worse (boot z -2.94) | 0.5220 vs 0.5000 (+0.0220): beats, noise (boot z +1.48) | 0.5020 vs 0.5000 (+0.0020): beats, noise (boot z +0.16) |
| class_prior | direction/brier | 0.2502 vs 0.2498 (-0.0004): does not beat, noise (DM z -1.68) | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.53) | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.41) |
| class_prior | direction/ece_pos | 0.0257 vs 0.0072 (-0.0184): does not beat, noise (boot z -1.91) | 0.0187 vs 0.0033 (-0.0154): does not beat, noise (boot z -1.45) | 0.0125 vs 0.0033 (-0.0092): does not beat, noise (boot z -1.14) |
| class_prior | direction/acc | 0.4763 vs 0.5153 (-0.0389): does not beat, significantly worse (DM z -2.05) | 0.5188 vs 0.5130 (+0.0058): beats, noise (DM z +0.36) | 0.4981 vs 0.5123 (-0.0142): does not beat, noise (DM z -0.68) |
| class_prior | direction/bal_acc | 0.4806 vs 0.5000 (-0.0194): does not beat, significantly worse (boot z -2.19) | 0.5155 vs 0.5000 (+0.0155): beats, noise (boot z +1.40) | 0.4991 vs 0.5000 (-0.0009): does not beat, noise (boot z -0.10) |
| zero_delta | delta/rmse | 99.85 vs 99.89 (+0.04, +0.04%): beats, noise (DM z +0.84) | 121.41 vs 121.41 (+0.00, +0.00%): does not beat | 139.61 vs 139.61 (+0.00, +0.00%): beats, noise (DM z +0.16) |
| zero_delta | delta/mae | 69.08 vs 69.09 (+0.02, +0.02%): beats, noise (DM z +0.50) | 84.32 vs 84.32 (+0.00, +0.00%): does not beat | 97.55 vs 97.56 (+0.02, +0.02%): beats, noise (DM z +0.79) |
| mean_delta | delta/rmse | 99.85 vs 99.88 (+0.03, +0.03%): beats, noise (DM z +0.68) | 121.41 vs 121.39 (-0.02, -0.02%): does not beat, noise (DM z -1.12) | 139.61 vs 139.58 (-0.03, -0.02%): does not beat, noise (DM z -0.51) |
| mean_delta | delta/mae | 69.08 vs 69.09 (+0.01, +0.01%): beats, noise (DM z +0.40) | 84.32 vs 84.31 (-0.01, -0.01%): does not beat, noise (DM z -0.47) | 97.55 vs 97.55 (+0.00, +0.00%): beats, noise (DM z +0.02) |
| const_var | variance/crps | 51.51 vs 52.80 (+1.29, +2.45%): beats (DM z +9.77) | 62.46 vs 64.13 (+1.66, +2.59%): beats (DM z +9.67) | 72.05 vs 73.92 (+1.87, +2.53%): beats (DM z +8.07) |
| const_var | variance/nll | 5.9696 vs 6.0313 (+0.0617): beats (DM z +3.52) | 6.1623 vs 6.2260 (+0.0638): beats (DM z +3.50) | 6.3013 vs 6.3652 (+0.0639): beats (DM z +2.82) |
| const_var | variance/pit_ks | 0.0683 vs 0.0900 (+0.0217): beats (boot z +6.74) | 0.0694 vs 0.0892 (+0.0199): beats (boot z +4.74) | 0.0734 vs 0.0876 (+0.0143): beats (boot z +3.03) |
| const_var | variance/corr_var_err2_spearman | 0.2703 vs 0.0000 (+0.2703): beats (boot z +10.88) | 0.2899 vs 0.0000 (+0.2899): beats (boot z +11.06) | 0.2963 vs 0.0000 (+0.2963): beats (boot z +10.72) |

## Backtest (costs included)

- n_trades: 669
- total_return: -0.0726
- sharpe_net: -10.0277
- sharpe_gross: -10.0277
- sortino: -13.4280
- max_drawdown: 0.0957
- hit_rate: 0.4903
- hit_rate_gross: 0.4903
- profit_factor: 0.8197
- avg_hold_bars: 7.7459
- exposure: 0.3489
- turnover: 1251.9393
- fees_paid: 0.0000
- traded_notional: 12519573.9356
- breakeven_cost_bps: -1.1599
- gross_edge_per_trade_bps: -1.1125
- costs_paid: 0.0000
- gross_pnl: -726.0512
- net_pnl: -726.0512

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 406.8910, indicator 963.8947 (clip 20).
Clipped steps over the run: main 28.0000, indicator 32.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 42.4111 / 14.8982 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3036.0000 / 3357.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.2443 / 16.6550 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3004.0000 / 3407.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 54.0700 / 99.5841 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3065.0000 / 3395.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.2214 / 7.8069 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3570.0000 / 4067.0000 / 4315.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 85.3671 / 288.0043 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3059.0000 / 3392.0000 / 3620.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.8866 / 33.2756 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2984.0000 / 3353.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 17.9361 / 57.7443 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3141.0000 / 3535.0000 / 3747.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 119.6221 / 424.8691 | 3.0000 / 7.0000 | 7.0% / 16.3% | 0.0000 | 3042.0000 / 3356.0000 / 3590.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 29.9338 / 164.7520 | 6.0000 / 6.0000 | 14.0% / 14.0% | 0.0000 | 3026.0000 / 3308.0000 / 3559.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 406.8910 / 963.8947 | 16.0000 / 13.0000 | 37.2% / 30.2% | 0.0000 | 2997.0000 / 3336.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.144 (corr skip/tower=-0.942), h1=0.842 (corr skip/tower=-0.066), h2=0.530 (corr skip/tower=-0.704).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-01T20:30:00 .. 2026-07-12T04:00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7913, long_above 0.5023, short_below 0.4962, median 0.4995. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -7.26% | -10.03 | +9.57% | 669 |
| buy and hold | +7.06% | +6.46 | +4.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.27% .. +5.99%) | -0.16% | -0.24 | | |

The random null enters at the strategy's rate (0.0692 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 0% of its seeds on net return, 1% on net Sharpe and 0% on gross return.
