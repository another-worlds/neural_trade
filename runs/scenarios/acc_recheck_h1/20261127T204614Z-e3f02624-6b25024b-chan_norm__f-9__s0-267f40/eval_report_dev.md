# Evaluation report - dev split - run `20261127T204614Z-e3f02624-6b25024b-chan_norm__f-9__s0-267f40`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12127 | 12601 | 12779 |
| n_eff of the scored moves (n scored // bars ahead) | 1212 | 840 | 638 |
| true up-rate | 0.4758 | 0.4699 | 0.4732 |
| calls up (predicted up-rate) | 0.5196 | 0.5903 | 0.4633 |
| accuracy | 0.5190 | 0.5101 | 0.5038 |
| balanced accuracy | 0.5200 | 0.5156 | 0.5018 |
| precision (up) | 0.4950 | 0.4831 | 0.4752 |
| recall / sensitivity (up) | 0.5406 | 0.6068 | 0.4652 |
| specificity (down) | 0.4994 | 0.4244 | 0.5385 |
| F1 (up) | 0.5168 | 0.5379 | 0.4701 |
| MCC | 0.0400 | 0.0317 | 0.0037 |
| AUC | 0.5186 | 0.5150 | 0.5066 |
| Brier | 0.2502 | 0.2520 | 0.2517 |
| ECE (positive class) | 0.0269 | 0.0422 | 0.0280 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0242 | 0.0301 | 0.0268 |
| TP / FP / TN / FN | 3119 / 3182 / 3175 / 2651 | 3593 / 3845 / 2835 / 2328 | 2813 / 3107 / 3625 / 3234 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.4972 | 0.4482 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | -0.0053 | 0.0080 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.4901 | 0.5002 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2507 | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0291 | 0.0248 |
| Gaussian readout of the raw heads: calls up | 0.5205 | 0.4972 | 0.4482 |
| Gaussian readout of the raw heads: MCC | -0.0073 | -0.0053 | 0.0080 |
| Gaussian readout of the raw heads: AUC | 0.4925 | 0.4901 | 0.5002 |
| Gaussian readout of the raw heads: Brier | 0.2617 | 0.2639 | 0.2627 |
| Gaussian readout of the raw heads: ECE | 0.0768 | 0.0905 | 0.0872 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 285.65 | 348.50 | 398.74 |
| RMSE ($), raw heads | 293.82 | 356.24 | 409.38 |
| RMSE ($), zero prediction | 285.65 | 348.29 | 398.81 |
| MAE ($), served | 194.91 | 238.92 | 271.52 |
| MAE ($), raw heads | 200.88 | 246.26 | 281.23 |
| MAE ($), zero prediction | 194.91 | 238.44 | 271.41 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0012 | 0.0003 |
| skill vs zero, raw heads | -0.0580 | -0.0462 | -0.0537 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0014 | -0.0001 |
| EV, raw heads | -0.0549 | -0.0474 | -0.0574 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0229 | 0.0036 | 0.0101 |
| corr, Spearman, raw heads | -0.0333 | -0.0298 | -0.0170 |
| mean predicted ($), served | 0.00 | -0.58 | -1.07 |
| mean predicted ($), raw heads | 7.51 | -3.07 | -11.81 |
| mean realised ($) | -14.25 | -21.38 | -28.51 |
| share predicted up, raw heads | 0.5068 | 0.4929 | 0.4430 |
| share realised up | 0.4786 | 0.4760 | 0.4775 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.1881 | 0.0906 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 141.88 | 174.69 | 198.54 |
| CRPSS vs constant variance | 0.0432 | 0.0363 | 0.0407 |
| NLL | 6.9084 | 7.1267 | 7.2409 |
| PIT KS | 0.0269 | 0.0334 | 0.0380 |
| var / err^2 Spearman | 0.4438 | 0.4267 | 0.4287 |
| coverage of the 90% interval | 0.8929 | 0.8931 | 0.8856 |
| width of the 90% interval ($) | 847.01 | 1037.61 | 1179.00 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0015 | [-0.0256, 0.0256] | NOISE |
| h1 | 0.0021 | [-0.0298, 0.0292] | NOISE |
| h2 | 0.0193 | [-0.0098, 0.0457] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.188 / h2 0.091) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6983 | n/a (beta = 0: served delta is 0) | 0.5971 |
| abs(d h1) <= abs(d h2) | 0.6952 | 0.2658 | 0.5618 |
| full chain h0 <= h1 <= h2 | 0.4715 | n/a (beta = 0: served delta is 0) | 0.3019 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6587 | 0.5880 | 0.6697 | 0.2891 |
| expected if the two signs were independent | 0.5002 | 0.4989 | 0.5039 | 0.1725 |

- P(up) unanimity (all three horizons call the same side): 0.4080

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0400 vs 0.0109 (+0.0290): beats, noise (boot z +1.38) | 0.0317 vs 0.0253 (+0.0064): beats, noise (boot z +0.21) | 0.0037 vs 0.0397 (-0.0361): does not beat, noise (boot z -1.15) |
| logreg_lags | direction/auc | 0.5186 vs 0.5098 (+0.0088): beats, noise (boot z +0.69) | 0.5150 vs 0.5194 (-0.0044): does not beat, noise (boot z -0.23) | 0.5066 vs 0.5262 (-0.0196): does not beat, noise (boot z -0.96) |
| logreg_lags | direction/brier | 0.2502 vs 0.2507 (+0.0005): beats, noise (DM z +0.83) | 0.2520 vs 0.2505 (-0.0015): does not beat, noise (DM z -1.16) | 0.2517 vs 0.2504 (-0.0013): does not beat, noise (DM z -0.80) |
| logreg_lags | direction/ece_pos | 0.0269 vs 0.0273 (+0.0004): beats, noise (boot z +0.10) | 0.0422 vs 0.0390 (-0.0031): does not beat, noise (boot z -0.77) | 0.0280 vs 0.0401 (+0.0120): beats, noise (boot z +1.16) |
| logreg_lags | direction/acc | 0.5190 vs 0.5080 (+0.0110): beats, noise (DM z +1.00) | 0.5101 vs 0.5115 (-0.0013): does not beat, noise (DM z -0.09) | 0.5038 vs 0.5173 (-0.0135): does not beat, noise (DM z -0.83) |
| logreg_lags | direction/bal_acc | 0.5200 vs 0.5054 (+0.0146): beats, noise (boot z +1.39) | 0.5156 vs 0.5126 (+0.0030): beats, noise (boot z +0.20) | 0.5018 vs 0.5198 (-0.0180): does not beat, noise (boot z -1.15) |
| class_prior | direction/mcc | 0.0400 vs 0.0000 (+0.0400): beats (boot z +2.33) | 0.0317 vs 0.0000 (+0.0317): beats, noise (boot z +1.56) | 0.0037 vs 0.0000 (+0.0037): beats, noise (boot z +0.19) |
| class_prior | direction/auc | 0.5186 vs 0.5000 (+0.0186): beats, noise (boot z +1.68) | 0.5150 vs 0.5000 (+0.0150): beats, noise (boot z +1.15) | 0.5066 vs 0.5000 (+0.0066): beats, noise (boot z +0.55) |
| class_prior | direction/brier | 0.2502 vs 0.2497 (-0.0004): does not beat, noise (DM z -1.08) | 0.2520 vs 0.2498 (-0.0022): does not beat, significantly worse (DM z -2.19) | 0.2517 vs 0.2499 (-0.0018): does not beat, noise (DM z -1.89) |
| class_prior | direction/ece_pos | 0.0269 vs 0.0179 (-0.0090): does not beat, significantly worse (boot z -2.88) | 0.0422 vs 0.0266 (-0.0156): does not beat, significantly worse (boot z -4.02) | 0.0280 vs 0.0242 (-0.0038): does not beat, noise (boot z -0.40) |
| class_prior | direction/acc | 0.5190 vs 0.5242 (-0.0052): does not beat, noise (DM z -0.35) | 0.5101 vs 0.5301 (-0.0200): does not beat, noise (DM z -1.08) | 0.5038 vs 0.5268 (-0.0230): does not beat, noise (DM z -1.35) |
| class_prior | direction/bal_acc | 0.5200 vs 0.5000 (+0.0200): beats (boot z +2.33) | 0.5156 vs 0.5000 (+0.0156): beats, noise (boot z +1.56) | 0.5018 vs 0.5000 (+0.0018): beats, noise (boot z +0.19) |
| zero_delta | delta/rmse | 285.65 vs 285.65 (+0.00, +0.00%): does not beat | 348.50 vs 348.29 (-0.21, -0.06%): does not beat, noise (DM z -0.36) | 398.74 vs 398.81 (+0.06, +0.02%): beats, noise (DM z +0.16) |
| zero_delta | delta/mae | 194.91 vs 194.91 (+0.00, +0.00%): does not beat | 238.92 vs 238.44 (-0.49, -0.20%): does not beat, noise (DM z -1.49) | 271.52 vs 271.41 (-0.11, -0.04%): does not beat, noise (DM z -0.51) |
| mean_delta | delta/rmse | 285.65 vs 285.55 (-0.09, -0.03%): does not beat, significantly worse (DM z -1.98) | 348.50 vs 348.12 (-0.39, -0.11%): does not beat, noise (DM z -0.66) | 398.74 vs 398.54 (-0.21, -0.05%): does not beat, noise (DM z -0.55) |
| mean_delta | delta/mae | 194.91 vs 194.84 (-0.07, -0.04%): does not beat, noise (DM z -1.87) | 238.92 vs 238.31 (-0.62, -0.26%): does not beat, noise (DM z -1.87) | 271.52 vs 271.26 (-0.26, -0.10%): does not beat, noise (DM z -1.11) |
| const_var | variance/crps | 141.88 vs 148.28 (+6.40, +4.32%): beats (DM z +10.90) | 174.69 vs 181.27 (+6.58, +3.63%): beats (DM z +8.59) | 198.54 vs 206.96 (+8.41, +4.07%): beats (DM z +7.83) |
| const_var | variance/nll | 6.9084 vs 7.2674 (+0.3590): beats (DM z +8.27) | 7.1267 vs 7.4558 (+0.3291): beats (DM z +6.77) | 7.2409 vs 7.5738 (+0.3329): beats (DM z +5.73) |
| const_var | variance/pit_ks | 0.0269 vs 0.0504 (+0.0235): beats (boot z +3.37) | 0.0334 vs 0.0508 (+0.0174): beats (boot z +3.16) | 0.0380 vs 0.0507 (+0.0127): beats, noise (boot z +1.42) |
| const_var | variance/corr_var_err2_spearman | 0.4438 vs 0.0000 (+0.4438): beats (boot z +21.63) | 0.4267 vs 0.0000 (+0.4267): beats (boot z +18.49) | 0.4287 vs 0.0000 (+0.4287): beats (boot z +16.66) |

## Backtest (costs included)

- n_trades: 631
- total_return: -0.0022
- sharpe_net: 0.2426
- sharpe_gross: 0.2426
- sortino: 0.3500
- max_drawdown: 0.0852
- hit_rate: 0.4818
- hit_rate_gross: 0.4818
- profit_factor: 0.9977
- avg_hold_bars: 10.2837
- exposure: 0.4369
- turnover: 1270.1863
- fees_paid: 0.0000
- traded_notional: 12701368.2375
- breakeven_cost_bps: -0.0352
- gross_edge_per_trade_bps: 0.0548
- costs_paid: 0.0000
- gross_pnl: -22.3288
- net_pnl: -22.3288

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 34.3020, indicator 60.5972 (clip 20).
Clipped steps over the run: main 16.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 34.3020 / 7.5706 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3690.0000 / 3923.0000 / 4059.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.9330 / 3.5729 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3667.0000 / 3910.0000 / 4056.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.3691 / 6.1675 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3666.0000 / 3885.0000 / 4058.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.0700 / 14.3092 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4427.0000 / 4752.0000 / 4897.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 17.5998 / 10.7732 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3636.0000 / 3931.0000 / 4109.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 26.2635 / 52.3827 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3688.0000 / 3972.0000 / 4081.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.4865 / 26.2905 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3781.0000 / 4052.0000 / 4261.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 33.6873 / 60.5972 | 9.0000 / 3.0000 | 20.9% / 7.0% | 0.0000 | 3676.0000 / 3870.0000 / 4049.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 30.7391 / 35.8911 | 4.0000 / 2.0000 | 9.3% / 4.7% | 0.0000 | 3659.0000 / 3913.0000 / 4038.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.068 (corr skip/tower=-0.914), h1=0.045 (corr skip/tower=-0.292), h2=0.280 (corr skip/tower=-0.561).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-28T03:45:00 .. 2026-02-07T11:15:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.277, long_above 0.5121, short_below 0.4450, median 0.4901. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.22% | +0.24 | +8.52% | 631 |
| buy and hold | -23.70% | -10.12 | +33.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -15.48% .. +16.46%) | -0.17% | -0.04 | | |

The random null enters at the strategy's rate (0.0755 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 51% of its seeds on net return, 53% on net Sharpe and 51% on gross return.
