# Evaluation report - dev split - run `20261201T220551Z-006d0d20-db0cf07b-hyg_noVC__f-9__s0-38921e`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.6191 | 0.7466 | 0.6004 |
| accuracy | 0.5369 | 0.5198 | 0.5342 |
| balanced accuracy | 0.5341 | 0.5129 | 0.5322 |
| precision (up) | 0.5394 | 0.5227 | 0.5369 |
| recall / sensitivity (up) | 0.6524 | 0.7591 | 0.6319 |
| specificity (down) | 0.4159 | 0.2667 | 0.4325 |
| F1 (up) | 0.5905 | 0.6191 | 0.5805 |
| MCC | 0.0702 | 0.0296 | 0.0657 |
| AUC | 0.5533 | 0.5377 | 0.5505 |
| Brier | 0.2492 | 0.2490 | 0.2484 |
| ECE (positive class) | 0.0295 | 0.0102 | 0.0182 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 3866 / 3301 / 2350 / 2060 | 4730 / 4320 / 1571 / 1501 | 4020 / 3467 / 2642 / 2342 |
| Gaussian readout: calls up | 0.6607 | 0.6727 | 0.7232 |
| Gaussian readout: MCC | 0.0039 | 0.0009 | 0.0215 |
| Gaussian readout: AUC | 0.4978 | 0.5111 | 0.5116 |
| Gaussian readout: Brier | 0.2500 | 0.2496 | 0.2496 |
| Gaussian readout: ECE | 0.0083 | 0.0101 | 0.0055 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.62 | 213.11 | 246.01 |
| RMSE ($), raw heads | 176.98 | 216.28 | 249.83 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.85 | 148.80 | 171.45 |
| MAE ($), raw heads | 124.03 | 151.87 | 175.19 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0001 | 0.0026 | 0.0022 |
| skill vs zero, raw heads | -0.0157 | -0.0273 | -0.0291 |
| EV, served | -0.0001 | 0.0026 | 0.0022 |
| EV, raw heads | -0.0145 | -0.0260 | -0.0262 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0074 | 0.0559 | 0.0536 |
| corr, Spearman, raw heads | 0.0019 | 0.0188 | 0.0176 |
| mean predicted ($), served | 0.92 | 1.17 | 1.67 |
| mean predicted ($), raw heads | 6.01 | 7.80 | 13.24 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.6657 | 0.6699 | 0.7210 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.1537 | 0.1494 | 0.1261 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 90.25 | 109.94 | 127.34 |
| CRPSS vs constant variance | 0.0230 | 0.0225 | 0.0183 |
| NLL | 6.5112 | 6.7069 | 6.8615 |
| PIT KS | 0.0444 | 0.0541 | 0.0539 |
| var / err^2 Spearman | 0.2953 | 0.2805 | 0.2691 |
| coverage of the 90% interval | 0.9129 | 0.9101 | 0.9129 |
| width of the 90% interval ($) | 563.54 | 689.58 | 800.65 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0527 | [0.0282, 0.0776] | WORKS |
| h1 | 0.0700 | [0.0406, 0.1056] | WORKS |
| h2 | 0.0502 | [0.0238, 0.0834] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.154 / h1 0.149 / h2 0.126) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7140 | 0.7012 | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.7034 | 0.5900 | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.4584 | 0.3439 | 0.2860 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6162 | 0.7457 | 0.6776 | 0.4555 |
| expected if the two signs were independent | 0.5369 | 0.5845 | 0.5440 | 0.3335 |

- P(up) unanimity (all three horizons call the same side): 0.7164

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0702 vs 0.0691 (+0.0011): beats, noise (boot z +0.20) | 0.0296 vs 0.0496 (-0.0199): does not beat, noise (boot z -1.16) | 0.0657 vs 0.0527 (+0.0130): beats, noise (boot z +0.96) |
| logreg_lags | direction/auc | 0.5533 vs 0.5537 (-0.0004): does not beat, noise (boot z -0.15) | 0.5377 vs 0.5520 (-0.0143): does not beat, noise (boot z -1.27) | 0.5505 vs 0.5501 (+0.0003): beats, noise (boot z +0.03) |
| logreg_lags | direction/brier | 0.2492 vs 0.2483 (-0.0009): does not beat, significantly worse (DM z -2.52) | 0.2490 vs 0.2481 (-0.0009): does not beat, noise (DM z -1.53) | 0.2484 vs 0.2480 (-0.0004): does not beat, noise (DM z -0.59) |
| logreg_lags | direction/ece_pos | 0.0295 vs 0.0180 (-0.0115): does not beat, significantly worse (boot z -2.68) | 0.0102 vs 0.0061 (-0.0042): does not beat, noise (boot z -0.49) | 0.0182 vs 0.0084 (-0.0098): does not beat, noise (boot z -0.82) |
| logreg_lags | direction/acc | 0.5369 vs 0.5365 (+0.0004): beats, noise (DM z +0.16) | 0.5198 vs 0.5285 (-0.0087): does not beat, noise (DM z -1.15) | 0.5342 vs 0.5279 (+0.0063): beats, noise (DM z +0.79) |
| logreg_lags | direction/bal_acc | 0.5341 vs 0.5332 (+0.0009): beats, noise (boot z +0.34) | 0.5129 vs 0.5214 (-0.0085): does not beat, noise (boot z -1.15) | 0.5322 vs 0.5230 (+0.0092): beats, noise (boot z +1.41) |
| class_prior | direction/mcc | 0.0702 vs 0.0000 (+0.0702): beats (boot z +4.41) | 0.0296 vs 0.0000 (+0.0296): beats, noise (boot z +1.46) | 0.0657 vs 0.0000 (+0.0657): beats (boot z +2.98) |
| class_prior | direction/auc | 0.5533 vs 0.5000 (+0.0533): beats (boot z +5.35) | 0.5377 vs 0.5000 (+0.0377): beats (boot z +2.81) | 0.5505 vs 0.5000 (+0.0505): beats (boot z +3.72) |
| class_prior | direction/brier | 0.2492 vs 0.2499 (+0.0007): beats (DM z +4.05) | 0.2490 vs 0.2498 (+0.0009): beats (DM z +2.07) | 0.2484 vs 0.2499 (+0.0015): beats (DM z +2.77) |
| class_prior | direction/ece_pos | 0.0295 vs 0.0064 (-0.0230): does not beat, significantly worse (boot z -2.34) | 0.0102 vs 0.0027 (-0.0075): does not beat, noise (boot z -1.03) | 0.0182 vs 0.0020 (-0.0162): does not beat, noise (boot z -1.42) |
| class_prior | direction/acc | 0.5369 vs 0.5119 (+0.0250): beats (DM z +2.13) | 0.5198 vs 0.5140 (+0.0058): beats, noise (DM z +0.50) | 0.5342 vs 0.5101 (+0.0241): beats, noise (DM z +1.49) |
| class_prior | direction/bal_acc | 0.5341 vs 0.5000 (+0.0341): beats (boot z +4.41) | 0.5129 vs 0.5000 (+0.0129): beats, noise (boot z +1.46) | 0.5322 vs 0.5000 (+0.0322): beats (boot z +2.98) |
| zero_delta | delta/rmse | 175.62 vs 175.61 (-0.01, -0.01%): does not beat, noise (DM z -0.12) | 213.11 vs 213.39 (+0.28, +0.13%): beats, noise (DM z +1.11) | 246.01 vs 246.28 (+0.27, +0.11%): beats, noise (DM z +0.98) |
| zero_delta | delta/mae | 122.85 vs 122.85 (+0.01, +0.00%): beats, noise (DM z +0.08) | 148.80 vs 148.95 (+0.14, +0.10%): beats, noise (DM z +0.97) | 171.45 vs 171.67 (+0.22, +0.13%): beats, noise (DM z +1.38) |
| mean_delta | delta/rmse | 175.62 vs 175.61 (-0.01, -0.01%): does not beat, noise (DM z -0.10) | 213.11 vs 213.39 (+0.28, +0.13%): beats, noise (DM z +1.12) | 246.01 vs 246.28 (+0.28, +0.11%): beats, noise (DM z +0.98) |
| mean_delta | delta/mae | 122.85 vs 122.87 (+0.02, +0.02%): beats, noise (DM z +0.31) | 148.80 vs 148.97 (+0.17, +0.11%): beats, noise (DM z +1.09) | 171.45 vs 171.71 (+0.26, +0.15%): beats, noise (DM z +1.43) |
| const_var | variance/crps | 90.25 vs 92.37 (+2.12, +2.30%): beats (DM z +6.86) | 109.94 vs 112.47 (+2.53, +2.25%): beats (DM z +5.06) | 127.34 vs 129.71 (+2.38, +1.83%): beats (DM z +3.15) |
| const_var | variance/nll | 6.5112 vs 6.5876 (+0.0765): beats (DM z +4.43) | 6.7069 vs 6.7821 (+0.0752): beats (DM z +3.73) | 6.8615 vs 6.9254 (+0.0639): beats (DM z +2.46) |
| const_var | variance/pit_ks | 0.0444 vs 0.0644 (+0.0200): beats (boot z +2.82) | 0.0541 vs 0.0740 (+0.0199): beats (boot z +2.55) | 0.0539 vs 0.0767 (+0.0228): beats (boot z +3.05) |
| const_var | variance/corr_var_err2_spearman | 0.2953 vs 0.0000 (+0.2953): beats (boot z +11.53) | 0.2805 vs 0.0000 (+0.2805): beats (boot z +10.17) | 0.2691 vs 0.0000 (+0.2691): beats (boot z +8.92) |

## Backtest (costs included)

- n_trades: 563
- total_return: 0.0348
- sharpe_net: 3.0718
- sharpe_gross: 3.0718
- sortino: 4.1429
- max_drawdown: 0.0505
- hit_rate: 0.6501
- hit_rate_gross: 0.6501
- profit_factor: 1.0610
- avg_hold_bars: 8.2948
- exposure: 0.3145
- turnover: 1171.9553
- fees_paid: 0.0000
- traded_notional: 11719206.2357
- breakeven_cost_bps: 0.5934
- gross_edge_per_trade_bps: 0.6438
- costs_paid: 0.0000
- gross_pnl: 347.6870
- net_pnl: 347.6870

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 32.9391, indicator 96.8039 (clip 20).
Clipped steps over the run: main 8.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8364 / 4.8415 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1587 / 1.6362 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.8771 / 10.0048 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.8549 / 8.0753 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.4621 / 12.5809 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.4580 / 30.1797 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 18.4669 / 32.7225 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 17.3948 / 34.1163 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3331.0000 / 3613.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 32.9391 / 96.8039 | 7.0000 / 5.0000 | 16.3% / 11.6% | 0.0000 | 3321.0000 / 3609.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.005 (corr skip/tower=-0.207), h1=0.588 (corr skip/tower=-0.155), h2=0.703 (corr skip/tower=-0.264).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7091, long_above 0.5200, short_below 0.4888, median 0.5031. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.48% | +3.07 | +5.05% | 563 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.97% .. +10.16%) | +0.91% | +0.98 | | |

The random null enters at the strategy's rate (0.0553 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 69% of its seeds on net return, 66% on net Sharpe and 69% on gross return.
