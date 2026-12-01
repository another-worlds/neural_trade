# Evaluation report - dev split - run `20261201T171516Z-006d0d20-96c4668e-skipfix__f-9__s0-7613b1`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.6591 | 0.7781 | 0.6195 |
| accuracy | 0.5322 | 0.5185 | 0.5206 |
| balanced accuracy | 0.5284 | 0.5107 | 0.5182 |
| precision (up) | 0.5334 | 0.5209 | 0.5249 |
| recall / sensitivity (up) | 0.6868 | 0.7885 | 0.6374 |
| specificity (down) | 0.3700 | 0.2329 | 0.3991 |
| F1 (up) | 0.6005 | 0.6273 | 0.5757 |
| MCC | 0.0599 | 0.0257 | 0.0375 |
| AUC | 0.5435 | 0.5364 | 0.5332 |
| Brier | 0.2492 | 0.2492 | 0.2491 |
| ECE (positive class) | 0.0236 | 0.0098 | 0.0112 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 4070 / 3560 / 2091 / 1856 | 4913 / 4519 / 1372 / 1318 | 4055 / 3671 / 2438 / 2307 |
| Gaussian readout: calls up | 0.5680 | 0.6154 | 0.6554 |
| Gaussian readout: MCC | -0.0014 | 0.0018 | 0.0000 |
| Gaussian readout: AUC | 0.5077 | 0.5024 | 0.5022 |
| Gaussian readout: Brier | 0.2500 | 0.2499 | 0.2500 |
| Gaussian readout: ECE | 0.0115 | 0.0127 | 0.0089 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.59 | 213.37 | 246.23 |
| RMSE ($), raw heads | 176.56 | 215.77 | 249.84 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.84 | 148.93 | 171.65 |
| MAE ($), raw heads | 123.55 | 150.80 | 175.10 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0002 | 0.0001 | 0.0004 |
| skill vs zero, raw heads | -0.0109 | -0.0224 | -0.0291 |
| EV, served | 0.0002 | 0.0001 | 0.0004 |
| EV, raw heads | -0.0109 | -0.0222 | -0.0279 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0171 | 0.0115 | 0.0280 |
| corr, Spearman, raw heads | 0.0178 | 0.0093 | 0.0140 |
| mean predicted ($), served | -0.00 | 0.19 | 0.38 |
| mean predicted ($), raw heads | -0.05 | 3.24 | 8.86 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.5731 | 0.6200 | 0.6588 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.0788 | 0.0573 | 0.0428 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 90.47 | 110.44 | 127.76 |
| CRPSS vs constant variance | 0.0206 | 0.0181 | 0.0151 |
| NLL | 6.5852 | 6.8145 | 6.9532 |
| PIT KS | 0.0213 | 0.0242 | 0.0257 |
| var / err^2 Spearman | 0.2666 | 0.2477 | 0.2362 |
| coverage of the 90% interval | 0.9129 | 0.9086 | 0.9119 |
| width of the 90% interval ($) | 563.23 | 688.21 | 800.05 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0418 | [0.0179, 0.0684] | WORKS |
| h1 | 0.0714 | [0.0387, 0.1062] | WORKS |
| h2 | 0.0404 | [0.0098, 0.0777] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.079 / h1 0.057 / h2 0.043) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8278 | 0.7187 | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.8113 | 0.6117 | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.6646 | 0.3984 | 0.2860 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7158 | 0.7568 | 0.7514 | 0.5719 |
| expected if the two signs were independent | 0.5227 | 0.5676 | 0.5356 | 0.3716 |

- P(up) unanimity (all three horizons call the same side): 0.7852

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0599 vs 0.0691 (-0.0092): does not beat, noise (boot z -0.87) | 0.0257 vs 0.0496 (-0.0238): does not beat, noise (boot z -1.82) | 0.0375 vs 0.0527 (-0.0152): does not beat, noise (boot z -1.22) |
| logreg_lags | direction/auc | 0.5435 vs 0.5537 (-0.0101): does not beat, noise (boot z -1.74) | 0.5364 vs 0.5520 (-0.0156): does not beat, significantly worse (boot z -2.14) | 0.5332 vs 0.5501 (-0.0170): does not beat, significantly worse (boot z -2.52) |
| logreg_lags | direction/brier | 0.2492 vs 0.2483 (-0.0009): does not beat, significantly worse (DM z -2.47) | 0.2492 vs 0.2481 (-0.0012): does not beat, significantly worse (DM z -2.37) | 0.2491 vs 0.2480 (-0.0012): does not beat, noise (DM z -1.89) |
| logreg_lags | direction/ece_pos | 0.0236 vs 0.0180 (-0.0056): does not beat, noise (boot z -1.05) | 0.0098 vs 0.0061 (-0.0037): does not beat, noise (boot z -0.49) | 0.0112 vs 0.0084 (-0.0028): does not beat, noise (boot z -0.26) |
| logreg_lags | direction/acc | 0.5322 vs 0.5365 (-0.0043): does not beat, noise (DM z -0.87) | 0.5185 vs 0.5285 (-0.0100): does not beat, noise (DM z -1.87) | 0.5206 vs 0.5279 (-0.0073): does not beat, noise (DM z -0.98) |
| logreg_lags | direction/bal_acc | 0.5284 vs 0.5332 (-0.0048): does not beat, noise (boot z -0.95) | 0.5107 vs 0.5214 (-0.0107): does not beat, significantly worse (boot z -1.97) | 0.5182 vs 0.5230 (-0.0048): does not beat, noise (boot z -0.78) |
| class_prior | direction/mcc | 0.0599 vs 0.0000 (+0.0599): beats (boot z +3.48) | 0.0257 vs 0.0000 (+0.0257): beats, noise (boot z +1.24) | 0.0375 vs 0.0000 (+0.0375): beats, noise (boot z +1.60) |
| class_prior | direction/auc | 0.5435 vs 0.5000 (+0.0435): beats (boot z +4.07) | 0.5364 vs 0.5000 (+0.0364): beats (boot z +2.65) | 0.5332 vs 0.5000 (+0.0332): beats (boot z +2.19) |
| class_prior | direction/brier | 0.2492 vs 0.2499 (+0.0007): beats (DM z +3.63) | 0.2492 vs 0.2498 (+0.0006): beats (DM z +2.19) | 0.2491 vs 0.2499 (+0.0008): beats, noise (DM z +1.84) |
| class_prior | direction/ece_pos | 0.0236 vs 0.0064 (-0.0172): does not beat, noise (boot z -1.83) | 0.0098 vs 0.0027 (-0.0071): does not beat, noise (boot z -0.94) | 0.0112 vs 0.0020 (-0.0092): does not beat, noise (boot z -0.93) |
| class_prior | direction/acc | 0.5322 vs 0.5119 (+0.0203): beats, noise (DM z +1.79) | 0.5185 vs 0.5140 (+0.0045): beats, noise (DM z +0.43) | 0.5206 vs 0.5101 (+0.0105): beats, noise (DM z +0.65) |
| class_prior | direction/bal_acc | 0.5284 vs 0.5000 (+0.0284): beats (boot z +3.49) | 0.5107 vs 0.5000 (+0.0107): beats, noise (boot z +1.24) | 0.5182 vs 0.5000 (+0.0182): beats, noise (boot z +1.60) |
| zero_delta | delta/rmse | 175.59 vs 175.61 (+0.02, +0.01%): beats, noise (DM z +0.48) | 213.37 vs 213.39 (+0.01, +0.01%): beats, noise (DM z +0.22) | 246.23 vs 246.28 (+0.05, +0.02%): beats, noise (DM z +0.64) |
| zero_delta | delta/mae | 122.84 vs 122.85 (+0.01, +0.01%): beats, noise (DM z +0.42) | 148.93 vs 148.95 (+0.01, +0.01%): beats, noise (DM z +0.35) | 171.65 vs 171.67 (+0.03, +0.02%): beats, noise (DM z +0.53) |
| mean_delta | delta/rmse | 175.59 vs 175.61 (+0.02, +0.01%): beats, noise (DM z +0.49) | 213.37 vs 213.39 (+0.02, +0.01%): beats, noise (DM z +0.25) | 246.23 vs 246.28 (+0.05, +0.02%): beats, noise (DM z +0.58) |
| mean_delta | delta/mae | 122.84 vs 122.87 (+0.03, +0.02%): beats, noise (DM z +0.87) | 148.93 vs 148.97 (+0.04, +0.03%): beats, noise (DM z +0.81) | 171.65 vs 171.71 (+0.06, +0.04%): beats, noise (DM z +0.88) |
| const_var | variance/crps | 90.47 vs 92.37 (+1.90, +2.06%): beats (DM z +5.67) | 110.44 vs 112.47 (+2.03, +1.81%): beats (DM z +3.79) | 127.76 vs 129.71 (+1.96, +1.51%): beats (DM z +2.61) |
| const_var | variance/nll | 6.5852 vs 6.5876 (+0.0024): beats, noise (DM z +0.08) | 6.8145 vs 6.7821 (-0.0325): does not beat, noise (DM z -0.86) | 6.9532 vs 6.9254 (-0.0278): does not beat, noise (DM z -0.70) |
| const_var | variance/pit_ks | 0.0213 vs 0.0644 (+0.0431): beats (boot z +6.33) | 0.0242 vs 0.0740 (+0.0498): beats (boot z +5.30) | 0.0257 vs 0.0767 (+0.0511): beats (boot z +4.99) |
| const_var | variance/corr_var_err2_spearman | 0.2666 vs 0.0000 (+0.2666): beats (boot z +10.08) | 0.2477 vs 0.0000 (+0.2477): beats (boot z +8.38) | 0.2362 vs 0.0000 (+0.2362): beats (boot z +7.42) |

## Backtest (costs included)

- n_trades: 558
- total_return: 0.0751
- sharpe_net: 6.3290
- sharpe_gross: 6.3290
- sortino: 8.7041
- max_drawdown: 0.0512
- hit_rate: 0.5950
- hit_rate_gross: 0.5950
- profit_factor: 1.1277
- avg_hold_bars: 7.9964
- exposure: 0.3005
- turnover: 1195.2284
- fees_paid: 0.0000
- traded_notional: 11951984.5348
- breakeven_cost_bps: 1.2566
- gross_edge_per_trade_bps: 1.3352
- costs_paid: 0.0000
- gross_pnl: 750.9170
- net_pnl: 750.9170

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 165.4186, indicator 706.8539 (clip 20).
Clipped steps over the run: main 24.0000, indicator 40.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 33.1408 / 18.7459 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 6.1275 / 9.6481 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 164.0512 / 706.8539 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.7311 / 8.1766 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.7225 / 72.0197 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.0797 / 29.5517 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 73.3057 / 222.0232 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 128.2027 / 198.7743 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3331.0000 / 3613.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 19.0032 / 47.7206 | 0.0000 / 5.0000 | 0.0% / 11.6% | 0.0000 | 3321.0000 / 3609.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 45.2929 / 109.1064 | 5.0000 / 11.0000 | 11.6% / 25.6% | 0.0000 | 3341.0000 / 3623.0000 / 3837.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 165.4186 / 296.0649 | 13.0000 / 11.0000 | 30.2% / 25.6% | 0.0000 | 3311.0000 / 3642.0000 / 3834.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.834 (corr skip/tower=-0.100), h1=0.795 (corr skip/tower=-0.319), h2=0.791 (corr skip/tower=0.069).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4735, long_above 0.5187, short_below 0.4913, median 0.5028. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +7.51% | +6.33 | +5.12% | 558 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.26% .. +10.07%) | +0.84% | +0.91 | | |

The random null enters at the strategy's rate (0.0537 per flat bar), holds 8 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 89% of its seeds on net return, 83% on net Sharpe and 89% on gross return.
