# Evaluation report - dev split - run `20261201T204941Z-006d0d20-7fe61ec0-hygiene__f-8__s0-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10177 | 11016 | 11567 |
| n_eff of the scored moves (n scored // bars ahead) | 1017 | 734 | 578 |
| true up-rate | 0.4884 | 0.4898 | 0.4923 |
| calls up (predicted up-rate) | 0.2155 | 0.2635 | 0.2966 |
| accuracy | 0.5398 | 0.5384 | 0.5391 |
| balanced accuracy | 0.5332 | 0.5336 | 0.5360 |
| precision (up) | 0.5654 | 0.5536 | 0.5529 |
| recall / sensitivity (up) | 0.2495 | 0.2978 | 0.3332 |
| specificity (down) | 0.8170 | 0.7694 | 0.7388 |
| F1 (up) | 0.3462 | 0.3873 | 0.4158 |
| MCC | 0.0808 | 0.0763 | 0.0788 |
| AUC | 0.5615 | 0.5571 | 0.5608 |
| Brier | 0.2479 | 0.2480 | 0.2478 |
| ECE (positive class) | 0.0186 | 0.0169 | 0.0145 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0116 | 0.0102 | 0.0077 |
| TP / FP / TN / FN | 1240 / 953 / 4254 / 3730 | 1607 / 1296 / 4324 / 3789 | 1897 / 1534 / 4339 / 3797 |
| Gaussian readout: calls up | 0.6265 | 0.4541 | 0.5698 |
| Gaussian readout: MCC | 0.0858 | 0.1057 | 0.0864 |
| Gaussian readout: AUC | 0.5508 | 0.5595 | 0.5646 |
| Gaussian readout: Brier | 0.2496 | 0.2493 | 0.2499 |
| Gaussian readout: ECE | 0.0341 | 0.0470 | 0.0409 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 146.82 | 178.56 | 203.26 |
| RMSE ($), raw heads | 147.17 | 179.71 | 205.10 |
| RMSE ($), zero prediction | 146.86 | 178.61 | 203.27 |
| MAE ($), served | 91.02 | 111.63 | 129.00 |
| MAE ($), raw heads | 91.08 | 111.74 | 129.41 |
| MAE ($), zero prediction | 91.11 | 111.83 | 129.04 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0005 | 0.0006 | 0.0001 |
| skill vs zero, raw heads | -0.0042 | -0.0124 | -0.0181 |
| EV, served | 0.0006 | 0.0007 | 0.0001 |
| EV, raw heads | -0.0025 | -0.0118 | -0.0163 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0367 | 0.0282 | 0.0313 |
| corr, Spearman, raw heads | 0.0765 | 0.0859 | 0.0826 |
| mean predicted ($), served | 0.42 | 0.31 | 0.07 |
| mean predicted ($), raw heads | 4.49 | 2.60 | 5.83 |
| mean realised ($) | -1.74 | -2.55 | -3.36 |
| share predicted up, raw heads | 0.6278 | 0.4288 | 0.5709 |
| share realised up | 0.4942 | 0.4905 | 0.4920 |
| shrink beta (served = beta x raw, fit on cal) | 0.0927 | 0.1183 | 0.0112 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 68.68 | 84.94 | 97.17 |
| CRPSS vs constant variance | 0.1080 | 0.0981 | 0.1016 |
| NLL | 6.3506 | 6.5822 | 6.7769 |
| PIT KS | 0.0784 | 0.0739 | 0.0618 |
| var / err^2 Spearman | 0.3289 | 0.3103 | 0.3025 |
| coverage of the 90% interval | 0.8988 | 0.8976 | 0.8967 |
| width of the 90% interval ($) | 398.83 | 493.91 | 571.54 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0494 | [0.0133, 0.0882] | WORKS |
| h1 | 0.0410 | [0.0119, 0.0763] | WORKS |
| h2 | 0.0437 | [0.0070, 0.0818] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.093 / h1 0.118 / h2 0.011) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6856 | 0.7495 | 0.5916 |
| abs(d h1) <= abs(d h2) | 0.6648 | 0.0504 | 0.5686 |
| full chain h0 <= h1 <= h2 | 0.3969 | 0.0029 | 0.3030 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5031 | 0.7624 | 0.6506 | 0.4107 |
| expected if the two signs were independent | 0.4199 | 0.5368 | 0.4678 | 0.2582 |

- P(up) unanimity (all three horizons call the same side): 0.8697

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0808 vs 0.0858 (-0.0050): does not beat, noise (boot z -0.53) | 0.0763 vs 0.0813 (-0.0050): does not beat, noise (boot z -0.59) | 0.0788 vs 0.0696 (+0.0091): beats, noise (boot z +0.70) |
| logreg_lags | direction/auc | 0.5615 vs 0.5660 (-0.0045): does not beat, noise (boot z -0.79) | 0.5571 vs 0.5574 (-0.0003): does not beat, noise (boot z -0.06) | 0.5608 vs 0.5612 (-0.0004): does not beat, noise (boot z -0.05) |
| logreg_lags | direction/brier | 0.2479 vs 0.2481 (+0.0002): beats, noise (DM z +0.88) | 0.2480 vs 0.2481 (+0.0001): beats, noise (DM z +0.52) | 0.2478 vs 0.2483 (+0.0005): beats, noise (DM z +1.32) |
| logreg_lags | direction/ece_pos | 0.0186 vs 0.0234 (+0.0048): beats, noise (boot z +1.15) | 0.0169 vs 0.0198 (+0.0028): beats, noise (boot z +0.81) | 0.0145 vs 0.0159 (+0.0014): beats, noise (boot z +0.26) |
| logreg_lags | direction/acc | 0.5398 vs 0.5401 (-0.0003): does not beat, noise (DM z -0.08) | 0.5384 vs 0.5389 (-0.0005): does not beat, noise (DM z -0.13) | 0.5391 vs 0.5330 (+0.0061): beats, noise (DM z +0.96) |
| logreg_lags | direction/bal_acc | 0.5332 vs 0.5326 (+0.0007): beats, noise (boot z +0.17) | 0.5336 vs 0.5330 (+0.0006): beats, noise (boot z +0.15) | 0.5360 vs 0.5286 (+0.0074): beats, noise (boot z +1.20) |
| class_prior | direction/mcc | 0.0808 vs 0.0000 (+0.0808): beats (boot z +3.82) | 0.0763 vs 0.0000 (+0.0763): beats (boot z +3.36) | 0.0788 vs 0.0000 (+0.0788): beats (boot z +2.93) |
| class_prior | direction/auc | 0.5615 vs 0.5000 (+0.0615): beats (boot z +4.89) | 0.5571 vs 0.5000 (+0.0571): beats (boot z +4.30) | 0.5608 vs 0.5000 (+0.0608): beats (boot z +3.89) |
| class_prior | direction/brier | 0.2479 vs 0.2499 (+0.0019): beats (DM z +3.96) | 0.2480 vs 0.2499 (+0.0019): beats (DM z +3.40) | 0.2478 vs 0.2499 (+0.0022): beats (DM z +2.98) |
| class_prior | direction/ece_pos | 0.0186 vs 0.0013 (-0.0173): does not beat, significantly worse (boot z -2.07) | 0.0169 vs 0.0006 (-0.0163): does not beat, noise (boot z -1.78) | 0.0145 vs 0.0003 (-0.0142): does not beat, noise (boot z -1.54) |
| class_prior | direction/acc | 0.5398 vs 0.5116 (+0.0282): beats (DM z +2.73) | 0.5384 vs 0.5102 (+0.0282): beats (DM z +2.33) | 0.5391 vs 0.5077 (+0.0314): beats (DM z +2.11) |
| class_prior | direction/bal_acc | 0.5332 vs 0.5000 (+0.0332): beats (boot z +3.87) | 0.5336 vs 0.5000 (+0.0336): beats (boot z +3.38) | 0.5360 vs 0.5000 (+0.0360): beats (boot z +2.96) |
| zero_delta | delta/rmse | 146.82 vs 146.86 (+0.04, +0.03%): beats, noise (DM z +1.39) | 178.56 vs 178.61 (+0.05, +0.03%): beats, noise (DM z +0.65) | 203.26 vs 203.27 (+0.01, +0.00%): beats, noise (DM z +0.94) |
| zero_delta | delta/mae | 91.02 vs 91.11 (+0.09, +0.10%): beats (DM z +3.63) | 111.63 vs 111.83 (+0.20, +0.18%): beats (DM z +3.04) | 129.00 vs 129.04 (+0.03, +0.02%): beats (DM z +3.56) |
| mean_delta | delta/rmse | 146.82 vs 146.88 (+0.06, +0.04%): beats, noise (DM z +0.48) | 178.56 vs 178.66 (+0.10, +0.05%): beats, noise (DM z +0.40) | 203.26 vs 203.34 (+0.08, +0.04%): beats, noise (DM z +0.26) |
| mean_delta | delta/mae | 91.02 vs 91.16 (+0.15, +0.16%): beats, noise (DM z +1.43) | 111.63 vs 111.89 (+0.26, +0.23%): beats, noise (DM z +1.39) | 129.00 vs 129.17 (+0.16, +0.13%): beats, noise (DM z +0.64) |
| const_var | variance/crps | 68.68 vs 76.99 (+8.31, +10.80%): beats (DM z +19.77) | 84.94 vs 94.18 (+9.24, +9.81%): beats (DM z +14.00) | 97.17 vs 108.15 (+10.99, +10.16%): beats (DM z +12.60) |
| const_var | variance/nll | 6.3506 vs 6.4903 (+0.1398): beats (DM z +2.09) | 6.5822 vs 6.6867 (+0.1044): beats, noise (DM z +1.43) | 6.7769 vs 6.8194 (+0.0425): beats, noise (DM z +0.38) |
| const_var | variance/pit_ks | 0.0784 vs 0.1575 (+0.0792): beats (boot z +9.04) | 0.0739 vs 0.1581 (+0.0842): beats (boot z +8.23) | 0.0618 vs 0.1590 (+0.0972): beats (boot z +7.96) |
| const_var | variance/corr_var_err2_spearman | 0.3289 vs 0.0000 (+0.3289): beats (boot z +13.42) | 0.3103 vs 0.0000 (+0.3103): beats (boot z +12.08) | 0.3025 vs 0.0000 (+0.3025): beats (boot z +11.12) |

## Backtest (costs included)

- n_trades: 333
- total_return: 0.0012
- sharpe_net: 0.2928
- sharpe_gross: 0.2928
- sortino: 0.3870
- max_drawdown: 0.0445
- hit_rate: 0.5465
- hit_rate_gross: 0.5465
- profit_factor: 1.0038
- avg_hold_bars: 12.9339
- exposure: 0.2901
- turnover: 658.2959
- fees_paid: 0.0000
- traded_notional: 6582611.0355
- breakeven_cost_bps: 0.0368
- gross_edge_per_trade_bps: 0.0687
- costs_paid: 0.0000
- gross_pnl: 12.0960
- net_pnl: 12.0960

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 30.8095, indicator 47.0934 (clip 20).
Clipped steps over the run: main 4.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8095 / 4.2265 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3398.0000 / 3649.0000 / 3879.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.1431 / 7.6912 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3382.0000 / 3632.0000 / 3821.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.0181 / 2.0510 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3359.0000 / 3696.0000 / 3819.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.4240 / 6.0483 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4043.0000 / 4389.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.3222 / 31.3149 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3382.0000 / 3620.0000 / 3803.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.8152 / 47.0934 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3324.0000 / 3640.0000 / 3803.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 26.1190 / 22.3082 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3544.0000 / 3802.0000 / 3966.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 20.3315 / 25.0269 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3377.0000 / 3634.0000 / 3780.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.891 (corr skip/tower=0.514), h1=0.988 (corr skip/tower=-0.148), h2=0.884 (corr skip/tower=0.200).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-20T17:20:00 .. 2026-03-31T00:50:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5499, long_above 0.5221, short_below 0.4610, median 0.4891. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.12% | +0.29 | +4.45% | 333 |
| buy and hold | -3.74% | -2.66 | +9.63% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.69% .. +6.86%) | +0.63% | +0.87 | | |

The random null enters at the strategy's rate (0.0316 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 47% of its seeds on net return, 47% on net Sharpe and 47% on gross return.
